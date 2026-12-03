# Cost-Aware Long-Range Dependency Distillation

An MLSys course research project investigating whether dependency-aware knowledge distillation can make speculative decoding faster on long-context workloads while preserving short-context performance.

**Status:** Complete-answer validation on 20 families supports a small M2/M3 training smoke. KV-cached decoders, profiling, adapter checks, and the systems benchmark are implemented. All 228 compute-node tests passed, and the completed FP32 GPU benchmark matched target outputs. The untuned draft showed no end-to-end speedup in the small pilot; BF16 output equivalence failed. Training and final PG-19/UltraChat/checkpoint comparisons remain pending. See [A's status](docs/member-a-status.md), [cached systems results](results/cached-systems-2026-12-03.md), and [complete-answer validation](results/answer-validation-2026-11-27.md).

## Research question

Can a small draft model learn when a target model relies on distant information, and can that improve speculative decoding enough to outweigh drafting and verification costs?

Long input sequences do not always require long-range reasoning. The project separates **total context length** from **the distance to relevant evidence**, then tests whether selectively emphasizing dependency-sensitive predictions improves draft–target alignment.

The proposed starting signal is the teacher's next-token distribution change when distant context is removed:

```text
s_t = KL(p_target(. | full context) || p_target(. | recent context))
w_t = 1 + alpha * normalized_and_clipped(s_t)
dependency_weighted_KD = sum_t(w_t * KL(p_target,t || p_draft,t)) / sum_t(w_t)
```

Sensitivity is a proposed proxy that needs validation: truncation and positional changes can also alter predictions. The initial method adds training-time supervision; it does not require a new inference-time scoring step.

## Planned comparisons

| Variant | Description | Purpose |
| --- | --- | --- |
| Target-only | Autoregressive generation with the target | Latency and output reference |
| M0 | Original, untuned draft | Speculative decoding baseline |
| M1 | Conventional forward-KL distillation | Standard distillation baseline |
| M2 | Length-balanced distillation | Control for mixed short/long training exposure |
| M3 | Dependency-weighted distillation | Test sensitivity-based token weighting |
| M4 | Balanced short, long, and dependency-weighted objectives | Test short-context retention |

Initial model candidates from the execution plan are **Qwen2.5-3B-Instruct** (target) and **Qwen2.5-0.5B-Instruct** (draft), beginning with batch size 1 and 1K–8K input contexts. Tokenizer compatibility, model revisions, context limits, precision, and memory use must be verified before runs.

## Evaluation

| Workload | Role | Priority |
| --- | --- | --- |
| RULER-style controlled prompts | Separate context-length and evidence-distance effects | Core |
| PG-19 | Sustained natural-text continuation | Core |
| UltraChat | Short-context performance retention | Core |
| LongBench / NoLiMa | Application generalization and harder retrieval | Optional after core experiments |

Record draft–target KL, top-1 agreement, teacher accuracy, proposed/accepted draft tokens, accepted tokens per verification, output throughput, time per output token, end-to-end latency, peak GPU memory, and training GPU-hours. Measure prefill and decode separately. Acceptance improvements alone do not establish a speedup.

## Repository layout

```text
configs/          Shared experiment manifest template
models/           Pinned preparation, tokenizer checks, and device-aware loading
data/             Paired retrieval prompt generator and dataset preparation notes
distillation/     Planned sensitivity scoring, losses, and training
decoding/         Reference and KV-cached target-only/speculative greedy decoders
analysis/         Complete-answer mismatch scoring, matched controls, and summaries
evaluation/       Correctness, cached benchmarks, adapter checks, and rejection analysis
experiments/      Slurm validation, scoring, and systems benchmark launchers
results/          Curated summaries and artifact references
tests/            Decoder equivalence, stopping/accounting, and loading guards
docs/             Milestones and experiment protocol
.github/          Issue and pull request templates
```

Raw data, model weights, checkpoints, caches, and run outputs are excluded from Git.

## Start here

1. Read the [research proposal](Speculative_Decoding_Research_Proposal.docx) and [two-person execution plan](Speculative_Decoding_Two_Person_Research_Plan%281%29.docx).
2. Follow the [milestones](docs/roadmap.md) and agree on the [experiment protocol](docs/experiment-protocol.md). Use the [data preparation commands](data/README.md#paired-retrieval-data) to prepare the pinned snapshots and generate the paired prompts.
3. Copy `configs/experiment.template.json` to a run-specific config and replace unresolved fields before collecting results.
4. Establish G1: compatible models, reproducible tokenized inputs, and a target-only/assisted greedy output check. Run a small mismatch pilot before scaling training.

Follow [runtime setup](docs/runtime-setup.md) for the environment and reference checks,
then [systems evaluation](docs/systems-evaluation.md) for the cached benchmark.
The uncached reference is for correctness only. Cached M0 pilot measurements are
available and include slowdowns; no training command is implemented yet.
[B's handoff contract](docs/member-b-handoff.md)
specifies the datasets and checkpoints needed for final evaluation.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the two-person workflow and experiment reporting requirements.
