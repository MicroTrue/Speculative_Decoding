# Phase B5-A3 · Weighting analysis and scaled training preparation

Completed December 5, 2026, Asia/Shanghai.

The B5-B experiment is frozen for **M2, M3, M3-Random and M-Entropy**.
Each method uses the same 1,080 examples, 49,987 supervised positions and
three-pass optimizer schedule. The teacher cache is the verified B5-A2
release. Held-out scores only enter the validation strata.
[Frozen experiment](../configs/b5/training/experiments.json) · [Teacher supervision](teacher-supervision-b5a2-2026-12-04.md)

## Supervision and initialization

The preparation verified the B5-A2 completion and cache manifest fingerprints,
the pinned model and tokenizer, all example IDs, causal positions and
reference IDs, and the raw sensitivity and entropy arrays against the cache
index. It opened all 1,080 training shards through the existing lazy KD
dataset, which re-tokenized the examples and checked each shard checksum.
Training and held-out source group IDs remained disjoint. The server cache
stays under `/storage/spec_dec/b5a2-supervision-2026-12-04/`.
[Archived aligned training cohort](summaries/b5bc/README.md) · [Frozen plan checksums](../configs/b5/training/SHA256SUMS)

The common adapter was freshly initialized on CPU from the pinned draft
using seed 42. Its tensor fingerprint,
`da5f38c15cf63471c37e82583ce15e00a0b810a234825e54b16af718007526a0`,
matches the original untrained initialization. All four methods start
from that same frozen tensor file. Training uses FP32 SDPA, LoRA rank 16,
alpha 32, dropout 0, AdamW with constant learning rate `1e-4`, weight decay
`0.01`, gradient clipping at `1.0`, gradient checkpointing and microbatch
size one. Optimizer windows contain ten examples, the same as B4.
[Archived common initialization](summaries/b5bc/README.md)

## Weighting and allocation

All fits used only the 49,987 training positions. M3 uses global linear
P95 scaling clipped to [0,1] with α = 1. M3-Random uses the same weights
permuted within each workload and context category. The exact multiset
matched in every such cell, and 83.89% of positions changed weight.
The same B4 entropy definition is used for M-Entropy. Its α was solved to
match the added weight above one in primary M3.

| Training cohort | Raw sensitivity median | P90 | P95 | P99 | Teacher entropy P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 0.01683 | 0.21750 | 2.30226 | 3.71999 | 4.52669 |
| Retrieval | 1.57691 | 3.42747 | 5.89160 | 10.77899 | 0.02847 |
| PG-19 | 0.03377 | 0.16754 | 0.29624 | 1.24797 | 5.08272 |
| UltraChat | 0.00143 | 0.05881 | 0.12083 | 0.74406 | 2.79122 |

| Method | Effective α | Added mass | ESS (% of 49,987) | Clipped | Weight ≤ 1.01 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 | 0 | 0 | 49,987.0 (100.00%) | 0% | 100.00% |
| M3 | 1.000000 | 3,819.473 | 47,828.2 (95.68%) | 5.00% | 55.60% |
| M3-Random | 1.000000 | 3,819.473 | 47,828.2 (95.68%) | 5.00% | 55.60% |
| M-Entropy | 0.229398 | 3,819.473 | 49,762.9 (99.55%) | 5.00% | 27.26% |
| Workload P95 diagnostic | 0.404383 | 3,819.473 | 49,488.2 (99.00%) | 5.00% | 35.93% |

Clipping counts feature values strictly above the corresponding P95
denominator. The companion analysis records per-workload and global
distribution summaries, exact clipping and cap fractions, weight mass by
context and sensitivity quintile, and concentration across the 226 source
groups. [Training-only fit](../configs/b5/training/normalization.json) · [Complete distributions and allocations](../configs/b5/training/weight-analysis.json) · [Archived frozen primary arrays](summaries/b5bc/README.md)

| Method | Retrieval total / added share | PG-19 total / added share | UltraChat total / added share |
| --- | ---: | ---: | ---: |
| M2 | 10.05% / — | 49.93% / — | 40.01% / — |
| M3 and M3-Random | 14.03% / 66.15% | 48.17% / 25.13% | 37.79% / 8.72% |
| M-Entropy | 9.35% / 0.11% | 51.67% / 74.41% | 38.98% / 25.49% |
| Workload P95 diagnostic | 10.37% / 14.56% | 50.32% / 55.43% | 39.30% / 30.00% |

B5's global sensitivity P95 is **2.30226 nats**, up from **0.52548** in
B4. M3's mean added weight fell from 0.11655 to 0.07641 per position, and
retrieval's share of added mass rose from **30.44% to 66.15%**. Entropy's
effective α fell from 0.34367 to 0.22940. The top ten source groups account
for 12.50% of the added mass under M3, 13.56% under M3-Random and 17.57%
under M-Entropy.

Global M3 still preferentially weights high-sensitivity PG-19 positions.
PG-19 Q5 averages **+0.14061** weight per token versus **+0.04041** under
M3-Random. It receives 701.90 units, about 73% of all added weight within
PG-19, and 2.64% of its positions hit the cap. The mass-matched workload
P95 diagnostic moves PG-19's share of added mass to **55.43%**
and raises mean PG-19 Q5 added weight to **+0.26171**. Its only role in
this phase is to measure the effect of the normalization choice.
[Archived diagnostic weight array](summaries/b5bc/README.md)

## Matched exposure and validation

| Pass | Cumulative updates | Examples | Causal input tokens | Supervised positions |
| --- | ---: | ---: | ---: | ---: |
| 1 | 108 | 1,080 | 4,990,412 | 49,987 |
| 2 | 216 | 2,160 | 9,980,824 | 99,974 |
| 3 | 324 | 3,240 | 14,971,236 | 149,961 |

Causal input tokens exclude the final reference token of every example.
The B5-A1 accounting includes those reference tokens, giving 4,991,492
tokens per pass. Every pass includes all examples exactly once. Only 82
PG-19 books and 83 UltraChat conversations are available for 108 windows,
so every window contains retrieval and at least one natural workload. Each
pass has **57 three-workload**, **25 retrieval/PG-19** and
**26 retrieval/UltraChat** windows. Among the schedules that keep every
window mixed, 57 is the maximum number of three-workload windows. Across
the full schedule, windows contain 22,230–74,619 causal input tokens and
67–1,006 supervised positions. The manifest records the data mix, maximum
example length, causal attention pairs and expected FP32 loss-weight
denominator for each window and method.
[Three-pass order](../configs/b5/training/order.json) · [Optimizer windows](../configs/b5/training/windows.json)

Validation freezes raw training quantiles for each workload. Equal scores
stay in the lower bin. The endpoint is pass three, with passes one and two
retained as trajectories. The primary comparisons are M2/M0, M3/M2,
M3/M3-Random, and M3/M-Entropy. The plan also tests the M3-over-M2 Q5 minus
Q1 interaction, natural-text-only performance, 4K and 8K PG-19, and
UltraChat short-context retention. It reports both token-weighted and
source-group-balanced metrics using 2,000 paired draws at seed 42, stratified
by workload. The prepared analysis verified all 521 frozen samples,
57,373 positions and 140 source groups against B5-A2. The natural-only
cohort contains 55,629 positions in 100 groups. Final test data are
outside these analyses.
[Validation configuration](../configs/b5/training/validation.json) · [Paired analysis code](../evaluation/b5_validation.py)

## Real-model readiness and cost

All four methods passed one isolated optimizer update on the same stress
window. It contained the longest available sample from each workload,
including an 8,703-token causal PG-19 input with 512 supervised positions.
The window included ten examples, 76,158 causal input tokens and 1,036
supervised positions. The trainer reproduced each configured weight
denominator, produced finite nonzero gradients and changed the disposable
adapter. The student base and the frozen adapter file passed their
unchanged-state checks.

| Method | Window seconds | FP32 weight denominator | Peak allocated GiB | Peak reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| M2 | 24.47 | 1,036.0000 | 18.58 | 23.48 |
| M3 | 24.52 | 1,082.9558 | 18.58 | 27.45 |
| M3-Random | 24.47 | 1,108.4780 | 18.58 | 23.48 |
| M-Entropy | 24.59 | 1,111.8354 | 18.58 | 27.45 |

Member A's current loader reloaded all **192 adapter tensors** exactly for
each smoke checkpoint. The training-example reload check also reproduced
the diagnostic logits and argmax exactly. The inference-only export checks
passed for all four disposable adapters, and the production exporter
rejected the one-update smoke under the pass-one budget. The first launch stopped before
an optimizer update because the deployed server copy has no Git metadata.
The successful runs carry the laptop checkout's source commit and the
working-file checksums. The repository CPU suite passed **283 tests in
14.30 seconds**.
[Smoke and resource evidence](summaries/b5a3-readiness.json)

Measured B4 throughput for these methods was **3,651–3,681 causal input
tokens/s** across optimizer windows. Scaling by the exact B5 exposure
gives **0.377–0.380 GPU-hours** for one pass, **0.753–0.759** for two and
**1.130–1.139** for three, per method. All four three-pass runs are
estimated at **4.54 GPU-hours**, or **2.28 hours of optimizer windows**
with two balanced RTX 5090 workers. Queueing, startup, checkpoint reload
and held-out evaluation time are separate. The 12 planned checkpoints
are estimated to use about **300 MiB**. The server had about 91.50 GiB
free on `/storage` and both RTX 5090s were available. Their starting free
memory was approximately 29.41 and 29.81 GiB. The 27.45 GiB observed peak
supports the bounded readiness check. Full-pass allocator behavior and
throughput remain measurements for B5-B.
[B4 measured throughput](matched-budget-training-b4b-2026-12-04.md)

## Reproduction and B5-B execution

Run from the shared repo root. The notes below assume the existing offline
GPU environment. On the research server, set `PYTHONPATH` to the existing
`.cache/b3b-deps` and `.cache/b2a-deps` directories if those dependencies
are outside your Python environment. Set `SOURCE_COMMIT` to the full base
commit from the source checkout before running on a server copy without
Git metadata.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
SUP=/storage/spec_dec/b5a2-supervision-2026-12-04
PLAN=configs/b5/training
SOURCE_COMMIT=0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d
CUDA_VISIBLE_DEVICES= python -m pytest -q tests -p no:cacheprovider
CUDA_VISIBLE_DEVICES= python -m distillation.prepare_b5a3 \
  --supervision-root "$SUP" --output /storage/spec_dec/b5a3-repro
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
# Set GPU0 and GPU1 to the selected physical RTX 5090 UUIDs.
CUDA_VISIBLE_DEVICES="$GPU0" python -m distillation.b5a3_training smoke \
  --supervision-root "$SUP" --plan "$PLAN" --method M2 --gpu-uuid "$GPU0" \
  --source-commit "$SOURCE_COMMIT" --output /storage/spec_dec/b5a3-smoke-repro
```

The following two-worker launch is for B5-B. Use a fresh run root, with
one directory per method.

```bash
RUN=/storage/spec_dec/b5b-comparative
mkdir -p "$RUN"
run_method() {
  CUDA_VISIBLE_DEVICES="$1" python -u -m distillation.b5a3_training train \
    --supervision-root "$SUP" --plan "$PLAN" --method "$2" --gpu-uuid "$1" \
    --source-commit "$SOURCE_COMMIT" --output "$RUN/$2"
}
( run_method "$GPU0" M2 && run_method "$GPU0" M3-Random ) > "$RUN/worker-0.log" 2>&1 &
w0=$!
( run_method "$GPU1" M3 && run_method "$GPU1" M-Entropy ) > "$RUN/worker-1.log" 2>&1 &
w1=$!
wait "$w0"; s0=$?
wait "$w1"; s1=$?
test "$s0" = 0 && test "$s1" = 0
```

To resume a method, use the same plan and source, a fresh output
directory, `--resume` pointed to its checkpoint and one or more
`--metrics-prefix` files in original update order. For Member A, the
export command accepts a verified checkpoint and its frozen pass number.
Optimizer and RNG state remain in the production checkpoint for resuming.
[Member A export and generation configuration](../configs/b5/training/member-a.json)

```bash
python -m distillation.b5a3_training export --plan "$PLAN" --method M2 \
  --checkpoint "$RUN/M2/step-000108" --pass-count 1 --output "$RUN/member-a/M2-pass1"
# After B5-B scoring, reduce B4-C-schema exact alignment rows.
python -m evaluation.b5_validation --plan "$PLAN" --supervision-root "$SUP" \
  --checkpoint-index "$RUN/checkpoint-index.json" --alignment "$RUN/alignment" \
  --output "$RUN/paired-validation"
```

B5-A3 ends with the frozen plan, verified disposable smokes and handoff
configuration. The comparative training and trained-checkpoint validation
are the next phase.
