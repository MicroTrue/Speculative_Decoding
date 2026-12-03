# Cached systems implementation and validation — December 2, 2026

Update December 3: job 41551 completed. See [the measured results](cached-systems-2026-12-03.md)
for FP32 correctness, M0 slowdowns, actual rejection correlations, and the isolated
BF16 failure. The queued status below is retained as the submission record.

A's KV-cached decoders, benchmark/profiling runner, adapter/data handoff contract,
and actual-rejection analysis are implemented. CPU validation passed; GPU timing
and rejection measurements remain queued. No new speedup claim is made here.

## Completed validation

- CPU cache-test batch 41534: 224 tests passed; exit code 0.
- Expanded real-pair batch 41544: 228 tests passed, then all nine pinned-pair
  FP32/SDPA CPU checks passed; exit code 0.
- Final syntax/full-test batch 41549: 228 tests passed in 23.84 seconds; exit 0.
- Shell syntax, JSON template, local documentation links, whitespace, and source
  privacy checks passed. Existing source work and the Windows environment were
  preserved; no commit or push was performed.

The real-pair CPU cases use three public prompts and draft lengths 1, 4, and 8:

| Prompt | Output tokens | Cached/HF/uncached equality |
| --- | ---: | --- |
| hello | 3 | Passed at all three draft lengths |
| count | 21 | Passed at all three draft lengths |
| explain | 24 (budget) | Passed at all three draft lengths |

Each case compares cached target-only and cached speculative output with both
uncached target-only output and Transformers cached greedy generation. The
models and tokenizer revisions are the pinned Qwen2.5-3B/0.5B pair from
`configs/model-pair.json`. Precision is FP32 and the attention backend is SDPA.
These CPU checks establish tested correctness only, not GPU speed or BF16 validity.

The tests exercise prefix-dependent cache contents, partial/full acceptance,
first rejection, EOS, bonuses, corrections, output/context budgets, tiny-model
HF equivalence, latency aggregation, adapter hash/revision checks, and correct
joining of verified proposals to reference-prefix-aligned sensitivity positions.

## GPU work submitted

The finalized batch is job **41551**, submitted with a dependency on the passed
CPU job 41549. It requests one GPU for 45 minutes and will run:

1. Full tests inside the GPU allocation.
2. Public prompt correctness/timing at draft lengths 1/4/8, output budget 64,
   one warmup and three timed repetitions per example.
3. Two paired retrieval families spanning all eight length/distance cells,
   output budget 16, using the same timing and correctness protocol.
4. A separate target-only process to measure model residency without the draft.
5. A separate BF16 validity check; failure excludes BF16 speedup claims.
6. Per-method tables, memory metrics, forward-phase profiles, and SVG figures.
7. Actual k=4 proposal acceptance/rejection on the 20-family validation dataset,
   joined to complete-answer sensitivity with paired-family uncertainty.

Slurm estimated a start near **21:27 Asia/Shanghai on December 2** at the last
queue check. This is a scheduler estimate, not a promised start. No other jobs
were interrupted. The superseded pending job 41538 was cancelled and replaced
with the final batch; no running job was cancelled.

Inspect `logs/systems_41551.out`, `logs/systems_41551.err`, and
`results/raw/systems/job-41551/exit-status.txt`. Successful benchmark summaries
and `report.md` are written only after their correctness checks pass. Every
warmup/timed/profiled output must equal the target reference. The batch stops
on an FP32 mismatch rather than reporting invalid speedup. The BF16 check is
isolated and records its own validity outcome.

## Handoff and remaining dependencies

The [B handoff](../docs/member-b-handoff.md) specifies the pinned models, available
pilot findings, provisional 512-token window, adapter files and hash contract,
dataset fields, and proposed retention criteria. The handoff is local; it has not
been externally sent or published.

B still needs to supply frozen PG-19/UltraChat evaluation manifests and trained
M2/M3 adapters, environments, budgets, and cost records. Actual PEFT integration
cannot be claimed validated without a real adapter. The final checkpoint/workload
comparisons and report therefore remain pending even after the queued baseline
finishes. A can inspect baseline speed, acceptance, profiles, and numerical
failures independently while B trains.

See [A's task checklist](../docs/member-a-status.md) and
[systems evaluation/reproduction](../docs/systems-evaluation.md).
