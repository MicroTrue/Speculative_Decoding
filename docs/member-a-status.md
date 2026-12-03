# A's task status — December 3, 2026

Update December 3: job 41551 completed with exit 0. All FP32 benchmark and
160-example rejection outputs matched the target; the optional BF16 check failed.
M0 showed no measured end-to-end speedup on the public/two-family retrieval pilot.
See [completed systems results](../results/cached-systems-2026-12-03.md), which
are reflected in the task statuses below. Final B workload/checkpoint
comparisons remain pending.

A owns systems and evaluation. B owns training and dataset preparation; this
status does not move B's trainer work onto A. Roles and scientific gates follow
[the roadmap](roadmap.md) and [the two-person plan](../Speculative_Decoding_Two_Person_Research_Plan%281%29.docx).

| A deliverable | Status | Evidence / remaining work |
| --- | --- | --- |
| Pinned loading/tokenizer interface | Complete | Linux runtime and pinned pair checks available. |
| Target-only/speculative correctness reference | Complete in tested FP32 cases | Nine short real-pair checks; prior BF16 mismatch retained. |
| Controlled length/distance mismatch pilot | Complete as a validation pilot | 20 families, 160 rows, whole-answer scores and paired uncertainty; final report must retain its sampling limits. |
| Validate B's sensitivity hypothesis | Validation pilot complete | Matched controls and actual rejection support a provisional 512-token window; r=0.284 with actual rejection, not a trained-model benefit. |
| KV-cached target and speculative decoder | FP32 CPU/GPU checks passed | Prefix-dependent rollback/EOS/budget cases, tiny Qwen/HF equivalence, nine real-pair CPU checks, and GPU pilot outputs passed. BF16 failed. |
| Timing/memory instrumentation and launchers | GPU pilot complete | Synchronized request/prefill timing, separate GPU-event profiling, explicit residency and repeated paired summaries are recorded. |
| Target-only/M0 speed baseline | Small pilot complete; no end-to-end speedup | Public smoke and two retrieval families showed slowdowns; those do not substitute for PG-19/UltraChat. |
| Actual greedy acceptance/sensitivity join | Complete on 160 validation examples | 57.6% acceptance; 715 aligned verified proposals, including 137 rejections; all FP32 outputs matched the target. |
| PG-19 and UltraChat final workload runs | Waiting for B's manifests | Evaluator accepts explicit formatted/raw JSONL; book/conversation-level split manifests are required. |
| M2/M3 adapter evaluation | Waiting for B's checkpoints | Adapter/base revision and hash validation implemented; real PEFT integration requires an actual checkpoint and agreed package version. |
| Final ablation and system tables/report | Partially ready | Raw-report renderer and SVG charts implemented; final conclusions require actual workloads, checkpoints, and measured costs. |
| B handoff | Prepared for repository sharing | [Contract and available findings](member-b-handoff.md); B still needs to supply workload manifests and trained adapters. |

## Completed executions

- CPU cache tests job 41534: completed, 224 tests passed.
- Expanded CPU suite and real-pair cache smoke job 41544: completed with exit 0;
  228 tests and nine real-pair FP32 CPU output-equivalence checks passed.
- Final CPU syntax/test job 41549: completed, 228 tests passed in 23.84 seconds.
- Final GPU batch 41551: completed with exit 0 on December 2, 21:28–22:13
  Asia/Shanghai. FP32 benchmarks and the 20-family rejection analysis passed;
  the isolated BF16 validity check failed and is excluded from speedup claims.
  The superseded pending entry 41538 was cancelled; no running job was cancelled.

Jobs and raw artifacts are under `results/raw/systems/` and `logs/`. No unrelated
running jobs have been cancelled or changed. GPU resource availability is an
external dependency; do not run model code on the login node while waiting.

## A's next actions

1. Investigate the recorded BF16 token mismatch before using that precision
   in final benchmarks. FP32 pilot outputs already passed equality checks.
2. Inspect prefill/decode, draft/verification profiles, memory, and actual
   acceptance. Keep slowdowns and negative results in the report.
3. With B, fix final dataset manifests, short-context regression criteria,
   adapter merge policy, precision, draft length, output budget, and repetition
   count using validation results.
4. Evaluate supplied M2/M3 adapters on held-out retrieval, PG-19, and UltraChat;
   compare target-only, M0, M2, and M3 with identical target/settings and matched
   training budgets. Include costs from B.
5. Analyze required ablations, produce final figures/tables, and write the decoder
   and systems sections. G4/G5 remain pending until the evidence exists.
