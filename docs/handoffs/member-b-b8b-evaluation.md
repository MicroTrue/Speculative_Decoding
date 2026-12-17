# 7B FP16 evaluation handout

We evaluated Qwen2.5-7B-Instruct with a Qwen2.5-0.5B-Instruct draft using FP16, batch size one, greedy decoding, SDPA, and the segmented CUDA Graph draft backend. The validation sweep covered the pretrained draft (M0), all three passes of M2, M3, M3-Random, and M-Entropy, and draft lengths $k=1,4,8$. Each timed condition used three repeats. Speed summaries include speculative outputs that matched the same GPU's target-only output.

## Results for the report

- **Validation.** Across 417 prompts, 2,511 of 65,052 records had output mismatches. On the exact M3 pass-one subsets at $k=4$, end-to-end speedup was **1.198× on PG-19** (99 of 113 prompts), **0.949× on retrieval** (256 of 256), and **1.512× on UltraChat** (42 of 48). Each ratio compares target-only time with speculative time on the included prompts.
- **Held-out retrieval.** We held out 104 prompts by source group, including 64 retrieval prompts. Only retrieval qualified for speculative evaluation under the validation exactness rule, so PG-19 and UltraChat used target-only generation. At the locked $k=8$, all retrieval outputs matched target-only. Acceptance rose from **53.6%** for M0 to **82.0–82.7%** for the trained drafts. End-to-end speedup rose from **0.938×** for M0 to **0.966–0.967×** for the trained drafts, still below the **1.0×** target-only baseline. The paired speed differences from uniform M2 were small, with 95% confidence intervals that included zero.
- **8K feasibility.** Two prompts near 8K completed on an RTX 4090 in FP16. The run peaked at 17.31 GiB of reserved PyTorch memory. The highest combined end-to-end speedup was **0.965×** for M3-Random pass three at $k=4$. This pilot establishes feasibility for the tested configuration and prompts.

Use the 1.512× result with its exact-output UltraChat validation scope. Use the locked retrieval result when discussing held-out performance. The held-out passes were M2 pass three, M3 pass one, M3-Random pass two, and M-Entropy pass three.

## Repository-relative file locations

| File | Contents |
| --- | --- |
| [results/reports/b8b-member-a-7b-full-validation-2026-12-17.md](../../results/reports/b8b-member-a-7b-full-validation-2026-12-17.md) | Validation protocol, aggregate results, and locked settings |
| [results/reports/b8b-member-a-7b-full-validation-2026-12-17-summary.csv](../../results/reports/b8b-member-a-7b-full-validation-2026-12-17-summary.csv) | Results by workload, context bucket, draft length, and adapter pass |
| [results/reports/b8b-member-a-7b-full-validation-2026-12-17-correctness-failures.csv](../../results/reports/b8b-member-a-7b-full-validation-2026-12-17-correctness-failures.csv) | Validation mismatch counts by condition |
| [results/reports/b8b-member-a-7b-full-validation-2026-12-17-samples.csv](../../results/reports/b8b-member-a-7b-full-validation-2026-12-17-samples.csv) | Per-prompt validation measurements |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17.md](../../results/reports/b8b-member-a-7b-full-test-2026-12-17.md) | Locked held-out setup and results |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17-summary.csv](../../results/reports/b8b-member-a-7b-full-test-2026-12-17-summary.csv) | Held-out timing, acceptance, and peak memory |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17-paired-contrasts.csv](../../results/reports/b8b-member-a-7b-full-test-2026-12-17-paired-contrasts.csv) | Paired speed differences versus M2 |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17-group-bootstrap.csv](../../results/reports/b8b-member-a-7b-full-test-2026-12-17-group-bootstrap.csv) | 95% intervals over held-out source groups |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17-groups.csv](../../results/reports/b8b-member-a-7b-full-test-2026-12-17-groups.csv) | Per-group measurements used for the bootstrap |
| [results/reports/b8b-member-a-7b-full-test-2026-12-17-samples.csv](../../results/reports/b8b-member-a-7b-full-test-2026-12-17-samples.csv) | Per-prompt held-out measurements |
| [results/reports/b8b-member-a-7b-8k-fp16-2026-12-16.md](../../results/reports/b8b-member-a-7b-8k-fp16-2026-12-16.md) | 8K feasibility pilot and scope |
| [results/reports/b8b-member-a-7b-8k-fp16-2026-12-16-summary.csv](../../results/reports/b8b-member-a-7b-8k-fp16-2026-12-16-summary.csv) | Combined and per-workload 8K results |
| [results/reports/b8b-member-a-7b-8k-fp16-2026-12-16-samples.csv](../../results/reports/b8b-member-a-7b-8k-fp16-2026-12-16-samples.csv) | Per-prompt 8K timing, acceptance, and memory |
| [docs/papers/final-report/main.pdf](../papers/final-report/main.pdf) | Compiled group report, with evaluation graphs and exact tables in the Appendix |
| [docs/papers/final-report/main.tex](../papers/final-report/main.tex) | LaTeX entry point |
| [configs/model-pair-7b.json](../../configs/model-pair-7b.json) | Pinned target and draft revisions |

Raw shard records, frozen inputs, and adapter weights are separate cluster artifacts. A reproduction of the full sweep requires those artifacts.
