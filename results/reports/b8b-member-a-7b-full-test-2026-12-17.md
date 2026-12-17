# Locked 7B end-to-end evaluation

This evaluation uses the group-level holdout frozen before the full sweep. No pass or draft length was selected from these results. It uses the validation-locked choices below.

| Workload | Locked k |
| --- | ---: |
| pg19 | 0 |
| retrieval | 8 |
| ultrachat | 0 |

| Method | Selected pass |
| --- | --- |
| M2 | pass3 |
| M3 | pass1 |
| M3-Random | pass2 |
| M-Entropy | pass3 |

0 repeat records mismatched the FP16 Qwen2.5-7B target-only output and are excluded from speedup summaries. Speedup is target-only divided by speculative time. Intervals are 95% percentile bootstrap intervals over source groups, with 4,000 draws.

| Method | Workload | Source groups | Acceptance | Matched total speedup | Mean group speedup (95% CI) | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M-Entropy-pass3 | retrieval | 8 | 82.7% | 0.967x | 0.967x [0.959, 0.974] | 82.6 |
| M0 | retrieval | 8 | 53.6% | 0.938x | 0.938x [0.925, 0.950] | 57.1 |
| M2-pass3 | retrieval | 8 | 82.0% | 0.966x | 0.966x [0.955, 0.975] | 81.3 |
| M3-Random-pass2 | retrieval | 8 | 82.4% | 0.966x | 0.966x [0.953, 0.977] | 81.7 |
| M3-pass1 | retrieval | 8 | 82.0% | 0.966x | 0.966x [0.953, 0.977] | 81.3 |

## Paired speedup contrasts

Positive differences mean the candidate has higher group-level speedup than M2 at the validation-locked settings.

| Candidate | Workload | Groups | Mean speedup difference (95% CI) |
| --- | --- | ---: | ---: |
| M3-pass1 | retrieval | 8 | +0.001x [-0.003, +0.004] |
| M3-Random-pass2 | retrieval | 8 | +0.001x [-0.002, +0.003] |
| M-Entropy-pass3 | retrieval | 8 | +0.001x [-0.003, +0.005] |

The per-prompt CSV reports prefill, decode, total time, throughput, acceptance and peak memory. The group CSV is the bootstrap unit. These results are a group-held-out subset of the supplied validation generation bundle; they are not an independently supplied official test split.

Artifacts: `results/reports/b8b-member-a-7b-full-test-2026-12-17-{samples,summary,groups,group-bootstrap,paired-contrasts}.csv` when valid speculation exists; raw per-shard records: `results/raw/b8b-member-a-7b/full-eval/test/`.
