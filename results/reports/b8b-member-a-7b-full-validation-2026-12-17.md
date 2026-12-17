# Full 7B adapter validation sweep

Completed the group-disjoint validation sweep on allocated RTX 5880 Ada and RTX A6000 GPUs. All requests use the segmented CUDA Graph draft, FP16, SDPA, batch one, greedy decoding, and three timed repeats. Only conditions whose generated token IDs exactly match target-only decoding are included in speedup summaries.

The sweep covers every supplied adapter at passes one, two, and three, plus M0, target-only baselines, and draft lengths 1, 4, and 8. Every warmup and measured sequence is checked against the same GPU's FP16 7B target output.

Validated 417 prompts with 65052 records; 2511 repeat records mismatched target-only output. All nine shards exited successfully.

## Locked final-test configuration

Draft length is selected by workload from M2 pass three validation speedup, then held fixed for every method. Each method's pass is selected by its mean speedup across workloads with a locked speculative draft length and a complete exact validation set. The choices below are frozen before the holdout jobs are submitted.

| Workload | Locked k | M2 pass 3 validation speedup at k |
| --- | ---: | ---: |
| pg19 | none; target-only | no fully exact k |
| retrieval | 8 | 0.976x |
| ultrachat | none; target-only | no fully exact k |

| Method | Selected pass | Mean validation speedup |
| --- | --- | ---: |
| M2 | pass3 | 0.976x |
| M3 | pass1 | 0.975x |
| M3-Random | pass2 | 0.974x |
| M-Entropy | pass3 | 0.976x |

## Aggregate speedup and acceptance

Speedup is the sum of per-prompt median target-only time divided by the corresponding speculative time. The complete method, workload, context, latency, throughput, acceptance, and memory table is in the summary CSV.

| Method | Workload | Contexts | k | Prompts | Acceptance | End-to-end speedup | Decode speedup | Tokens/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | all | all | 1 | 393 | 72.1% | 0.936x | 0.961x | 45.0 |
| M0 | pg19 | all | 1 | 96 | 70.9% | 0.928x | 0.937x | 43.4 |
| M0 | retrieval | all | 1 | 256 | 80.8% | 0.903x | 0.819x | 42.7 |
| M0 | ultrachat | all | 1 | 41 | 72.3% | 1.194x | 1.232x | 57.0 |
| M0 | all | all | 4 | 397 | 46.9% | 1.088x | 1.311x | 61.2 |
| M0 | pg19 | all | 4 | 99 | 45.5% | 1.196x | 1.304x | 60.2 |
| M0 | retrieval | all | 4 | 256 | 61.3% | 0.933x | 1.083x | 56.5 |
| M0 | ultrachat | all | 4 | 42 | 45.8% | 1.447x | 1.523x | 70.3 |
| M0 | all | all | 8 | 395 | 31.0% | 1.057x | 1.231x | 57.7 |
| M0 | pg19 | all | 8 | 95 | 29.2% | 1.129x | 1.206x | 56.0 |
| M0 | retrieval | all | 8 | 256 | 53.9% | 0.944x | 1.218x | 63.5 |
| M0 | ultrachat | all | 8 | 44 | 29.6% | 1.308x | 1.359x | 62.7 |
| M2-pass1 | all | all | 1 | 395 | 74.1% | 0.941x | 0.972x | 45.6 |
| M2-pass1 | pg19 | all | 1 | 97 | 71.3% | 0.930x | 0.940x | 43.6 |
| M2-pass1 | retrieval | all | 1 | 256 | 97.0% | 0.909x | 0.859x | 44.9 |
| M2-pass1 | ultrachat | all | 1 | 42 | 73.5% | 1.217x | 1.258x | 58.6 |
| M2-pass1 | all | all | 4 | 397 | 49.1% | 1.099x | 1.342x | 63.0 |
| M2-pass1 | pg19 | all | 4 | 99 | 45.9% | 1.198x | 1.308x | 60.7 |
| M2-pass1 | retrieval | all | 4 | 256 | 92.3% | 0.948x | 1.286x | 67.1 |
| M2-pass1 | ultrachat | all | 4 | 42 | 47.4% | 1.486x | 1.571x | 73.2 |
| M2-pass1 | all | all | 8 | 395 | 33.0% | 1.080x | 1.294x | 61.0 |
| M2-pass1 | pg19 | all | 8 | 95 | 29.8% | 1.140x | 1.223x | 57.1 |
| M2-pass1 | retrieval | all | 8 | 256 | 90.3% | 0.974x | 1.897x | 99.1 |
| M2-pass1 | ultrachat | all | 8 | 44 | 31.2% | 1.352x | 1.412x | 65.9 |
| M2-pass2 | all | all | 1 | 395 | 73.8% | 0.939x | 0.968x | 45.5 |
| M2-pass2 | pg19 | all | 1 | 97 | 71.0% | 0.928x | 0.937x | 43.6 |
| M2-pass2 | retrieval | all | 1 | 256 | 97.8% | 0.908x | 0.862x | 45.0 |
| M2-pass2 | ultrachat | all | 1 | 42 | 72.6% | 1.201x | 1.241x | 57.7 |
| M2-pass2 | all | all | 4 | 397 | 49.1% | 1.097x | 1.338x | 62.9 |
| M2-pass2 | pg19 | all | 4 | 99 | 45.7% | 1.195x | 1.305x | 60.7 |
| M2-pass2 | retrieval | all | 4 | 256 | 94.2% | 0.948x | 1.293x | 67.4 |
| M2-pass2 | ultrachat | all | 4 | 42 | 47.3% | 1.474x | 1.558x | 72.5 |
| M2-pass2 | all | all | 8 | 395 | 32.8% | 1.077x | 1.287x | 60.7 |
| M2-pass2 | pg19 | all | 8 | 95 | 29.5% | 1.133x | 1.214x | 56.7 |
| M2-pass2 | retrieval | all | 8 | 256 | 93.0% | 0.975x | 1.944x | 101.3 |
| M2-pass2 | ultrachat | all | 8 | 44 | 31.0% | 1.341x | 1.400x | 65.2 |
| M2-pass3 | all | all | 1 | 395 | 73.7% | 0.940x | 0.969x | 45.5 |
| M2-pass3 | pg19 | all | 1 | 97 | 70.9% | 0.929x | 0.938x | 43.5 |
| M2-pass3 | retrieval | all | 1 | 256 | 97.3% | 0.909x | 0.862x | 44.8 |
| M2-pass3 | ultrachat | all | 1 | 42 | 72.8% | 1.206x | 1.248x | 58.1 |
| M2-pass3 | all | all | 4 | 397 | 49.0% | 1.097x | 1.336x | 62.8 |
| M2-pass3 | pg19 | all | 4 | 99 | 45.6% | 1.193x | 1.301x | 60.4 |
| M2-pass3 | retrieval | all | 4 | 256 | 93.5% | 0.949x | 1.290x | 67.1 |
| M2-pass3 | ultrachat | all | 4 | 42 | 47.6% | 1.484x | 1.569x | 73.1 |
| M2-pass3 | all | all | 8 | 395 | 32.8% | 1.078x | 1.287x | 60.7 |
| M2-pass3 | pg19 | all | 8 | 95 | 29.5% | 1.132x | 1.212x | 56.6 |
| M2-pass3 | retrieval | all | 8 | 256 | 92.0% | 0.976x | 1.924x | 100.1 |
| M2-pass3 | ultrachat | all | 8 | 44 | 31.5% | 1.360x | 1.421x | 66.2 |
| M3-pass1 | all | all | 1 | 395 | 74.1% | 0.942x | 0.973x | 45.1 |
| M3-pass1 | pg19 | all | 1 | 97 | 71.4% | 0.930x | 0.939x | 43.7 |
| M3-pass1 | retrieval | all | 1 | 256 | 97.1% | 0.909x | 0.860x | 44.8 |
| M3-pass1 | ultrachat | all | 1 | 42 | 73.0% | 1.207x | 1.244x | 53.2 |
| M3-pass1 | all | all | 4 | 397 | 49.1% | 1.102x | 1.347x | 62.4 |
| M3-pass1 | pg19 | all | 4 | 99 | 45.9% | 1.198x | 1.308x | 60.8 |
| M3-pass1 | retrieval | all | 4 | 256 | 92.4% | 0.949x | 1.290x | 67.2 |
| M3-pass1 | ultrachat | all | 4 | 42 | 47.2% | 1.512x | 1.594x | 68.2 |
| M3-pass1 | all | all | 8 | 395 | 33.1% | 1.085x | 1.304x | 60.6 |
| M3-pass1 | pg19 | all | 8 | 95 | 29.8% | 1.140x | 1.223x | 57.2 |
| M3-pass1 | retrieval | all | 8 | 256 | 90.6% | 0.975x | 1.907x | 99.4 |
| M3-pass1 | ultrachat | all | 8 | 44 | 31.4% | 1.401x | 1.464x | 62.2 |
| M3-pass2 | all | all | 1 | 395 | 73.7% | 0.942x | 0.973x | 45.7 |
| M3-pass2 | pg19 | all | 1 | 97 | 71.0% | 0.931x | 0.941x | 43.7 |
| M3-pass2 | retrieval | all | 1 | 256 | 96.8% | 0.909x | 0.860x | 44.6 |
| M3-pass2 | ultrachat | all | 1 | 42 | 72.5% | 1.218x | 1.260x | 58.9 |
| M3-pass2 | all | all | 4 | 397 | 48.9% | 1.100x | 1.343x | 62.8 |
| M3-pass2 | pg19 | all | 4 | 99 | 45.6% | 1.200x | 1.309x | 60.5 |
| M3-pass2 | retrieval | all | 4 | 256 | 92.0% | 0.948x | 1.285x | 66.7 |
| M3-pass2 | ultrachat | all | 4 | 42 | 47.1% | 1.487x | 1.572x | 73.5 |
| M3-pass2 | all | all | 8 | 395 | 32.6% | 1.078x | 1.288x | 60.5 |
| M3-pass2 | pg19 | all | 8 | 95 | 29.4% | 1.136x | 1.216x | 56.5 |
| M3-pass2 | retrieval | all | 8 | 256 | 90.3% | 0.975x | 1.896x | 98.3 |
| M3-pass2 | ultrachat | all | 8 | 44 | 30.9% | 1.349x | 1.408x | 65.9 |
| M3-pass3 | all | all | 1 | 394 | 73.6% | 0.940x | 0.969x | 45.7 |
| M3-pass3 | pg19 | all | 1 | 97 | 70.8% | 0.928x | 0.938x | 43.7 |
| M3-pass3 | retrieval | all | 1 | 256 | 97.2% | 0.909x | 0.859x | 44.9 |
| M3-pass3 | ultrachat | all | 1 | 41 | 72.7% | 1.219x | 1.263x | 59.3 |
| M3-pass3 | all | all | 4 | 397 | 48.6% | 1.095x | 1.333x | 62.8 |
| M3-pass3 | pg19 | all | 4 | 99 | 45.3% | 1.190x | 1.296x | 60.4 |
| M3-pass3 | retrieval | all | 4 | 256 | 92.4% | 0.948x | 1.288x | 67.4 |
| M3-pass3 | ultrachat | all | 4 | 42 | 47.1% | 1.487x | 1.575x | 73.7 |
| M3-pass3 | all | all | 8 | 395 | 32.5% | 1.075x | 1.280x | 60.6 |
| M3-pass3 | pg19 | all | 8 | 95 | 29.2% | 1.127x | 1.204x | 56.4 |
| M3-pass3 | retrieval | all | 8 | 256 | 90.4% | 0.974x | 1.889x | 98.9 |
| M3-pass3 | ultrachat | all | 8 | 44 | 31.3% | 1.365x | 1.426x | 66.8 |
| M3-Random-pass1 | all | all | 1 | 395 | 74.0% | 0.941x | 0.972x | 45.9 |
| M3-Random-pass1 | pg19 | all | 1 | 97 | 71.3% | 0.930x | 0.940x | 43.8 |
| M3-Random-pass1 | retrieval | all | 1 | 256 | 96.8% | 0.909x | 0.860x | 45.0 |
| M3-Random-pass1 | ultrachat | all | 1 | 42 | 72.8% | 1.221x | 1.265x | 59.2 |
| M3-Random-pass1 | all | all | 4 | 397 | 49.1% | 1.099x | 1.343x | 63.3 |
| M3-Random-pass1 | pg19 | all | 4 | 99 | 45.9% | 1.198x | 1.308x | 61.0 |
| M3-Random-pass1 | retrieval | all | 4 | 256 | 91.2% | 0.947x | 1.276x | 66.8 |
| M3-Random-pass1 | ultrachat | all | 4 | 42 | 47.5% | 1.498x | 1.587x | 74.3 |
| M3-Random-pass1 | all | all | 8 | 395 | 33.0% | 1.080x | 1.296x | 61.4 |
| M3-Random-pass1 | pg19 | all | 8 | 95 | 29.9% | 1.141x | 1.225x | 57.5 |
| M3-Random-pass1 | retrieval | all | 8 | 256 | 88.9% | 0.973x | 1.861x | 97.4 |
| M3-Random-pass1 | ultrachat | all | 8 | 44 | 31.2% | 1.362x | 1.424x | 66.7 |
| M3-Random-pass2 | all | all | 1 | 395 | 73.8% | 0.941x | 0.971x | 45.8 |
| M3-Random-pass2 | pg19 | all | 1 | 97 | 70.9% | 0.928x | 0.938x | 43.8 |
| M3-Random-pass2 | retrieval | all | 1 | 256 | 97.3% | 0.909x | 0.860x | 45.0 |
| M3-Random-pass2 | ultrachat | all | 1 | 42 | 73.1% | 1.223x | 1.266x | 59.3 |
| M3-Random-pass2 | all | all | 4 | 397 | 48.9% | 1.098x | 1.340x | 63.2 |
| M3-Random-pass2 | pg19 | all | 4 | 99 | 45.7% | 1.195x | 1.305x | 60.8 |
| M3-Random-pass2 | retrieval | all | 4 | 256 | 92.7% | 0.948x | 1.286x | 67.3 |
| M3-Random-pass2 | ultrachat | all | 4 | 42 | 47.3% | 1.491x | 1.578x | 73.9 |
| M3-Random-pass2 | all | all | 8 | 395 | 32.6% | 1.076x | 1.285x | 60.9 |
| M3-Random-pass2 | pg19 | all | 8 | 95 | 29.4% | 1.131x | 1.211x | 56.8 |
| M3-Random-pass2 | retrieval | all | 8 | 256 | 91.1% | 0.974x | 1.907x | 99.8 |
| M3-Random-pass2 | ultrachat | all | 8 | 44 | 31.1% | 1.356x | 1.416x | 66.4 |
| M3-Random-pass3 | all | all | 1 | 394 | 73.7% | 0.940x | 0.969x | 45.7 |
| M3-Random-pass3 | pg19 | all | 1 | 97 | 70.9% | 0.928x | 0.938x | 43.8 |
| M3-Random-pass3 | retrieval | all | 1 | 256 | 96.8% | 0.908x | 0.854x | 44.7 |
| M3-Random-pass3 | ultrachat | all | 1 | 41 | 72.9% | 1.221x | 1.265x | 59.4 |
| M3-Random-pass3 | all | all | 4 | 397 | 48.8% | 1.096x | 1.337x | 63.1 |
| M3-Random-pass3 | pg19 | all | 4 | 99 | 45.5% | 1.192x | 1.300x | 60.7 |
| M3-Random-pass3 | retrieval | all | 4 | 256 | 91.5% | 0.947x | 1.276x | 66.8 |
| M3-Random-pass3 | ultrachat | all | 4 | 42 | 47.8% | 1.499x | 1.590x | 74.5 |
| M3-Random-pass3 | all | all | 8 | 395 | 32.6% | 1.076x | 1.284x | 60.8 |
| M3-Random-pass3 | pg19 | all | 8 | 95 | 29.4% | 1.130x | 1.209x | 56.7 |
| M3-Random-pass3 | retrieval | all | 8 | 256 | 89.7% | 0.973x | 1.863x | 97.5 |
| M3-Random-pass3 | ultrachat | all | 8 | 44 | 31.4% | 1.369x | 1.431x | 67.1 |
| M-Entropy-pass1 | all | all | 1 | 395 | 74.1% | 0.941x | 0.972x | 45.9 |
| M-Entropy-pass1 | pg19 | all | 1 | 97 | 71.4% | 0.930x | 0.940x | 43.9 |
| M-Entropy-pass1 | retrieval | all | 1 | 256 | 97.3% | 0.909x | 0.860x | 45.0 |
| M-Entropy-pass1 | ultrachat | all | 1 | 42 | 73.1% | 1.225x | 1.267x | 59.4 |
| M-Entropy-pass1 | all | all | 4 | 397 | 49.1% | 1.099x | 1.342x | 63.3 |
| M-Entropy-pass1 | pg19 | all | 4 | 99 | 45.9% | 1.198x | 1.308x | 61.0 |
| M-Entropy-pass1 | retrieval | all | 4 | 256 | 93.1% | 0.949x | 1.286x | 67.4 |
| M-Entropy-pass1 | ultrachat | all | 4 | 42 | 47.2% | 1.494x | 1.580x | 74.0 |
| M-Entropy-pass1 | all | all | 8 | 395 | 33.0% | 1.080x | 1.295x | 61.4 |
| M-Entropy-pass1 | pg19 | all | 8 | 95 | 29.8% | 1.140x | 1.223x | 57.4 |
| M-Entropy-pass1 | retrieval | all | 8 | 256 | 91.5% | 0.975x | 1.915x | 100.3 |
| M-Entropy-pass1 | ultrachat | all | 8 | 44 | 30.9% | 1.354x | 1.413x | 66.3 |
| M-Entropy-pass2 | all | all | 1 | 395 | 73.8% | 0.940x | 0.971x | 45.8 |
| M-Entropy-pass2 | pg19 | all | 1 | 97 | 71.0% | 0.929x | 0.938x | 43.8 |
| M-Entropy-pass2 | retrieval | all | 1 | 256 | 97.4% | 0.909x | 0.859x | 45.0 |
| M-Entropy-pass2 | ultrachat | all | 1 | 42 | 72.7% | 1.221x | 1.265x | 59.3 |
| M-Entropy-pass2 | all | all | 4 | 397 | 49.1% | 1.098x | 1.341x | 63.3 |
| M-Entropy-pass2 | pg19 | all | 4 | 99 | 45.7% | 1.196x | 1.305x | 60.9 |
| M-Entropy-pass2 | retrieval | all | 4 | 256 | 93.4% | 0.948x | 1.283x | 67.2 |
| M-Entropy-pass2 | ultrachat | all | 4 | 42 | 47.5% | 1.494x | 1.583x | 74.2 |
| M-Entropy-pass2 | all | all | 8 | 395 | 32.8% | 1.078x | 1.289x | 61.1 |
| M-Entropy-pass2 | pg19 | all | 8 | 95 | 29.6% | 1.134x | 1.215x | 57.0 |
| M-Entropy-pass2 | retrieval | all | 8 | 256 | 91.9% | 0.975x | 1.925x | 100.8 |
| M-Entropy-pass2 | ultrachat | all | 8 | 44 | 31.2% | 1.357x | 1.418x | 66.5 |
| M-Entropy-pass3 | all | all | 1 | 394 | 73.9% | 0.940x | 0.969x | 45.7 |
| M-Entropy-pass3 | pg19 | all | 1 | 97 | 71.1% | 0.928x | 0.938x | 43.7 |
| M-Entropy-pass3 | retrieval | all | 1 | 256 | 97.7% | 0.909x | 0.860x | 44.9 |
| M-Entropy-pass3 | ultrachat | all | 1 | 41 | 72.8% | 1.219x | 1.262x | 59.2 |
| M-Entropy-pass3 | all | all | 4 | 397 | 49.0% | 1.098x | 1.338x | 63.1 |
| M-Entropy-pass3 | pg19 | all | 4 | 99 | 45.7% | 1.195x | 1.303x | 60.7 |
| M-Entropy-pass3 | retrieval | all | 4 | 256 | 94.1% | 0.948x | 1.283x | 67.1 |
| M-Entropy-pass3 | ultrachat | all | 4 | 42 | 47.5% | 1.496x | 1.581x | 74.0 |
| M-Entropy-pass3 | all | all | 8 | 395 | 32.9% | 1.078x | 1.289x | 61.0 |
| M-Entropy-pass3 | pg19 | all | 8 | 95 | 29.5% | 1.132x | 1.212x | 56.8 |
| M-Entropy-pass3 | retrieval | all | 8 | 256 | 93.1% | 0.976x | 1.937x | 101.3 |
| M-Entropy-pass3 | ultrachat | all | 8 | 44 | 31.4% | 1.366x | 1.426x | 66.8 |

This is validation used to choose the pass and k. The locked holdout is evaluated separately and is not used to change those choices.

Artifacts: `results/reports/b8b-member-a-7b-full-validation-2026-12-17-{samples,summary,correctness-failures}.csv` when failures occurred; locked choices: `results/raw/b8b-member-a-7b/full-eval/selection.json`; raw per-shard records: `results/raw/b8b-member-a-7b/full-eval/validation/`.
