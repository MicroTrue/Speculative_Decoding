# M0 latency investigation: B5 measurements and B7B focused check

**Date:** 14 December 2026
**Model pair:** Qwen2.5-3B target and Qwen2.5-0.5B draft
**Primary evidence:** 521 B5 validation prompts across retrieval, PG-19, and UltraChat; separate six-prompt B7B diagnostic.

The accompanying [`b7b-m0-latency-measurements-2026-12-14.csv`](b7b-m0-latency-measurements-2026-12-14.csv) contains the 9 workload/draft-length rows used for the phase and 100%-acceptance calculations. Raw prompts, request-level logs, and model outputs remain in local ignored project storage and are not part of this handout.

## Scope and inputs

This diagnosis reuses the complete B5 M0 validation measurements and their per-forward CUDA event profiles. It does not repeat the B5 evaluation. The saved profiles cover 320 retrieval examples, 141 PG-19 examples, and 60 UltraChat examples, with M0 draft lengths 1, 4, and 8. Each primary B5 run used FP32 SDPA on one RTX 5880 Ada GPU, with the target and draft resident together.

The B7B handoff adds an independent six-prompt diagnostic for the original decoder (V0) and four opt-in control-loop variants (V1–V4). It checks target-output equality and records forward-call shapes and per-phase CUDA event time. These six prompts diagnose mechanisms; they are not population-level benchmarks.

## What the B5 profiles say

The B5 timing runner's synchronized wall times and separately recorded CUDA forward-event totals agree closely: average `profile_over_timed_mean` is about 1.00 for M0 across all three workloads and draft lengths. The non-forward residual in decode is approximately 0.14–0.29 ms per output token. In these runs, host synchronization and Python/KV bookkeeping are measurable but too small to explain the observed 12–44% end-to-end slowdowns by themselves.

Target-only autoregressive decode costs about 25.2 ms/output token on retrieval and PG-19, and 18.4 ms/token on UltraChat. Average target and draft prompt-prefill event times are:

| Workload | Target prefill | Draft prefill | AR decode per output token |
|---|---:|---:|---:|
| Retrieval | 3.085 s | 1.020 s | 25.28 ms |
| PG-19 | 2.167 s | 0.670 s | 25.17 ms |
| UltraChat | 0.218 s | 0.048 s | 18.35 ms |

Although the draft has one sixth as many parameters as the target, its measured autoregressive forward event costs 10.6–16.1 ms per proposal token, or roughly 0.46–0.64 times the target's per-token cost. This is not a 6x latency ratio: each decode step launches a full model forward, with different memory, kernels, context lengths, and output-head costs.

The target verification forward costs roughly 42–51 ms per call on retrieval/PG-19 and 24 ms on UltraChat. Verification processes several positions in parallel, but a whole verification call costs about as much as 1.7–2.0 target AR tokens. Sequential draft proposals add another 11–16 ms each. At k=1, a proposal usually yields only one token before the next round, so draft plus verification is intrinsically more expensive than one target AR step. Larger k amortizes verification only when enough proposals are accepted.

| Workload | k | Acceptance | Mean verify width | Draft event per proposal | Verify event per call | Measured M0 end-to-end speedup | Optimistic decode speedup at 100% acceptance | Optimistic end-to-end speedup at 100% acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrieval | 1 | 0.788 | 1.00 | 14.44 ms | 45.01 ms | 0.749 | 0.86 | 0.76 |
| Retrieval | 4 | 0.582 | 3.38 | 10.96 ms | 50.16 ms | 0.753 | 1.35 | 0.77 |
| Retrieval | 8 | 0.507 | 5.94 | 10.65 ms | 50.86 ms | 0.753 | 1.68 | 0.77 |
| PG-19 | 1 | 0.750 | 1.00 | 16.13 ms | 41.59 ms | 0.759 | 0.87 | 0.82 |
| PG-19 | 4 | 0.505 | 3.96 | 12.10 ms | 41.78 ms | 0.803 | 1.40 | 1.05 |
| PG-19 | 8 | 0.327 | 7.85 | 11.71 ms | 42.56 ms | 0.698 | 1.67 | 1.13 |
| UltraChat | 1 | 0.720 | 1.00 | 11.53 ms | 23.66 ms | 0.876 | 1.05 | 1.00 |
| UltraChat | 4 | 0.466 | 3.91 | 11.62 ms | 23.76 ms | 0.749 | 1.31 | 1.20 |
| UltraChat | 8 | 0.302 | 7.57 | 11.64 ms | 24.40 ms | 0.559 | 1.41 | 1.27 |

Speedup below 1 means slower than target-only. The theoretical columns assume every draft proposal is accepted, yielding k accepted tokens plus one target bonus per verification round. They use observed draft-token and per-call verification event times, include the measured target/draft prefill costs, and omit residual host/control work and some terminal-round effects. They are optimistic bounds, not predictions. They show that the current pair has some potential at larger k on PG-19 and UltraChat, but retrieval's repeated draft prefill dominates its short output budget even under perfect acceptance.

Actual acceptance is insufficient to approach those bounds, particularly at k=8. For example, on PG-19 the k=8 run proposes about 283 tokens per 128-token response, accepts only about 93 proposals, and reaches just 0.698 end-to-end speedup. Retrieval has only about seven output tokens per request but pays the roughly 1.0 s draft prefill on every speculative request; this fixed cost is a large fraction of decode work. The speculative model pair also keeps roughly 23.6 GiB allocated versus about 21.8 GiB for the separately measured target-only process.

## B7B optimization diagnostic

The focused job 44154 completed on an RTX A6000. The FP32 clean run passed exact target greedy equality for all 192 measured requests (six prompts × AR/V0–V4 at k=1/4/8 × two repeats). On the six prompts, V1/V2 changes to device token handling and prefix buffering yielded about 0–2% average decode changes versus V0. V3/V4 terminal and early-rejection trimming yielded up to about 20–25% on a few individual prompt/k cells and up to about 24% mean decode improvement for retrieval k=8, but mean end-to-end remained around 0.83x target AR for retrieval. PG-19 and UltraChat changes were small, around 0–3% on average. The sample is too small for broad speedup claims.

The B7B profiler's operation census explains where the changes act: V4 reduces repeated prefix copying, Python tensor reads, verification positions on tail/first-rejection cases, and sometimes physical verification calls. It does not remove the target/draft prefill, sequential draft forwards, or the cost of a target verification call. Thus cache/control optimizations can recover part of the overhead but cannot overcome a poor acceptance/cost ratio on their own.

## BF16 and a larger target

The focused BF16 run failed exact equality on the first PG-19 diagnostic at V0, k=1: the first differing generated token was at index 33 (target token 11, assisted token 17825). The earlier retained explanation failure identifies a BF16 near-tie: serial target logits preferred token 39020 at generated token 15, while parallel verification rounded the competing logits to a tie and selected token 23327. Therefore BF16 might improve throughput, but it is not usable for this exact greedy speculative decoder until the numerical mismatch is fixed and the full tested configuration passes equality. The B7B traceback and status remain in local ignored job artifacts (`logs/b7b_latency_44154.err` and `results/raw/b7b-m0-latency/job-44154/bf16-status.txt`); BF16 timing is excluded.

A larger target could improve the target-to-draft cost ratio because the 0.5B draft cost would stay roughly fixed while target autoregressive and verification work increased. This is a scaling hypothesis, not a measured conclusion. The current checkout pins a 3B/0.5B pair; no larger target snapshot is cached here. A follow-up requires a larger target whose tokenizer and output vocabulary exactly match the draft, followed by output-equivalence checks and the same small diagnostic. Keep it focused rather than rerunning the B5 workload sweep.

## Artifact locations

- B5 phase table: `results/raw/b7b-m0-latency/b5-components.csv`.
- B5 source runs/profiles: `results/raw/member-a/b5-pass3/job-43682/M0-{retrieval,pg19,ultrachat}/`.
- B7B focused clean timing, profile, BF16 result, and provenance: `results/raw/b7b-m0-latency/job-44154/`.
- Focused Slurm logs: `logs/b7b_latency_44154.out` and `logs/b7b_latency_44154.err`.
- B7B implementation and diagnostic scope: extracted under `data/processed/b7b-member-a/`; the original archive is `b7b-member-a.zip`.
