# Phase B2-A dependency sensitivity

The experiment measures how much the frozen teacher's next-token
distribution changes when the start of a prompt is removed. The comparison
uses the same reference-token positions for full and local prediction.
This is evidence about the intervention, with trained-checkpoint acceptance
and latency left to later experiments.

## Implementation and setup

[Scoring](../analysis/measure_sensitivity.py) consumes frozen B1 JSONL
and verifies its SHA-256 and the reference token boundaries.
[Causal projection and distribution comparison](../analysis/sensitivity_scoring.py)
reuse the existing single-example
[complete-answer scorer](../analysis/answer_mismatch.py) and add padded
batching for heterogeneous lengths. Synthetic controls reuse the existing
[matched replacement code](../analysis/retrieval_controls.py) and validate
B1's saved edit spans. [Reporting](../analysis/sensitivity_report.py)
verifies the measured-file hash and builds source-group bootstrap intervals.

| Setting | Value |
| --- | --- |
| Teacher revision | Qwen2.5-3B-Instruct, `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Tokenizer | Same pinned target revision, 151,936 vocabulary IDs |
| Inference | FP32 SDPA, TF32 disabled, inference mode, batch size 1 |
| Local intervention | Last 128, 512 or 1,024 prompt tokens plus the identical reference prefix |
| Positions | Preserved throughout. The historical comparison also resets positions. |
| GPU and runtime | One RTX 5090, PyTorch 2.9.1+cu130, Transformers 4.57.3, tokenizers 0.22.1 |
| Experimental splits | Historical synthetic validation and B1 training. Final test rows were never scored. |

The two target weight shards matched their reference SHA-256 hashes. The first
attempt was stopped by the loader's free-memory check on a busy GPU before it
loaded the model. Subsequent scoring used the idle RTX 5090. An initial test
invocation lacked its temporary-directory parent. Once the parent existed,
the full suite passed **237 tests**, including the final scorer.

## Historical reproduction and numerical validation

Historical v3 input regeneration reproduced payload SHA-256
`4a6d81484b4ad5744c5ab0cef5b613577a360806bd3a5dac1963f76687659fd2`.
Two sampled validation families were scored with the existing comparison
path on the same rows and with the new runner. The full-report historical
means of 8.180 and 0.067 nats came from 20 validation families.
[Earlier complete-answer validation](answer-validation-2026-11-27.md)

On the 80 historical validation positions, the new scorer's maximum
absolute full-context log-probability difference from the existing scorer
was zero. The maximum absolute per-token KL difference was
`1.01e-7` nats across the six window and position-policy conditions, below
the `1e-5` check threshold. On those rows, changing the evidence gave mean
KL **6.721** nats, and changing a length-matched irrelevant value gave
**0.0694** nats. The smaller sample reproduces the contrast between the
edits and the same-row numerical behavior of the earlier implementation.
Across the three windows, the mean absolute per-position KL change from
resetting position IDs was at most `4.0e-5` nats, with a maximum individual
change of `8.99e-4` nats. The main B1 measurements preserve positions.

The independent preflight and full retrieval smoke produced **identical**
KL for their 270 overlapping token/window comparisons. PG-19, UltraChat,
historical, and retrieval smoke dumps use exact FP32 log probabilities
over the complete vocabulary.

The 23 dumped arrays passed hash and shape verification. Independent
FP64 KL recomputation from the saved FP32 log probabilities differed from
the reported KL by at most `5.62e-7` nats. The FP32 measurements do not extend
the decoding equivalence checks to BF16. [Existing BF16 failure](cached-systems-2026-12-03.md#bf16-failure-and-overall-job-status)

## Pilot sensitivity at 512 tokens

The values below describe the measured positions. The source-group
bootstrap, recorded in the statistics file, weights families, books, or
conversations equally and resamples complete groups. A response position is
approximately zero at KL at most `1e-6` nats. The exploratory substantial
threshold is `0.1` nats.

| Run | Examples | Groups | Positions | Mean | Median | SD | P90 | P95 | P99 | Max | Approx. zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical validation | 16 | 2 | 80 | 1.7163 | 0.000007 | 2.6263 | 3.6416 | 7.5756 | 10.1731 | 14.5648 | 46.25% |
| Retrieval smoke | 150 | 10 | 840 | 1.6232 | 1.1384 | 2.0479 | 3.2943 | 4.5551 | 7.4145 | 25.2819 | 32.02% |
| Retrieval pilot | 90 | 6 | 510 | 1.6164 | 1.4836 | 2.1183 | 3.1521 | 4.1167 | 7.3146 | 19.0302 | 27.65% |
| PG-19 smoke | 6 | 2 | 1,152 | 0.1191 | 0.0452 | 0.3325 | 0.2215 | 0.4103 | 1.2854 | 5.8370 | 0.00% |
| PG-19 pilot | 12 | 12 | 3,200 | 0.1221 | 0.0330 | 0.5339 | 0.1581 | 0.3264 | 2.2684 | 11.2199 | 0.00% |
| UltraChat smoke | 9 | 9 | 2,615 | 0.0264 | 0.0012 | 0.1074 | 0.0526 | 0.1053 | 0.4129 | 2.1124 | 35.11% |
| UltraChat pilot | 15 | 15 | 3,733 | 0.0285 | 0.0030 | 0.1393 | 0.0642 | 0.1090 | 0.3154 | 5.4293 | 29.23% |

## What the measurements show

- **PG-19.** At 512 tokens, 17.47% of the 3,200 positions reached the
  exploratory 0.1-nat threshold. Mean KL at 2K, 4K and 8K context was
  0.1010, 0.1314 and 0.1226 nats, respectively. The observed mean was
  highest in the 4K subset. The pilot has four independent books per
  context and estimates for the full corpus would require broader sampling.
- **UltraChat.** The mean KL was 0.0000, 0.0313 and 0.0476 nats across
  the three short-context buckets. All **563** positions whose complete
  prediction prefix fit within 512 tokens had KL exactly zero. Under the
  fixed-prompt intervention, all 1,034 positions from the shortest prompt
  bucket also preserved the identical input and had KL zero, including
  response positions after the full prefix exceeded 512 tokens.
- **Window comparison.** Changing the local window from 128 to 512 to
  1,024 tokens changed the mean KL from 0.2124 to 0.1221 to 0.0893 on
  PG-19, and from 0.1589 to 0.0285 to 0.0062 on UltraChat. The study
  keeps 512 as the provisional setting from prior rejection analysis.

- **New retrieval families.** The pilot used six families disjoint from
  the smoke families. Matched relevant and irrelevant replacements produced
  **8.401** and **0.00410** mean KL, respectively. At a fixed 8K context,
  512-window sensitivity rose from **0.667** at about 128 tokens of
  evidence distance to **3.021** at about 4,096 tokens and was nearly flat
  beyond about 1K on this subset. Mean KL was 1.513 on positions from
  teacher-correct answers and 3.470 on positions from teacher-incorrect
  answers. The incorrect group contained only 27 positions, and the
  teacher's complete-answer accuracy of 94.44% is under teacher forcing.

## Resource measurements

The timer covers forward scoring, diagnostics, and writing the raw outputs,
excluding model loading. Peak allocated GPU memory includes the model.
Temporary storage includes raw per-position scores, provenance, and any
bounded log-probability dumps.

| Run | Seconds | Positions/s | Peak allocated GiB | Artifacts MiB |
| --- | ---: | ---: | ---: | ---: |
| Historical validation | 90.34 | 0.89 | 12.84 | 24.45 |
| Retrieval preflight | 44.40 | 2.03 | 12.84 | 13.98 |
| Retrieval smoke | 175.99 | 4.77 | 12.84 | 12.04 |
| Retrieval pilot | 270.07 | 1.89 | 12.84 | 0.40 |
| PG-19 smoke | 7.50 | 153.52 | 12.88 | 37.52 |
| PG-19 pilot | 15.20 | 210.49 | 12.92 | 1.17 |
| UltraChat smoke | 4.62 | 565.81 | 12.76 | 37.94 |
| UltraChat pilot | 7.15 | 522.44 | 12.55 | 1.20 |

Measured scoring totaled **0.171 GPU-hours**. Retrieval scores fewer
positions per forward pass than the natural workloads. The historical and
controlled retrieval runs also perform extra edited-prompt or reference
forwards, so their positions-per-second figures represent different amounts
of inference work.

## Figures and reproduction

- [Raw sensitivity distributions](../docs/figures/b2a/raw-sensitivity.svg)
- [Sensitivity versus context length](../docs/figures/b2a/context-length.svg)
- [Sensitivity versus evidence distance](../docs/figures/b2a/dependency-distance.svg)
- [Sensitivity versus answer or continuation position](../docs/figures/b2a/response-position.svg)
- [Comparison of local windows](../docs/figures/b2a/window-comparison.svg)
- [Matched evidence and irrelevant replacements](../docs/figures/b2a/replacement-controls.svg)

[Full statistics](summaries/b2a-statistics.json) ·
[Exact run and figure commands](../docs/sensitivity-b2a.md) ·
[Numerical and alignment tests](../tests/test_sensitivity.py)

Run-level provenance, artifact hashes, and raw rows are under
`results/raw/b2a/` on the laptop and server. The bounded FP32 `.npy`
teacher distributions are in the corresponding server directories under
`/workspace/spec_dec/results/raw/b2a/`.

## Phase B2-B handoff

The raw artifacts are ready for pilot use in Phase B2-B. They preserve
sample IDs, absolute reference-token positions, reference IDs, model and
dataset fingerprints, and the exact intervention configuration. The next
phase can use the B1 training runs to fit its statistics and keep the
historical validation rows as numerical checks. The measured pilots estimate
behavior only on their sampled families, books, and conversations. The
optional rolling-window intervention, broader scoring, and trained-checkpoint
tests remain separate experiments.
