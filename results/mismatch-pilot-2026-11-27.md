# Validation mismatch pilot — November 27, 2026

The validation-only scorer evaluated 32 rows from the v3 synthetic retrieval
pilot with the pinned Qwen2.5-3B target and Qwen2.5-0.5B draft in FP32 on an RTX
5880 Ada. It compares the target distribution on the full prompt with target
distributions after retaining only the last 128, 512, or 1,024 tokens. It also
replaces the evidence record with a token-length-matched irrelevant record at
the same character position, and records draft–target KL and top-1 agreement on
the full prompt.

## Aggregate results

| Metric | Mean | Sample SD | Rows |
| --- | ---: | ---: | ---: |
| Full teacher first-value-token accuracy | 0.875 | 0.336 | 32 |
| Full draft top-1 agreement with teacher | 0.469 | 0.507 | 32 |
| Full teacher-to-draft KL | 1.930 | 1.918 | 32 |
| Position-control teacher KL versus full | 6.676 | 2.556 | 32 |
| Local 128 teacher KL versus full | 3.578 | 1.364 | 32 |
| Local 512 teacher KL versus full | 2.607 | 4.373 | 32 |
| Local 1,024 teacher KL versus full | 1.531 | 2.235 | 32 |

The local 128-token top-1 agreement and first-value-token accuracy were both 0:
the fixed recent suffix intentionally places the retrieval evidence outside that
window. At 512 tokens, local teacher accuracy was 0.625 and top-1 agreement with
the full teacher was 0.563. At 1,024 tokens, those values were 0.563 and 0.625.

For the 8K distance sweep, full teacher-to-draft KL means by target distance
were 1.728 (128), 1.303 (512), 2.110 (2,048), 4.597 (4,096), and 2.356 (7,168).
The small four-family cells show a large disagreement at 4,096 tokens, but they
are not monotonic and do not establish a distance law.

## Interpretation and next control

The control rerun preserved the tokenized context length exactly for every row.
Replacing the evidence produced a larger teacher KL (6.676) than any local
window mean and zero control/full top-1 agreement. That edit changed the entire
record, including the queried key, and lacked a matched irrelevant-span edit.
It establishes sensitivity to this record change but cannot establish evidence
specificity by comparison with truncation alone. Its accuracy figures describe
the first answer token, not complete-answer retrieval accuracy.
The 128-token result is expected from the fixed-suffix design, and the distance
cells contain only four families each.

This supports proceeding to full-answer teacher-forced scoring and a larger
validation sample. Do not freeze M3 weights yet: the current pilot has only four
families per cell, and random replacement and position-preserving irrelevant-span
controls should be added before selecting normalization or clipping.

The raw report is local and ignored at
`results/raw/mismatch-pilot/mismatch.json`; it contains row metrics keyed by
sample ID and no raw prompt text.
