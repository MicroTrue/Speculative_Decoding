# Phase B2-C dependency sensitivity diagnostics

PG-19's weak linear correlation concealed a clearer rank relationship on
this pilot. At the same time, teacher entropy ranked draft disagreements
better than dependency sensitivity on all three workloads. These results
support keeping sensitivity-only KD as the hypothesis under test and
adding a separate mismatch baseline in B3.

## Data and analysis

This CPU analysis used the same **7,443 training positions** from six retrieval
families, 12 PG-19 books, and 15 UltraChat conversations. It checked target,
draft and tokenizer revisions, dataset and score hashes, cache and weight
manifests, and the sample IDs, absolute supervised positions, and reference
token IDs. The original scores use the 512-token position-preserved local
condition. The analysis required no model inference or training.
[B2-A scores](sensitivity-b2a-2026-12-03.md) · [B2-B supervision](supervision-b2b-2026-12-03.md)

Quintile cuts are per dataset. Scores on a cut stay together in the lower
bin. Top subsets include all scores equal to the cutoff and report the
actual subset size. Intervals use 1,000 whole-source bootstrap draws with
seed 42 and keep the observed cuts fixed. Token-weighted estimates pool
positions. Source-balanced estimates give each represented family, book,
or conversation equal weight. Intervals are exploratory and reflect the
limited groups in each pilot.

## Quintiles and high-sensitivity subsets

| Workload | Q1 disagreement | Q2 | Q3 | Q4 | Q5 | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | 0.0% | 13.7% | 28.8% | 14.0% | 16.7% | 14.7% |
| PG-19 | 14.5% | 34.4% | 43.9% | 48.9% | 50.5% | 38.4% |
| UltraChat | 33.0% | 3.3% | 23.0% | 34.2% | 42.3% | 29.5% |

PG-19's mean draft KL rose from **0.366** to **0.824 nats** from Q1 to
Q5, and TV rose from **0.225** to **0.412**. Its source-balanced
disagreement also rose from **12.7%** to **50.2%**. UltraChat had
1,040 exact-zero positions in Q1. Their disagreement was **33.0%**
token-weighted and **16.6%** source-balanced, so splitting the zeros across
quintiles or reporting one aggregation alone would hide important structure.
The [full statistics](summaries/b2c-statistics.json) give each bin's counts,
sensitivity range and mean, KL, TV, disagreement, draft probability at
teacher argmax, entropy, context length, and both sets of intervals.

| Workload | Top 50% | Top 25% | Top 20% | Top 10% | Top 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retrieval | 1.17× | 1.01× | 1.13× | 2.27× | 2.62× |
| PG-19 | 1.25× | 1.31× | 1.31× | 1.30× | 1.17× |
| UltraChat | 1.23× | 1.38× | 1.43× | 1.56× | 1.70× |

Ratios compare token-weighted disagreement with the complete workload.
Retrieval's top 5% contained 26 positions across six families and had a
wide interval of **1.73–5.30×**. PG-19's fixed cutoff of **0.1 nats**
selected 559 positions from all 12 books. Their disagreement was **50.8%**
versus **38.4%** overall, a **1.32×** enrichment with a **1.26–1.40×**
interval. PG-19's top 5% showed less token-weighted enrichment than its
top 20%. The pilot gives no basis for selecting the most extreme cutoff.

## Nonlinear and controlled diagnostics

| Workload | Sensitivity vs. draft KL Pearson / Spearman / Kendall τ-b | Sensitivity AUROC / AP | Entropy AUROC / AP | Disagreement prevalence |
| --- | --- | --- | --- | ---: |
| Retrieval | 0.220 / 0.263 / 0.177 | 0.628 / 0.280 | 0.881 / 0.572 | 0.147 |
| PG-19 | 0.060 / 0.366 / 0.257 | 0.652 / 0.482 | 0.722 / 0.585 | 0.384 |
| UltraChat | 0.092 / 0.256 / 0.193 | 0.573 / 0.380 | 0.818 / 0.600 | 0.295 |

Average precision (AP) is compared with the prevalence column. PG-19's
Spearman correlation with draft KL was **0.366** with a **0.297–0.438**
interval. After residualizing both quantities on teacher entropy,
log response position, and context-length indicators, PG-19's Pearson
correlation was **0.076**, with a **0.034–0.125** interval. The entropy
terciles varied, and only four books represented each context length.
In retrieval, the descriptive sensitivity–KL correlation was **0.108**
for teacher-correct answers and **0.466** for teacher-incorrect answers,
with only four families in the latter group. The machine-readable results
include context, entropy, response-position, distance, and correctness
strata, along with TV and disagreement correlations and predictor intervals.
These associations are from teacher-forced predictions.

## Weight allocation at matched added mass

Every nonuniform candidate adds **867.50** total weight units. Sensitivity
uses the existing global P95 fit at alpha 1. Draft KL is normalized using
the global training P95 of **1.968 nats**. Mismatch and combined alphas
are scaled to match sensitivity's added mass. The random control uses the
frozen within-dataset, within-context permutation.

| Candidate | Alpha | Relative ESS | Overall weighted disagreement | Disagreement receiving added weight | Added weight to Retrieval / PG-19 / UltraChat |
| --- | ---: | ---: | ---: | ---: | --- |
| Uniform | 0 | 100.0% | 32.3% | — | — |
| Sensitivity | 1 | 95.8% | 32.9% | 37.8% | 30.4% / 49.7% / 19.8% |
| Mismatch | 0.432 | 98.8% | 35.4% | 62.2% | 4.1% / 47.0% / 48.9% |
| Combined | 3.068 | 90.7% | 36.1% | 68.7% | 18.8% / 56.7% / 24.5% |
| Random sensitivity | 1 | 95.8% | 32.0% | 29.3% | 30.4% / 49.7% / 19.8% |

Mismatch and combined weights prioritize initially misaligned positions
by construction. The combined mechanism also uses a higher maximum
weight (**4.07**) and a lower ESS at the same added mass. TV and binary
disagreement were checked as diagnostic mismatch alternatives in the
statistics file. This analysis measures initial difficulty. Learnability
requires observing how the draft changes under training.

## Recommendation for Phase B3

- Keep **sensitivity-only KD** as the primary proposed method. Compare it
  with uniform KD on identical examples, positions, and budgets.
- Include **random-weight KD** as the control for redistributing weight
  within the same dataset and context groups.
- Add **mismatch-only KD** as a separate baseline. Use **combined
  sensitivity–mismatch KD** as an extension after the core comparisons.
  Judge changes using held-out alignment, acceptance, and timing.

## Figures and reproduction

- [Disagreement by quintile](../docs/figures/b2c/quintile-disagreement.svg)
- [Draft KL by quintile](../docs/figures/b2c/quintile-draft-kl.svg)
- [Total variation by quintile](../docs/figures/b2c/quintile-tv.svg)
- [High-sensitivity disagreement enrichment](../docs/figures/b2c/high-sensitivity-enrichment.svg)
- [Sensitivity and entropy ROC and precision–recall](../docs/figures/b2c/disagreement-predictors.svg)
- [Candidate weight allocation and ESS](../docs/figures/b2c/candidate-weight-mass.svg)

Run from the repository root with NumPy, SciPy and Matplotlib. The
measured analysis used NumPy 2.4.6, SciPy 1.15.3 and Matplotlib 3.10.9.
Choose a fresh output directory for regeneration.

```bash
python -m pip install scipy==1.15.3 matplotlib==3.10.9
python -m analysis.sensitivity_diagnostics \
  --run-dir results/raw/b2a/retrieval-pilot \
  --run-dir results/raw/b2a/pg19-pilot \
  --run-dir results/raw/b2a/ultrachat-pilot \
  --mismatch-dir results/raw/b2b/pilot-mismatch \
  --weights-dir results/raw/b2b/pilot-weights \
  --normalization results/raw/b2b/fit/normalization.json \
  --cache-dir results/raw/b2b/cache-pilot \
  --output-dir results/figures/b2c \
  --draws 1000 --seed 42 --alpha 1
python -m pytest -q tests/test_sensitivity_diagnostics.py
```

The analysis reads cache metadata and aligned scalar scores. The binary
teacher tensors stay on the GPU server.

The full server CPU test suite passed **247 tests**. A fresh local run
reproduced all six SVGs and the statistics JSON byte-for-byte.
