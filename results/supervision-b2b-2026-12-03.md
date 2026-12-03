# Phase B2-B dependency weighting and teacher supervision

The measured B2-A sensitivity now feeds a reproducible, bounded weighting
function and an exact teacher cache for B3. The weights use sensitivity
alone. The draft mismatch results describe the original frozen draft on
the same supervised prefixes.

## Implementation and source data

[Source validation](../distillation/supervision_sources.py) checks the
B2-A score hashes, pinned pair, frozen B1 manifests and payloads, and
supervised token IDs and positions. [Weighting](../distillation/sensitivity_weights.py)
fits training-only statistics and exports the candidate and random-control
weight configurations. [Teacher caching](../distillation/supervision_cache.py)
reuses the B2-A causal scorer and stored teacher rows. The
[mismatch scorer](../analysis/score_draft_mismatch.py) uses the existing
FP32 forward-KL and total-variation comparison with the pinned original
draft. [Analysis](../analysis/supervision_report.py) produces the measured
figures and grouped uncertainty estimates.

The provisional fit used one vote per position from six retrieval families,
12 PG-19 books, and 15 UltraChat conversations, totaling **7,443 training
positions**. It used the existing **512-token**, fixed-prompt,
position-preserved intervention. The separate smoke application uses the
frozen pilot fit. Validation and test positions did not enter the fit.

## Normalization

| Workload | Training positions | Raw median | Raw P90 | Raw P95 | Raw P99 | Median after global linear P95 | Clipped by global P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | 510 | 1.4836 | 3.1521 | 4.1167 | 7.3146 | 1.0000 | 50.78% |
| PG-19 | 3,200 | 0.0330 | 0.1581 | 0.3264 | 2.2684 | 0.0629 | 3.06% |
| UltraChat | 3,733 | 0.00301 | 0.0642 | 0.1090 | 0.3154 | 0.00573 | 0.43% |
| Pooled | 7,443 | 0.0157 | 0.1453 | 0.5255 | 3.1521 | 0.0300 | 5.01% |

Global linear P95 preserves the absolute scale differences between
workloads. It caps half of the retrieval positions on this mixture,
so retain P99 as a control if saturation masks meaningful retrieval
differences. Global P90, P95, and P99 clipped **10.01%**, **5.01%**, and
**1.01%** of all positions. The maximum raw value was 19.030 nats. The
percentile fit bounds its influence on weights. Under P95, values above
the threshold receive the same normalized value.

Dataset-specific P95 moved each workload's clipping rate to about 5%.
It raised the UltraChat median normalized score from 0.00573 to 0.02760.
Log1p at the global P95 retained the same clipping threshold and raised
PG-19's median normalized score to 0.07698. Use global linear P95 provisionally
and refit it after freezing the final training mixture. The observed pilot
composition heavily influences the global threshold.

## Training weights

| α | Mean | SD | P95 | Range | ESS | ESS relative | Retrieval mass | PG-19 mass | UltraChat mass |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.000 | 0.000 | 1.000 | 1–1 | 7,443 | 100.0% | 6.85% | 42.99% | 50.15% |
| 0.5 | 1.058 | 0.117 | 1.500 | 1–1.5 | 7,353 | 98.8% | 8.15% | 43.36% | 48.48% |
| 1 | 1.117 | 0.235 | 1.999 | 1–2 | 7,128 | 95.8% | 9.31% | 43.70% | 46.99% |
| 2 | 1.233 | 0.469 | 2.998 | 1–3 | 6,501 | 87.3% | 11.31% | 44.27% | 44.42% |
| 4 | 1.466 | 0.939 | 4.997 | 1–5 | 5,279 | 70.9% | 14.35% | 45.14% | 40.51% |

At positive alpha, 85.33% of positions gained some weight. The percentile
and mass tables include context-length and evidence-distance categories.
At alpha 1, global linear P95 yielded 95.8% relative ESS compared with
94.9% under dataset-specific P95 and 95.7% under global log1p P95.
Alpha 0.5 is a starting point for the B3 smoke because it retains 98.8%
relative ESS. Alpha 1 can test greater emphasis under the same budgets.
These are pilot choices for validation.

The random control uses seed 42 and permutes weights within dataset and
context-length category. It preserves the exact weight multiset within
each category and the overall ESS. At alpha 1, 83.76% of positions received
a different weight under permutation. Repeating the fit and weight generation
reproduced `normalization.json`, `positions.json`, `weights.json`, and
`weights.npz` byte-for-byte.

## Draft mismatch

The original draft was scored on **117 samples** and **7,443 aligned
positions**. The cache, weight, and mismatch indexes match sample-for-sample
and position-for-position.

| Workload | Independent groups | Sensitivity vs. KL | Sensitivity vs. TV | Sensitivity vs. top-1 disagreement |
| --- | ---: | ---: | ---: | ---: |
| Retrieval | 6 | 0.220 | 0.209 | 0.185 |
| PG-19 | 12 | 0.060 | 0.017 | 0.025 |
| UltraChat | 15 | 0.092 | 0.114 | 0.068 |
| Pooled | 33 | 0.126 | −0.005 | −0.006 |

The pooled KL correlation's 95% whole-group bootstrap interval was
**[0.046, 0.189]**. Pooled TV and top-1 disagreement intervals both
spanned zero. After accounting descriptively for log response position,
teacher entropy, and pooled dataset indicators, the correlations were
**0.141**, **0.103**, and **0.057**, respectively. Within retrieval, the
adjusted KL correlation was 0.161 and the adjusted disagreement interval
spanned zero. The adjustment and the intervals are exploratory,
particularly for the six retrieval families.

The [measured statistics](summaries/b2b-statistics.json) include context-length
and evidence-distance strata. These are teacher-forced measurements.
The earlier [verified-proposal rejection analysis](cached-systems-2026-12-03.md#actual-rejection-validation)
used historical validation examples and reported `r = 0.284` for the
512-token sensitivity score. There were no matching verified-proposal
rows for this training cohort. Keep mismatch as a diagnostic for this
phase and test acceptance separately after training.

## Teacher supervision cache

The cache stores one memory-mapped FP32 log-probability matrix per sample
over all **151,936** vocabulary IDs. It publishes each shard atomically and
publishes a separate manifest only after all selected samples are ready.
The manifests bind model and tokenizer revisions, B1 data hashes and
positions, FP32 SDPA, scoring-window policy, and artifact checksums.
Weights are held separately and can be recomputed from the same cache.

The B1 pilot training manifests contain **395,638** supervised positions
across the three complete datasets. Materializing those distributions
would require **240.45 GB FP32** or **120.22 GB FP16**, before metadata.
Full-cache generation requires a larger volume and a finalized training
mixture. The current phase builds exact probe, smoke, and representative
pilot caches.

| Cache | Samples | Positions | Reused B2-A positions | Tensor storage | Teacher inference | New positions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU serialization probe | 1 | 6 | 6 | 3.48 MiB | 0 s | — |
| Smoke | 165 | 4,607 | 43 | 2.61 GiB | 140.06 s | 32.6 |
| Pilot | 117 | 7,443 | 0 | 4.21 GiB | 95.10 s | 78.3 |

The pilot sustained **824 MiB/s** for writing and fsync, **2,063 MiB/s**
for immediate memory-mapped reload and exact comparison, and **660 MiB/s**
for the separate read and integrity scan. Smoke rates were **795**,
**2,014**, and **596 MiB/s**, respectively. The immediate reload includes
filesystem caching. Total build times were 165.09 seconds for smoke and
126.47 seconds for pilot. Every shard matched its FP32 input exactly.

On one RTX 5090, teacher inference took **0.0653 GPU-hours** and peaked
at **12.92 GiB** allocated. The draft pass took **28.08 seconds** elapsed
including cache reads and output writes, or **0.0078 GPU-hours**, and
peaked at **3.24 GiB** allocated. It reused the entire pilot teacher cache.

## Validation and artifacts

**243 tests passed** on the server CPU. Tests cover training-only fitting,
zero and clipped values, bounded and uniform weights, deterministic
permutations, ESS, mismatch direction and alignment, exact cache reload,
and rejection of incompatible, duplicate, incomplete, or damaged shards.
Interrupted unpublished shard recovery was exercised with a fixture.
The production smoke and pilot caches passed full checksum and finiteness
scans. Reapplying the pilot statistics to their reloaded indexes reproduced
the saved weighting arrays.

Small artifacts mirror under `results/raw/b2b/` on the laptop and server.
The exact teacher tensors are on the server at
`/workspace/spec_dec/results/raw/b2b/cache-smoke` and
`/workspace/spec_dec/results/raw/b2b/cache-pilot`. The CPU probe is in
`cache-probe` under the same directory.

- [Raw and normalized sensitivity](../docs/figures/b2b/raw-normalized.svg)
- [Clipping rates by percentile](../docs/figures/b2b/clipping-percentiles.svg)
- [Weight distributions by alpha](../docs/figures/b2b/weight-distributions.svg)
- [Weight mass by dataset](../docs/figures/b2b/dataset-weight-mass.svg)
- [Sensitivity versus draft KL and total variation](../docs/figures/b2b/sensitivity-draft-mismatch.svg)
- [Sensitivity versus top-1 disagreement](../docs/figures/b2b/sensitivity-top1-disagreement.svg)
- [Effective sample size](../docs/figures/b2b/effective-sample-size.svg)
- [Cache storage and I/O](../docs/figures/b2b/cache-storage-io.svg)

[Measured statistics](summaries/b2b-statistics.json) ·
[Reproduction and B3 loader contract](../docs/supervision-b2b.md)

## Phase B3 readiness

The caches and aligned indexes are ready for a **conventional KD smoke**,
an **M2/M3 matched-budget smoke**, and a **random-weight ablation** in B3.
Use alpha 0 to check uniform weighting and compare the real and permuted
weights on identical samples and positions. The same artifacts support
a **small LoRA training smoke** once B3 implements its training loop.
For full matched-budget experiments, settle the short/long mixture, refit
the training normalization, and provision the full-cache volume. The
current evidence is drawn from the representative pilot and cannot
establish trained acceptance or speed.
