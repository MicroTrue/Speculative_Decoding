# Phase B4-C · Scientific evaluation of comparative distillation

Uniform KD (M2) reduced five-pass held-out teacher–draft KL by **2.92%**
relative to the original draft. Dependency weighting (M3) showed no clear
advantage over M2 or M3-Random. Its positive estimates on 8K retrieval came
from two synthetic families. For every method, pooled validation KL rose
from pass three to five as training KL continued to fall. The recommended
B5 comparison is M2 against M-Entropy, with M3 and M3-Random retained as a
matched diagnostic on a larger, independently grouped dependency cohort.

## Matched-budget audit and validation protocol

The audit verified all 18 frozen adapters and all 360 logged optimizer windows.
Every method used the same LoRA initialization, frozen draft, FP32 targets,
sample interleaving, gradient accumulation windows, causal positions, AdamW
settings and seed 42. Each five-pass run consumed 2,592,410 input tokens and
37,215 supervised positions in 60 updates. The M4 run resumed at update 12
from the saved optimizer, scheduler, RNG and data cursor after correction of
a floating-point tolerance in its first-pass audit. The resumed windows
passed the same matched-budget checks as the other five runs.
[B4-B audit](matched-budget-training-b4b-2026-12-04.md)
· [Checkpoint index](summaries/b4b-checkpoint-index.json)

| Validation workload | Examples | Supervised positions | Source groups |
| --- | ---: | ---: | ---: |
| Retrieval | 16 | 80 | 2 |
| PG-19 | 9 | 2,944 | 9 |
| UltraChat | 9 | 2,138 | 9 |
| All | 34 | 5,162 | 20 |

M0 is the original Qwen2.5-0.5B-Instruct draft. The teacher, draft and tokenizer
use the frozen revisions in the [model-pair file](../configs/model-pair.json).
Every model saw the same full prompt and preceding reference tokens at every
scored position. FP32 scores use all 151,936 vocabulary entries, with SDPA and
TF32 disabled. The scorer reuses one teacher distribution per example across
the 19 variants and reduces KL and TV in blocks of 32 positions. Its outputs
contain scalar metrics and positions. The frozen sensitivity scores, labels
and prompt boundaries come from B4-A.
[B4-A validation specification](long-context-preparation-b4a-2026-12-04.md)

Scoring completed 646 sample–variant rows, covering 98,078 scored positions
across all variants. All 18 adapters loaded bit for bit. The recomputed
teacher argmax matched the frozen B4-A argmax at all 5,162 positions. The
scoring loop took 847.05 seconds and peaked at 12.94 GiB allocated and
13.05 GiB reserved with one model's weights on the GPU at a time. The final
repository CPU suite passed **268 tests in 13.99 seconds**.

Positive paired differences favor the first model named. KL and TV differences
subtract the candidate from the control. Agreement and reference accuracy
differences subtract the control from the candidate and are reported in
percentage points (pp). Relative improvements divide the signed difference
by the control mean. Token-weighted means give each supervised position equal
weight. Group-balanced means give each source group equal weight. The 95%
percentile intervals use 2,000 paired source-group bootstrap draws with seed
42, preserving the count of groups per workload. Each draw uses the same
groups and positions for both models. Intervals describe variability across
held-out source groups for one training seed. The two retrieval families give
descriptive pilot estimates. The intervals are pointwise. Small cells and
multiple secondary comparisons limit the strength of subgroup conclusions.

The sensitivity score is the teacher's forward KL between the full prefix
and its frozen 512-token local view with preserved positions. The quintile
edges were fit per workload on B4-A training data, before examining these
validation results. Scores equal to an edge go in the lower bin. The pooled
quintiles combine the corresponding workload-relative groups. Empty cells
have blank estimates. A source-group interval is omitted when no group
resampling variability is available.

## Training weights

Every weighted method added 867.501 units of mass to the 7,443 unit-weight
positions in one training pass. Weight concentration and workload allocation
varied. M3 and M3-Random share the same effective sample size (ESS) and
allocation because the random control permutes M3 weights within workload and
context cells. Their contrast tests whether assigning those weights to the
specific tokens identified by sensitivity is helpful. M5 has the lowest ESS.
[Frozen weight plans](../configs/b4/full-pilot/experiments.json)

| Method | ESS | Retrieval total / added (%) | PG-19 total / added (%) | UltraChat total / added (%) |
| --- | ---: | ---: | ---: | ---: |
| M2 | 7,443.00 | 6.85 / — | 42.99 / — | 50.15 / — |
| M3 | 7,128.01 | 9.31 / 30.44 | 43.70 / 49.73 | 46.99 / 19.83 |
| M3-Random | 7,128.01 | 9.31 / 30.44 | 43.70 / 49.73 | 46.99 / 19.83 |
| M4 | 7,356.46 | 6.56 / 4.10 | 43.41 / 47.02 | 50.02 / 48.87 |
| M5 | 6,752.12 | 8.10 / 18.78 | 44.43 / 56.72 | 47.48 / 24.50 |
| M-Entropy | 7,378.17 | 6.14 / 0.05 | 45.49 / 66.90 | 48.37 / 33.06 |

ESS summarizes the fixed weight distribution. Actual gradient contributions
also depend on the loss and gradient at each position.

## Training convergence and cost

| Method | Unweighted training KL, pass 1 / 3 / 5 (nats) | Median / maximum pre-clip gradient norm | Input tokens/s | GPU-hours |
| --- | --- | --- | ---: | ---: |
| M2 | 0.5503 / 0.4551 / 0.3912 | 0.701 / 1.835 | 3,653 | 0.1972 |
| M3 | 0.5507 / 0.4613 / 0.3976 | 0.747 / 2.726 | 3,677 | 0.1958 |
| M3-Random | 0.5522 / 0.4612 / 0.3980 | 0.723 / 2.625 | 3,651 | 0.1972 |
| M4 | 0.5508 / 0.4557 / 0.3905 | 0.791 / 2.219 | 3,677 | 0.1958 |
| M5 | 0.5535 / 0.4694 / 0.4055 | 0.911 / 7.380 | 3,661 | 0.1967 |
| M-Entropy | 0.5505 / 0.4536 / 0.3895 | 0.705 / 1.709 | 3,681 | 0.1956 |

Unweighted training KL fell through all five passes for every method. M5
had the highest median and maximum pre-clip gradient norms. The six runs
used 1.178 GPU-hours of measured optimizer-window wall time. The cost
columns exclude model setup, queueing, prior sensitivity scoring and
checkpoint validation. Weighted loss remains in the training logs for
diagnosing each objective's optimization. The held-out comparison uses
unweighted metrics throughout. [Training window data](summaries/b4b-training-curves.csv)

## Five-pass held-out comparison

Absolute token-weighted results are shown below. Reference top-1 is the
draft argmax's agreement with the reference token given the reference
prefix. Teacher top-1 agreement and its assigned probability measure
alignment to the teacher distribution at the same prefix.

| Method | KL (nats) | TV (%) | Top-1 agreement (%) | Draft P(teacher top-1) (%) | Reference top-1 (%) |
| --- | --- | --- | --- | --- | --- |
| M0 | 0.5765 | 30.28 | 68.98 | 48.72 | 53.24 |
| M2 | 0.5597 | 29.97 | 69.41 | 48.88 | 53.29 |
| M3 | 0.5595 | 30.02 | 69.31 | 48.81 | 53.27 |
| M3-Random | 0.5595 | 29.99 | 69.12 | 48.84 | 53.18 |
| M4 | 0.5616 | 30.12 | 69.18 | 48.68 | 53.16 |
| M5 | 0.5613 | 30.14 | 69.24 | 48.67 | 53.10 |
| M-Entropy | 0.5599 | 30.04 | 69.35 | 48.74 | 53.29 |

The seven prespecified contrasts report token-weighted absolute improvement,
relative improvement in parentheses, and the paired 95% interval in
brackets. The last column gives group-balanced KL and its paired interval.
The full results provide both weightings and intervals for all five metrics.

| Candidate vs control | ΔKL (nats) | ΔTV (pp) | Δagreement (pp) | Group-balanced ΔKL (nats) |
| --- | --- | --- | --- | --- |
| M2 vs M0 | +0.01682 (+2.92%) [+0.00788, +0.02824] | +0.31 (+1.01%) [+0.13, +0.53] | +0.43 (+0.62%) [-0.07, +0.98] | +0.08032 [+0.05837, +0.10270] |
| M3 vs M2 | +0.00016 (+0.03%) [-0.00101, +0.00153] | -0.04 (-0.15%) [-0.09, +0.01] | -0.10 (-0.14%) [-0.26, +0.08] | +0.00170 [-0.00325, +0.00668] |
| M3 vs M3-Random | -0.00004 (-0.01%) [-0.00145, +0.00152] | -0.03 (-0.09%) [-0.08, +0.03] | +0.19 (+0.28%) [+0.00, +0.38] | +0.00226 [-0.00308, +0.00766] |
| M4 vs M2 | -0.00192 (-0.34%) [-0.00256, -0.00119] | -0.14 (-0.47%) [-0.16, -0.12] | -0.23 (-0.33%) [-0.45, +0.00] | -0.00111 [-0.00240, +0.00021] |
| M5 vs M4 | +0.00031 (+0.06%) [-0.00126, +0.00212] | -0.02 (-0.07%) [-0.06, +0.03] | +0.06 (+0.08%) [-0.22, +0.39] | -0.00039 [-0.00700, +0.00623] |
| M3 vs M-Entropy | +0.00039 (+0.07%) [-0.00085, +0.00185] | +0.02 (+0.06%) [-0.03, +0.07] | -0.04 (-0.06%) [-0.21, +0.13] | +0.00246 [-0.00303, +0.00796] |
| M5 vs M-Entropy | -0.00137 (-0.25%) [-0.00341, +0.00093] | -0.10 (-0.33%) [-0.15, -0.04] | -0.12 (-0.17%) [-0.38, +0.15] | -0.00074 [-0.00896, +0.00744] |

- **M2 reduced KL and TV relative to M0.** Its 0.01682-nat pooled KL reduction
  had a paired 95% interval of +0.0079 to +0.0282. The point estimate for
  agreement rose by 0.43 pp, with an interval that included zero. Group
  balancing gives the two retrieval families 10% of the pooled weight versus
  1.55% under token weighting, which helps explain the larger group-balanced
  KL gain.
- **M3 versus M2 and M3-Random was inconclusive.** The pooled M3–M2 KL gain
  was +0.00016 nats (0.03%), with the TV and agreement point estimates
  slightly favoring M2. M3–M3-Random KL was −0.00004 nats. M3 gained 0.19 pp
  in token-weighted agreement over M3-Random, with a paired interval touching
  zero and a group-balanced interval crossing it.
- **Mismatch-based variants gave little support for scaling.** M4 had worse
  pooled KL and TV than M2. M5 showed a small token-weighted KL gain over M4
  and a small group-balanced KL loss, both inconclusive. M-Entropy matched
  M3 within the observed uncertainty and had better token-weighted TV than
  M5. Entropy is available from the full teacher distribution without an
  extra truncated-prefix teacher pass.

## Workloads and dependency sensitivity

Token-weighted KL improvements are in nats. The 4K+ cell comprises the
nominal 4,096 and 8,192 retrieval and PG-19 categories, with 2,108 positions
and eight groups.

| Candidate vs control | Retrieval ΔKL | PG-19 ΔKL | UltraChat ΔKL | 4K+ ΔKL |
| --- | --- | --- | --- | --- |
| M2 vs M0 | +0.76872 | -0.00180 | +0.01433 | +0.02524 |
| M3 vs M2 | +0.02552 | -0.00023 | -0.00026 | +0.00123 |
| M3 vs M3-Random | +0.03705 | -0.00070 | -0.00053 | +0.00125 |
| M4 vs M2 | +0.00678 | -0.00243 | -0.00153 | -0.00223 |
| M5 vs M4 | +0.00573 | +0.00037 | +0.00003 | +0.00133 |
| M3 vs M-Entropy | +0.03345 | +0.00001 | -0.00032 | +0.00177 |
| M5 vs M-Entropy | +0.02044 | -0.00183 | -0.00156 | -0.00036 |

Retrieval supplies about **71%** of M2's pooled KL gain despite contributing
only 80 tokens. UltraChat also improved in KL under M2 (+0.0143 nats,
95% interval +0.0041 to +0.0301). PG-19 showed no clear five-pass benefit.
M3's pooled gain over M2 changes sign when the two synthetic families are
excluded, from +0.00016 to −0.00024 nats. The 8K PG-19 cell showed a small
positive M3 estimate (+0.00063 nats across three books), alongside negative
point estimates at 2K and 4K. The pooled 4K+ M3 estimate was +0.0012 nats
with an interval of −0.0007 to +0.0041.

At 8K retrieval, M3 improved on M2 by +0.0486 nats and raised reference
top-1 from 94% to 98% over 50 positions. With prompt length fixed at 8K,
the M3 gain was +0.2503 nats at distance 4,096 and reversed at distances
128 (−0.0694) and 7,168 (−0.0032). Each distance cell spans ten positions
across the same two families. Using the frozen teacher's whole-answer
correctness label, M3's ΔKL was +0.0421 nats on the 70 positions from
teacher-correct examples and −0.0905 nats on the ten positions from
teacher-incorrect examples.

The pooled quintile comparison below measures Δdependency = KL(M2) − KL(M3)
at pass five. All five bins contained observations. The Q3 regression and
nonmonotonic point estimates indicate that the sensitivity rank did not
reliably order the incremental benefit.

| Quintile | Positions | Groups | ΔKL | 95% CI | Group-balanced ΔKL | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | 1333 | 16 | +0.0003 | [-0.0005, +0.0010] | -0.0008 | [-0.0019, +0.0003] |
| Q2 | 690 | 17 | -0.0013 | [-0.0028, +0.0006] | -0.0025 | [-0.0064, +0.0016] |
| Q3 | 794 | 17 | -0.0015 | [-0.0026, -0.0007] | -0.0005 | [-0.0028, +0.0015] |
| Q4 | 976 | 17 | +0.0010 | [-0.0014, +0.0046] | +0.0184 | [-0.0008, +0.0375] |
| Q5 | 1369 | 17 | +0.0012 | [-0.0008, +0.0038] | +0.0000 | [-0.0101, +0.0101] |

The joint Q5-minus-Q1 comparison uses the same bootstrap group draws for both
bins. The pooled estimate was +0.00087 nats, with an interval of −0.00114
to +0.00348. UltraChat's estimate was negative. Its interval uses 1,999
draws because one draw had an empty bin. The interaction estimates provide
no clear evidence of a larger M3 benefit in Q5.

| Workload | Q1 / Q5 positions | Groups in both | Q5−Q1 ΔKL | 95% CI | Group-balanced Q5−Q1 | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| all | 1333 / 1369 | 13 | +0.0009 | [-0.0011, +0.0035] | +0.0008 | [-0.0091, +0.0104] |
| retrieval | 31 / 21 | 2 | +0.0330 | [-0.0496, +0.0757] | +0.0130 | [-0.0496, +0.0757] |
| pg19 | 646 / 884 | 9 | +0.0009 | [-0.0008, +0.0029] | +0.0008 | [-0.0015, +0.0032] |
| ultrachat | 656 / 464 | 2 | -0.0005 | [-0.0031, +0.0034] | -0.0035 | [-0.0129, +0.0030] |

## Learning trajectories and retention

| Method | Pass 1 KL | Pass 3 KL | Pass 5 KL | ΔKL 3 vs 1 [95% CI] | ΔKL 5 vs 3 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| M2 | 0.5518 | 0.5513 | 0.5597 | +0.0004 [-0.0026, +0.0043] | -0.0083 [-0.0111, -0.0057] |
| M3 | 0.5515 | 0.5506 | 0.5595 | +0.0009 [-0.0025, +0.0052] | -0.0089 [-0.0120, -0.0059] |
| M3-Random | 0.5517 | 0.5516 | 0.5595 | +0.0001 [-0.0029, +0.0041] | -0.0078 [-0.0106, -0.0050] |
| M4 | 0.5527 | 0.5521 | 0.5616 | +0.0006 [-0.0027, +0.0048] | -0.0095 [-0.0125, -0.0065] |
| M5 | 0.5524 | 0.5511 | 0.5613 | +0.0013 [-0.0027, +0.0065] | -0.0102 [-0.0138, -0.0068] |
| M-Entropy | 0.5520 | 0.5515 | 0.5599 | +0.0005 [-0.0025, +0.0044] | -0.0084 [-0.0112, -0.0057] |

All six methods have their lowest pooled validation KL at pass three among
the measured checkpoints. The pass-one to pass-three pooled changes were
small and their token-weighted intervals included zero. The pass-three to
pass-five KL increase was 0.0078–0.0102 nats across methods, with every pooled
token-weighted paired interval excluding zero. PG-19 and UltraChat each
regressed from pass three to pass five for all six methods. Retrieval KL
kept improving. Combined with decreasing training KL, this is evidence of
late-pass overfitting on the two natural workloads in this pilot. Three
passes is an informative candidate to prioritize in the next experiment.
The lowest individual overall KL was M3 at pass three (0.5506). M3's
pass-three incremental gain over M2 was only +0.0007 nats.

UltraChat's three context cells contain 653, 316 and 1,169 positions,
respectively, with three conversations per cell. At pass five, every method
reduced KL in all three categories by point estimate. Every method also
lost 0.15–0.77 pp of agreement and 1.38–1.53 pp of reference-token accuracy
on the shortest prompts relative to M0. Across all UltraChat, M3 improved
KL by 0.0141 nats and agreement by 0.56 pp relative to M0 while reference
top-1 fell by 0.94 pp and probability assigned to the teacher's argmax fell
by 1.03 pp. The five-pass evidence shows a short-context trade-off on these
teacher-forced metrics. End-to-end response quality remains unmeasured.

| UltraChat context | Method | ΔKL vs M0 | ΔKL vs M2 | Δagreement vs M0 (pp) | Δagreement vs M2 (pp) |
| --- | --- | --- | --- | --- | --- |
| 128–512 | M2 | +0.0079 | 0.0000 | -0.61 | 0.00 |
| 128–512 | M3 | +0.0086 | +0.0006 | -0.31 | +0.31 |
| 128–512 | M3-Random | +0.0077 | -0.0002 | -0.77 | -0.15 |
| 128–512 | M4 | +0.0076 | -0.0004 | -0.61 | +0.00 |
| 128–512 | M5 | +0.0095 | +0.0016 | -0.15 | +0.46 |
| 128–512 | M-Entropy | +0.0084 | +0.0005 | -0.77 | -0.15 |
| 513–1024 | M2 | +0.0384 | 0.0000 | +1.27 | 0.00 |
| 513–1024 | M3 | +0.0394 | +0.0010 | +0.63 | -0.63 |
| 513–1024 | M3-Random | +0.0392 | +0.0008 | +0.63 | -0.63 |
| 513–1024 | M4 | +0.0377 | -0.0007 | +1.27 | +0.00 |
| 513–1024 | M5 | +0.0380 | -0.0004 | +0.63 | -0.63 |
| 513–1024 | M-Entropy | +0.0384 | +0.0000 | +1.58 | +0.32 |
| 1025–2048 | M2 | +0.0114 | 0.0000 | +1.11 | 0.00 |
| 1025–2048 | M3 | +0.0103 | -0.0011 | +1.03 | -0.09 |
| 1025–2048 | M3-Random | +0.0118 | +0.0004 | +0.86 | -0.26 |
| 1025–2048 | M4 | +0.0090 | -0.0024 | +0.94 | -0.17 |
| 1025–2048 | M5 | +0.0079 | -0.0035 | +0.77 | -0.34 |
| 1025–2048 | M-Entropy | +0.0112 | -0.0002 | +1.03 | -0.09 |

## B5 recommendation and Member A integration

Carry **M2** into B5 as the reference method and include **M-Entropy** as the
cheaper weighting comparator. Retain **M3 and M3-Random** as a paired
diagnostic to test the 8K retrieval signal with more independent retrieval
families and long natural sequences. Hold exposure fixed across methods,
replicate over multiple training seeds, predefine the Q5-minus-Q1 comparison,
and evaluate earlier stopping on independent validation, with pass three
as a candidate. Track reference-token accuracy and teacher–draft TV on
short contexts alongside KL. The five-pass results give low priority to
scaling M4 or M5.

The Member A table is ready to join with matching workload manifests,
checkpoint fingerprints, model revisions, context categories and evaluation
settings. No compatible B4-C speculative decoding runs were available to
join. Actual proposal acceptance, output equivalence, latency and speedup
remain pending Member A's independent evaluation.

## Artifacts and reproduction

- Full comparative metrics and paired intervals (`results/raw/b4c/statistics/results.json`)
  · [Compact summary](summaries/b4c-statistics.json)
  · Per-position KL effects (`results/raw/b4c/statistics/position-effects.csv.gz`)
  · Scored validation rows (`results/raw/b4c/alignment/rows.jsonl`)
  · Scoring provenance (`results/raw/b4c/alignment/provenance.json`)
  · Training and checkpoint preflight (`results/raw/b4c/preflight.json`)
- [Member A alignment table](summaries/b4c-member-a-alignment.csv) keys
  results by method, checkpoint fingerprint, training passes, workload,
  context category and validation manifest SHA-256. For M0, the fingerprint
  is the pinned draft revision. For adapted models, it is the adapter
  safetensors SHA-256. The table contains token-weighted and group-balanced
  results for each of the ten workload and context combinations.
- Training convergence [SVG](../docs/figures/b4c/01-training-convergence.svg) · [CSV](../docs/figures/b4c/01-training-convergence.csv)
- Held-out KL by workload and pass [SVG](../docs/figures/b4c/02-heldout-kl.svg) · [CSV](../docs/figures/b4c/02-heldout-kl.csv)
- Teacher–draft top-1 agreement [SVG](../docs/figures/b4c/03-top1-agreement.svg) · [CSV](../docs/figures/b4c/03-top1-agreement.csv)
- M3 versus M2 by sensitivity quintile [SVG](../docs/figures/b4c/04-sensitivity-increment.svg) · [CSV](../docs/figures/b4c/04-sensitivity-increment.csv)
- Alignment improvement by context [SVG](../docs/figures/b4c/05-context-improvement.svg) · [CSV](../docs/figures/b4c/05-context-improvement.csv)
- Retrieval by evidence distance at 8K [SVG](../docs/figures/b4c/06-retrieval-distance.svg) · [CSV](../docs/figures/b4c/06-retrieval-distance.csv)
- UltraChat retention [SVG](../docs/figures/b4c/07-short-context-retention.svg) · [CSV](../docs/figures/b4c/07-short-context-retention.csv)
- Training cost versus alignment improvement [SVG](../docs/figures/b4c/08-cost-versus-alignment.svg) · [CSV](../docs/figures/b4c/08-cost-versus-alignment.csv)

Run from the repo root with the frozen B4-A validation tree at
`data/processed/b4a-validation-final` and its scalar sensitivity runs at
`results/raw/b4a-sensitivity`. Set `CHECKPOINT_INDEX` to the completed B4-B
index with paths valid on the evaluation machine and `GPU_UUID` to an
available CUDA device. Prepare the pinned model snapshots with
`python -m models.prepare_models --weights both` before enabling offline
mode. The CPU tables and figures only need the scalar scores, matching
checkpoint index, training CSV, NumPy and Matplotlib. Use fresh output paths.
This run used an RTX 5090 with PyTorch 2.9.1+cu130, Transformers 4.57.3,
PEFT 0.18.0 and Tokenizers 0.22.1. Analysis used NumPy 2.4.6 and
Matplotlib 3.10.9.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES= python -B -m pytest -q tests -p no:cacheprovider
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -Bu -m evaluation.b4c_alignment \
  --checkpoint-index "$CHECKPOINT_INDEX" --output runs/b4c-repro/alignment \
  --offload-between-models --gpu-memory-mib 14900
python -B -m evaluation.b4c_statistics \
  --alignment runs/b4c-repro/alignment --checkpoint-index "$CHECKPOINT_INDEX" \
  --output runs/b4c-repro/statistics
python -B -m evaluation.b4c_figures \
  --results runs/b4c-repro/statistics/results.json \
  --training-curves results/summaries/b4b-training-curves.csv \
  --output runs/b4c-repro/figures
```

The B4-B log audit can be repeated without training via
`python -m distillation.b4b_report --root "$B4B_RUN_ROOT" --output runs/b4b-reaudit`.
The output is a fresh audit. GPU model residency, transfer time and the
memory cap apply to the alignment scorer only. They are separate from
Member A's end-to-end benchmark settings.
