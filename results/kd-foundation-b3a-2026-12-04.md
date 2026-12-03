# Phase B3-A · Knowledge distillation mathematical foundation

Phase B3-A passed its CPU validation on December 4, 2026. The loader verified
all 12,050 cached prediction positions across the two training profiles. The
full test suite passed 253 tests. The pinned pair is Qwen2.5-3B-Instruct as
teacher and Qwen2.5-0.5B-Instruct as draft, with 151,936 logits per position.
The audit used the existing caches and fabricated student logits.
[B2-B cache report](supervision-b2b-2026-12-03.md) · [Pinned revisions](../configs/model-pair.json)

## Implementation

| File | Role |
| --- | --- |
| [kd_data.py](../distillation/kd_data.py) | Check cache provenance and alignment, map shards lazily, and batch causal positions with right padding. |
| [kd_objective.py](../distillation/kd_objective.py) | Compute exact temperature-one forward KL and expose sums and counts for accumulation. |
| [kd_weights.py](../distillation/kd_weights.py) | Build frozen weight plans and report their mass, range, effective sample size, and allocation. |
| [validate_kd.py](../distillation/validate_kd.py) | Audit the frozen profiles and compare pilot weights to B2-C. |
| [test_kd_foundation.py](../tests/test_kd_foundation.py) | Test the loss, gradients, weighting, causal alignment, and cache integrity. |
| [results index](README.md) | Link to this report from the project results. |

The loader uses B2 source fingerprints, the cache reader and its shard
checksums, and the same tokenization code that prepared the teacher targets.
Weight plans reuse the B2 global linear P95 fit code and the archived random
permutation. M4 and M5 use the frozen draft mismatch rows with the B2-C pilot
normalization. [Source loader](../distillation/supervision_sources.py) ·
[Cache reader](../distillation/supervision_cache.py) ·
[Scorer tokenization](../analysis/measure_sensitivity.py) ·
[Weight utilities](../distillation/sensitivity_weights.py) ·
[Mismatch reader](../analysis/supervision_report.py) ·
[B2-C diagnostics](sensitivity-b2c-2026-12-04.md)

## Loader and loss

`CachedKDCohort(cache_dir, run_dirs, normalization, random_dir=..., mismatch_dir=..., b2c_statistics=...)`
checks model and tokenizer revisions, vocabulary size, input dataset hashes,
and the ordered sample IDs, absolute positions, and reference IDs. When a
sample is read, the loader rechecks the tokenized alignment and shard checksum
and returns a read-only FP32 memory map. `cohort.dataset(WeightConfig(...))`
selects a weight plan on that same cohort.

Each example carries sample and source-group IDs, dataset identity, input
token IDs and attention mask, absolute positions and reference IDs, exact
teacher log probabilities, raw and normalized sensitivity, teacher entropy,
configured weights, and frozen draft mismatch when available. For a reference
token at absolute position `t`, the model consumes its predecessors and the
prediction comes from the logit row at `t - 1`. The model input contains the
prompt followed by the reference prefix up to the last required predecessor.

`dataset.collate(examples)` produces a `KDBatch` with right-padded `input_ids`,
boolean attention and supervision masks, and flat teacher rows of shape
`[N, 151936]` for the `N` supervised positions. Each flat row has a matching
`sample_indices` and `logit_positions` coordinate, reference ID, and weight.
The collator copies only the selected batch of teacher rows into a CPU tensor.

For each supervised position $t$, the objective is
$K_t = \sum_v p_T(v)(\log p_T(v) - \log p_D(v))$ over the full vocabulary.
`kd_objective` applies a stable FP32 student log-softmax at temperature 1,
detaches cached teacher probabilities and weights, and excludes masked rows
before computing KL. The primary objective uses only this distillation term.
It returns $K_t$, the weighted numerator $\sum_t w_tK_t$, the weight
denominator $\sum_t w_t$, the unweighted numerator $\sum_t K_t$, and the
supervised count $N$. The corresponding weighted and uniform losses divide
those numerators by weight mass and token count, respectively.

## Weight reproduction

Each normalized scalar uses the training-only linear P95 rule
`clip(value / max(P95, 1e-6), 0, 1)`, with zero extra weight when the feature
is degenerate. The reused sensitivity P95 is 0.5254818976.
The pilot mismatch P95 is 1.9675238729. Teacher entropy was fit once per weight
plan on its training cohort, with P95 of 4.5090007782 nats on pilot and
3.9701846838 nats on smoke. The resulting weights are fixed for the plan.

| Mechanism | Weight |
| --- | --- |
| M2 | `1` |
| M3 | `1 + alpha * sensitivity` |
| M3-Random | M3 weights permuted using the frozen B2-B seed within dataset and context-length category |
| M4 | `1 + alpha * frozen_draft_mismatch` |
| M5 | `1 + alpha * sensitivity * frozen_draft_mismatch` |
| M-Entropy | `1 + alpha * teacher_entropy` |

The scalar features in the table are normalized. For a candidate feature
$f_t$, matched mass solves $\alpha\sum_t f_t = A$ with
$A = \sum_t(w_t^{\mathrm{M3}}-1)$ on the identical training cohort. Each
candidate coefficient is computed from that cohort. Effective sample size
(ESS) is $(\sum_t w_t)^2 / \sum_t w_t^2$. Equal added mass still permits
differences in weight variance, allocation, and gradient contributions.

On the original pilot, M3, M4, and M5 reproduced the B2-C coefficients and
M3's added mass to an absolute tolerance of `1e-10`. The measured alpha
differences were exactly zero. Matched added mass was 867.501162515 on the
pilot and 734.424242412 on smoke. M3-Random preserved the exact M3 weight
multiset at all five tested coefficients `0, 0.5, 1, 2, 4`. M3 at zero had
exactly the M2 weights. [B2-C reference statistics](summaries/b2c-statistics.json)

| Pilot setting | α | Total mass | Added mass | Min weight | Max weight | ESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 | 0 | 7,443.00 | 0.00 | 1.000000000 | 1.000000 | 7,443.0 |
| M3 fixed and matched | 1 | 8,310.50 | 867.50 | 1.000000000 | 2.000000 | 7,128.0 |
| M3-Random fixed and matched | 1 | 8,310.50 | 867.50 | 1.000000000 | 2.000000 | 7,128.0 |
| M4 fixed | 1 | 9,451.41 | 2,008.41 | 1.000000289 | 2.000000 | 7,097.0 |
| M4 matched | 0.4319340419 | 8,310.50 | 867.50 | 1.000000125 | 1.431934 | 7,356.5 |
| M5 fixed | 1 | 7,725.77 | 282.77 | 1.000000000 | 2.000000 | 7,350.5 |
| M5 matched | 3.0678283251 | 8,310.50 | 867.50 | 1.000000000 | 4.067828 | 6,752.1 |
| M-Entropy fixed | 1 | 9,967.26 | 2,524.26 | 1.000000000 | 2.000000 | 7,077.0 |
| M-Entropy matched | 0.3436655223 | 8,310.50 | 867.50 | 1.000000000 | 1.343666 | 7,378.2 |

Dataset allocation is shown as a percentage of total pilot weight, with the
percentage of added mass in parentheses where defined. The two audit JSON
files record full-precision allocation for both profiles and the M3 sweep.

| Pilot setting | Retrieval | PG-19 | UltraChat |
| --- | ---: | ---: | ---: |
| M2 | 6.85% | 42.99% | 50.15% |
| M3 and M3-Random, fixed and matched | 9.31% (30.44%) | 43.70% (49.73%) | 46.99% (19.83%) |
| M4 fixed | 6.27% (4.10%) | 43.85% (47.02%) | 49.88% (48.87%) |
| M4 matched | 6.56% (4.10%) | 43.41% (47.02%) | 50.02% (48.87%) |
| M5 fixed | 7.29% (18.78%) | 43.50% (56.72%) | 49.22% (24.50%) |
| M5 matched | 8.10% (18.78%) | 44.43% (56.72%) | 47.48% (24.50%) |
| M-Entropy fixed | 5.13% (0.05%) | 49.05% (66.90%) | 45.82% (33.06%) |
| M-Entropy matched | 6.14% (0.05%) | 45.49% (66.90%) | 48.37% (33.06%) |

## Validation and reproduction

| Profile | Samples | Positions | Max absolute KL on identical rows | Max absolute difference from direct FP64 KL |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 117 | 7,443 | 0 | 4.01e-10 |
| Smoke | 165 | 4,607 | 1.19e-7 | 3.96e-8 |

Every shard passed the alignment, shape, dtype, and checksum checks. The
numerical check used two full-vocabulary rows per profile, an absolute
tolerance of `1e-5`, and finite gradients through perturbed student logits.
The padded pilot batch contained sequences of 1,026 and 8,201 input tokens
with six supervised positions each. The smoke batch contained 1,022 and
8,200 input tokens with five and six supervised positions. All supervised
coordinates pointed to valid input positions.

The server CPU test run passed **253 tests in 13.30 seconds**, including six
new tests. They cover manual directional KL, a direct reference computation,
finite student gradients, mask and weight validation, scale invariance,
accumulated gradient equivalence, training-only fits, deterministic controls,
and rejection of missing or changed cache data and metadata.

Run from `/workspace/spec_dec` with the existing offline model and data
artifacts. The audit used Python from `/opt/conda`, PyTorch 2.9.1, and NumPy
2.4.6. Choose a fresh output directory for each run.

```bash
cd /workspace/spec_dec
export PYTHONPATH="$PWD/.cache/b2a-deps" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
out=$(mktemp -d results/raw/b3a-repro.XXXXXXXX)
/opt/conda/bin/python -m pytest -q tests --basetemp "$out/tests" -p no:cacheprovider

prior=results/summaries/b2c-statistics.json
if [ ! -f "$prior" ]; then prior=results/figures/b2c/statistics.json; fi
/opt/conda/bin/python -m distillation.validate_kd --profile pilot \
  --b2c-statistics "$prior" --output "$out/pilot.json"
/opt/conda/bin/python -m distillation.validate_kd --profile smoke \
  --output "$out/smoke.json"
```

The recorded audit files are `results/raw/b3a/pilot.json` and
`results/raw/b3a/smoke.json` on the server and laptop, with fingerprints of
their input artifacts. Teacher tensors remain in the original server caches.

## B3-B handoff

No blockers remain for B3-A. The pilot cache supports all six mechanisms.
The smoke cache supports M2, M3, M3-Random, and M-Entropy because the frozen
draft mismatch rows cover the pilot only. Any B3-B smoke that exercises M4
or M5 can draw a small subset from the pilot with its frozen plan.

B3-B can use `cohort.dataset(config)` with `collate_fn=dataset.collate`. Use
the batch's flat causal coordinates to produce student logits in teacher-row
order. `batch.select_student_logits(full_logits)` provides a reference gather
for small batches. For long sequences, producing only the required vocabulary
rows at the output head avoids materializing `[batch, sequence, vocabulary]`
logits. Pass the gathered rows, `batch.teacher_logp`, and `batch.weights` to
`kd_objective`. Keep the cohort, frozen plan, sampling, and supervision counts
recorded so comparable runs can use the same positions.

For an accumulation window, the loss is the sum of its weighted numerators
divided by the sum of its weight denominators. For microbatch backward passes,
use the same window denominator for each microbatch's weighted numerator.
Report uniform KL as the sum of unweighted numerators divided by the sum of
the supervised-token counts. B3-B owns adapter setup, optimizer and checkpoint
handling, and the first actual student run.
