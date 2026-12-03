# Phase B2-B supervision preparation

Use the [validated B2-A runs](../results/sensitivity-b2a-2026-12-03.md)
with the pinned B1 datasets and model pair. These commands consume the
512-token position-preserved sensitivity from B2-A. The pilot fit pools
training positions with equal weight per position. Keep the same fitted
statistics for the separate smoke application or validation examples.

## Fit normalization and create the weights

Run these Bash commands from the repository root. The same Python commands
can run on CPU. Fresh output directories keep frozen experiments intact.

```bash
pilot=(--run-dir results/raw/b2a/retrieval-pilot
       --run-dir results/raw/b2a/pg19-pilot
       --run-dir results/raw/b2a/ultrachat-pilot)
smoke=(--run-dir results/raw/b2a/retrieval-smoke
       --run-dir results/raw/b2a/pg19-smoke
       --run-dir results/raw/b2a/ultrachat-smoke)
python -m distillation.sensitivity_weights fit "\${pilot[@]}" \
  --output-dir results/raw/b2b/fit
python -m distillation.sensitivity_weights weights "\${pilot[@]}" \
  --normalization results/raw/b2b/fit/normalization.json \
  --output-dir results/raw/b2b/pilot-weights
python -m distillation.sensitivity_weights weights "\${smoke[@]}" \
  --normalization results/raw/b2b/fit/normalization.json \
  --output-dir results/raw/b2b/smoke-weights
```

The fit records the source-score hashes, manifests, mixture, linear
percentiles and epsilon. Linear and log1p scaling share the raw percentile
threshold. A training group with all scores at or below epsilon receives
zero normalized values. Dataset-specific application requires a corresponding
training group in the fit. The provisional primary is global linear P95.

The `weights` command also generates the random-weight control. It writes
one permutation in `weights.npz`, seeded with 42 by default. The permutation
only exchanges positions within the same dataset and context-length category.
Use `weights[permutation]` for the random control at the chosen alpha.
`positions.json` gives sample IDs, absolute positions, and the order used
by every vector. `weights.json` records candidate statistics and the frozen
normalization hash. The Python API can apply a new alpha dynamically without
recomputing teacher distributions.

## Build and validate exact caches

On the GPU server use a Blackwell-capable PyTorch environment. For the
experiment server this was `/opt/conda/bin/python` with
`/workspace/spec_dec/.cache/b2a-deps` on `PYTHONPATH`. Only CUDA inference
requires a GPU. Select an available device by UUID with `nvidia-smi`.
Use the pinned snapshots in `hf_cache/`. The existing setup command
`python -m models.prepare_models --weights draft` fetches the draft weights
when needed.

```bash
export CUDA_VISIBLE_DEVICES=GPU-UUID
mkdir -p logs
python -m distillation.supervision_cache build --device cpu --limit-examples 1 \
  --run-dir results/raw/b2a/retrieval-preflight \
  --output-dir results/raw/b2b/cache-probe
python -m distillation.supervision_cache validate --output-dir results/raw/b2b/cache-probe \
  | tee logs/b2b-cache-probe-verify.txt
python -m distillation.supervision_cache build "\${smoke[@]}" \
  --reuse-dir results/raw/b2a/retrieval-preflight \
  --output-dir results/raw/b2b/cache-smoke
python -m distillation.supervision_cache validate --output-dir results/raw/b2b/cache-smoke \
  | tee logs/b2b-cache-smoke-verify.txt
python -m distillation.supervision_cache build "\${pilot[@]}" \
  --output-dir results/raw/b2b/cache-pilot
python -m distillation.supervision_cache validate --output-dir results/raw/b2b/cache-pilot \
  | tee logs/b2b-cache-pilot-verify.txt
```

The storage preflight estimates exact FP32 and hypothetical FP16 sizes and
keeps a 3 GiB free-space reserve by default. Only full teacher log-probabilities
are stored. Aligned B2-A distributions are reused and the teacher fills
missing rows. The builder checks vocabulary size, hashes, token boundaries,
teacher argmax, reference-token probability, and entropy. Each sample is
written as a separate FP32 `.npy` with a completion record. B3 can consume
one read-only memory map per sample with `iter_cache`, using the experiment's
expected scoring configuration and dataset-manifest hashes. Pair the returned
sample ID and absolute positions with the frozen B1 prompt and reference.

For an interrupted build, add `--resume` to the identical build command.
Completed shards are checksum-verified and reused. The builder ignores
unfinished staging directories, preserves corrupted unpublished shards for
inspection, and rebuilds their canonical slots. A completed cache is
immutable. Use a fresh output directory to replace a damaged completed cache.

For a future full cache, freeze the B1 training inputs and run
`python -m analysis.measure_sensitivity --data-dir DATA_DIR --output-dir SCORE_DIR --split train --windows 512`
for each training dataset without a sampling flag. Then pass those verified
run directories to `supervision_cache build` on a volume with sufficient
space. Keep the smoke and representative pilot caches as separate artifacts.

## Draft diagnostics and figures

```bash
python -m analysis.score_draft_mismatch "\${pilot[@]}" \
  --cache results/raw/b2b/cache-pilot --output-dir results/raw/b2b/pilot-mismatch
python -m analysis.supervision_report \
  --weights-dir results/raw/b2b/pilot-weights \
  --mismatch-dir results/raw/b2b/pilot-mismatch \
  --cache-dir results/raw/b2b/cache-probe --cache-dir results/raw/b2b/cache-smoke \
  --cache-dir results/raw/b2b/cache-pilot --verification-dir logs \
  --output-dir results/figures/b2b
mkdir -p runs
CUDA_VISIBLE_DEVICES= python -m pytest -q tests \
  --basetemp runs/b2b-full-tests -p no:cacheprovider
```

The diagnostic scorer reads each cached teacher sample and scores the same
causal prefixes with the original, frozen Qwen2.5-0.5B draft. It records
forward KL, total variation, agreement, and draft probability at teacher
argmax. The report uses Pearson correlations and whole-family, book, or
conversation bootstrap intervals. The adjusted analysis residualizes
sensitivity and mismatch on log response position, teacher entropy and,
when pooled, dataset indicators. Neither diagnostic replaces the earlier
verified-proposal rejection measurements.
