# Phase B2-A raw dependency sensitivity

B2-A uses the pinned Qwen teacher in evaluation mode and FP32 inference.
It reads frozen B1 training or validation rows and verifies the JSONL hash and
response tokenization. The historical v3 validation schema is also supported.

For reference token index `i`, the complete input is the prompt and the
reference tokens strictly before `i`. The local input replaces the prompt
with its last `W` tokens and retains that same reference prefix. This
fixed-prompt policy applies to all three workloads. The output position is
the zero-based index of the reference token in the complete sequence, so the
first output uses the logits at the last prompt position. By default, local
position IDs start at the location the suffix occupied in the original prompt.
The historical reproduction also tests local position IDs reset to zero.

Raw sensitivity is forward KL from the full teacher distribution to the
local teacher distribution. The scorer reduces log-softmax values in FP32,
rejects nonfinite values and negative KL below `-1e-6`, and clamps smaller
rounding artifacts to zero. Identical inputs are checked against
`1e-6` KL and `1e-5` total variation. Teacher forcing applies only to
sensitivity measurement. B1 generation prompts remain separate from their
reference responses.

## Run the experiments

Run from the project root in a Python environment with the pinned
Transformers, Hub, tokenizer, and safetensors packages and Blackwell-compatible
CUDA PyTorch. Use `nvidia-smi` to select an available GPU by UUID before
starting an inference process. Each command uses batch size one, four CPU
threads, FP32 SDPA with TF32 disabled, and all three 128/512/1,024-token
windows. The suggested analysis window is 512. Output directories must be
fresh. The commands use independent inference jobs on one device.

On the experiment server, run from `/workspace/spec_dec` with
`/opt/conda/bin` on `PATH` and the installed project-local packages at
`$PWD/.cache/b2a-deps` on `PYTHONPATH`.

```bash
export CUDA_VISIBLE_DEVICES=GPU-UUID
python -m data.generate_retrieval --offline --validation-families 20 --output-dir data/generated/b2a-historical-v3
python -m analysis.measure_sensitivity --data-dir data/generated/b1-retrieval-smoke --output-dir results/raw/b2a/retrieval-preflight --groups 1 --controls --store-examples 1
python -m analysis.measure_sensitivity --data-dir data/generated/b2a-historical-v3 --output-dir results/raw/b2a/historical --legacy --split validation --groups 2 --controls --position-policies preserved reset --check-reference --store-examples 1
python -m analysis.measure_sensitivity --data-dir data/processed/b1-pg19-smoke --output-dir results/raw/b2a/pg19-smoke --store-examples 1 --store-positions 16
python -m analysis.measure_sensitivity --data-dir data/processed/b1-ultrachat-smoke --output-dir results/raw/b2a/ultrachat-smoke --store-examples 1 --store-positions 16
python -m analysis.measure_sensitivity --data-dir data/processed/b1-pg19-pilot --output-dir results/raw/b2a/pg19-pilot --per-length 4
python -m analysis.measure_sensitivity --data-dir data/processed/b1-ultrachat-pilot --output-dir results/raw/b2a/ultrachat-pilot --per-length 5
python -m analysis.measure_sensitivity --data-dir data/generated/b1-retrieval-smoke --output-dir results/raw/b2a/retrieval-smoke --store-examples 1
python -m analysis.measure_sensitivity --data-dir data/generated/b1-retrieval-pilot --output-dir results/raw/b2a/retrieval-pilot --groups 6 --seed 44 --controls
mkdir -p runs
CUDA_VISIBLE_DEVICES= python -m pytest -q tests --basetemp runs/b2a-tests -p no:cacheprovider
```

The scorer verifies the B1 JSONL hashes. Retrieve the corresponding
`manifest.json` and `examples.jsonl` using the [B1 commands](../data/README.md#phase-b1-dataset-preparation)
if they are missing. Use the pinned model metadata and target weights in
`hf_cache/`. The draft weights are unnecessary for these runs.

## Artifacts and plots

Each finished run has `summary.json`, `provenance.json`, and `rows.jsonl`.
The summary is written after measurement and records per-file SHA-256
digests. Each row maps a sample ID and independent group to absolute
prediction positions, reference IDs, and teacher and local diagnostics.
Optional FP32 `.npy` files are uncompressed log probabilities. New pilot
dumps include the exact list of stored positions, bounded with
`--store-positions`, and a column for every vocabulary ID. Read these files
with `numpy.load(path, allow_pickle=False)`. The first preflight recorded all
reference positions of its single dumped example.

Use NumPy and Matplotlib to regenerate the figures and statistical summaries
from the measured JSONL files. The report reader checks their digests.

```bash
python -m analysis.sensitivity_report \
  --run "Historical validation=results/raw/b2a/historical" \
  --run "Retrieval preflight=results/raw/b2a/retrieval-preflight" \
  --run "Retrieval smoke=results/raw/b2a/retrieval-smoke" \
  --run "Retrieval pilot=results/raw/b2a/retrieval-pilot" \
  --run "PG-19 smoke=results/raw/b2a/pg19-smoke" \
  --run "PG-19 pilot=results/raw/b2a/pg19-pilot" \
  --run "UltraChat smoke=results/raw/b2a/ultrachat-smoke" \
  --run "UltraChat pilot=results/raw/b2a/ultrachat-pilot" \
  --figure-run "Retrieval pilot" --figure-run "PG-19 pilot" --figure-run "UltraChat pilot" \
  --output-dir results/figures/b2a
```

The descriptive statistics use token-level means, quantiles and proportions
with `1e-6` as the approximately-zero threshold and `0.1` nats as an
exploratory substantial-sensitivity threshold. The figures for mean KL use
independent source-group means. The confidence intervals resample whole
families, books, or conversations 2,000 times with seed 42.
