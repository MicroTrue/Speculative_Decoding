# Runtime setup and correctness checks

Use Python 3.12 and a separate environment. The direct requirements pin PyTorch
2.6.0 with CUDA 12.4 and the tokenizer/tooling versions. The CUDA wheel requires
a compatible NVIDIA driver. The Windows lock file records the tested transitive
versions; `requirements-lock-linux.txt` records the resolved Linux x86_64
environment. Direct dependency pins are in `requirements.txt`. CPU execution is
supported by the same wheel. On the cluster, run all Python, installation, test,
and inference commands on an allocated compute
node. Use the login node only for editing, log inspection, and Slurm commands.

## Linux cluster setup

Check availability with `sinfo -N` and choose a suitable available GPU. For example,
allocate one GPU for up to two hours (replace the example node if unavailable):

```bash
srun --partition=sirius --nodelist=byt5880i0 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty bash
```

Confirm the allocation with `hostname` and `nvidia-smi`. Keep Slurm's
`CUDA_VISIBLE_DEVICES` unchanged. Run from the repository root on the compute
node. Keep a relocated Windows environment intact and create `.venv/linux`:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export TMPDIR="$PWD/.cache/tmp"
export PIP_CACHE_DIR="$PWD/.cache/pip-linux"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_PYTHON_BIN_DIR="$PWD/.cache/tools/bin"
export UV_NO_MODIFY_PATH=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" .cache/tools/bin

# Bootstrap uv locally if it is not already available; no shell-profile changes.
curl --fail --location --retry 2 \
  https://github.com/astral-sh/uv/releases/download/0.9.11/uv-x86_64-unknown-linux-gnu.tar.gz \
  --output .cache/tools/uv-0.9.11.tar.gz
tar -xzf .cache/tools/uv-0.9.11.tar.gz -C .cache/tools
UV="$PWD/.cache/tools/uv-x86_64-unknown-linux-gnu/uv"
"$UV" python install 3.12
"$UV" venv --python 3.12 .venv/linux
"$UV" pip install --python .venv/linux/bin/python -r requirements-lock-linux.txt
"$UV" pip check --python .venv/linux/bin/python

# Keep pytest temporary files within the project.
.venv/linux/bin/python -m pytest -q --basetemp "$TMPDIR/pytest-g1"
.venv/linux/bin/python -m evaluation.smoke --mode tiny --device cuda \
  --output-dir results/raw/g1-smoke/tiny-linux
```

Create an environment once; do not reinstall packages while jobs use it. The
system drivers and shared environments must remain unchanged. An installed
Python 3.12 can also create this environment with `python3.12 -m venv .venv/linux`
and install the requirements with that environment's pip.

For unattended validation, `experiments/g1_smoke.sbatch` runs the tests, CPU/CUDA
tiny checks, and nine offline full-pair checks: three built-in prompts with draft
lengths 1, 4, and 8 and a 32-token output budget. Full-pair checks default to FP32
to establish the correctness reference; tiny CUDA checks still use automatic
precision. Submit from the repository root after creating the environment. These shell commands
can run on the login node:

```bash
mkdir -p logs results/raw/g1-smoke
bash -n experiments/g1_smoke.sbatch
sbatch --nodelist=byt5880i0 experiments/g1_smoke.sbatch

# If the pinned pair weights are missing, explicitly allow their download:
# sbatch --nodelist=byt5880i0 --export=ALL,G1_DOWNLOAD=1 experiments/g1_smoke.sbatch
```

Select a node with sufficient GPU memory rather than accepting a 6 GB GPU.
Inspect `logs/g1_JOB_ID.out`, `logs/g1_JOB_ID.err`, and
`results/raw/g1-smoke/job-JOB_ID-float32/`. Reports use a unique directory for each
job and precision; requeued jobs refuse to overwrite it. Use `sacct -j JOB_ID` to check completion
and exit status. Actual model snapshots remain in the existing `hf_cache/` path;
changing `HF_HOME` does not relocate the preparer's explicit cache.

BF16 requires separate output-equivalence validation. On the real pair, a
32-token explanation check with draft length 1 diverged at generated token 15:
serial target evaluation preferred one token, while parallel BF16 verification
rounded the leading two logits to an exact tie and chose a different token.
This is an observed numerical limitation, not a permitted output mismatch.
The failing report is retained; do not claim BF16 correctness from short smoke
prompts alone. To test another precision explicitly, submit with, for example,
`--export=ALL,G1_DTYPE=bfloat16`. No automatic precision fallback is performed.

If the compute node cannot resolve `huggingface.co`, an accessible public mirror
can be selected for one download command with `HF_ENDPOINT`. Keep the pinned
revisions unchanged, then use offline validation. For example, on the compute
node:

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  HF_HOME="$PWD/.cache/huggingface" \
  .venv/linux/bin/python -m models.prepare_models --weights both
```

## Windows setup

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock-windows.txt
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pytest -q
```

The environment, model cache, downloaded weights, and raw smoke reports are ignored
by Git. No changes to a shared Anaconda environment or duplicate-OpenMP workaround
are needed. Use the environment's Python explicitly; activation is optional.

## Three smoke modes

```powershell
# Tiny random Qwen2 target and draft: no pretrained weights or network needed.
.venv/Scripts/python.exe -m evaluation.smoke --mode tiny --device cpu
.venv/Scripts/python.exe -m evaluation.smoke --mode tiny --device cuda

# Download only the pinned draft weights, then check the real model on the GPU.
.venv/Scripts/python.exe -m evaluation.smoke --mode draft --device cuda --download

# Repeat using only cached files.
.venv/Scripts/python.exe -m evaluation.smoke --mode draft --device cuda

# On a larger GPU, download and validate the actual target/draft pair.
.venv/Scripts/python.exe -m evaluation.smoke --mode pair --device cuda --download
```

`tiny` checks distinct random target/draft models. `draft` uses the pretrained
0.5B model as both roles: it verifies loading, GPU execution, and the full-accept
control, but does not validate the real 3B/0.5B pair. `pair` uses both pinned
checkpoints. CPU float32 pair checks are possible with `--device cpu` on a host
with sufficient RAM, but can be slow.

Pretrained checks accept `--prompt-case hello`, `count`, or `explain`. The
default is the original short `hello` check. Use the other cases with
`--max-new-tokens 32` to exercise longer output sequences. Reports identify the
case without storing raw prompt text. Use separate output directories per case
and draft length to preserve all reports.

The runtime checks CUDA availability, precision support, output-head dimensions,
and approximate free GPU memory before allocating each model. Weight estimates
come from safetensors headers. The memory margin is a guard, not a guarantee:
activation and context memory still grow with the workload. A 6 GB GPU cannot
hold this 3B/0.5B pair in BF16 with inference overhead. Use short draft-only tests
locally and reserve pair validation for hardware with sufficient memory.

## What the correctness check establishes

The runner compares token IDs from target-only reference decoding, greedy draft
verification, and Transformers greedy generation. All use raw argmax without
sampling or generation processors. The runner checks stopping at EOS and token
accounting; tests cover rejection, partial acceptance, bonus tokens, and budgets.

These reference decoders recompute prefixes and disable KV caching. Their reports
are explicitly marked `correctness_only_not_a_speed_benchmark`. Do not compare
their timings as evidence of speculative speedup. The separate
[cached decoder and systems runner](systems-evaluation.md) now implement KV
rollback, warm-up/repeated timing, profiling, and adapter checks. Its
[GPU pilot results](../results/cached-systems-2026-12-03.md) include M0 slowdowns
and a BF16 correctness failure. Final workload evaluation needs B's data handoff.

Reports go to `results/raw/g1-smoke/{tiny,draft,pair}.json`. They record model
revisions, package versions, code commit/dirty state, device/precision, generated
token IDs, equivalence, token counts, and peak allocated GPU memory. They contain
no local user names, home paths, hostnames, or raw user prompts. Peak allocated
memory covers the full smoke process, including model loading. Use unique
`--output-dir` values to retain multiple runs.

The actual target/draft pair passed nine FP32 output-equivalence checks; see the
[runtime validation results](../results/g1-runtime-2026-11-27.md) for scope and
the retained BF16 failure. The v3 retrieval pilot preserves the local suffix and
uses value-bearing answer tokens; see the [pilot audit](../results/retrieval-pilot-2026-11-27.md).
[Complete-answer validation](../results/answer-validation-2026-11-27.md) now covers
20 validation families with matched replacement and position controls. The next
implementation step is a tiny reloadable M2/M3 KD training smoke.
