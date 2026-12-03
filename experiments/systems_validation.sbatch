#!/usr/bin/env bash
#SBATCH --job-name=specdec_systems
#SBATCH --partition=sirius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --output=logs/systems_%j.out
#SBATCH --error=logs/systems_%j.err
set -Eeuo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$PROJECT_DIR"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache" TMPDIR="$PROJECT_DIR/.cache/tmp"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TORCH_HOME="$PROJECT_DIR/.cache/torch" TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton" CUDA_CACHE_PATH="$PROJECT_DIR/.cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
RUN_DIR="$PROJECT_DIR/results/raw/systems/job-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$RUN_DIR"
trap 'printf "exit_code=%s\n" "$?" > "$RUN_DIR/exit-status.txt"' EXIT
PYTHON="$PROJECT_DIR/.venv/linux/bin/python"
nvidia-smi
"$PYTHON" -m pytest -q --basetemp "$RUN_DIR/pytest-tmp" | tee "$RUN_DIR/tests.log"
# Built-in public prompts cover EOS, corrections, and a longer output budget.
"$PYTHON" -m evaluation.benchmark --output-dir "$RUN_DIR/public" \
    --dtype float32 --max-new-tokens 64 --draft-lengths 1 4 8 \
    --warmup 1 --repeats 3 --check-uncached
# Two whole validation families span all 8 context-length/evidence-distance cells.
DATA_PATH="$PROJECT_DIR/data/generated/paired-retrieval-validation20/paired-retrieval.jsonl"
"$PYTHON" -m evaluation.benchmark --output-dir "$RUN_DIR/retrieval" --data "$DATA_PATH" \
    --families 2 --dtype float32 --max-new-tokens 16 --draft-lengths 1 4 8 --warmup 1 --repeats 3
# Isolate target-only residency to avoid attributing the draft's memory to target-only deployment.
"$PYTHON" -m evaluation.benchmark --output-dir "$RUN_DIR/target-only" --target-only \
    --dtype float32 --max-new-tokens 64 --warmup 1 --repeats 3
# Reduced precision is a separate validity test, never a silent fallback.
if "$PYTHON" -m evaluation.benchmark --output-dir "$RUN_DIR/bfloat16-validity" \
    --dtype bfloat16 --max-new-tokens 64 --draft-lengths 1 4 8 --warmup 1 --repeats 2; then
    printf 'passed tested public cases only\n' > "$RUN_DIR/bfloat16-status.txt"
else
    printf 'failed; inspect failure.json/logs for error type; excluded from speedup claims\n' > "$RUN_DIR/bfloat16-status.txt"
fi
"$PYTHON" -m evaluation.systems_report --run-dir "$RUN_DIR"
"$PYTHON" -m evaluation.rejections --data "$DATA_PATH" \
    --scores-dir results/raw/answer-validation/validation20-complete \
    --output-dir "$RUN_DIR/actual-rejections"
