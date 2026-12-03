#!/usr/bin/env bash
#SBATCH --job-name=specdec_answers
#SBATCH --partition=sirius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/answers_%j.out
#SBATCH --error=logs/answers_%j.err
set -Eeuo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$PROJECT_DIR"
PYTHON="$PROJECT_DIR/.venv/linux/bin/python"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$PROJECT_DIR/.cache/torch"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton"
export CUDA_CACHE_PATH="$PROJECT_DIR/.cache/cuda"
export TMPDIR="$PROJECT_DIR/.cache/tmp"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
RUN_DIR="$PROJECT_DIR/results/raw/answer-validation/job-${SLURM_JOB_ID}"
mkdir -p "$PROJECT_DIR/results/raw/answer-validation"
mkdir "$RUN_DIR"
trap 'printf "exit_code=%s\n" "$?" > "$RUN_DIR/exit-status.txt"' EXIT

"$PYTHON" -m pytest -q --basetemp "$RUN_DIR/pytest-tmp" | tee "$RUN_DIR/tests.log"
# Use job-specific dataset/output paths to preserve all earlier pilot artifacts.
DATA_DIR="$PROJECT_DIR/data/generated/answer-validation-job-${SLURM_JOB_ID}"
if [[ -e "$DATA_DIR" ]]; then
    echo "Dataset path already exists; refusing to overwrite it." >&2
    exit 1
fi
"$PYTHON" -m data.generate_retrieval --offline --validation-families 20 --output-dir "$DATA_DIR"
"$PYTHON" -m analysis.answer_mismatch --data-dir "$DATA_DIR" \
    --output-dir "$RUN_DIR/full-answer" --families 20 --windows 128 512 1024
"$PYTHON" -m analysis.answer_diagnostics --run-dir "$RUN_DIR/full-answer"
