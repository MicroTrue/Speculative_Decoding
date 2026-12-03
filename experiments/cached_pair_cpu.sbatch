#!/usr/bin/env bash
#SBATCH --job-name=specdec_pair_cpu
#SBATCH --partition=sirius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/pair_cpu_%j.out
#SBATCH --error=logs/pair_cpu_%j.err
set -Eeuo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "$PROJECT_DIR"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache" TMPDIR="$PROJECT_DIR/.cache/tmp"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
RUN_DIR="$PROJECT_DIR/results/raw/systems/pair-cpu-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$RUN_DIR"
trap 'printf "exit_code=%s\n" "$?" > "$RUN_DIR/exit-status.txt"' EXIT
.venv/linux/bin/python -m pytest -q --basetemp "$RUN_DIR/pytest-tmp" | tee "$RUN_DIR/tests.log"
.venv/linux/bin/python -m evaluation.cached_smoke --device cpu --dtype float32 \
    --output-dir "$RUN_DIR/real-pair" --max-new-tokens 24
