#!/usr/bin/env bash
#SBATCH --job-name=specdec_cached_tests
#SBATCH --partition=sirius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/cached_tests_%j.out
#SBATCH --error=logs/cached_tests_%j.err
set -Eeuo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "$PROJECT_DIR"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache" TMPDIR="$PROJECT_DIR/.cache/tmp"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# A CPU-only job must not use GPUs allocated to other jobs on the node.
export CUDA_VISIBLE_DEVICES=""
RUN_DIR="$PROJECT_DIR/results/raw/systems/cpu-tests-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$RUN_DIR"
trap 'printf "exit_code=%s\n" "$?" > "$RUN_DIR/exit-status.txt"' EXIT
.venv/linux/bin/python -m compileall -q decoding evaluation analysis tests
.venv/linux/bin/python -m pytest -q --basetemp "$RUN_DIR/pytest-tmp" | tee "$RUN_DIR/tests.log"
