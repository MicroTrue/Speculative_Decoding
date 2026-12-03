#!/usr/bin/env bash
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run this worker inside a Slurm allocation}"
: "${1:?Provide a validation family offset}"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TORCH_HOME="$PROJECT_DIR/.cache/torch"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton"
export CUDA_CACHE_PATH="$PROJECT_DIR/.cache/cuda"
export TMPDIR="$PROJECT_DIR/.cache/tmp"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
OUTPUT_BASE="$PROJECT_DIR/results/raw/answer-validation/five-family-shards"
mkdir -p "$OUTPUT_BASE"
LOG_PATH="$OUTPUT_BASE/offset-${1}-job-${SLURM_JOB_ID}.log"
.venv/linux/bin/python -m analysis.answer_mismatch \
  --data-dir data/generated/paired-retrieval-validation20 \
  --output-dir "$OUTPUT_BASE/offset-${1}-job-${SLURM_JOB_ID}" \
  --families 5 --family-offset "$1" --windows 128 512 1024 > "$LOG_PATH" 2>&1
