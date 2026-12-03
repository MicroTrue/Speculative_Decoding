#!/usr/bin/env bash
#SBATCH --job-name=specdec_g1
#SBATCH --partition=sirius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/g1_%j.out
#SBATCH --error=logs/g1_%j.err
set -Eeuo pipefail

# Submit from the repository root; choose a GPU with room for the pinned pair.
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit this script through sbatch}"
cd "$PROJECT_DIR"
PYTHON="$PROJECT_DIR/.venv/linux/bin/python"
if [[ ! -x "$PYTHON" || ! -f configs/model-pair.json ]]; then
    echo "Submit from the project root after creating .venv/linux." >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export TORCH_HOME="$PROJECT_DIR/.cache/torch"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton"
export CUDA_CACHE_PATH="$PROJECT_DIR/.cache/cuda"
export TMPDIR="$PROJECT_DIR/.cache/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"

# Use FP32 for the correctness reference; BF16 can change greedy ties when
# serial and multi-position verification use different matrix shapes.
G1_DTYPE="${G1_DTYPE:-float32}"
case "$G1_DTYPE" in
    float32|bfloat16|float16) ;;
    *) echo "G1_DTYPE must be float32, bfloat16, or float16." >&2; exit 1 ;;
esac
RUN_DIR="$PROJECT_DIR/results/raw/g1-smoke/job-${SLURM_JOB_ID}-${G1_DTYPE}"
mkdir -p "$PROJECT_DIR/results/raw/g1-smoke"
# Refuse to overwrite results if the job is requeued.
mkdir "$RUN_DIR"
trap 'printf "exit_code=%s\n" "$?" > "$RUN_DIR/exit-status.txt"' EXIT
sha256sum requirements*.txt configs/model-pair.json models/*.py decoding/*.py \
    evaluation/*.py tests/test_*.py experiments/g1_smoke.sbatch > "$RUN_DIR/source-sha256.txt"
nvidia-smi
"$PYTHON" --version

"$PYTHON" -m pytest -q --basetemp "$RUN_DIR/pytest-tmp" | tee "$RUN_DIR/pytest.txt"
"$PYTHON" -m evaluation.smoke --mode tiny --device cpu \
    --output-dir "$RUN_DIR/tiny-cpu"
"$PYTHON" -m evaluation.smoke --mode tiny --device cuda --seed 0 \
    --output-dir "$RUN_DIR/tiny-cuda"

# Weight downloads are explicit. The preparer uses the existing hf_cache/ path.
if [[ "${G1_DOWNLOAD:-0}" == 1 ]]; then
    "$PYTHON" -m models.prepare_models --weights both
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
for prompt_case in hello count explain; do
    for draft_length in 1 4 8; do
        "$PYTHON" -m evaluation.smoke --mode pair --device cuda --dtype "$G1_DTYPE" \
            --max-new-tokens 32 --draft-length "$draft_length" \
            --prompt-case "$prompt_case" \
            --output-dir "$RUN_DIR/pair-${prompt_case}-k${draft_length}"
    done
done
