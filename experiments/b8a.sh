#!/usr/bin/env bash
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
B=$1
mkdir "$B"
IFS=, read -r gpu0 gpu1 <<< "${CUDA_VISIBLE_DEVICES:?assign both 5090 UUIDs}"
[[ "$gpu0" == GPU-* && "$gpu1" == GPU-* && "$gpu0" != "$gpu1" ]]
nvidia-smi --query-gpu=uuid,name,memory.free --format=csv >"$B/hardware.csv"
CUDA_VISIBLE_DEVICES=$gpu0 python -m evaluation.b8_supervision "$B" bf16 >"$B/bf.log" 2>&1 &
bf=$!
CUDA_VISIBLE_DEVICES=$gpu1 python -m evaluation.b8_supervision "$B" historical --old "$2" >"$B/old.log" 2>&1 &
old=$!
wait "$bf"
wait "$old"
python -m evaluation.b8_supervision "$B" fp32 >"$B/fp.log" 2>&1
CUDA_VISIBLE_DEVICES=$gpu0 python -m evaluation.b8_train "$B" >"$B/train.log" 2>&1
echo complete
