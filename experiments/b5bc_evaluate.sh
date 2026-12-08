#!/usr/bin/env bash
# Run from the research checkout with the B5-A3 runtime variables set.
set -euo pipefail

root=${1:?Provide the B5-B run directory}
supervision=${2:?Provide the verified B5-A2 supervision directory}
gpu0=${3:?Provide GPU 0 physical UUID}
gpu1=${4:?Provide GPU 1 physical UUID}
python=${PYTHON_BIN:-python}
plan=configs/b5/training
index="$root/checkpoint-index.json"
export CUDA_VISIBLE_DEVICES=

export_passes() {
    local pass method marker step finished
    while :; do
        finished=0
        [[ ! -s "$root/training.exit" ]] || finished=1
        for pass in 1 2 3; do
            step=$(printf '%06d' "$((pass * 108))")
            for method in M2 M3 M3-Random M-Entropy; do
                marker="$root/$method/validated-step-$step.json"
                if [[ -s "$marker" && ! -s "$root/member-a/$method-pass$pass.tar.gz.sha256" ]]; then
                    "$python" -Bu -m distillation.b5_checkpoints package --root "$root" --plan "$plan" \
                        --method "$method" --passes "$pass"
                    printf 'Exported %s pass %s\n' "$method" "$pass"
                fi
            done
        done
        if (( finished )); then
            return
        fi
        sleep 20
    done
}

score() {
    local cohort=$1 gpu=$2 name=$3 partition=$4 partitions=$5
    local free
    local options=()
    if [[ -s "$root/$name/summary.json" ]]; then
        return
    fi
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 16000 )); then
        printf 'Only %s MiB free on %s\n' "$free" "$gpu" >&2
        return 1
    fi
    if (( free < 24000 )); then
        options+=(--offload-between-models)
    fi
    options+=(--gpu-memory-mib "$((free - 1024))")
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -Bu -m evaluation.b5_alignment score \
        --cohort "$cohort" --plan "$plan" --checkpoint-index "$index" --supervision-root "$supervision" \
        --gpu-uuid "$gpu" --partitions "$partitions" --partition "$partition" --output "$root/$name" "${options[@]}" \
        > "$root/$name.log" 2>&1
}

export_passes
read -r status0 status1 < "$root/training.exit"
(( status0 == 0 && status1 == 0 ))
if [[ ! -s "$index" ]]; then
    "$python" -Bu -m distillation.b5_checkpoints index --root "$root" --plan "$plan"
fi
(
    score b5 "$gpu0" alignment-part-0 0 2
    score b4 "$gpu0" alignment-b4 0 1
) &
p0=$!
score b5 "$gpu1" alignment-part-1 1 2 &
p1=$!
status0=0
status1=0
wait "$p0" || status0=$?
wait "$p1" || status1=$?
(( status0 == 0 && status1 == 0 ))

"$python" -Bu -m evaluation.b5_alignment merge --part "$root/alignment-part-0" --part "$root/alignment-part-1" \
    --output "$root/alignment"
"$python" -Bu -m evaluation.b5_validation --plan "$plan" --supervision-root "$supervision" \
    --checkpoint-index "$index" --alignment "$root/alignment" --output "$root/paired-validation"
"$python" -Bu -m evaluation.b5_history --plan "$plan" --b5-index "$index" --b5-alignment "$root/alignment-b4" \
    --b4-index results/summaries/b4b-checkpoint-index.json --b4-alignment results/raw/b4c/alignment \
    --output "$root/paired-validation/b4-comparison.json"
printf '0\n' > "$root/evaluation.exit"
