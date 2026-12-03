# Phase B3-B · LoRA student training infrastructure

The shared trainer passed **260 CPU tests** and completed **one FP32 AdamW
update** on the pinned Qwen2.5-0.5B-Instruct draft. The server check used a
single frozen retrieval example and the existing B2-B teacher rows. The
infrastructure is ready for B3-C comparisons. This phase measured correctness
and compatibility on a small input. [B3-A foundation](kd-foundation-b3a-2026-12-04.md) ·
[Pinned model revisions](../configs/model-pair.json)

## Implementation

| File | Change |
| --- | --- |
| [kd_student.py](../distillation/kd_student.py) | Load the pinned draft, inject seeded LoRA, and compute differentiable student logits. |
| [kd_training.py](../distillation/kd_training.py) | Run deterministic data windows, normalize accumulated gradients, and record budgets and diagnostics. |
| [kd_checkpoint.py](../distillation/kd_checkpoint.py) | Publish checksummed adapter checkpoints and restore model, optimizer, scheduler, cursor, and RNG state. |
| [train_cached_kd.py](../distillation/train_cached_kd.py) | Provide one CLI for all six B3-A mechanisms, including single-device assignment and resumption. |
| [kd_data.py](../distillation/kd_data.py) and [validate_kd.py](../distillation/validate_kd.py) | Share frozen profile paths and let the collator represent empty supervision in fixtures. |
| [kd_objective.py](../distillation/kd_objective.py) | Expose a typed nonfinite prediction error for the training log. The exact FP32 loss calculation is reused. |
| [requirements-training.txt](../distillation/requirements-training.txt) and [test_kd_training.py](../tests/test_kd_training.py) | Pin the optional PEFT dependencies and exercise the trainer on tiny Qwen2 models. |
| [results index](README.md) | Link the B3-B report. |

The trainer reuses the B3-A frozen cohort, exact forward KL, and weight plans.
It uses the existing offline snapshot locations and Member A’s adapter
manifest validator. The Qwen2 implementation runs its decoder on the entire
causal prefix with an attention mask and KV caching disabled. The selective
path gathers the flat `t - 1` hidden states before applying the tied output
head. The ordinary path gathers rows after the standard language-model
forward. Both paths retain student gradients. [Existing scorer](../analysis/sensitivity_scoring.py) ·
[Qwen2 implementation at Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2/modeling_qwen2.py) ·
[Member A’s adapter contract](../docs/member-b-handoff.md)

The cached draft has 24 Qwen2 layers with hidden dimension 896, 14 attention
heads, two key-value heads, and 151,936 output logits. Only the LoRA matrices
in `q_proj`, `k_proj`, `v_proj`, and `o_proj` are trainable. The provisional
configuration is rank 16, alpha 32, dropout 0, FP32, and seed 42. It exposes
**2,162,688 trainable parameters** and **494,032,768 frozen parameters**. The
adapter is initialized on CPU with the selected seed and its initial matrices
are hashed. Future runs can confirm identical initialization by comparing
`initialization_id` in `run.json`. The CLI allows configurable rank, alpha,
dropout, attention targets, microbatch size, accumulation steps, and optional
non-reentrant gradient checkpointing. [PEFT 0.18.0 model API](https://huggingface.co/docs/peft/v0.18.0/package_reference/peft_model)

## Accumulation, diagnostics, and resumption

Each microbatch backpropagates its weighted numerator. Immediately before
clipping and the AdamW step, the trainer divides the accumulated gradients
by the sum of its weight denominators. This computes the gradient of
$\sum_j \mathrm{numerator}_j / \sum_j \mathrm{denominator}_j$ without keeping
every microbatch graph alive. Empty supervision contributes exposure only.
At an epoch boundary, any final partial window uses the same normalization.
The LR scheduler advances once per successful optimizer update.

`metrics.jsonl` records the weighted and unweighted KD sums and ratios,
active token counts, unpadded input tokens, dataset exposure, sample indices,
window time, peak CUDA allocated memory, pre-clip gradient norm, LR, and
nonfinite events. `summary.json` aggregates losses using their weight mass
and token counts. The handoff groups sequences of at most 2,048 input tokens
as short and reports the corresponding examples and tokens. AdamW defaults
are LR `1e-4`, weight decay `0.01`, and gradient clipping at `1.0`. Constant,
linear, and cosine schedules support optional warmup.

Each checkpoint contains PEFT weights and config, `handoff.json`, the
artifact manifest, and the resume state. The manifest ties the checkpoint
to the pinned revisions, frozen data and cache hashes, weighting and
normalization fingerprints, settings, package versions, and exact source
hashes. The handoff uses the source baseline commit plus working-file hashes
because this implementation is uncommitted. Resume verifies the checksums
and compatibility, reloads AdamW and scheduler state, restores the CPU and
assigned CUDA RNG states and Python RNG, and continues from the saved sample
cursor. Publish checkpoints at completed updates through a staging directory.
The default saves only the final checkpoint. `--save-every` enables periodic
checkpoints. `--stop-after-update` can pause a run while preserving its full
schedule budget. Resume uses the same configuration with `--resume` and a
fresh output directory.

## Validation

The final server suite passed **260 tests in 13.80 s**, including seven new
tests. The padded tiny-model batch matched individual causal prefixes. The
gradient test included unequal sequence lengths, per-microbatch token counts
of 1 and 3, weight denominators of 1 and 10, and an empty microbatch. The
combined and accumulated gradients differed by at most **1.86e-9**, within
`atol=1e-7`, `rtol=1e-5`. Both gave a denominator of 11.0 and a pre-clip
gradient norm of 0.04082505. Tests also exercised a final incomplete window,
empty windows spanning epochs, nonfinite events, exact CPU interrupted-run
resumption with LoRA dropout enabled, budget accounting, and checksum
rejection. The resumed adapter and optimizer tensors matched uninterrupted
training bit for bit. Both B3-A cache audits passed again on CPU.

The real smoke used `retrieval-10000-l1024-d128`, with 1,022 input tokens
and five supervised positions, and M2 weights. Ordinary and selective
projection agreed under `atol=2e-4`, `rtol=3e-4`.

| Real-model check | Result |
| --- | ---: |
| Maximum supervised logit difference | 3.05e-5 |
| Maximum per-token KL difference | 4.77e-6 |
| Weighted loss difference | 1.07e-6 |
| Maximum adapter-gradient difference | 1.93e-5 |
| Training weighted and unweighted KL | 1.07914219 |
| Gradient norm before clipping | 37.94 |
| Optimization window time | 0.278 s |
| Peak CUDA allocated, projection comparison | 5.69 GiB |
| Peak CUDA allocated, selective training with checkpointing | 2.19 GiB |
| Optimizer updates and nonfinite events | 1 and 0 |

The adapter changed on the optimizer step and all frozen draft parameters
kept their version counters. Member A’s CPU evaluator reloaded all 192
adapter tensors bit for bit from the real checkpoint, with inference
parameters frozen. The checkpoint held 192 AdamW states and the saved
cursor was epoch 1, offset 0. The adapter was 8.27 MiB and the full
checkpoint was 24.96 MiB.

The initial CUDA selection by numeric index
landed on a busy physical GPU and ran out of memory during the projection
check, before any update. The successful check bound the idle RTX 5090 by
its physical GPU UUID. The workspace had about 11 GiB available and the
complete validation run occupied about 25 MiB. The test used Python 3.11,
PyTorch 2.9.1+cu130, Transformers 4.57.3, PEFT 0.18.0, and Accelerate 1.12.0.

## Reproduction

Run from `/workspace/spec_dec` in the existing offline environment with the
frozen data and caches. Install the [training requirements](../distillation/requirements-training.txt)
in an isolated project environment if PEFT is absent. Choose an available
physical GPU using `nvidia-smi` and pass its UUID. The archived audit remains
at `checkpoints/b3b-implementation-validated` on the server. Logs and manifests
are mirrored locally under `results/raw/b3b/`.

```bash
cd /workspace/spec_dec
export PYTHONPATH="$PWD/.cache/b3b-deps:$PWD/.cache/b2a-deps"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
tmp=$(mktemp -d runs/b3b-repro.XXXXXXXX)
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m pytest -q tests \
  --basetemp "$tmp/pytest" -p no:cacheprovider

nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
# Set GPU_UUID to the UUID of the selected available card.
CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -m distillation.train_cached_kd \
  --profile smoke --sample-id retrieval-10000-l1024-d128 --mechanism M2 \
  --max-updates 1 --gradient-checkpointing --verify-projection --device cuda:0 \
  --source-commit 3619120ff86238956a3529470bae844e76bdd0e0 --output-dir "$tmp/check"
```

## B3-C readiness

Use the full pilot cohort for the six-mechanism comparison and for its
matched-mass configurations. `--sample-id` is useful for isolated checks
and retains the full profile’s fitted weights. A sample filter changes that
subset’s aggregate mass. The smoke profile has no original draft mismatch
rows, so M4 and M5 require the pilot. Keep the initial adapter hash, seeded
order, optimizer settings, update budget, and supervision exposure fixed
across comparative runs.

The real check covered one short retrieval context and one GPU. Peak memory
and step time for 8K contexts, longer runs, and larger microbatches still
need to be measured. Real-model validation of held-out alignment,
acceptance, and speculative decoding speed belongs to the subsequent
experiments.
