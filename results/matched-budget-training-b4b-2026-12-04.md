# Phase B4-B · Matched-budget comparative distillation

All six B4-B methods completed the frozen five-pass schedule. The audit
verified **360 optimizer windows and 18 checkpoints**. Checkpoints and raw
diagnostics are under `/storage/spec_dec/b4b-full-pilot-2026-12-04` on the
GPU server. The teacher tensors remain in the existing B2-B cache.
[Full-pilot configuration](../configs/b4/full-pilot/experiments.json) ·
[B4-A validation and resource estimates](long-context-preparation-b4a-2026-12-04.md)

## Preflight and first-pass gate

Preflight verified all five plan-file SHA-256 fingerprints against the
laptop copies, rechecked the 117 teacher shards and causal coordinates,
reconstructed the interleaved order and all FP32 window denominators, and
reproduced the six primary weight vectors and effective coefficients. It
also verified the pinned model and tokenizer revisions, the initial
adapter file checksum and tensor fingerprint, and the full-pilot budget.
The complete preflight suite passed **265 tests in 14.58 seconds**.

M2’s first pass completed all 12 updates and consumed 117 unique examples,
518,482 input tokens, and 7,443 supervised positions. The live base
parameter version counters were unchanged. All gradients and losses were
finite. Member A’s loader reloaded all 192 adapter tensors bit for bit, and
the artifact and training-budget checks passed. The gate ran before the
second pass in the same training process.

The first pass took **142.64 s** across its optimizer windows, including
**5.90 s** of cache access. It peaked at **18.58 GiB allocated** and
**27.28 GiB reserved** with **29.81 GiB** free at launch. Multiplying the
observed pass time by 30 gives an updated estimate of **1.19 training
GPU-hours** for all six methods. This estimate excludes checkpoint
validation and time waiting for the cards. Mixed-length allocation raised
reserved memory above the 21.42 GiB observed in the isolated B4-A check.

### M4 checkpoint recovery

The initial M4 gate stopped at update 12 because the update-6 denominator
differed from its NumPy FP32 reference by `1.22e-4` at a mass of `1034.33`.
Against an FP64 sum of the same FP32 weights, the CUDA and NumPy errors were
`+6.99e-5` and `-5.22e-5`. The gate now accepts a relative tolerance of
`5e-7` with `1e-4` absolute tolerance. The archived first-pass logs passed
the corrected audit, and Member A’s loader reloaded the update-12 adapter.
M4 resumed from the saved optimizer, scheduler, RNG, and sample cursor in
`M4/resume-000012/`. The trainer, weights, order, and budgets were unchanged.
The revised full test suite passed **266 tests in 13.86 seconds**, including
the regression that accepts this summation difference and rejects a changed
weight mass.

## Frozen comparison

All runs use the pinned Qwen2.5-0.5B-Instruct draft, exact FP32 full-vocabulary
forward KL from the Qwen2.5-3B-Instruct cache, and one common untrained LoRA
adapter. The shared settings are rank 16, LoRA alpha 32, dropout 0, FP32,
AdamW with constant LR `1e-4` and weight decay `0.01`, gradient clipping at
`1.0`, seed 42, microbatch size one, up to ten examples per optimizer window,
selective vocabulary projection, and gradient checkpointing. The diagnostic
flags record per-update adapter fingerprints and synchronized compute timing
for every method. Checkpoint reloads use the existing Member A adapter loader
on CPU. [Adapter contract](../docs/member-b-handoff.md)

The common initial tensor fingerprint is
`da5f38c15cf63471c37e82583ce15e00a0b810a234825e54b16af718007526a0`.
The cohort fingerprint is
`6940e7a43b1cbba508852ffc82529ad898b7c16fc5a6a76794107bebbf251d05` and the
order fingerprint is
`d91d2488d92be424e05bac9ab947b2aee48492a8d0719e90c36c63f46c937169`.

| Method | Effective α | Primary weight plan |
| --- | ---: | --- |
| M2 | 0 | Uniform KD |
| M3 | 1 | Global linear P95 sensitivity |
| M3-Random | 1 | Sensitivity weights permuted within dataset and context groups |
| M4 | 0.431934042 | Frozen-draft mismatch, matched added mass |
| M5 | 3.067828325 | Sensitivity × mismatch, matched added mass |
| M-Entropy | 0.343665522 | Teacher entropy, matched added mass |

M0 is the original draft and remains evaluation-only. Each trained method’s
three checkpoint positions are boundaries of one continuous five-pass run.

| Passes | Updates | Examples consumed | Input tokens | Supervised positions |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12 | 117 | 518,482 | 7,443 |
| 3 | 36 | 351 | 1,555,446 | 22,329 |
| 5 | 60 | 585 | 2,592,410 | 37,215 |

## Matched-budget outcome and handoff

The final audit matched every logged sample order, dataset exposure,
supervised and input token count, update number, constant learning rate,
and weight denominator to the frozen plan. All six runs used the same
initialization, model revisions, FP32 settings, and optimizer windows. The
largest absolute denominator difference from the NumPy FP32 plan was
`1.226e-4` for M4. All six runs had zero nonfinite events, nonzero finite
gradient norms, changed adapters, and unchanged frozen draft parameters.

Each checkpoint passed artifact checksum, optimizer-state, scheduler-state,
cursor, and budget checks. Member A’s loader reloaded all 192 adapter
tensors exactly from each checkpoint. The per-method `index.json` files
were published as each group completed. The combined index identifies the
absolute server checkpoint locations, including M4’s continuation paths.
It records the effective weight coefficient, initialization and adapter
fingerprints, exposure, and reload outcome. [Member A checkpoint index](summaries/b4b-checkpoint-index.json)

| Method | Pass 1 unweighted KL | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 | 0.550264 | 0.491788 | 0.455068 | 0.422230 | 0.391212 |
| M3 | 0.550710 | 0.496354 | 0.461322 | 0.428568 | 0.397592 |
| M3-Random | 0.552158 | 0.496371 | 0.461248 | 0.429117 | 0.397990 |
| M4 | 0.550754 | 0.493850 | 0.455661 | 0.421914 | 0.390486 |
| M5 | 0.553523 | 0.503010 | 0.469427 | 0.436987 | 0.405471 |
| M-Entropy | 0.550473 | 0.491020 | 0.453648 | 0.420568 | 0.389463 |

The table pools logged KL numerators and supervised-position counts within
each pass. It describes training under a changing student. The figures use
the same unweighted measure per optimizer window, indexed by update and
cumulative supervised positions. Weighted numerators and denominators,
pre-clip gradient norms, adapter fingerprints, and resource measurements
remain available per update. [Training curves](../docs/figures/b4b-training-kl.svg) ·
[Curve data](summaries/b4b-training-curves.csv)

## Actual resources

| Method | Optimizer windows s | Forward/backward s | AdamW/scheduler s | Cache read s | Worker elapsed s | Peak allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 | 709.77 | 667.93 | 0.282 | 28.10 | 720.32 | 18.59 / 27.28 |
| M3 | 704.98 | 663.79 | 0.281 | 27.68 | 713.59 | 18.59 / 23.33 |
| M3-Random | 710.05 | 668.42 | 0.285 | 27.94 | 719.03 | 18.59 / 27.28 |
| M4 | 704.96 | 663.71 | 0.347 | 27.66 | 711.70 | 18.59 / 26.34 |
| M5 | 708.10 | 667.24 | 0.271 | 27.53 | 718.33 | 18.59 / 27.28 |
| M-Entropy | 704.22 | 663.39 | 0.272 | 27.37 | 713.83 | 18.59 / 23.33 |

Measured optimization time summed to **1.178 GPU-hours**, close to the
first-pass projection of 1.19. The aggregate worker elapsed time was
**1.194 hours**, including setup and checkpoint verification where timed.
M4’s elapsed time combines its measured first-pass windows and resumed
worker elapsed time. Queueing and audit recovery delays are outside those
figures. The 18 checkpoints occupied **449.32 MiB**, and the complete run
directory occupied approximately 452 MiB. `/storage` held about 120 GiB free
after the last method. Both RTX 5090s were idle at the final occupancy check.
[Full measurements and matched-budget audit](summaries/b4b-statistics.json)

## B4-C readiness

All three scheduled checkpoints per method are ready for the frozen B4-A
validation cohorts. M0 remains the pinned original draft. The training
curves measure optimization on the pilot cohort. Held-out KL and agreement,
actual proposal acceptance, output equivalence, and speed remain B4-C
measurements. [Validation and Member A evaluation plan](long-context-preparation-b4a-2026-12-04.md)

## Reproduction

Run from the server project directory. Use the existing offline environment
and check the physical UUIDs before scheduling. The preflight writes to a
new root. The scheduler runs one method per available RTX 5090 and waits
for M2’s first-pass gate before starting another method. It prioritizes M2,
M3, and M3-Random. [Experiment runner](../distillation/b4b_experiment.py)

```bash
cd /workspace/spec_dec
export PYTHONPATH="$PWD/.cache/b3b-deps:$PWD/.cache/b2a-deps"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=$(mktemp -d /storage/spec_dec/b4b-repro.XXXXXXXX)/run
test_dir=$(mktemp -d /storage/spec_dec/b4b-test.XXXXXXXX)
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m pytest -q tests \
  --basetemp "$test_dir/pytest" -p no:cacheprovider
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.b4b_experiment preflight --root "$root"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
# Set GPU_UUID to an available physical RTX 5090 UUID. Add a second --gpu-uuid when available.
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -u -m distillation.b4b_experiment schedule \
  --root "$root" --source-commit 0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d --gpu-uuid "$GPU_UUID"
PYTHONPATH="$PYTHONPATH:/storage/spec_dec/.b4b-report-deps" CUDA_VISIBLE_DEVICES= \
  /opt/conda/bin/python -m distillation.b4b_report --root "$root" --output "$root/report"
```

The source baseline is the Stage 3 Git commit. The uncommitted B4 source
files are fingerprinted in the run metadata. The reporting script uses
Matplotlib 3.10.9 and compares unweighted training KL on the same optimizer
windows. Held-out validation and speculative behavior belong to B4-C.

The recorded M4 recovery used the following command with `GPU_UUID` set
to the card that ran its first pass and `root` set to the existing run.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -u -m distillation.b4b_experiment train \
  --root "$root" --source-commit 0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d \
  --gpu-uuid "$GPU_UUID" --method M4 --resume-step 12
```
