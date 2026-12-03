# Phase B3-C · Real-model KD validation

The bounded FP32 validation passed on one RTX 5090. Uniform M2 and M3 with
α=0 produced identical adapter updates, and resuming M2 from update 3
reproduced the uninterrupted run. M3 with α=0.5 and all four alternative
weighting paths completed their planned updates. The final repository suite
passed **261 tests**. [B3-A foundation](kd-foundation-b3a-2026-12-04.md) ·
[B3-B training infrastructure](lora-training-b3b-2026-12-04.md)

## Frozen setup

The teacher is Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
The student is Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`.
The shared tokenizer was verified against the teacher revision and the cache
contains 151,936 FP32 log probabilities per position. The environment used
Python 3.11.14, PyTorch 2.9.1+cu130, Transformers 4.57.3, PEFT 0.18.0,
Accelerate 1.12.0, and NumPy 2.4.6. One GPU was selected by UUID after checking
occupancy. [Model configuration](../configs/model-pair.json)

The cohort selects the first two pilot **training** entries per dataset
under ascending context length, supervised count, and sample ID. Training
and diagnostics used only those IDs. The existing B1 loader verified the
frozen payload files before filtering train rows. The cohort file records
every absolute supervised position and reference ID, and the plan records
every window in its actual seeded order.

| Dataset | Sample ID | Student input tokens | Supervised positions |
| --- | --- | ---: | ---: |
| Retrieval | `retrieval-10026-l1024-d128` | 1,026 | 6 |
| Retrieval | `retrieval-10026-l1024-d512` | 1,026 | 6 |
| PG-19 | `pg19-b8a2b9d2962881ef9c59-0-2048-128` | 2,175 | 128 |
| PG-19 | `pg19-470ff68ed3dc885af71b-0-2048-128` | 2,175 | 128 |
| UltraChat | `ultrachat-812e102e640791add2e757a8-3` | 407 | 119 |
| UltraChat | `ultrachat-16e706bc8cc6fa7b5c98787d-1` | 363 | 141 |

| Artifact | SHA-256 |
| --- | --- |
| Pilot cache completion manifest | `6aa1d8bbd306c8a1377a73e8e058713e870cb9104716e6322b334af4ed6f05ed` |
| Pilot cache spec | `f1dd077a6503fa5fb93401c272fa21861ede202a49ca2d9922558d014059cb44` |
| Retrieval training manifest | `dcc36a9bd2ecf4638ca430ce6ee5cbd21b4e063c875d7a3701a1e3e158bcf611` |
| PG-19 training manifest | `859d9eb1b5d9231b653d44bb51a2994a97973e0ef5e0ab9d7c65940ad47782ce` |
| UltraChat training manifest | `2a5d40cb1ef445aa4caaa92cb0849c31a1179b7c6111ddd5a262fa219f08eac3` |
| Frozen six-sample cohort | `97201ffe051585f2cad9b9cb0d5e591220f7311966c9b5ed4839ce1d66537200` |
| Sensitivity normalization | `e5765e20b0c66062cc075cdfbdcd248cdd5d84dd9dca7f3476f76b9fde16e195` |
| B2-C mismatch normalization source | `a3cebb24f1e41d239bcdc84b122faf608099e728bb4620959c44056e082f8e56` |
| Common initial adapter file | `bb8888d77977402ab1f6d0d1c855eaa9841acae570c3fe8c9d398a73a52d13bc` |
| Common initial adapter tensor fingerprint | `da5f38c15cf63471c37e82583ce15e00a0b810a234825e54b16af718007526a0` |

All methods loaded the same initial adapter file. The shared settings were
LoRA rank 16, α 32, dropout 0, attention Q/K/V/O projection targets, AdamW
with LR `1e-4` and weight decay `0.01`, clip norm `1.0`, seed `42`, FP32,
microbatch size one, selective vocabulary projection, non-reentrant
gradient checkpointing, and deterministic CUDA operations. M2 and both M3
runs used three microbatches per update for six updates. The alternative
paths accumulated six microbatches and performed one update to exercise the
entire six-example cohort once. Each run used the unchanged base draft with
2,162,688 trainable adapter parameters and 494,032,768 frozen parameters.

## Weighting and training validation

Selected-cohort plans retain the frozen training sensitivity and B2-C
mismatch normalization. Entropy P95 is fit on the selected training rows.
The random control reapplies the B2 seed and within-dataset, context-length
grouping to the selected rows. Its weights retained the M3 multiset to
`atol=1e-12` and changed token assignments. The four alternative coefficients
were solved to match M3’s added mass at α=0.5 on the **six-sample cohort**.
The measured added mass was 7.976861105, with agreement within `1e-10`.

| Mechanism | Effective α | Weight mass per pass | Min–max weight | ESS |
| --- | ---: | ---: | ---: | ---: |
| M2 | 0 | 528.000000 | 1–1 | 528.000 |
| M3 α=0 | 0 | 528.000000 | 1–1 | 528.000 |
| M3 | 0.5 | 535.976861 | 1–1.5 | 527.380 |
| M3-Random | 0.5 | 535.976861 | 1–1.5 | 527.380 |
| M4 | 0.051189299 | 535.976861 | 1.000000077–1.051189299 | 527.890 |
| M5 | 1.742289208 | 535.976861 | 1–1.606144677 | 527.015 |
| M-Entropy | 0.037716253 | 535.976861 | 1–1.037716253 | 527.935 |

| Run | Updates | Examples | Input tokens | Supervised tokens | Weighted KL | Unweighted KL | Pre-clip gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 | 6 | 18 | 21,516 | 1,584 | 0.551065 | 0.551065 | 0.862–3.317 |
| M3 α=0 | 6 | 18 | 21,516 | 1,584 | 0.551065 | 0.551065 | 0.862–3.317 |
| M3 α=0.5 | 6 | 18 | 21,516 | 1,584 | 0.550731 | 0.550999 | 0.850–3.316 |
| M3-Random | 1 | 6 | 7,172 | 528 | 0.621734 | 0.623011 | 1.728 |
| M4 | 1 | 6 | 7,172 | 528 | 0.632638 | 0.623011 | 1.780 |
| M5 | 1 | 6 | 7,172 | 528 | 0.628044 | 0.623011 | 1.731 |
| M-Entropy | 1 | 6 | 7,172 | 528 | 0.625269 | 0.623011 | 1.747 |
| M2 resumed, cumulative | 6 | 18 | 21,516 | 1,584 | 0.551065 | 0.551065 | 0.862–1.211 after resume |

Every run had finite losses, nonzero finite adapter gradient norms, changed
adapter tensors, unchanged frozen parameter version counters, and a
checkpoint accepted by Member A’s handoff validator. Actual token counts and
sample order matched every frozen optimizer window. Weight denominators
matched their FP32 budget within `atol=1e-4`, `rtol=1e-7`. M3’s aggregate
weight denominator was 1,607.930574 across six updates, compared with
1,584.0 for M2.

The fixed diagnostic contains one training sample per dataset and 275
supervised positions. M2 unweighted KL moved from 0.636027 to 0.464491.
M3 α=0.5 moved from 0.636027 to 0.464674. At the shared start, M3’s
weighted diagnostic KL was 0.636969 versus 0.636027 unweighted. These are
training-set implementation checks. Held-out generalization, acceptance,
and decoding speed remain unmeasured for these adapters.

## Equivalence and Member A handoff

- **Alpha-zero.** M2 and M3 α=0 agreed at initialization and at all six
  updates. Maximum differences in weighted and unweighted KL, weight
  denominators, pre-clip gradient norms, selected clipped-gradient elements,
  and learning rate were all **0** under the absolute tolerance `1e-6`.
  Every post-update adapter fingerprint, final adapter tensor, optimizer
  tensor, scheduler state, data cursor, and saved RNG state matched exactly.
- **Interrupted training.** A fresh process branched from M2’s update-3
  checkpoint and ran updates 4–6. Its observed sample order, loss values,
  gradient probes, per-update and final adapters, optimizer state, scheduler,
  RNG states, and logical budget matched the uninterrupted reference exactly.
- **Fresh draft reload.** Member A’s actual loader loaded both final
  M2 and M3 α=0.5 checkpoints. All **192 adapter tensors** per checkpoint
  matched bit for bit. Maximum supervised logit error and unweighted
  diagnostic KL difference were **0** on both, with identical token argmax
  predictions. Reload used FP32 tolerances `atol=2e-4`, `rtol=3e-4` for logits
  and `atol=1e-5` for KL. [Adapter contract](../docs/member-b-handoff.md)

The checkpoint directories are
`checkpoints/b3c-validation/m2/step-000006` and
`checkpoints/b3c-validation/m3/step-000006` on the server and laptop.
Each includes `handoff.json`, PEFT weights and config, resume state, and
artifact checksums. The server also retains the step-3 checkpoint, the
alternative and resume checkpoints, and complete per-update diagnostics.

## Resources

Window time includes cache access, collation, FP32 forward/backward,
optimization, and the update fingerprint. Cache-read time covers tokenization
and checksummed shard mapping. End-to-end elapsed also includes setup,
diagnostics, and checkpointing where enabled. GPU-hours are optimization
window seconds divided by 3,600. Memory values are PyTorch peaks during
the training windows. The resume row reports only work after the checkpoint.

| Run | End-to-end s | Window s | GPU-h | Cache read s | Input tok/s | Supervised tok/s | Alloc./reserved GiB | Final checkpoint MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 | 15.37 | 6.01 | 0.001669 | 1.026 | 3,582 | 264 | 3.14 / 3.39 | 24.96 |
| M3 α=0 | 11.65 | 6.14 | 0.001704 | 1.028 | 3,506 | 258 | 3.14 / 3.39 | 24.96 |
| M3 α=0.5 | 16.01 | 6.05 | 0.001681 | 1.026 | 3,555 | 262 | 3.14 / 3.39 | 24.96 |
| M3-Random | 6.70 | 2.63 | 0.000730 | 0.354 | 2,727 | 201 | 3.12 / 3.54 | 24.96 |
| M4 | 6.72 | 2.46 | 0.000684 | 0.354 | 2,911 | 214 | 3.12 / 3.54 | 24.96 |
| M5 | 6.69 | 2.50 | 0.000693 | 0.353 | 2,873 | 211 | 3.12 / 3.54 | 24.96 |
| M-Entropy | 6.72 | 2.62 | 0.000727 | 0.356 | 2,740 | 202 | 3.12 / 3.54 | 24.96 |
| M2 resumed tail | 8.86 | 3.21 | 0.000891 | 0.522 | 3,913 | 246 | 3.14 / 3.39 | 24.96 |

The server experiment directory occupied 234 MiB and `/workspace` had
approximately 11 GiB available afterward. No teacher inference or additional
teacher supervision tensors were needed. The full post-run CPU test suite
reported **261 passed, 0 failed** in 13.47 seconds. The 14 relevant
foundation and trainer tests also passed before the GPU runs.

## Reproduction and B4 readiness

The [B3-C runner](../distillation/b3c_validation.py) freezes the training
cohort and common initial adapter, runs the bounded smokes via the shared
[trainer](../distillation/train_cached_kd.py), compares the checkpoints,
and prepares the B4 manifests. The [cohort loader](../distillation/kd_data.py)
now computes matched weights on selected rows. The
[student module](../distillation/kd_student.py) serializes common initialization
and the [training loop](../distillation/kd_training.py) records the gradient
probes, shard access timing, and reserved memory. The new
[subset regression test](../tests/test_kd_foundation.py) checks preserved
shard alignment and weights.

Run from the existing server workspace with the frozen offline artifacts.
Choose an idle GPU and set `GPU_UUID` to its actual UUID.

```bash
cd /workspace/spec_dec
export PYTHONPATH="$PWD/.cache/b3b-deps:$PWD/.cache/b2a-deps"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=$(mktemp -d checkpoints/b3c-repro.XXXXXXXX)/smoke
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.b3c_validation freeze --root "$root"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -m distillation.b3c_validation run \
  --root "$root" --source-commit 3619120ff86238956a3529470bae844e76bdd0e0
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.b3c_validation audit --root "$root"
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m pytest -q tests --basetemp "$root/pytest" -p no:cacheprovider
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.b3c_validation prepare-b4 \
  --root "$root" --b4-output "$root/b4"
```

**Ready for an initial matched-budget B4 pass.** The prepared configurations
select 49 pilot training samples up to 2,304 input tokens. All six methods
share the recorded adapter fingerprint, seed, ordered windows, optimizer,
and budget of **17 updates, 4,543 supervised tokens, and 73,322 processed
input tokens**. The configurations record per-method effective coefficients,
normalization, weight statistics, and CLI flags. Use `--profile pilot`,
`--cohort-manifest configs/b4/cohort.json`,
`--b2c-statistics results/summaries/b2c-statistics.json`, and
`--initial-adapter checkpoints/b3c-validation/initial.safetensors` with the
shared `training` settings and the chosen method’s `cli` flags. Weight mass for the
alternatives was recalculated over the 49 B4 rows. [B4 experiment settings](../configs/b4/experiments.json) ·
[B4 training cohort](../configs/b4/cohort.json)

The initial B4 budget is one pass. At the 2.7k–3.6k input tokens/s observed
in the fresh smokes, 73,322 tokens correspond to roughly 20–27 seconds of
optimizer-window time per method if the workload scales similarly. Six
final checkpoints at the observed size would occupy about 150 MiB. The
prepared B4 cohort contributes 170 retrieval, 640 PG-19, and 3,733 UltraChat
supervised positions, so matched exposure across methods still gives
UltraChat the largest share of supervised tokens. Eight-thousand-token
contexts and BF16 remain outside this validation. B4 configurations are
prepared and remain unexecuted.
