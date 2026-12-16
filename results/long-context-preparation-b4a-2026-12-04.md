# Phase B4-A · Full-pilot preparation and long-context validation

Both retrieval and PG-19 passed one real FP32 optimizer update at each of
2K, 4K, and 8K. The longest example processed **8,703 input tokens** and
**512 supervised positions**, with **18.57 GiB allocated** and **21.42 GiB
reserved**. The full training pilot and independent validation cohorts are
frozen. B4-B can start one matched-budget comparison run at a time on the
available RTX 5090. [Machine-readable evidence](summaries/b4a-evidence.json)

## Long-context training checks

The six checks reused the pinned Qwen2.5-3B-Instruct teacher cache and
Qwen2.5-0.5B-Instruct draft. Within each workload and nominal context band,
selection maximized supervised positions, followed by input length and
sample ID. Each run used a fresh copy of the common seed-42 LoRA start,
exact full-vocabulary forward KL, FP32 SDPA, selective output projection,
non-reentrant gradient checkpointing, and one AdamW step. The trained
adapters from these checks are disposable and the common start remains the
untrained B3-C initialization. [Model revisions](../configs/model-pair.json) ·
[B3-C validation](kd-validation-b3c-2026-12-04.md)

| Workload and nominal context | Input tokens | Supervised | KL | Pre-clip gradient norm | Window s | Forward/backward s | AdamW/scheduler s | Cache read s | Input tok/s | Supervised tok/s | Allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval 2K | 2,059 | 6 | 0.683330 | 38.692 | 1.021 | 0.845 | 0.077 | 0.016 | 2,016 | 5.9 | 3.00 / 3.30 |
| PG-19 2K | 2,303 | 256 | 0.636560 | 1.748 | 1.255 | 0.838 | 0.078 | 0.165 | 1,835 | 204.0 | 3.25 / 4.10 |
| Retrieval 4K | 4,101 | 6 | 0.046698 | 7.491 | 1.478 | 1.298 | 0.076 | 0.021 | 2,775 | 4.1 | 5.82 / 6.41 |
| PG-19 4K | 4,607 | 512 | 0.653412 | 0.924 | 2.205 | 1.527 | 0.077 | 0.326 | 2,090 | 232.2 | 6.79 / 7.52 |
| Retrieval 8K | 8,201 | 6 | 0.194385 | 26.877 | 3.261 | 3.066 | 0.077 | 0.033 | 2,515 | 1.8 | 16.74 / 18.39 |
| PG-19 8K | 8,703 | 512 | 0.627272 | 0.798 | 4.067 | 3.375 | 0.080 | 0.341 | 2,140 | 125.9 | 18.57 / 21.42 |

All six adapter hashes changed, all frozen base parameter version counters
stayed fixed, and every run had finite KL and nonzero finite gradients.
There were zero nonfinite events and zero memory failures. Timing is for
one update per shape, with CUDA synchronization around the profiled regions.
The optimizer column covers AdamW and scheduler steps. Cache time includes
tokenization and the shard checksum and mapping. The window additionally
covers collation, clipping, and bookkeeping. The measured software stack
was PyTorch 2.9.1+cu130, Transformers 4.57.3, PEFT 0.18.0, Accelerate 1.12.0,
and Python 3.11.14. The logs and selected IDs are in
`checkpoints/b4a-long-context/` on the server and `results/raw/b4a-long-context/`
on the laptop. The initial checks used the B3 reader to verify combined B1
payloads and filter to training. Final preparation uses a split-aware reader
before decoding rows. Final-test examples entered no training, scoring, or
generation manifests.

## Frozen training cohort and window choice

The full cache contains **117 training samples, 33 independent source groups,
7,443 supervised positions, and 518,482 processed input tokens per pass**.
All 117 shards passed the existing B3 row, checksum, shape, dtype, tokenizer,
and causal-position checks. The preparation also verified sensitivity,
mismatch and entropy alignment, training split and source groups. The 49-row
short-context preflight remains under `configs/b4/`. The full plan lives
under `configs/b4/full-pilot/`. [Archived training cohort](summaries/b5bc/README.md) ·
[Dataset, source group, length, distance and feature breakdown](../configs/b4/full-pilot/training-mixture.json)

| Dataset | Samples | Groups | Input tokens | Supervised | Supervised/sample min–max | Median sensitivity | Median mismatch KL | Median entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | 90 | 6 | 442,828 | 510 | 5–6 | 1.483583 | 0.000143 | 0.000001 |
| PG-19 | 12 | 12 | 60,532 | 3,200 | 128–512 | 0.033043 | 0.433177 | 2.356704 |
| UltraChat | 15 | 15 | 15,122 | 3,733 | 119–387 | 0.003009 | 0.310276 | 0.847560 |

Retrieval covers 1K, 2K, 4K and 8K, with 68, 102, 136 and 204 positions,
respectively. PG-19 covers 2K, 4K and 8K, with 640, 1,408 and 1,152
positions. UltraChat covers prompt buckets 128–512, 513–1,024 and
1,025–2,048, with 1,034, 1,350 and 1,349 positions. Retrieval evidence
distances range from 128 to 7,168 tokens. The natural workloads lack
annotated evidence distances and are reported as a separate stratum.

Both ordering proposals use one example per microbatch, up to 10 examples
per optimizer window, and a seven-example last window. The natural order
uses the existing seeded shuffle. Workload interleaving puts one PG-19 and
at least one UltraChat example into each window, assigns the three extra
UltraChat examples to eligible windows with fewer supervised positions,
and fills the remaining slots with retrieval. Each complete pass uses
each row once, with the original cached positions and weights.

| Five-pass ordering | Windows with all three workloads | Retrieval-only windows | Supervised positions per window | Mean retrieval position share across windows | Maximum retrieval share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeded shuffle | 30/60 | 9 | 54–1,527 | 21.77% | 100% |
| Workload interleaved | 60/60 | 0 | 412–936 | 7.11% | 10.60% |

Retrieval accounts for 6.85% of all supervised positions. The primary
ordering is workload interleaving because normalized updates give each
window its own denominator. Interleaving prevents standalone retrieval
windows and reduces the gap between the mean within-window retrieval share
and the overall share. These shares describe the objective’s token
allocation. Gradient contributions still depend on the examples and model
state. The detailed window file includes the rows, dataset mix, token
counts, and FP32 denominators for every method at both alpha settings.
[Frozen order](../configs/b4/full-pilot/order.json) · [Window analysis](../configs/b4/full-pilot/windows.json)

## Weights, initialization, and matched budgets

The training-only B2 fit reproduced exactly on the full pilot. Global linear
P95 is 0.525481898 for sensitivity, 1.967523873 for frozen-draft mismatch,
and 4.509000778 for teacher entropy. M3-Random reuses the archived seed-42
permutation within dataset and context-length buckets. M4, M5 and M-Entropy
coefficients were re-solved over the full cohort. Added mass agrees with
M3 within `1e-10`. The alternative α=0.5 is prepared and unevaluated.

| Method at primary M3 α=1 | Effective α | Total mass | Added mass | Min–max weight | ESS | Total mass by dataset, retrieval / PG-19 / UltraChat |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| M2 | 0 | 7,443.000 | 0 | 1–1 | 7,443.0 | 6.85% / 42.99% / 50.15% |
| M3 | 1 | 8,310.501 | 867.501 | 1–2 | 7,128.0 | 9.31% / 43.70% / 46.99% |
| M3-Random | 1 | 8,310.501 | 867.501 | 1–2 | 7,128.0 | 9.31% / 43.70% / 46.99% |
| M4 | 0.431934042 | 8,310.501 | 867.501 | 1.000000125–1.431934042 | 7,356.5 | 6.56% / 43.41% / 50.02% |
| M5 | 3.067828325 | 8,310.501 | 867.501 | 1–4.067828325 | 6,752.1 | 8.10% / 44.43% / 47.48% |
| M-Entropy | 0.343665522 | 8,310.501 | 867.501 | 1–1.343665522 | 7,378.2 | 6.14% / 45.49% / 48.37% |

The shared learning rate remains `1e-4` with constant scheduling, AdamW
weight decay `0.01`, clip norm `1.0`, LoRA rank 16, LoRA α 32, dropout 0,
seed 42, FP32, selective projection, and gradient checkpointing. M0 is
evaluation only. All six trained methods use one continuous five-pass run
with exactly the saved boundaries below. Context-level weight shares,
full-precision mass and ESS, and coefficients for α=0.5 are in the
[experiment configuration](../configs/b4/full-pilot/experiments.json).

| Checkpoint after passes | Optimizer update | Examples consumed | Input tokens | Supervised positions |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12 | 117 | 518,482 | 7,443 |
| 3 | 36 | 351 | 1,555,446 | 22,329 |
| 5 | 60 | 585 | 2,592,410 | 37,215 |

| Frozen artifact | SHA-256 |
| --- | --- |
| Training cohort | `6940e7a43b1cbba508852ffc82529ad898b7c16fc5a6a76794107bebbf251d05` |
| Training order | `d91d2488d92be424e05bac9ab947b2aee48492a8d0719e90c36c63f46c937169` |
| Existing teacher cache manifest | `6aa1d8bbd306c8a1377a73e8e058713e870cb9104716e6322b334af4ed6f05ed` |
| Initial untrained LoRA file | `bb8888d77977402ab1f6d0d1c855eaa9841acae570c3fe8c9d398a73a52d13bc` |
| Initial untrained LoRA tensors | `da5f38c15cf63471c37e82583ce15e00a0b810a234825e54b16af718007526a0` |

## Independent validation and Member A handoff

B1’s retrieval pilot is training-only. Retrieval validation reuses two
frozen historical v3 validation families, converted to the B1 record
schema, with 16 examples across eight cells. PG-19 and UltraChat use the
B1 pilot validation splits, with three independent groups per length
category. Source-group comparison against the complete B1 training sources
found zero overlaps for all three workloads. The B1 source payload and
derived subset hashes, sample IDs, reference counts, and prompt hashes are
in the frozen validation manifests.

| Workload | Validation examples / independent groups | Context coverage | Positions | B1 training groups checked |
| --- | ---: | --- | ---: | ---: |
| Retrieval | 16 / 2 | 1K, 2K, 4K, 8K and evidence distances 128–7,168 | 80 | 100 |
| PG-19 | 9 / 9 | 2K, 4K, 8K, with reference continuations | 2,944 | 134 |
| UltraChat | 9 / 9 | 128–512, 513–1,024, 1,025–2,048 | 2,138 | 1,000 |

The bounded B2-A FP32 teacher pass measured full-versus-recent sensitivity
with a 512-token preserved-position window, one example at a time, and zero
stored vocabulary tensors. The companion evidence applied the exact
training-fitted global normalization and dataset-level raw quintile edges
to these 5,162 positions. Retrieval had 14 teacher-correct and two
teacher-incorrect samples under all-reference-token top-1. These two
independent families give a narrow validation sample.

For B4-B alignment, teacher-force the same reference prefixes for every
variant and report mean unweighted teacher-to-draft KL, total variation,
and top-1 agreement by dataset, context category, evidence distance,
frozen sensitivity quintile, and retrieval teacher-correct status. Reuse
the per-position formulas in the existing scorer. Divide pooled sums by
their position counts and report equal-source-group means alongside them.
Use paired source-group bootstrap intervals with seed 42 and 2,000 draws
where at least two groups are available. For short-context retention,
report UltraChat categories against M0 and M2 on these same rows.
[Alignment metric primitives](../analysis/sensitivity_scoring.py)

The generation JSONL files keep the original exact prompt boundary and
exclude appended reference continuations or answer tokens. Retrieval
retains the evidence in its prompt, while the separate `reference_answer`
field serves evaluator scoring. The files passed Member A’s actual
validation reader. The handoff specifies natural EOS, three timed repeats
after one warmup, and draft lengths 1, 4 and 8. Report actual proposals
accepted per proposal, accepted and committed tokens per verification,
exact greedy target equivalence, decode-only timing and throughput, and
prefill-plus-decode latency. Count correction and bonus tokens in committed
tokens. Teacher-forced top-1 agreement and actual proposal acceptance are
separate measurements. The [adapter interface](../docs/member-b-handoff.md)
and [systems evaluator](../evaluation/benchmark.py) are reused unchanged.

The mirrored validation directory is `data/processed/b4a-validation-final/`.
It contains `validation.json`, `member-a.json`, per-workload data manifests,
and `generation/manifest.json` adjacent to the generation inputs. Scalar
teacher scores are under `results/raw/b4a-sensitivity/`.

## Resource feasibility and readiness

Applying measured per-workload and context-band window times to the 117
examples predicts **247 s per pass**. The estimate assigns 1K retrieval the
2K measurement and UltraChat the conservative 4K PG-19 measurement. It
includes one-sample profiling and update overhead in each anchor, then
uses a 20% planning margin. The resulting budget is **4.9 min per pass**,
**14.8 min for three passes**, and **24.7 min per full run**, or about
**2.47 GPU-hours** for the six five-pass runs. Measure the first complete
pass directly before treating these estimates as scheduler limits.

The 18 training checkpoints at the observed size require approximately
449 MiB. The six disposable checks used 151 MiB on disk, and the validation
payload and scalar scores each used under 1 MiB. `/workspace` had about
3.3 GiB free. The single-model teacher validation run took **31.20 s**
of scored GPU time over all three workloads and peaked at **12.92 GiB
allocated / 16.27 GiB reserved**. Future paired alignment or systems runs
also need resident draft memory and, for systems, separate KV caches. Run
them separately from training and verify peak memory before increasing the
validation budget. End-to-end systems latency and checkpoint alignment
remain B4-B measurements.

At the final occupancy check, RTX 5090 GPU 1 was idle with about 30,525 MiB
free. GPU 0 was active with about 6,976 MiB free. Start with GPU 1 by UUID
and run one method per card. If both RTX 5090s become available with
sufficient headroom over the measured 21.42 GiB reserved peak, run M2 and
M3 first on separate cards, then the controls. Keep latency runs on an
otherwise idle device. Multi-window allocator peaks and timing variation
will be measured during B4-B. The full pilot is an initial research
comparison with limited independent groups.

## Reproduce preparation and launch B4-B when authorized

The [pilot preparation](../distillation/prepare_b4a.py) verifies cached
shards and writes cohort, order, budgets and window diagnostics. The
[validation preparation](../distillation/prepare_b4_validation.py) freezes
the subset manifests and evaluator inputs. The
[evidence join](../distillation/b4a_evidence.py) verifies score provenance
and reproduces the resource estimates. The final server suite passed
**265 tests**. [Preparation tests](../tests/test_b4_preparation.py)

On the server, set `GPU_UUID` to the selected card’s UUID. These preparation
commands use fresh output paths and the existing cache and offline models.

```bash
cd /workspace/spec_dec
export PYTHONPATH="$PWD/.cache/b3b-deps:$PWD/.cache/b2a-deps"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=$(mktemp -d runs/b4a-repro.XXXXXXXX)
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.prepare_b4a --output "$root/train-plan"
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.prepare_b4_validation --output "$root/validation"

while read -r label sample; do
  CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -m distillation.train_cached_kd \
    --profile pilot --sample-id "$sample" --max-updates 1 --gradient-checkpointing \
    --deterministic --trace-updates --profile-compute --device cuda:0 \
    --initial-adapter checkpoints/b3c-validation/initial.safetensors \
    --source-commit 0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d --output-dir "$root/long/$label"
done < checkpoints/b4a-long-context/selected.tsv

for workload in retrieval pg19 ultrachat; do
  CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -m analysis.measure_sensitivity \
    --data-dir "$root/validation/$workload" --output-dir "$root/scores/$workload" \
    --split validation --windows 512 --position-policies preserved --batch-size 1 \
    --store-examples 0 --max-teacher-mib 0 --device cuda --gpu-index 0
done
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m distillation.b4a_evidence \
  --training-plan "$root/train-plan" --long-checks "$root/long" --validation "$root/validation" \
  --validation-scores "$root/scores" --output "$root/evidence.json"
CUDA_VISIBLE_DEVICES= /opt/conda/bin/python -m pytest -q tests \
  --basetemp "$root/pytest" -p no:cacheprovider
```

The following B4-B commands are prepared and were left unexecuted. Set the
GPU UUID and choose the source commit of the working tree. Run `train_one`
once per method using the six invocations shown. Use a fresh output root.

```bash
SOURCE_COMMIT=0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d
out=$(mktemp -d checkpoints/b4b-full-pilot.XXXXXXXX)
train_one() {
  method=$1
  shift
  CUDA_VISIBLE_DEVICES="$GPU_UUID" /opt/conda/bin/python -m distillation.train_cached_kd \
    --profile pilot --b2c-statistics results/summaries/b2c-statistics.json \
    --cohort-manifest configs/b4/full-pilot/cohort.json --order-manifest configs/b4/full-pilot/order.json \
    --initial-adapter checkpoints/b3c-validation/initial.safetensors \
    --expected-initialization-id da5f38c15cf63471c37e82583ce15e00a0b810a234825e54b16af718007526a0 \
    --max-updates 60 --save-at-update 12 --save-at-update 36 --save-at-update 60 \
    --microbatch-size 1 --accumulation-steps 10 --seed 42 --gradient-checkpointing --deterministic \
    --rank 16 --lora-alpha 32 --lora-dropout 0 --learning-rate 0.0001 --weight-decay 0.01 \
    --gradient-clip 1 --scheduler constant --device cuda:0 --source-commit "$SOURCE_COMMIT" \
    --mechanism "$method" --output-dir "$out/$method" "$@"
}
train_one M2
train_one M3 --alpha 1
train_one M3-Random --alpha 1
train_one M4 --match-added-mass --sensitivity-alpha 1
train_one M5 --match-added-mass --sensitivity-alpha 1
train_one M-Entropy --match-added-mass --sensitivity-alpha 1
```

For the separate generation evaluation, Member A can run
`python -m evaluation.benchmark --split validation --dtype float32 --data <workload-jsonl> --max-new-tokens <workload-budget> --output-dir <fresh-dir>`.
Use the generation manifest’s budgets and `--adapter <checkpoint-dir>` for
each trained draft. Omit `--adapter` for M0 and use `--target-only` for a
separate target-only residency measurement. Use the evaluator’s greedy
equivalence gate for each timed variant.
