# Phase B5-A2 · Teacher supervision and dependency scoring

B5-A2 finished all **49,987 training positions** and **57,373 validation
positions**. The exact FP32 training cache holds 1,080 verified shards.
Validation has scalar scores for all 521 examples. The expanded natural-text
cohorts provide more high-sensitivity positions in absolute terms, while
their incidence varies by dataset and split.

## Frozen inputs and historical gate

The B5-A1 checksums, pinned revisions and source-isolation audit passed before
scoring. The pinned tokenizer reproduced the prompt and reference coordinates
for all 1,601 examples. The training and validation cohorts have 49,987 and
57,373 supervised positions, respectively. The scorer used the original
Qwen2.5-3B-Instruct teacher, the shared pinned tokenizer and the frozen
151,936-entry output vocabulary. The draft revision remained pinned for
handoff. Reserved test rows were outside the workload.
[B5-A1 dataset report](dataset-preparation-b5a1-2026-12-04.md) · Frozen dataset checksums (`data/processed/b5a1/SHA256SUMS`) · [Pinned model pair](../configs/model-pair.json)

The representative gate scored one example per workload in each split,
with priority given to the longest input. It separately checked three
historical B2-B cache examples (513 positions) and three historical B4-A
validation examples (520 positions). The maximum B2-B full log-probability
difference was exactly zero. The B4-A raw KL, entropy and reference
probability differences were also exactly zero, with identical teacher
argmax IDs. The six representative B5 samples are part of the frozen
cohort, with their verified outputs reused by the workers. The gate took
29.98 seconds including model loading and historical checks, and reserved
up to 15.42 GiB. Pilot detail (`results/raw/b5a2/pilot.json`)

The original historical B2 lookup used a mixed-split reader that decoded
reserved rows while filtering for training. Only the requested training
examples went into the teacher. The B5 workers read split-only B5 payloads.
The corrected historical lookup filters before decoding, and a dedicated
regression test covers this behavior. Its rerun reproduced the original
gate exactly. The correction affects historical sample loading. The
production scorer used for the frozen cache is preserved in the server run
directory, with its SHA-256 in the cache spec.
Corrected historical recheck (`results/raw/b5a2/historical-reread.json`)

## Scoring and publication

The scorer used batch-one FP32 SDPA with TF32 disabled and the original
teacher-forced sequence. For sensitivity it truncated the prompt to the last
512 tokens, retaining all preceding reference-response tokens and original
position IDs. A full-context forward supplied the cache rows, entropy and
argmax. Short prompts whose full and local views coincide shared a single
forward. The B2-A forward KL implementation produced raw sensitivity.

Two deterministic partitions balanced sequence length, attention work and
supervised positions within each workload and split. Each worker selected
one RTX 5090 by physical UUID and held an exclusive partition lock. A
training example's FP32 array and scalar score record publish together in
the B2-B atomic shard directory. Validation publishes a separate atomic
scalar record per example. Final assembly orders rows by the frozen
workload manifests and checks exact coverage, shape, hashes, and causal
coordinates. The original cache loader reopens the assembled training
arrays. Validation stays in a separate scalar score tree.
[Scorer and worker](../distillation/b5a2_supervision.py) · [Merge and audit](../distillation/b5a2_finalize.py)

## Measured resources and integrity

| Split | Examples | Source groups | Positions | Full scoring (GPU-s) | Local scoring and remaining work (GPU-s) | Positions per scoring GPU-s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 1,080 | 226 | 49,987 | 884.02 | 109.86 | 50.29 |
| Validation | 521 | 140 | 57,373 | 488.58 | 46.99 | 107.13 |

The training and validation loops spent 16.56 and 8.93 summed GPU-minutes
scoring, close to B5-A1's estimates of 16.52 and 9.09. The worker sessions
ran for 15.32 and 15.57 minutes including model loading, cache writing and
in-session checks. Combined with the initial pilot, they used **0.523
GPU-hours**. Peak allocation was **12.95 GiB** and peak reservation
**17.92 GiB**. The corrected historical recheck used another 14.67 seconds,
for **0.527 GPU-hours** across all GPU sessions. Retrieval accounted for 88%
of training scoring time because
many long prompts supervise only four to six tokens.
[A1 resource estimates](dataset-preparation-b5a1-2026-12-04.md#resource-feasibility-for-b5-a2)

The cache uses **30,379,437,568 bytes (28.29 GiB)** of `.npy` files, including
1,080 headers and excluding metadata. All writes performed an exact mmap
round-trip and persisted a checksum. The summed serialization time was
248.11 seconds, or 116.77 MiB per summed writer-second. The merge rechecked
every committed shard and the expected ordering in 29.95 seconds. The
independent cache loader then reopened all arrays and checked every value
for finiteness in 38.51 seconds. There were no pending shard writes.
Validation's assembled score rows use 9.36 MiB, with zero dense validation
shards. `/storage` had 91.64 GiB available after assembly.
The final repository CPU suite passed **279 tests in 13.88 seconds**.
Test and historical recheck log (`results/raw/b5a2/split-reader-rerun.log`)

## Raw sensitivity and teacher entropy

Each row uses all valid positions in that workload. The complete JSON also
contains distributions by context category, evidence distance, retrieval
context/distance cell and independent source group. Values are in nats.

### Forward KL from the full teacher to the local teacher

| Split | Workload | Positions | Mean | Median | P90 | P95 | P99 | Exact zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | Retrieval | 5,025 | 1.7574 | 1.5769 | 3.4275 | 5.8916 | 10.7790 | 16.84% |
| Train | PG-19 | 24,960 | 0.0994 | 0.0338 | 0.1675 | 0.2962 | 1.2480 | 0.00% |
| Train | UltraChat | 20,002 | 0.0453 | 0.0014 | 0.0588 | 0.1208 | 0.7441 | 33.45% |
| Validation | Retrieval | 1,744 | 1.4827 | 0.0000 | 3.2823 | 5.3865 | 12.6238 | 21.79% |
| Validation | PG-19 | 41,728 | 0.1064 | 0.0312 | 0.1933 | 0.3603 | 1.4930 | 0.01% |
| Validation | UltraChat | 13,901 | 0.0639 | 0.0029 | 0.0924 | 0.2060 | 1.2122 | 26.66% |

At fixed 8K retrieval context, the median validation sensitivity was near
zero at evidence distances 128 and 512, and ranged from 2.86 to 2.87 nats
at distances 2,048, 4,096 and 7,168. Each distance has 218 positions from
the same 40 families. The 128-distance P95 was 9.19 nats, which shows why
the near-zero median alone does not describe that cell's upper tail.

### Full-context teacher entropy

| Split | Workload | Positions | Mean | Median | P90 | P95 | P99 | Exact zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | Retrieval | 5,025 | 0.0163 | 0.0000 | 0.0007 | 0.0285 | 0.5532 | 0.00% |
| Train | PG-19 | 24,960 | 2.3179 | 2.1826 | 4.5035 | 5.0827 | 6.0851 | 0.00% |
| Train | UltraChat | 20,002 | 0.9622 | 0.7384 | 2.3046 | 2.7912 | 3.8029 | 0.00% |
| Validation | Retrieval | 1,744 | 0.0149 | 0.0000 | 0.0005 | 0.0182 | 0.5315 | 0.00% |
| Validation | PG-19 | 41,728 | 2.2651 | 2.1442 | 4.4689 | 5.0612 | 6.0490 | 0.00% |
| Validation | UltraChat | 13,901 | 0.9857 | 0.7397 | 2.4101 | 2.8939 | 3.8122 | 0.00% |

### Natural-text comparison with B4

The table reuses B2-A's descriptive cutoff of raw KL ≥ 0.1 nats for both
cohorts. It reports the count and incidence separately. The stored scores
remain raw, with normalization and weighting deferred to B5-A3.

| Split | Workload | B4 high / valid | B5 high / valid | B4 rate | B5 rate |
| --- | --- | --- | --- | --- | --- |
| Train | PG-19 overall | 559 / 3,200 | 4,728 / 24,960 | 17.47% | 18.94% |
| Train | PG-19 4K/8K | 503 / 2,560 | 3,528 / 16,640 | 19.65% | 21.20% |
| Train | UltraChat | 209 / 3,733 | 1,196 / 20,002 | 5.60% | 5.98% |
| Validation | PG-19 overall | 822 / 2,944 | 8,324 / 41,728 | 27.92% | 19.95% |
| Validation | PG-19 4K/8K | 737 / 2,048 | 6,508 / 27,776 | 35.99% | 23.43% |
| Validation | UltraChat | 157 / 2,138 | 1,290 / 13,901 | 7.34% | 9.28% |

Across PG-19 and UltraChat, the training count at the descriptive cutoff
rose from **768 to 5,924** and the validation count from **979 to 9,614**.
In long PG-19, the training share rose from 19.65% to 21.20%, while the
validation share fell from 35.99% to 23.43% as coverage expanded from six
to 35 books in the 4K/8K categories. The natural validation dataset still
contains 6,508 such long PG-19 positions, up from 737. UltraChat validation
shows a larger upper tail at 1,025–2,048 tokens, where the share rose from
8.47% to 14.91% and P95 rose from 0.1550 to 0.3441 nats. The change in
coverage gives B5 far more high-sensitivity cases to evaluate. The smaller
B4 cohort and differences in source composition limit conclusions about
the underlying population incidence.

## Handoff files

On the GPU server, the dense cache is under `cache/` in
`/storage/spec_dec/b5a2-supervision-2026-12-04/`. The laptop synchronization
contains the cache manifests, raw scalar scores, diagnostics and report.
The training and validation scores each have an independent
`scores/<split>/<workload>/` tree. The 512-preserved score summaries use the
project-relative B5-A1 dataset paths required by `load_sources`; the training
cache spec uses the same sample order and dataset fingerprints.

- Training cache spec (`results/raw/b5a2/cache/spec.json`) · Cache shard manifest (`results/raw/b5a2/cache/manifest.json`) · Independent mmap verification (`results/raw/b5a2/validation.json`)
- Training and validation scalar runs (`results/raw/b5a2/scores`) · Raw sensitivity and entropy distributions (`results/raw/b5a2/distributions.json`)
- Supervision audit and measured resources (`results/raw/b5a2/audit.json`) · Frozen partition plan (`results/raw/b5a2/plan.json`)

B5-A3 can consume the exact training cache and its matched training scores.
Use the separate validation scores for held-out diagnostics. Normalization,
weight fitting and model training are outside this completed stage.

## Reproduction and recovery

From the project root, make the frozen B5-A1 directory available at
`data/processed/b5a1`. The B2-B historical cache and B2-A/B4-A scalar runs
must be available at their original repo-relative locations for the historical
gate and distribution comparison. Use the pinned, locally cached teacher
weights and the existing dependency environment. Set `RUN` to a new location
on `/storage` and `GPU0`/`GPU1` to the UUIDs of two available RTX 5090s with
sufficient memory. Confirm current free space before starting.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES= python -B -m pytest -q tests -p no:cacheprovider
CUDA_VISIBLE_DEVICES= python -Bu -m distillation.b5a2_supervision init --root "$RUN" --workers 2
CUDA_VISIBLE_DEVICES="$GPU0" python -Bu -m distillation.b5a2_supervision pilot --root "$RUN"
CUDA_VISIBLE_DEVICES="$GPU0" python -Bu -m distillation.b5a2_supervision worker --root "$RUN" --index 0 &
p0=$!
CUDA_VISIBLE_DEVICES="$GPU1" python -Bu -m distillation.b5a2_supervision worker --root "$RUN" --index 1 &
p1=$!
wait "$p0" && wait "$p1" && \
  CUDA_VISIBLE_DEVICES= python -Bu -m distillation.b5a2_finalize merge --root "$RUN" && \
  CUDA_VISIBLE_DEVICES= python -Bu -m distillation.b5a2_finalize validate --root "$RUN"
```

To resume, keep the same run directory and original plan. Once the previous
worker for that index has exited, rerun only its worker command with an
available RTX 5090 UUID. The worker verifies each committed shard before
reusing it and continues from missing tasks. If the pilot exits before its
completion record, rerun the pilot first. An interrupted training write
can leave a hidden `.pending-*` directory, which is outside the committed
shard namespace. A checksum mismatch in a committed output fails the worker
and should be investigated before a deliberate repair. After all partitions
complete, merge and validate using the commands above.
