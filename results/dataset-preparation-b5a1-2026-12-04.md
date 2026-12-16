# Phase B5-A1 · Larger-scale dataset preparation

B5 training contains **49,987 unique supervised positions** in **1,080 examples
from 226 source groups**. The B5 validation set contains **57,373 supervised
positions** in **521 examples from 140 independent source groups**. All three
validation workloads reached their selected group targets. The datasets use
the existing Qwen teacher/draft pair, tokenization and supervision contract.
Training manifest (`data/processed/b5a1/train.json`) · Validation manifest (`data/processed/b5a1/validation.json`) · Member A generation manifest (`data/processed/b5a1/member-a.json`)

## Source inventory

The three frozen B1 pilot manifests contain 395,638 train-split positions.
All counts below describe unique examples and reference positions. The
smoke profiles supplied no independent source groups outside the pilots.
Some natural smoke examples use alternative windows or turns from the same
source groups, so their exposure is outside this inventory. The retrieval
validation inventory came from the fingerprinted historical v3 set. Its
four legacy training families use the older eight-cell design and are
outside the eligible fifteen-cell B1 training pool.

| Available before the B5 freeze | Examples | Groups | Supervised positions | Processed input tokens |
| --- | ---: | ---: | ---: | ---: |
| Retrieval B1 train | 1,500 | 100 | 8,250 | 7,380,374 |
| PG-19 B1 train | 500 | 134 | 148,736 | 2,534,656 |
| UltraChat B1 train | 1,000 | 1,000 | 238,652 | 952,758 |
| Retrieval historical validation | 160 | 20 | 872 | 963,220 |
| PG-19 B1 validation | 100 | 26 | 29,696 | 504,832 |
| UltraChat B1 validation | 100 | 100 | 23,820 | 95,888 |

Screening against the expanded validation cohort excluded 14 candidate
windows from four PG-19 training books. The eligible B1 training pool after
that screen contains **392,310 positions**, 2,986 examples and 1,230 groups.
Source inventory, exact length histograms and screen results (`data/processed/b5a1/audit.json`)

## Frozen cohorts and comparison with B4

Processed input counts include the full prefix and the reference. Generation
JSONL carries the exact prompt and a prescribed output budget. Retrieval
reference answers are in a separate field. Natural references remain in the
validation payloads under the same sample IDs.

| Split and workload | Examples | Source groups | Supervised positions | Processed input tokens |
| --- | ---: | ---: | ---: | ---: |
| Train · retrieval | 915 | 61 | 5,025 | 4,501,884 |
| Train · PG-19 | 82 | 82 | 24,960 | 416,128 |
| Train · UltraChat | 83 | 83 | 20,002 | 73,480 |
| **Train total** | **1,080** | **226** | **49,987** | **4,991,492** |
| Validation · retrieval | 320 | 40 | 1,744 | 1,926,661 |
| Validation · PG-19 | 141 | 40 | 41,728 | 709,376 |
| Validation · UltraChat | 60 | 60 | 13,901 | 57,959 |
| **Validation total** | **521** | **140** | **57,373** | **2,693,996** |

| Training cohort | Examples | Source groups | Supervised positions | PG-19 examples at 4K / 8K | PG-19 supervision at 4K / 8K |
| --- | ---: | ---: | ---: | ---: | ---: |
| B4 | 117 | 33 | 7,443 | 4 / 4 | 1,408 / 1,152 |
| B5 | 1,080 | 226 | 49,987 | 25 / 28 | 8,192 / 8,448 |

B5 has 6.72× the B4 training supervision and 6.85× as many independent
training groups. Natural 4K/8K training grows from eight to 53 PG-19 books
with those windows and from 2,560 to 16,640 supervised positions. B4
validation covered 34 examples, 20 groups and 5,162 positions. B5 has 7× the
groups and 11.11× the positions, with 93 PG-19 validation windows at 4K/8K.
[B4 cohort and validation](long-context-preparation-b4a-2026-12-04.md) · [B4-C scientific results](scientific-evaluation-b4c-2026-12-04.md)

| Workload | Nominal context | Train examples / positions | Validation examples / positions |
| --- | --- | ---: | ---: |
| Retrieval | 1,024 | 122 / 670 | 40 / 218 |
| Retrieval | 2,048 | 183 / 1,005 | 40 / 218 |
| Retrieval | 4,096 | 244 / 1,340 | 40 / 218 |
| Retrieval | 8,192 | 366 / 2,010 | 200 / 1,090 |
| PG-19 | 2,048 | 29 / 8,320 | 48 / 13,952 |
| PG-19 | 4,096 | 25 / 8,192 | 47 / 14,208 |
| PG-19 | 8,192 | 28 / 8,448 | 46 / 13,568 |
| UltraChat | 128–512 | 32 / 6,608 | 20 / 3,629 |
| UltraChat | 513–1,024 | 29 / 6,628 | 20 / 4,538 |
| UltraChat | 1,025–2,048 | 22 / 6,766 | 20 / 5,734 |

Retrieval training uses 61 complete families with one example per feasible
B1 cell. Validation uses the eight-cell historical design, with distance
128 at every context length and variable evidence distance at 8K. It
preserves all 20 historical families and adds 20 validated families from
seeds 40001–40020. Candidate seed 40000 failed the matched replacement
control and was excluded. The response spans contain 4–6 tokens, with the
same recent suffix within each family. PG-19 training uses one window per
book and 128-, 256-, or 512-token contiguous continuations. Validation uses
the 26 existing B1 books plus 14 additional official validation books,
six already cached and eight fetched from the pinned source. UltraChat
uses one assistant turn per conversation in both splits, with 15–494-token
training responses and 24–504-token validation responses. The original chat
template and assistant boundaries were retained.

## Leakage and integrity checks

The PG-19 audit verified all official train, validation and test split list
hashes, book memberships and within-book intervals. A cross-book text scan
found shared sequences of 64 contiguous normalized words in the training
candidate pool. It excluded the entire affected training books, then
rechecked the selected samples and B4 PG-19 training against B5 validation.
There were zero remaining matches by that criterion. UltraChat retained the
B1 upstream split and seeded conversation assignment, which excluded held-out
normalized first-prompt hashes from training. The freeze checks normalized
conversation groups, selected source prompt IDs, retrieval family IDs and
seeds against the applicable split metadata. Reserved test membership came
from manifests, split lists and B1 provenance, with zero test rows decoded.

All six dataset payloads passed the existing tokenizer/supervision verifier
and the existing sensitivity pipeline's dataset loader. The build checked
unique sample IDs, prompt and payload hashes, contiguous reference spans and
group separation from B4 and B5 training. It also proved that none of the
selected training prompts or prompt/reference pairs duplicated the frozen
B4 validation payload. Member A's benchmark loader accepted all three
generation files, whose prompts matched the validation prefixes exactly.
The B4 validation manifests and payload hashes matched their frozen values.
The full CPU suite passed **274 tests in 14.00 seconds**, including six new
regressions covering selection, split and text overlap, and resource counts.
An independent CPU rerun with four workers reproduced all 19 freeze files
byte for byte from the original six-worker run. The training, validation and
generation index SHA-256 values begin with `b9a220ae03e8`, `db30efd7829d`
and `a4dd30d4f579`, respectively.
Manifest and payload checksums (`data/processed/b5a1/SHA256SUMS`)

## Resource feasibility for B5-A2

The live server measurement found **120.01 GiB** available on `/storage` and
**2.47 GiB** on `/workspace`. The laptop workspace drive had **132.69 GiB**
available after syncing the frozen inputs. Training supervision requires
**30,379,299,328 bytes** of FP32 tensor data over 151,936 vocabulary entries.
With the measured 128-byte `.npy` header on each of 1,080 shards, training
requires exactly **30,379,437,568 bytes (28.29 GiB)** of `.npy` files. This
excludes small manifests, sidecars, and filesystem allocation overhead.
Persisting all validation distributions would add **32.47 GiB**. Scalar-only
validation scoring leaves approximately **91.71 GiB** on `/storage` after
the training tensor files, at the measured free space. A dense cache requires
`/storage` on this server. Resource calculations (`data/processed/b5a1/resources.json`)

| Teacher workload | Train | Validation |
| --- | ---: | ---: |
| Full teacher forwards / causal input tokens | 1,080 / 4,990,412 | 521 / 2,693,475 |
| Additional 512-token local forwards / causal input tokens | 1,048 / 578,907 | 501 / 309,755 |
| Estimated full teacher inference | 15.17 min | 8.57 min |
| Estimated additional local forward compute | 2.06 min | 1.24 min |
| Estimated full and local sensitivity pass with reductions | 16.52 min | 9.09 min |

The causal workload excludes each response's final token after its last
prediction. Prefixes of at most 512 tokens reuse the full view for the local
comparison. These estimates use B2-B per-example FP32 teacher measurements
and B4-A 512-preserved sensitivity timing. A cache-writing pass also incurs
serialization, fsync and checksums. The full-and-local sensitivity row
already includes the full teacher work for that pass. Estimate additional
scoring variants or any separate full teacher run independently.

The student optimization estimate per method is **0.374, 0.749, and 1.123
GPU-hours** for one, two and three complete passes, respectively. It fits B4-B
window times to example count, causal input tokens, causal attention pairs,
and supervised positions, assuming batch-one microbatches and at most ten
examples per window. Retrieval provides 10.1% of training supervision and
90.2% of processed input, so supervised-token scaling alone would understate
the long-prefix work. Queueing, setup and checkpoint validation are outside
these estimates. [B2-B cache measurements](supervision-b2b-2026-12-03.md) · [B4-B training measurements](matched-budget-training-b4b-2026-12-04.md)

## Reproduction and handoff

The freeze is available on the laptop at `data/processed/b5a1/` and on the
server at `/storage/spec_dec/b5a1-dataset-2026-12-04/frozen/`. Relative paths
inside the manifest resolve from the freeze root. For reproduction, use the
existing B1 pilot and smoke directories and the B4 artifacts in the shared
repo. Set `PG19_SOURCE` to the pinned cache directory containing the three
official split lists and the supplemental files under `validation/`. Their
book IDs and checksums are recorded in the B5 configuration. Only those
validation files and split metadata are needed from the cache.
[Pinned B5 configuration](../configs/b5/datasets.json) · [Preparation code](../data/prepare_b5a1.py)

```bash
# From the repository root in the existing Python environment.
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest -q tests -p no:cacheprovider
python -B -m data.prepare_b5a1 \
  --output data/processed/b5a1-repro --pg19-source "$PG19_SOURCE" \
  --historical-retrieval data/generated/b2a-historical-v3 --workers 4
(
  cd data/processed/b5a1-repro
  grep -v '  resources.json$' ../b5a1/SHA256SUMS | sha256sum -c -
)
server_free=$(df -B1 --output=avail /storage | tail -n 1)
workspace_free=$(df -B1 --output=avail /workspace | tail -n 1)
python -B -m data.b5a1_resources --cohort data/processed/b5a1-repro \
  --output data/processed/b5a1-repro/resources.json \
  --server-free-bytes "$server_free" --workspace-free-bytes "$workspace_free"
```

Reproduction uses existing pinned tokenizer snapshots, with Transformers
4.57.3 and Tokenizers 0.22.1 in the measured run. The `--training-positions`
flag takes independent retrieval, PG-19 and UltraChat targets in that order.
Future allocations can request about 150K total positions from the screened
sources, subject to the separate supply limits of each workload. The current
freeze targets 50K.

B5-A2 can consume the workload directories under `train/` and `validation/`
directly. Pass the project-relative paths, such as
`data/processed/b5a1/train/pg19`, to the sensitivity CLI so the existing
supervision loader can locate the original manifests from scoring provenance.
The remaining work is teacher scoring, training-only sensitivity
normalization, and cache verification in B5-A2. Capacity is sufficient at
the recorded measurement. Shared free space and GPU availability can change.
