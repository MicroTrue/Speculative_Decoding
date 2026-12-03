# Data preparation

## Paired retrieval data

The model pair is Qwen2.5-3B-Instruct for the target and Qwen2.5-0.5B-Instruct for the draft. Both revisions are pinned in the [model pair config](../configs/model-pair.json). The 3B checkpoint is about 6.2 GB in BF16 before inference overhead. Use the 4 GB laptop for data preparation and draft-only smoke runs if the draft fits. Use a larger GPU for joint inference and distillation. [Target model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [Draft model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

Run from the repository root in the project environment described in [runtime setup](../docs/runtime-setup.md). Use `.venv/Scripts/python.exe` for the commands below, or activate that environment before using `python`.

```powershell
# Cache and compare model configs, vocabulary, tokenizer behavior, and the chat template.
python -m models.prepare_models

# Use cached tokenizers to generate the pilot JSONL and split manifest.
python -m data.generate_retrieval --offline

# Download draft weights on the laptop, or use --weights both on the training host.
python -m models.prepare_models --weights draft

# Verify the cached files for both models when the full pair is available.
python -m models.prepare_models --weights both --offline
```

The downloader stores pinned snapshots in the ignored `hf_cache/` directory. The generator writes `paired-retrieval.jsonl` and `manifest.json` to `data/generated/paired-retrieval/` by default. The manifest records seed ranges, split counts, length/distance cells, fixed suffix settings, answer format, replacement-control metadata, and the JSONL hash. There are 10 test families, four validation families, and four train families across eight cells. The train split supports a small smoke run. For the mismatch development pilot, select validation rows. Keep the test rows for the held-out handoff.

Each `prompt` is the fully formatted text up to the first answer prediction. To recover `input_ids`, encode it with `add_special_tokens=False`. Use `pair_id` to join variants. The evidence end index is exclusive. Use the measured length and distance fields for analysis. Targets are rounded to whole distractor records and checked within 24 tokens. Each family uses the same fixed recent suffix and deterministic padding across all length and distance variants; the smallest padding that makes the suffix at least 128 tokens is selected per family. Each row also identifies an irrelevant replacement record with the closest available token length for a position-preserving control. Length changes add records before the evidence, while distance changes move the evidence relative to that suffix. Answers are six hexadecimal characters without a constant prefix, so score the value-bearing answer tokens or the complete answer.

Use the record schema in the [experiment protocol](../docs/experiment-protocol.md). Follow the synthetic pilot with independent held-out subsets from PG-19 and UltraChat. LongBench and NoLiMa are optional extensions. [DeepMind PG-19](https://huggingface.co/datasets/deepmind/pg19) · [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)

Public dataset metadata was verified for PG-19 at `4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b` and UltraChat 200k at `8049631c405ae6576f93f445c6b8166f76f5505a`. Record the exact upstream split and source IDs when extracting subsets.

Place downloaded data in `raw/`, prepared subsets in `processed/`, synthetic prompts in `generated/`, and sensitivity caches in `scores/`. These directories are ignored by Git. Commit preparation code and provenance/split manifests rather than dataset contents.

## Expanded complete-answer validation

Run the following on an allocated compute node, using the Linux environment.
The original pilot stays in place; the expanded manifest includes 20 validation
families (160 rows), with the original train/test seeds unchanged:

```bash
.venv/linux/bin/python -m data.generate_retrieval --offline \
  --validation-families 20 --output-dir data/generated/paired-retrieval-validation20
.venv/linux/bin/python -m analysis.answer_mismatch \
  --data-dir data/generated/paired-retrieval-validation20 \
  --output-dir results/raw/answer-validation/example-run --families 20
```

The scorer refuses an existing output directory. It reads only validation rows
and checks the dataset hash against its manifest. All reference answer tokens
are scored with identical teacher-forced prefixes across conditions; EOS is
excluded. Whole-answer correctness requires every reference token to be the
teacher's argmax at its reference prefix. It is not an EOS-terminated free
response evaluation.

The matched controls change only a value, retaining the record key. Evidence
and nearby irrelevant values have equal token-span lengths and receive the same
novel replacement. All token IDs outside each edited span must remain identical.
The scorer also evaluates recent windows with reset and original position IDs.
It records per-token KL, per-example means, teacher-correct subsets, and paired
family-bootstrap intervals. Output JSON contains no prompt text. Raw row metrics
and final summaries are saved separately so partial runs retain completed work.

For unattended execution, create `logs/` and submit
`sbatch --nodelist=byt5880i0 experiments/answer_validation.sbatch` from the
repository root. The script uses fresh job-specific dataset and result paths.

For shorter elapsed time, `experiments/answer_worker.sh OFFSET` can score five
validation families inside each independent one-GPU Slurm allocation. Offsets
0, 5, 10, and 15 cover the 20-family experiment. Workers preserve their own
provenance and result directories. Merge only completed shards:

```bash
.venv/linux/bin/python -m analysis.merge_answer_runs \
  --run-dirs PATH_TO_SHARD_0 PATH_TO_SHARD_5 PATH_TO_SHARD_10 PATH_TO_SHARD_15 \
  --output-dir results/raw/answer-validation/merged-example --expected-families 20
.venv/linux/bin/python -m analysis.answer_diagnostics \
  --run-dir results/raw/answer-validation/merged-example
```

The merge checks model/source/data hashes, numerical settings, disjoint family
seeds, unique rows, and all eight cells per family, then recomputes aggregate
intervals across all families. The diagnostics report paired length/distance
contrasts and exploratory token-level correlations with draft disagreement.
These correlations are validation analyses, not measured speculative acceptance.
FP32 SDPA is the default scoring backend; short/long checks against eager must
match every checked argmax and have absolute mean KL below `1e-5`. Use
`--attention-backend eager` to retain eager attention explicitly.
