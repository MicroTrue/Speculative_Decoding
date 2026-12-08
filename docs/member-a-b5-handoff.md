# B5 systems evaluation handoff for Member A

Use the B5 adapter exports with your local checkout of the shared evaluator. Start with the original draft (M0), uniform KD (M2), and sensitivity-weighted KD (M3). The same frozen validation prompts apply to every variant.

## Files to copy

- `b5-validation-generation.tar.gz` contains the frozen generation inputs and the `member-a.json` manifest. Copy its `.sha256` file too.
- `M2-pass3.tar.gz` and `M3-pass3.tar.gz` are the first adapters to evaluate. Copy each archive with its `.sha256` file. Each extracts into a directory of the same name with the archive suffix removed.
- `M3-Random-pass3.tar.gz` and `M-Entropy-pass3.tar.gz` add the two B5 controls. Pass-one and pass-two archives are also available for all four trained methods. Use matched passes when comparing methods. Pass three is the primary endpoint and pass one is the early-stopping candidate.

The adapter archives contain `adapter_config.json`, `adapter_model.safetensors`, `handoff.json`, and `export-manifest.json`. The evaluator checks the adapter fingerprint and the base model and tokenizer revisions when loading. The [checkpoint index](https://github.com/MicroTrue/Speculative_Decoding/blob/d30c0f38f8b07facd11c16a07039eddddd75e2c9/results/summaries/b5bc/checkpoint-index.json) gives the expected adapter fingerprints.

| Validation workload | Prompts | Source groups | Maximum new tokens |
| --- | ---: | ---: | ---: |
| Synthetic retrieval | 320 | 40 | 16 |
| PG-19 | 141 | 40 | 128 |
| UltraChat | 60 | 60 | 64 |

## Verify and extract the starter files

Run from the shared repository checkout in Bash. Point `DROP` to the directory holding the archives and checksum files.

```bash
DROP=/path/to/b5-archives
PKG="$PWD/data/processed/b5-member-a"
mkdir -p "$PKG"

(
  set -e
  cd "$DROP"
  sha256sum -c b5-validation-generation.tar.gz.sha256 M2-pass3.tar.gz.sha256 M3-pass3.tar.gz.sha256
  for archive in b5-validation-generation.tar.gz M2-pass3.tar.gz M3-pass3.tar.gz; do
    tar -xzf "$archive" -C "$PKG"
  done
)
```

`PKG/generation/` now holds the three JSONL inputs. `PKG/M2-pass3/` and `PKG/M3-pass3/` are the directories for the evaluator's `--adapter` flag. Verify and extract any optional control archives the same way.

## Run the benchmark

Use the shared evaluator on an allocated CUDA GPU. In the existing environment, install the pinned PEFT and Accelerate dependencies and cache the public target and draft snapshots:

```bash
python -m pip install -r distillation/requirements-training.txt
python -m models.prepare_models --weights both
python -m models.prepare_models --weights both --offline
```

The target and tokenizer are `Qwen/Qwen2.5-3B-Instruct` at `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The draft is `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`. A local model cache and the copied archives are sufficient for benchmarking.

Run M0 without an adapter. Use FP32 SDPA, natural EOS, one warmup, three measured repeats, and draft lengths 1, 4, and 8. The loop keeps the adapter unmerged and uses a fresh output directory for each run.

```bash
export PYTHONUTF8=1
OUT=results/raw/member-a/b5-pass3

(
  set -e
  while read -r workload horizon; do
    for variant in M0 M2-pass3 M3-pass3; do
      adapter=()
      if [[ "$variant" != M0 ]]; then
        adapter=(--adapter "$PKG/$variant")
      fi
      python -m evaluation.benchmark \
        --data "$PKG/generation/$workload.jsonl" --split validation \
        --max-new-tokens "$horizon" --dtype float32 --attention-backend sdpa \
        --warmup 1 --repeats 3 --draft-lengths 1 4 8 "${adapter[@]}" \
        --output-dir "$OUT/$variant-$workload"
    done
  done <<'WORKLOADS'
retrieval 16
pg19 128
ultrachat 64
WORKLOADS
)
```

For an initial compatibility check, add `--limit 1` and use a separate output root. The benchmark verifies exact token equality against the target's greedy output. Keep `summary.json`, `provenance.json`, and `runs.jsonl` for each run. Use these files for actual proposal acceptance, latency, throughput, and speedup.

Join the [B5 teacher-forced alignment table](https://github.com/MicroTrue/Speculative_Decoding/blob/d30c0f38f8b07facd11c16a07039eddddd75e2c9/results/summaries/b5bc/member-a-alignment.csv) by method, training pass, adapter SHA-256 (draft revision for M0), dataset, and context category. The [B5-C report](https://github.com/MicroTrue/Speculative_Decoding/blob/d30c0f38f8b07facd11c16a07039eddddd75e2c9/results/scientific-evaluation-b5c-2026-12-08.md) describes the teacher-forced measurements.
