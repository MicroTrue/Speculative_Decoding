# Member B handoff: Qwen2.5-7B focused M0 test

This handoff records a focused target-scaling test intended to see whether the larger target gives the existing Qwen2.5-0.5B draft enough relative-cost headroom to accelerate speculative decoding. It is a small feasibility result, not a full workload evaluation or a result for a 7B-trained draft.

## What was tested

- Target: `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- Draft: `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775` (original draft; no adapter).
- Hardware and settings: one RTX A6000, FP32, SDPA, batch size one, greedy decoding, draft lengths 1/4/8.
- Prompts: four B7B validation diagnostics at 193, 1,019, 1,263, and 2,048 context tokens. The comparison includes target-only AR and M0 speculative decoding.
- Correctness: all 32 clean measured requests and all profile requests matched the 7B target output exactly.

## Tokenizer and padded-output compatibility

The model configs report `vocab_size=152064` for 7B and `vocab_size=151936` for the draft. The tokenizer files themselves have identical token-to-ID maps, special-token maps, and chat templates, with 151,665 usable IDs. The config-size difference is extra padded output rows.

The diagnostic copy resized the draft output width in memory to 152,064, zeroed its non-token embedding rows, and masked draft logits from ID 151,665 onward to negative infinity. The target's logits were not masked or changed. This allowed the decoder to compare the existing target and draft while preserving the target's own greedy output. The helper implementation is [`draft_vocab_compat.py`](draft_vocab_compat.py).

This compatibility path is experimental. It changes the draft's padded rows only; it does not retrain the draft or change any saved checkpoint. Exact output equality was checked on each measured prompt before the timing results were accepted.

## Result

The full matched-prompt table is in [the focused comparison report](../../../results/reports/qwen2.5-7b-focused-comparison-2026-12-14.md) and [its CSV](../../../results/reports/qwen2.5-7b-focused-measurements-2026-12-14.csv).

On the single 2K PG-19 prompt, 7B M0 measured 1.14–1.20x end-to-end speedup over 7B target-only, versus 0.93–1.01x for 3B M0 on the same prompt. The 1K retrieval prompt was near break-even for the 7B target. UltraChat remained slower at k=4 and k=8. The 7B results are promising for sustained generation, but four prompts cannot support general workload claims.

An 8K prompt exceeded the RTX A6000's 48 GB memory with both models resident in FP32. The OOM attempt was excluded. BF16 was not tested in this 7B run; a prior 3B-pair BF16 run failed exact output equivalence.

## Relevant local raw artifacts

These raw files remain in shared project storage and are intentionally excluded from Git:

- `results/raw/b7b-qwen7b/job-44162/fp32-clean/summary.json`, `runs.jsonl`, and `provenance.json`.
- `results/raw/b7b-qwen7b/job-44162/fp32-profile/summary.json`, `runs.jsonl`, and `provenance.json`.
- `logs/b7b_qwen7b_44162.out` and `.err`; Slurm job 44162 completed with exit code 0.
- `logs/b7b_qwen7b_44157.err` records the excluded 8K OOM attempt.
- The 7B weights and tokenizer metadata are cached locally under `hf_cache/`; they are not part of the repository.

## Suggested next experiment

If we continue with the 7B target, train a small draft against the 7B teacher using the same tokenizer IDs. Compare target-only, M0, uniform KD, and dependency-weighted KD on frozen validation prompts, then reserve separate locked prompts for final evaluation. Start with 1K–2K contexts on the available 48 GB GPU. Test 8K only with a larger-memory GPU or a separately validated memory-efficient setup. Include training and teacher-scoring GPU-hours; the current 7B test only evaluates the untrained original draft.
