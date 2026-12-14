# Focused Qwen2.5-7B speculative decoding comparison

## Setup

This was a focused M0 pilot, not a repeat of the B5 sweep. It compares the original Qwen2.5-0.5B draft with the Qwen2.5-7B-Instruct target against target-only autoregressive decoding. Both target sizes were measured on an RTX A6000 in FP32 with SDPA using the B7B diagnostic prompts and draft lengths 1, 4, and 8.

The tokenizer files were compared directly. The draft and target have identical token ID maps, special tokens, and chat templates (151,665 usable token IDs). Their model configs report padded output dimensions of 151,936 and 152,064. For this diagnostic, the draft was resized in memory to the target output width; its non-token output rows were masked to negative infinity. Target logits were left unchanged. No model checkpoint or adapter was rewritten.

The four prompts were two UltraChat conversations, one 1K retrieval prompt, and one 2K PG-19 prompt. Every one of the 32 measured 7B requests passed exact token equality against the 7B target. A separate per-forward profiling pass also completed. An 8K-context attempt exceeded the A6000's 48 GB memory and was excluded; conclusions below apply only to the four shorter prompts.

## Matched-prompt comparison

The table compares the existing 3B target B7B diagnostic with the 7B run on the same four prompts. Values are averages across prompts within each workload; retrieval and PG-19 have one prompt each, and UltraChat has two. Speedup is target-only time divided by speculative time, so values above 1 are faster. `Accepted/round` is a diagnostic average, not a population estimate.

| Workload | k | 3B end-to-end speedup | 7B end-to-end speedup | 3B decode speedup | 7B decode speedup | 3B accepted / round | 7B accepted / round |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retrieval, 1K | 1 | 0.866 | 0.943 | 0.955 | 1.072 | 1.00 | 1.00 |
| Retrieval, 1K | 4 | 0.903 | 0.992 | 1.103 | 1.363 | 3.00 | 3.00 |
| Retrieval, 1K | 8 | 0.919 | 1.019 | 1.186 | 1.573 | 7.00 | 7.00 |
| PG-19, 2K | 1 | 0.934 | 1.146 | 0.969 | 1.243 | 0.93 | 0.91 |
| PG-19, 2K | 4 | 1.008 | 1.195 | 1.070 | 1.318 | 3.30 | 2.69 |
| PG-19, 2K | 8 | 0.971 | 1.143 | 1.019 | 1.238 | 5.79 | 4.38 |
| UltraChat, 0.2–1.3K | 1 | 0.960 | 1.047 | 0.987 | 1.082 | 0.73 | 0.70 |
| UltraChat, 0.2–1.3K | 4 | 0.781 | 0.865 | 0.783 | 0.862 | 1.98 | 1.55 |
| UltraChat, 0.2–1.3K | 8 | 0.545 | 0.659 | 0.522 | 0.627 | 2.35 | 1.89 |

## Interpretation

- A larger target improved the measured speedup ratio on these matched prompts. The strongest signal is the single 2K PG-19 example: the 7B target measured 1.14–1.20x end-to-end speedup, while the 3B target measured 0.93–1.01x.
- The 1K retrieval example was near break-even at k=4 and slightly faster at k=8 with the 7B target. This is one prompt and does not establish a retrieval workload result.
- UltraChat remained slower at k=4 and k=8 with either target. The 7B target improved the ratio but did not repay speculative overhead on these conversations.
- The 0.5B draft was trained against the 3B target. Its PG-19 acceptance did not improve when paired with the 7B target, so these results isolate target-size scaling only imperfectly. A draft trained against the 7B teacher may accept more proposals, but that remains untested.
- The result supports a larger target as a promising direction for long generation, not as a general speedup claim. The 8K workload could not be tested in FP32 with both models resident on this 48 GB GPU.

## Recommended next step

If the project chooses to pursue the 7B target, keep this tokenizer-compatible padding adapter and train a small draft against the 7B teacher. Start with a bounded PG-19 validation run, include target-only/M0 and draft lengths 1/4/8, and require exact output equality before timing claims. Use a shorter context limit or a larger-memory GPU for any 8K follow-up. Keep the current 3B results as the completed broad-workload comparison.

## Artifacts

- Matched-prompt metric table: [`qwen2.5-7b-focused-measurements-2026-12-14.csv`](qwen2.5-7b-focused-measurements-2026-12-14.csv).
- 7B clean summary and provenance: local ignored `results/raw/b7b-qwen7b/job-44162/fp32-clean/`.
- 7B phase profile and provenance: local ignored `results/raw/b7b-qwen7b/job-44162/fp32-profile/`.
- Job log: local `logs/b7b_qwen7b_44162.out`; job 44162 completed with exit code 0.
- 7B model revision: `a09a35458c702b33eeacc393d103063234e8bc28`.
- The first 8K-context attempt failed from CUDA out of memory; partial rows are excluded from this report.
