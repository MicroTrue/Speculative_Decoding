# Handoff from A to B

A owns instrumented decoding, mismatch analysis, and reproducible inference
benchmarks. B owns datasets, sensitivity implementation, losses, training, and
reproducible checkpoints. B can start trainer work while A completes inference
benchmarks; a cached decoder is not a prerequisite for a tiny KD run.

## Available findings and shared inputs

Use the [complete-answer validation report](../results/answer-validation-2026-11-27.md)
and [model pair configuration](../configs/model-pair.json). The pinned target is
Qwen2.5-3B-Instruct and the pinned draft is Qwen2.5-0.5B-Instruct. Tokenizer/chat
compatibility has been verified. Preserve those revisions and the frozen target.

The validated synthetic generator supports paired 1K/2K/4K/8K lengths and an
8K distance sweep. Twenty validation families have full-answer, matched-value-edit,
position, and mismatch diagnostics. A 512-token local window is a provisional
starting setting, not a claim that optimal weighting is known.

Use all valid answer tokens with identical teacher-forced prefixes for the first
retrieval smoke; exclude EOS from that mask. M2 and M3 must use identical masks,
training examples, short/long sampling, initialization, valid token budgets,
optimizer settings, and step counts. M3 with alpha=0 must recover M2 under the
same inputs. Fit clipping/normalization from training scores; choose alpha on
validation data. Do not select settings using held-out test examples.

A's published 88.75% teacher correctness describes complete reference answer
tokens under teacher forcing. The older 87.5% pilot describes first-token accuracy.
Neither figure is an inference speedup or an M2/M3 training result.

## B's next deliverables

1. A tiny LoRA KD smoke with finite loss, a learnable tiny batch, and a saved,
   reloadable adapter. Supply both training and reload commands.
2. Frozen PG-19 and UltraChat evaluation subsets with source revisions, splits,
   book/conversation IDs, tokenizer settings, seed, and token budgets. Split
   books/conversations before extracting windows. Keep the test set untouched
   until configurations and retention criteria are fixed.
3. M2 and M3 checkpoints at matched budgets, with validation metrics and scoring/
   training costs. M1/M4 and extra ablations are lower priority than the core
   target-only/M0/M2/M3 comparison.
4. A random-weight control if budget permits, to test whether sensitivity is
   better than merely allocating uneven training weight.

## Adapter contract

Place each adapter under ignored `checkpoints/` or another project-local ignored
artifact directory. Do not replace base-model weights. Supply:

- `adapter_config.json`: PEFT LoRA, task CAUSAL_LM, public
  `base_model_name_or_path` set to `Qwen/Qwen2.5-0.5B-Instruct`.
- `adapter_model.safetensors`: one standard PEFT adapter weight file.
- `handoff.json`: copy [the handoff template](../configs/adapter-handoff.template.json),
  resolve every required field, and record the weight file's SHA-256.
- Training configuration, environment/package versions including PEFT,
  initialization ID, actual optimizer steps, and validation results.

The evaluator validates base/tokenizer revisions and the adapter hash before
loading it. `evaluation.adapters.load_adapter` supports frozen unmerged PEFT
loading and optional merge-and-unload. The merge choice is recorded because it
can affect latency and numerical results. A merged adapter must not overwrite the
original checkpoint. PEFT is optional in A's current runtime and must be agreed
and installed in the project environment on a compute node before adapter runs.
A real B adapter is still required to validate that integration end to end.

## Evaluation-data contract

Provide JSONL plus a dataset manifest/hash. Each example must have:

- `sample_id`, `split` (`validation` or `test`), and `workload`.
- `prompt`, containing the exact inference prefix.
- `prompt_format`: `raw_text` for continuation prefixes or `chat_formatted` for
  prompts already formatted with the pinned tokenizer. The evaluator encodes
  with `add_special_tokens=False` and does not silently apply another template.
- `pair_id` where examples are paired; source book/conversation identity and
  dataset revision in the manifest. Optional `context_tokens` is verified.
- For retrieval: `reference_answer`, target/measured lengths and distances.

No training examples may enter held-out evaluation. A scores `validation` by
default; final test evaluation must use the locked configuration explicitly.

## Evaluation agreement

The implemented baseline uses batch-one raw greedy generation, the same EOS
policy and output budgets, fresh caches per request, synchronized wall timing,
and separate prefill/decode. All outputs must match the frozen target before
speedups are reported. FP32 is the correctness reference; the previous BF16
mismatch remains a material limitation until the exact evaluation configuration
passes its own checks.

Suggested initial sweep: draft lengths 1/4/8, batch one, 1K–8K contexts, at least
one warmup and three timed repetitions per example. Select the final draft
length on validation data, then fix it before evaluating test data. The default
is a pilot setting; final claims need sufficient sample counts and repeated
measurements. The cached M0/public/retrieval pilot cannot stand in for PG-19 or
UltraChat results.

The concrete short-context regression threshold is not yet jointly agreed.
As a starting proposal, flag >5% worse decode time per token or >2 percentage
points lower agreement/retrieval accuracy than the agreed baseline, with paired
uncertainty. These are proposed review thresholds, not retrospectively tuned
pass/fail criteria. B should review the dataset/retention protocol before final
checkpoint selection.

A will return output-equivalence results, acceptance/proposal counts, rejection
positions, throughput/latency/memory, and short/long breakdowns for each supplied
checkpoint. Supply scoring/training GPU-hours so the report can assess cost.

## Sharing source

The runtime/analysis progress is shared on `feat/g1-runtime-smoke`. B should
fetch that branch to use the implementation; it is not automatically merged
into `main`. Review shared interfaces before merging source changes.
No credentials, session material, environments, weights, raw datasets, or raw
reports belong in the public repository. This document prepares the handoff;
it does not send a message or publish files to B.
