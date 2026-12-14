# Member A handoff: B5 systems evaluation

This handout reports Member A's completed systems evaluation of the B5 pass-three M2 and M3 adapters. It is intended to be read together with Member B's B5 training, scoring, and teacher-forced alignment results.

## What was evaluated

All 12 primary validation runs completed with exact greedy token equality against the pinned target model:

| Workload | Validation prompts | Output-token budget |
|---|---:|---:|
| Synthetic retrieval | 320 | 16 |
| PG-19 | 141 | 128 |
| UltraChat | 60 | 64 |

The four variants were standalone target-only, the original draft (M0), uniform-KD M2 pass 3, and sensitivity-weighted M3 pass 3. Speculative runs tested draft lengths 1, 4, and 8. All used FP32, SDPA, one warmup, and three measured repeats. Target-only runs loaded no draft. The adapter runs used the adapters unmerged.

## Main findings

- Every primary run passed exact output-equivalence checks. No speedup is reported for an unequal output.
- Speculative decoding was slower end to end than target-only for every workload, trained variant, and tested draft length. The CSV's `speedup_end_to_end` is target-only latency divided by assisted latency, so values below 1 mean a slowdown.
- M3 and M2 had nearly identical systems results. M3 was not consistently faster or more accepting.
- Retrieval had the strongest acceptance after training: M2/M3 acceptance was about 0.92–0.93 at draft length 1 and 0.76–0.77 at length 8. Yet end-to-end speedup stayed near 0.75 at length 1 and 0.76 at length 8.
- On PG-19, M2 and M3 acceptance and speed were almost indistinguishable. At draft length 4, end-to-end speedup was 0.717 for M2 and 0.719 for M3.
- UltraChat favored draft length 1 among the tested speculative settings. At length 8, end-to-end speedup was 0.448 for M2 and 0.442 for M3.
- These measurements do not demonstrate a systems benefit from sensitivity weighting. Interpret them alongside B's held-out teacher-forced alignment and training-cost evidence; do not infer causality from tiny differences in these system metrics.

Confidence intervals in the CSV are the benchmark's paired family-bootstrap 95% intervals. They characterize the observed validation samples, not performance on an untouched test set.

## Files and artifact locations

- `systems-summary.csv` in this directory contains the curated per-workload, per-variant metrics for target-only and draft lengths 1/4/8. It excludes workstation-specific absolute paths.
- Raw benchmark runs, summaries, provenance, and per-request records remain in the local ignored results directory `results/raw/member-a/b5-pass3/`.
- The complete 12-run index from the successful primary job is `results/raw/member-a/b5-pass3/job-43682/summary-index.json`.
- Primary raw summaries are in `results/raw/member-a/b5-pass3/job-43682/{target-only,M0,M2-pass3,M3-pass3}-{retrieval,pg19,ultrachat}/`.
- Retrieval target-only was completed before the continuation in `results/raw/member-a/b5-pass3/job-43662/target-only-retrieval/`.
- The one-example adapter compatibility checks are under `results/raw/member-a/b5-pass3/job-43662/compat/`.
- The Slurm logs are `logs/b5_cont_43682.out` and `logs/b5_cont_43682.err`. Job 43682 completed with exit code 0.

The raw results are not committed here: the project handoff guidance keeps raw reports, prompts, weights, and datasets outside the public repository. The tracked CSV is the portable result table; retain the raw artifacts in the local project storage for audit and reproduction.

## Interpretation and next decisions

1. Compare this systems table with B's teacher-forced M2/M3 alignment, validation quality, and scoring/training GPU-hour records.
2. Decide jointly whether the small M3/M2 differences are meaningful. The current systems results alone support no claim that M3 improves decoding speed.
3. Decide whether to run the supplied random-weight and entropy-weight controls through the full systems benchmark. They were not part of the 12 primary runs.
4. Lock draft length, precision, regression criteria, and checkpoint selection using validation evidence only.
5. For final held-out claims, prepare separate frozen test prompts and manifests. The B5 generation inputs evaluated here are validation data.
6. Combine the systems findings with B's training and sensitivity findings in the final report, retaining the measured slowdowns and other negative results.

## Reproduction context

- Repository source commit: `0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d` (`Complete Stage 3 knowledge distillation validation`).
- Target: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Draft: `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- Primary runs used one NVIDIA RTX 5880 Ada Generation GPU on `byt5880i0`.
- The separate PG-19 attempt on an RTX 4090 failed with CUDA out of memory; the successful primary PG-19 run is the completed run on the RTX 5880 Ada.
- The additional UltraChat run on an RTX 4090 is not used in the curated comparison because it ran concurrently with another GPU job and produced timing conditions that differed from the primary series.

The benchmark's full provenance records model/data hashes, library versions, GPU, source hashes, settings, and Slurm job ID. See the raw paths above in the local project workspace.
