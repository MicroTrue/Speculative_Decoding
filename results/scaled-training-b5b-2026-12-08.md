# B5-B · Scaled comparative distillation

M2, M3, M3-Random and M-Entropy completed three continuous passes. All 12 pass checkpoints passed exposure, provenance and base-preservation checks and reloaded all 192 adapter tensors exactly through Member A's loader. M0 is the original draft.

The frozen training order matched **108 / 216 / 324** updates, **4,990,412 / 9,980,824 / 14,971,236** causal input tokens and **49,987 / 99,974 / 149,961** supervised positions per method. The trainer validated the first pass at update 108 before starting update 109. Seed 42, common LoRA initialization, FP32, AdamW and the weight arrays match the [B5-A3 freeze](training-preparation-b5a3-2026-12-05.md).

| Method | Pass | Unweighted KL | Weighted KL | Weight denominator | Gradient norm median / max | Window minutes | Allocated / reserved GiB | Input tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 1 | 0.51794 | 0.51794 | 49987.00 | 1.0804 / 5.4498 | 24.80 | 18.58 / 26.09 | 3353 |
| M2 | 2 | 0.47020 | 0.47020 | 49987.00 | 0.8684 / 2.2819 | 22.42 | 18.58 / 26.09 | 3710 |
| M2 | 3 | 0.43201 | 0.43201 | 49987.00 | 0.8545 / 2.2177 | 22.55 | 18.59 / 26.09 | 3688 |
| M3 | 1 | 0.51776 | 0.51750 | 53806.47 | 1.1427 / 8.5321 | 24.80 | 18.58 / 27.84 | 3353 |
| M3 | 2 | 0.47210 | 0.46691 | 53806.47 | 0.9347 / 3.3687 | 22.51 | 18.58 / 27.84 | 3694 |
| M3 | 3 | 0.43541 | 0.42930 | 53806.47 | 0.9201 / 3.3831 | 22.68 | 18.59 / 27.84 | 3667 |
| M3-Random | 1 | 0.51790 | 0.50638 | 53806.47 | 1.1682 / 7.4046 | 22.47 | 18.58 / 26.09 | 3702 |
| M3-Random | 2 | 0.47187 | 0.45836 | 53806.47 | 0.8648 / 2.2341 | 22.48 | 18.58 / 26.09 | 3700 |
| M3-Random | 3 | 0.43469 | 0.42167 | 53806.47 | 0.8581 / 2.7499 | 22.38 | 18.59 / 26.09 | 3716 |
| M-Entropy | 1 | 0.51799 | 0.53539 | 53806.47 | 1.0969 / 4.9410 | 22.63 | 18.58 / 27.84 | 3675 |
| M-Entropy | 2 | 0.46999 | 0.48759 | 53806.47 | 0.8806 / 2.2745 | 22.61 | 18.58 / 27.84 | 3679 |
| M-Entropy | 3 | 0.43158 | 0.44889 | 53806.47 | 0.8640 / 2.2652 | 22.55 | 18.59 / 27.84 | 3688 |

KL is in nats and pooled over each pass by the corresponding weight or position denominator. Gradient norms are pre-clip. The memory columns show each process's high-water marks through that pass. The four runs used **4.582 GPU-hours** inside optimizer windows and **4.597 GPU-hours** from process start to exit, including startup and checkpoint audits. The validated training checkpoints total **299.97 MiB**. The two workers used physical UUIDs `GPU-dfb2449a-9eff-e868-3597-2c448c9a8e48` and `GPU-c62a3b14-42bb-3c9b-c2b2-3374726b1a02`.

The checkpoint index includes content hashes, exact pass budgets, checkpoint sizes and validated adapter fingerprints. Member A's packages contain adapter weights, the adapter configuration, handoff metadata, and checksums. [Checkpoint index](summaries/b5bc/checkpoint-index.json) · [Adapter and generation artifacts](summaries/b5bc/README.md) · [Training curves and data](../docs/figures/b5bc/) · [Per-update CSV](summaries/b5bc/training-updates.csv)

The research server CPU suite reported **284 passed in 13.58s**. [Archived run artifacts](summaries/b5bc/README.md)

## Reproduction

Use the [B5-A3 environment and pinned cache](training-preparation-b5a3-2026-12-05.md). Use the two-worker launch in that report with a fresh run directory and both physical UUIDs. The individual training command is `CUDA_VISIBLE_DEVICES="$GPU" python -Bu -m distillation.b5a3_training train --plan configs/b5/training --supervision-root "$SUP" --gpu-uuid "$GPU" --method "$METHOD" --source-commit "$SOURCE_COMMIT" --output "$RUN/$METHOD"`.

Run `bash experiments/b5bc_evaluate.sh "$RUN" "$SUP" "$GPU0" "$GPU1"` from the same checkout for export, scoring and reduction. Run `python -m evaluation.b5_report --root "$RUN" --output "$OUTPUT"` to regenerate reports and figures. The source base commit is `0009d7c73c23dffe9dc21c1e6cdbd2d0077aa97d`.
