# B5 artifacts

This directory contains the aggregate B5-B/C tables, the checkpoint index, the Member A alignment table, and GPU resource measurements. The [figures and plotting data](../../../docs/figures/b5bc/) accompany the [training](../../scaled-training-b5b-2026-12-08.md) and [scientific evaluation](../../scientific-evaluation-b5c-2026-12-08.md) reports.

Use the [Member A handoff README](../../../docs/member-a-b5-handoff.md) with the exported archives.

The research server stores the production checkpoints, complete scoring records, and validation logs under `/storage/spec_dec/b5b-comparative-2026-12-08/`. The verified publication bundle at that location contains the portable adapter archives and their SHA-256 checksums, the separate B5 generation bundle, and the raw score files. The local workspace copy is under `results/raw/b5bc/`. The [checkpoint index](checkpoint-index.json) gives the twelve checkpoint paths and verified fingerprints.

The frozen B5 plan lives at `/storage/spec_dec/b5a3-preparation-2026-12-04/plan/`. Copy its cohort, initialization, and weight-array artifacts into `configs/b5/training/` and verify them against the [plan checksums](../../../configs/b5/training/SHA256SUMS). The verified training cache is at `/storage/spec_dec/b5a2-supervision-2026-12-04/` and the frozen B5 dataset is at `/storage/spec_dec/b5a1-dataset-2026-12-04/frozen/`. For the B4 full-pilot cohort, use the frozen `plan/cohort.json` from the B4-B run at `/storage/spec_dec/b4b-full-pilot-2026-12-04/` and verify its hash against the [B4 experiment configuration](../../../configs/b4/full-pilot/experiments.json).
