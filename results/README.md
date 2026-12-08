# Results

[Phase B5-C scientific evaluation](scientific-evaluation-b5c-2026-12-08.md)
compares M0 and all 12 B5 checkpoints on the frozen B5 and historical B4
cohorts, with paired intervals, sensitivity analysis and the B5-D recommendation.

[Phase B5-B scaled comparative distillation](scaled-training-b5b-2026-12-08.md)
records four completed runs, 12 validated checkpoints, portable adapter
packages, training curves, and measured GPU use.

[Phase B5-A3 weighting and training preparation](training-preparation-b5a3-2026-12-05.md)
records the four frozen primary methods, matched three-pass windows,
held-out analysis protocol, and four verified disposable updates.

[Phase B5-A2 teacher supervision and dependency scoring](teacher-supervision-b5a2-2026-12-04.md)
records the verified training cache, scalar validation scores, B4 comparison,
and measured resource use.

[Phase B5-A1 larger-scale dataset preparation](dataset-preparation-b5a1-2026-12-04.md)
records 49,987 train positions, 140 validation source groups, the leakage
audit, generation manifests, and storage estimates for teacher supervision.

[Phase B4-C scientific evaluation](scientific-evaluation-b4c-2026-12-04.md)
compares M0 and all 18 frozen checkpoints on 5,162 held-out positions and
provides paired intervals, research figures, and a Member A integration table.

[Phase B4-B matched-budget distillation](matched-budget-training-b4b-2026-12-04.md)
records six completed runs, 18 validated checkpoints, and the training curves.

[Phase B4-A long-context preparation](long-context-preparation-b4a-2026-12-04.md)
records the 8K training checks, full-pilot budgets, and independent validation cohorts.

[Phase B3-C real-model KD validation](kd-validation-b3c-2026-12-04.md)
records the alpha-zero and resume gates, all weighting smokes, and the B4 budget.

[Phase B3-B LoRA student training infrastructure](lora-training-b3b-2026-12-04.md)
records projection and accumulation checks, the one-update GPU smoke, and checkpoint validation.

[Phase B3-A knowledge distillation foundation](kd-foundation-b3a-2026-12-04.md)
records the exact cache loader, weighted KL, six weight plans, and CPU validation.

[Phase B2-C sensitivity diagnostics](sensitivity-b2c-2026-12-04.md) compares
quintiles, high-sensitivity subsets, nonlinear predictors, and allocation
under matched added weight.

[Phase B2-B teacher supervision](supervision-b2b-2026-12-03.md) records the
training-only normalization fit, weight controls, draft mismatch, and exact
teacher caches for B3.

[Phase B2-A dependency sensitivity](sensitivity-b2a-2026-12-03.md) records the
FP32 historical reproduction and the retrieval, PG-19, and UltraChat pilots.

[Phase B1 dataset preparation](dataset-b1-2026-12-03.md) records the frozen
retrieval, PG-19, and UltraChat profiles, integrity checks, and handoff commands.

[Completed cached systems results](cached-systems-2026-12-03.md): job 41551
passed FP32 correctness and measured actual proposal rejection. M0 did not
produce end-to-end speedup in the small pilot; BF16 output equivalence failed.
This update supersedes the queued statuses in earlier reports.

[G1 runtime validation](g1-runtime-2026-11-27.md) records full-pair FP32 correctness
checks and a BF16 numerical failure. The [validation mismatch pilot](mismatch-pilot-2026-11-27.md)
records full/local teacher and draft disagreement metrics. No trained-checkpoint
or final PG-19/UltraChat performance results are available yet.

[Complete-answer validation](answer-validation-2026-11-27.md) expands the pilot
to 20 validation families and 872 answer tokens, with matched irrelevant-value
controls and paired uncertainty. Its findings support a small M2/M3 KD smoke.

A's [cached systems validation status](cached-systems-status-2026-12-02.md)
records 228 passing tests and nine real-pair FP32 CPU cached checks.
Implementation and evaluation work are described in
[systems evaluation](../docs/systems-evaluation.md) and
[A's task status](../docs/member-a-status.md). The GPU baseline and actual-rejection
analysis are complete; the measured M0 slowdown is reported above.

Commit curated summary tables and artifact references here when experiments are complete. Link each summary to its run configuration, code/model/data revisions, checkpoint ID, and raw output location. Report uncertainty, short-context retention, and training cost alongside long-context improvements.

The tracked `manifests/` directory contains frozen dataset metadata and fit
parameters. The `summaries/` directory contains aggregate statistics, and
published figures are under [docs/figures](../docs/figures/). Use the phase
reproduction commands to prepare the corresponding payloads and raw outputs.
`raw/` and the figure-generation output directory remain local.
