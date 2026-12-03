# Results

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

Raw outputs belong in `raw/` or external artifact storage. Generated figures belong in `figures/` until selected for publication. Both directories are ignored by Git; publish selected figures in a dedicated tracked location such as `docs/figures/`.
