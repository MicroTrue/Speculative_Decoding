import json

import pytest

from analysis.merge_answer_runs import COMPATIBILITY_FIELDS, merge_runs


def make_shard(directory, seed, source_hash="same"):
    directory.mkdir()
    report = {field: None for field in COMPATIBILITY_FIELDS}
    report.update({"source_sha256": source_hash, "dataset": {"cells": [[1024, 128], [8192, 128]]},
                   "selected_seeds": [seed], "rows": 2, "scoring_elapsed_seconds": 1,
                   "peak_allocated_bytes": 1, "job_id": str(seed), "attention_backend_checks": []})
    rows = [{"sample_id": f"{seed}-{length}", "pair_id": str(seed), "seed": seed,
             "target_context_tokens": length, "target_dependency_distance": 128,
             "answer_token_count": 2,
             "metrics": {"teacher_all_tokens_correct_teacher_forced": 1., "draft_teacher_kl": float(seed)}}
            for length in (1024, 8192)]
    (directory / "summary.json").write_text(json.dumps(report))
    (directory / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return directory


def test_merge_preserves_family_count_and_recomputes_summary(tmp_path):
    a = make_shard(tmp_path / "a", 1)
    b = make_shard(tmp_path / "b", 3)
    result = merge_runs([a, b], tmp_path / "merged", expected_families=2)
    assert result["rows"] == 4
    assert result["answer_tokens"] == 8
    assert result["summary"]["all_examples"]["draft_teacher_kl"]["mean"] == 2
    assert result["summary"]["all_examples"]["draft_teacher_kl"]["families"] == 2


def test_merge_rejects_overlapping_families_and_mismatched_sources(tmp_path):
    a = make_shard(tmp_path / "a", 1)
    b = make_shard(tmp_path / "b", 1)
    with pytest.raises(ValueError, match="overlap"):
        merge_runs([a, b], tmp_path / "bad", expected_families=2)
    c = make_shard(tmp_path / "c", 3, source_hash="different")
    with pytest.raises(ValueError, match="provenance"):
        merge_runs([a, c], tmp_path / "bad", expected_families=2)


def test_merge_rejects_incomplete_paired_family(tmp_path):
    a = make_shard(tmp_path / "a", 1)
    path = a / "rows.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        merge_runs([a], tmp_path / "bad", expected_families=1)
