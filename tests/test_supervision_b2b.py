import numpy as np
import pytest
import torch

from analysis.score_draft_mismatch import mismatch
from analysis.supervision_report import group_correlation, residuals
from data.dataset_manifest import sha256
from distillation.sensitivity_weights import (
    dependency_weights, effective_sample_size, fit_statistics, normalize, permutation_index,
)
from distillation.supervision_cache import (
    FORMAT, SCHEMA, atomic_json, inspect_shards, iter_cache, prepare_cache, publish_shard, shard_path,
)
from distillation.supervision_sources import validate_alignment


def fit_rows():
    return [
        {"split": "train", "dataset": "retrieval", "positions": list(range(5)),
         "context_category": 1024, "dependency_distance": 128, "sensitivity": [0, 1, 2, 3, 100]},
        {"split": "train", "dataset": "ultrachat", "positions": list(range(5)),
         "context_category": [128, 512], "dependency_distance": None, "sensitivity": [0, 0, 0, 0, 1e-8]},
    ]


def test_fitting_normalization_and_applying_to_future_examples():
    rows = fit_rows()
    for split in ("validation", "test"):
        with pytest.raises(ValueError, match="only be fitted"):
            fit_statistics([rows[0], {**rows[1], "split": split}])
    stats = fit_statistics(rows)
    assert stats == fit_statistics(rows)
    assert stats["groups"]["retrieval"]["raw"]["p95"] == pytest.approx(80.6)
    assert stats["groups"]["ultrachat"]["degenerate"]
    raw = np.array([0, 1, 200, 1e-8, 20])
    labels = np.array(["retrieval"] * 3 + ["ultrachat"] * 2)
    v, clipped = normalize(raw, labels, stats, "dataset", "linear", 95)
    np.testing.assert_allclose(v, [0, 1 / 80.6, 1, 0, 0])
    np.testing.assert_array_equal(clipped, [False, False, True, False, False])
    global_v, _ = normalize(raw, labels, stats, "global", "linear", 95)
    log_v, _ = normalize(raw, labels, stats, "global", "log1p", 95)
    assert global_v[4] > 0 and log_v[1] > global_v[1]
    assert log_v[0] == 0 and log_v[2] == 1
    with pytest.raises(ValueError, match="No training normalization"):
        normalize([1], ["unknown"], stats, "dataset", "linear", 95)


def test_weights_effective_sample_size_and_control():
    sensitivity = np.linspace(0, 1, 24)
    np.testing.assert_array_equal(dependency_weights(sensitivity, 0), np.ones_like(sensitivity))
    w = dependency_weights(sensitivity, 4)
    assert w[0] == 1 and w[-1] == 5 and np.all(np.diff(w) > 0) and np.isfinite(w).all()
    for alpha in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            dependency_weights(sensitivity, alpha)
    assert effective_sample_size([1, 1]) == 2
    assert effective_sample_size([1, 3]) == pytest.approx(1.6)
    labels = np.repeat(["pg19", "retrieval"], 12)
    lengths = np.tile(np.repeat(["2K", "4K"], 6), 2)
    order = permutation_index(labels, lengths, 42)
    np.testing.assert_array_equal(order, permutation_index(labels, lengths, 42))
    np.testing.assert_array_equal(labels[order], labels)
    np.testing.assert_array_equal(lengths[order], lengths)
    np.testing.assert_array_equal(np.sort(w[order]), np.sort(w))
    assert np.any(order != np.arange(len(order)))


def cache_fixture():
    row = {"number": 0, "dataset": "retrieval", "sample_id": "a", "context_tokens": 8,
           "positions": [8, 9], "reference_ids": [1, 2], "sensitivity": [0.0, 2.0]}
    identity = {"model": {"revision": "pinned"}, "vocabulary_size": 3}
    spec = {"schema_version": SCHEMA, "representation": FORMAT, "score_configuration": identity,
            "dataset_sources": [{"dataset_manifest_sha256": "fixture"}], "examples": [row]}
    logp = np.log(np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]], dtype=np.float32))
    return spec, identity, row, logp


def test_cache_exact_reload_and_mismatch_rejection(tmp_path):
    spec, identity, row, logp = cache_fixture()
    cache = tmp_path / "cache"
    prepare_cache(cache, spec)
    item = publish_shard(cache, row, logp, {})
    atomic_json(cache / "manifest.json", {"spec_sha256": sha256(cache / "spec.json"), "shards": [item]})
    reloaded_row, values = next(iter_cache(cache, identity, {"fixture"}))
    assert reloaded_row == row and isinstance(values, np.memmap) and not values.flags.writeable
    np.testing.assert_array_equal(values, logp)
    del values
    with pytest.raises(ValueError, match="Incompatible"):
        next(iter_cache(cache, identity, {"changed"}))
    with pytest.raises(ValueError, match="Incompatible"):
        next(iter_cache(cache, {**identity, "model": {"revision": "new"}}, {"fixture"}))
    with (shard_path(cache, 0) / "logp.npy").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="corrupted"):
        next(iter_cache(cache, identity, {"fixture"}))


def test_interruption_recovery_and_duplicate_positions(tmp_path):
    spec, identity, row, logp = cache_fixture()
    cache = tmp_path / "cache"
    prepare_cache(cache, spec)
    with pytest.raises(FileExistsError):
        prepare_cache(cache, spec)
    prepare_cache(cache, spec, resume=True)
    with pytest.raises(ValueError, match="original"):
        prepare_cache(cache, {**spec, "score_configuration": {**identity, "vocabulary_size": 4}}, resume=True)
    with pytest.raises(ValueError, match="no completion"):
        next(iter_cache(cache, identity, {"fixture"}))
    broken = shard_path(cache, 0)
    broken.mkdir()
    (broken / "logp.npy").write_bytes(b"partial")
    (cache / "shards" / ".pending-previous").mkdir()
    with pytest.raises(ValueError, match="Incomplete"):
        inspect_shards(cache, spec)
    assert inspect_shards(cache, spec, repair=True) == ({}, [0])
    assert len(list((cache / "shards").glob(".incomplete-*"))) == 1
    publish_shard(cache, row, logp, {})
    complete, missing = inspect_shards(cache, spec)
    assert list(complete) == [0] and not missing
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_cache(tmp_path / "duplicate", {**spec, "examples": [row, {**row, "number": 1}]})
    with pytest.raises(ValueError, match="malformed"):
        prepare_cache(tmp_path / "position", {**spec, "examples": [{**row, "positions": [8, 8]}]})


def test_mismatch_direction_and_alignment_with_frozen_rows():
    full = torch.tensor([[0.8, 0.2], [0.3, 0.7]]).log()
    draft = torch.tensor([[0.5, 0.5], [0.9, 0.1]]).log()
    result = mismatch(full, draft, (0, 1))
    np.testing.assert_allclose(result["draft_kl"], [0.8 * np.log(1.6) + 0.2 * np.log(0.4),
                                                  0.3 * np.log(1 / 3) + 0.7 * np.log(7)], rtol=1e-6)
    assert result["draft_tv"] == pytest.approx([0.3, 0.6])
    assert result["draft_top1_agreement"] == [True, False]
    assert result["draft_probability_at_teacher_argmax"] == pytest.approx([0.5, 0.1])
    source = {"sample_id": "a", "split": "train", "group_id": "g", "dataset_name": "retrieval",
              "context_tokens": 8, "supervision_start": 8, "supervision_end": 10,
              "response_token_ids": [0, 1]}
    row = {"sample_id": "a", "split": "train", "group_id": "g", "dataset": "retrieval",
           "context_tokens": 8, "target_dependency_distance": None, "prediction_positions": [8, 9],
           "reference_token_ids": [0, 1], "teacher_entropy": [1.0, 1.0], "teacher_argmax": [0, 1],
           "teacher_reference_probability": [0.8, 0.7],
           "local": {"512_preserved": {"kl": [0.0, 1.0], "identical_input": False}}}
    validate_alignment(source, row, "512_preserved", 2)
    with pytest.raises(ValueError, match="misaligned"):
        validate_alignment(source, {**row, "prediction_positions": [9, 10]}, "512_preserved", 2)


def test_cluster_bootstrap_and_entropy_adjustment():
    x = np.arange(6, dtype=float)
    result = group_correlation(x, -x, ["a"] * 3 + ["b"] * 3)
    assert result["r"] == pytest.approx(-1)
    assert result["groups"] == 2 and result["ci95"] == pytest.approx([-1, -1])
    assert group_correlation(x, np.ones_like(x), ["a"] * 6)["r"] is None
    entropy = x ** 2
    y = 2 + np.log1p(x) + 3 * entropy
    np.testing.assert_allclose(residuals(y, x, entropy, np.array(["d"] * 6)), 0, atol=1e-12)
