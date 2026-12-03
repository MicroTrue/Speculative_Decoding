import numpy as np
import pytest

pytest.importorskip("scipy")

from analysis.sensitivity_diagnostics import (
    OUTCOMES, bucket, cluster_layout, curves, match_mass, relations, ties_quantiles, weight_diagnostics,
)
from distillation.sensitivity_weights import dependency_weights


def test_quantiles_keep_zero_and_cutoff_ties_together():
    values = np.array([0] * 6 + [1, 1, 2, 3])
    bins, cutoffs = ties_quantiles(values, 5)
    assert bins[:6].tolist() == [1] * 6
    assert bins[6] == bins[7]
    assert cutoffs[:2] == [0, 0]
    assert 2 not in bins


def test_whole_group_bootstrap_and_ratio_use_same_groups():
    data = {key: np.array([1.0, 1, 1, 0]) for key in OUTCOMES}
    layout = cluster_layout(["a", "a", "a", "b"], 100, 42)
    again = cluster_layout(["a", "a", "a", "b"], 100, 42)
    np.testing.assert_array_equal(layout[1], again[1])
    assert layout[1].shape == (100, 2)
    full = bucket(data, np.ones(4, dtype=bool), layout)
    assert full["metrics"]["disagreement"]["token"] == 0.75
    assert full["metrics"]["disagreement"]["balanced"] == 0.5
    assert full["enrichment"]["token_ci95"] == [1, 1]
    top = bucket(data, np.array([True, True, True, False]), layout)
    assert top["enrichment"]["token"] == pytest.approx(4 / 3)
    assert top["enrichment"]["balanced"] == 2
    assert top["enrichment"]["token_ci95"] is None
    assert bucket(data, np.zeros(4, dtype=bool), layout)["metrics"]["disagreement"]["token"] is None


def test_roc_and_average_precision_account_for_ties():
    target = np.array([1, 0, 1, 0])
    score = np.array([0.5, 0.5, 0.8, 0.2])
    result = curves(score, target)
    assert result["auroc"] == pytest.approx(0.875)
    assert result["average_precision"] == pytest.approx(5 / 6)
    tied = curves(np.ones(4), target)
    assert tied["auroc"] == 0.5 and tied["average_precision"] == 0.5
    assert curves(score, np.zeros(4)) is None


def test_rank_relationship_and_matched_extra_mass():
    a = np.array([0.1, 0.2, 0.3, 0.9])
    data = {"kl": a**2, "tv": a, "disagreement": np.array([0, 0, 1, 1]),
            "dataset": np.array(["a", "a", "b", "b"])}
    r = relations(a, data)
    assert r["kl_spearman"] == pytest.approx(1)
    assert r["kl_kendall_tau_b"] == pytest.approx(1)
    assert r["kl_pearson"] < 1
    w, alpha = match_mass(a, 0.8)
    diagnostics = weight_diagnostics(dependency_weights(w, alpha), alpha, data)
    assert diagnostics["extra_mass"] == pytest.approx(0.8)
    assert sum(item["extra_share"] for item in diagnostics["dataset_mass"].values()) == pytest.approx(1)
    assert match_mass(np.zeros(1), 1)[1] == 0
