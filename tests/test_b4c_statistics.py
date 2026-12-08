"""Check B4-C paired cluster accounting and improvement signs."""

import numpy as np

from evaluation.b4c_statistics import Stratum, add_relative, cluster_draws, high_minus_low, improvement
from evaluation.b5_validation import paired_effect


def test_paired_metrics_keep_position_and_source_weighting_distinct():
    group = Stratum({("pg19", "a"): [0, 1, 2], ("pg19", "b"): [3]})
    candidate = np.array([[2, .4, 0, .6, 1]] * 3 + [[0, 0, 1, .9, 1]])
    baseline = np.array([[3, .6, 0, .4, 1]] * 3 + [[3, .6, 0, .4, 1]])
    result = add_relative(group.summarize(improvement(candidate, baseline)), group.summarize(baseline))
    assert result["positions"] == 4 and result["groups"] == 2
    kl = result["metrics"]["kl"]
    assert kl["token_weighted"] == 1.5 and kl["group_balanced"] == 2.0
    assert kl["token_weighted_relative_percent"] == 50.0 and kl["token_ci95"] == [1.0, 3.0]
    assert result["metrics"]["top1"]["token_weighted"] == .25
    empty = Stratum({}).summarize(candidate)
    assert empty["metrics"]["kl"]["token_weighted"] is None


def test_workload_bootstrap_and_joint_quintile_difference():
    groups = [("retrieval", "a"), ("retrieval", "b"), ("pg19", "x")]
    draws = cluster_draws(groups, draws=10)
    np.testing.assert_array_equal(draws, cluster_draws(groups, draws=10))
    np.testing.assert_array_equal(draws[:, 0] + draws[:, 1], [2] * 10)
    np.testing.assert_array_equal(draws[:, 2], [1] * 10)
    raw = np.array([[1.], [2.], [4.], [5.]])
    low = {groups[0]: [0], groups[1]: [1]}
    high = {groups[0]: [2], groups[1]: [3]}
    stats = high_minus_low(raw, low, high)
    assert stats["token_weighted"] == stats["group_balanced"] == 3
    assert stats["token_ci95"] == [3, 3] and stats["valid_bootstrap_draws"] == 2000


def test_b5_relative_interval_reuses_paired_draws_and_handles_zero_control():
    stratum = Stratum({("pg19", "a"): [0, 1, 2], ("pg19", "b"): [3]})
    baseline = np.array([[2, .5, 0, .5, 1]] * 3 + [[4, .75, 0, .25, 1]])
    candidate = baseline.copy()
    candidate[:, 0] *= .5
    candidate[3, 2] = 1
    metrics = paired_effect(stratum, improvement(candidate, baseline), baseline, stratum.summarize(baseline))["metrics"]
    assert metrics["kl"]["token_relative_ci95"] == [50, 50]
    assert metrics["kl"]["group_relative_ci95"] == [50, 50]
    assert metrics["top1"]["token_weighted"] == .25
    assert metrics["top1"]["token_relative_ci95"] is None
    assert metrics["top1"]["token_relative_valid_draws"] == 0
