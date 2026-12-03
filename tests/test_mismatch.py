import math

import torch

from analysis.mismatch import _kl, _mean_std


def test_kl_is_zero_for_identical_logits_and_nonnegative():
    logits = torch.tensor([1.0, -2.0, 0.5])
    other = torch.tensor([-1.0, 2.0, 0.0])
    assert math.isclose(_kl(logits, logits), 0.0, abs_tol=1e-6)
    assert _kl(logits, other) >= 0.0


def test_mean_std_handles_singleton():
    assert _mean_std([3.0]) == {"mean": 3.0, "std": 0.0, "count": 1}
