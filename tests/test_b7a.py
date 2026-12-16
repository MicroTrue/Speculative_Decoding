import pytest
import torch

from decoding.cached import speculative_cached, target_cached
from evaluation.b7a_analyze import estimate
from evaluation.b7a_profile import trace
from evaluation.smoke import tiny_models
from test_cached import StatefulTable


@pytest.mark.parametrize("kind,accepted,second", [
    ("target", 4, 2), ("partial", 2, 1), ("reject", 0, 1)])
def test_pending_and_rollback(kind, accepted, second):
    ids = torch.tensor([[1, 5, 3]])
    target, draft = StatefulTable(), StatefulTable(kind)
    row = trace(lambda: speculative_cached(target, draft, ids, 10, 4), ids.device)
    assert row["token_ids"] == target_cached(target, ids, 10).token_ids
    calls = row["calls"]
    assert [c["shape"] for c in calls[:2]] == [[1, 3]] * 2
    verify = [c for c in calls if c["phase"] == "target_verify"]
    draws = [c for c in calls if c["phase"] == "draft_decode"]
    assert len(draws) == row["proposed_tokens"] - 1
    assert len(verify) == len(row["rounds"])
    assert row["rounds"][0]["accepted"] == accepted
    assert row["rounds"][0]["bonus"] == int(accepted == 4)
    assert row["rounds"][0]["correction"] == int(accepted < 4)
    assert [c["after"] for c in calls[6:8]] == [3 + accepted, 3 + min(3, accepted)]
    assert draws[3]["shape"] == [1, second]
    for i, (v, rnd) in enumerate(zip(verify, row["rounds"])):
        assert v["shape"][1] == v["logits"] == rnd["proposed"] + (i > 0)
        assert v["past"] == 3 + rnd["output_offset"] - (i > 0)
    assert row["total_seconds"] == pytest.approx(row["prefill_seconds"] + row["decode_seconds"])


def test_update_trace():
    ids = torch.tensor([[1, 2]])
    target, _ = tiny_models("cpu", torch.float32)
    row = trace(lambda: target_cached(target, ids, 3), ids.device, True)
    assert row["seconds"]["update_target_decode"] > 0
    assert [c["shape"][1] for c in row["calls"]] == [2, 1, 1]


def test_estimates():
    ar = dict(output_tokens=6, decode_seconds=6, prefill_seconds=2, total_seconds=8)
    spec = dict(verification_rounds=2, proposed_tokens=8, accepted_tokens=4,
                decode_seconds=8, prefill_seconds=4, total_seconds=12)
    result = estimate(ar, spec, 4, dict(target_verify=4, draft_decode=2,
                                       target_prefill=2, draft_prefill=2))
    assert result["break_even_committed"] == 4
    assert result["fixed_cost_perfect_ceiling"] == 1.25
    assert result["observed_decode_speedup"] == .75
    assert result["forward_only_estimate"] == 1
    assert result["equal_prefill_speedup"] == .8
