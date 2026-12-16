"""CPU invariants and reproducible operation census for the B7-B ablations."""
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

from decoding import cached
from decoding.optimized import decode
from evaluation.smoke import tiny_models
from test_cached import StatefulTable

VARIANTS = ("V0", "V1", "V2", "V3", "V4")
IDS = torch.tensor([[1, 5, 3]])


def check(target, draft, ids, budget, k, eos=None):
    original = ids.clone()
    expected = cached.target_cached(target, ids, budget, eos).token_ids
    results = []
    for v in VARIANTS:
        r = decode(target, draft, ids, budget, k, eos, variant=v)
        assert torch.equal(ids, original)
        assert r.token_ids == expected
        assert r.verification_rounds == len(r.rounds)
        assert r.proposed_tokens == sum(x["proposed"] for x in r.rounds)
        offset = 0
        for x in r.rounds:
            assert x["output_offset"] == offset
            assert 0 <= x["accepted"] <= x["proposed"] <= min(k, budget-offset)
            assert x["correction"] == (x["accepted"] < x["proposed"])
            offset += x["accepted"] + x["correction"] + x["bonus"]
        assert offset + getattr(r, "terminal_tokens", 0) == len(expected)
        assert offset == r.accepted_tokens + r.correction_tokens + r.bonus_tokens
        if v in ("V1", "V2"):
            assert r.rounds == results[0].rounds
        if v == "V4":
            assert r.rounds == results[3].rounds
        results.append(r)
    return results


@pytest.mark.parametrize("kind", ["target", "partial", "reject"])
@pytest.mark.parametrize("k", [1, 4, 8])
@pytest.mark.parametrize("budget", [0, 1, 2, 3, 8, 9, 10, 19])
@pytest.mark.parametrize("eos", [None, [2, 8]])
def test_matrix(kind, k, budget, eos):
    check(StatefulTable(), StatefulTable(kind), IDS, budget, k, eos)


class OneMiss(StatefulTable):
    def __init__(self, index):
        super().__init__()
        self.position = IDS.shape[1] + index

    def forward(self, **kwargs):
        out = super().forward(**kwargs)
        if out.past_key_values.get_seq_length() == self.position:
            out.logits = out.logits.roll(1, -1)
        return out


@pytest.mark.parametrize("k", [1, 4, 8])
def test_every_rejection(k):
    for i in range(k):
        for r in check(StatefulTable(), OneMiss(i), IDS, 22, k):
            assert r.rounds[0]["rejection_index"] == i
            assert r.rounds[0]["correction"] == 1
            assert r.bonus_tokens


def test_eos_paths():
    first, second = cached.target_cached(StatefulTable(), IDS, 2).token_ids
    for r in check(StatefulTable(), StatefulTable(), IDS, 10, 8, first):
        assert r.accepted_tokens == 1 and not r.bonus_tokens
    for r in check(StatefulTable(), OneMiss(0), IDS, 10, 8, (first+1) % 11):
        assert r.correction_tokens and len(r.token_ids) > 1
    for r in check(StatefulTable(), OneMiss(0), IDS, 10, 8, first):
        assert r.token_ids == [first] and r.correction_tokens
    for r in check(StatefulTable(), StatefulTable(), IDS, 10, 1, second):
        assert r.bonus_tokens and len(r.token_ids) == 2


@pytest.mark.parametrize("k", [1, 4, 8])
@pytest.mark.parametrize("seed", [0, 42])
def test_tiny(k, seed):
    torch.manual_seed(seed)
    target, draft = tiny_models("cpu", torch.float32)
    for model in (target, draft):
        model.set_attn_implementation("sdpa")
    check(target, draft, IDS, 14, k, [2])
    check(target, target, IDS, 14, k)


def census(v, kind, budget, eos=None):
    # Count decoder operations only. Model internals (including mock KV cat)
    # and temporary prediction vectors are excluded from prefix allocation totals.
    counts = Counter()
    inside = False
    forward = cached.ForwardProfiler.forward

    def run(self, model, ids, cache=None, count=1, phase="decode"):
        nonlocal inside
        counts[phase] += 1
        counts["inputs"] += ids.shape[1]
        counts["heads"] += count
        inside = True
        result = forward(self, model, ids, cache, count, phase)
        inside = False
        return result

    def wrap(name, original):
        def record(*args, **kwargs):
            out = original(*args, **kwargs)
            if not inside:
                if name == "cat":
                    if out.ndim == 2:
                        counts["prefix_cat"] += 1
                        counts["cat_elements"] += out.numel()
                else:
                    counts[name] += 1
            return out
        return record

    target, draft = StatefulTable(), StatefulTable(kind)
    with ExitStack() as stack:
        stack.enter_context(patch.object(cached.ForwardProfiler, "forward", run))
        for name in ("__int__", "__bool__", "tolist", "new_empty", "new_tensor", "__setitem__"):
            stack.enter_context(patch.object(torch.Tensor, name, wrap(name, getattr(torch.Tensor, name))))
        stack.enter_context(patch.object(torch, "cat", wrap("cat", torch.cat)))
        r = decode(target, draft, IDS, budget, 4, eos, variant=v)
    counts["reads"] = sum(counts[key] for key in ("__int__", "__bool__", "tolist"))
    counts["proposals"] = r.proposed_tokens
    counts["rounds"] = r.verification_rounds
    return counts


@pytest.mark.parametrize("kind,budget,eos", [("target", 14, None), ("target", 14, [99]),
                                             ("reject", 5, None), ("target", 1, None)])
def test_census(kind, budget, eos):
    rows = [census(v, kind, budget, eos) for v in VARIANTS]
    for v, row in zip(VARIANTS, rows):
        print(kind, budget, eos, v, dict(row))
    base, sync, buf, trim, all_on = rows
    assert sync["reads"] < base["reads"]
    assert sync["new_tensor"] == all_on["new_tensor"] == 0
    assert buf["prefix_cat"] == all_on["prefix_cat"] == 0
    assert buf["new_empty"] == 1
    assert base["prefix_cat"] == base["new_tensor"] > 0
    assert base["inputs"] == sync["inputs"] == buf["inputs"]
    assert trim["inputs"] == all_on["inputs"] < base["inputs"]
    if budget == 1:
        assert not trim["draft_prefill"] and not trim["target_verify"]
    if kind == "reject":
        assert trim["target_verify"] == trim["rounds"] - 1
        assert trim["target_tail"] == 1


def test_exact_context_capacity():
    ids = torch.arange(247).remainder(11).view(1, -1)
    check(StatefulTable(), StatefulTable("partial"), ids, 9, 8)
    for v in VARIANTS:
        with pytest.raises(ValueError):
            decode(StatefulTable(), StatefulTable(), ids, 10, variant=v)


def test_benchmark_clean_and_profile():
    from evaluation.b7b_benchmark import run_case, summary

    torch.manual_seed(42)
    target, draft = tiny_models("cpu", torch.float32)
    sample = dict(budget=6, sample_id="tiny", workload="synthetic")
    clean = run_case(target, draft, IDS, sample, False, 2, 0)
    profile = run_case(target, draft, IDS, sample, True, 1, 0)
    assert len(clean) == 32 and len(profile) == 16
    assert all(not r["forward_seconds"] and "calls" not in r for r in clean)
    assert all(r["calls"] and r["forward_seconds"] for r in profile)
    assert all(r["token_ids"] == clean[0]["token_ids"] for r in clean + profile)
    report = summary(clean)
    assert len(report) == 16
    for row in report:
        if row["variant"] == "V0":
            assert row["total_seconds_speedup_vs_V0"] == 1
        if row["variant"] == "AR":
            assert row["decode_seconds_speedup_vs_AR"] == 1
