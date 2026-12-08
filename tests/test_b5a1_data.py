"""B5-A1 split, allocation, excerpt and resource-estimation regression tests."""

import numpy as np
import pytest

from data.b5a1_integrity import audit_split, balanced, family_cohort, pg19_overlap
from data.b5a1_resources import fit_nonnegative, shape, workload


def row(group, sample, context=2048, response=128, split="train", start=0):
    return {"sample_id": sample, "group_id": group, "dataset_name": "pg19", "split": split, "source_split": split,
            "context_tokens": context, "response_tokens": response, "prompt": f"prompt {sample}", "reference_response": f"answer {sample}",
            "book_token_start": start, "book_token_boundary": start + context, "book_token_end": start + context + response}


def test_balanced_selection_is_order_independent_and_uses_one_window_per_group():
    rows = [row(str(i), f"{i}-{n}", context=n) for i in range(6) for n in (2048, 4096, 8192)]
    a = balanced(rows, 42, positions=768)
    assert a == balanced(list(reversed(rows)), 42, positions=768)
    assert len(a) == len({r["group_id"] for r in a}) == 6
    assert {n: sum(r["context_tokens"] == n for r in a) for n in (2048, 4096, 8192)} == {2048: 2, 4096: 2, 8192: 2}


def test_retrieval_selection_keeps_complete_families():
    rows = [row(group, sample, response=5) for group, sample in (('a', 'a1'), ('a', 'a2'), ('b', 'b1'), ('b', 'b2'))]
    assert len(family_cohort(rows, 42, target=11)) == 2
    assert len({r["group_id"] for r in family_cohort(rows, 42, target=11)}) == 1


def test_split_audit_rejects_historical_and_reserved_groups():
    parts = {"train": [row("a", "a1")], "validation": [row("b", "b1", split="validation")]}
    audit_split("pg19", parts, set(), set(), {"c"})
    for prior_train, prior_val, reserved in (({"b"}, set(), set()), (set(), {"a"}, set()), (set(), set(), {"b"})):
        with pytest.raises(ValueError, match="Source groups"):
            audit_split("pg19", parts, prior_train, prior_val, reserved)


def test_split_audit_rejects_duplicate_prompts_and_overlapping_book_windows():
    a, b = row("book", "a"), row("book", "b", start=3)
    with pytest.raises(ValueError, match="Overlapping excerpts"):
        audit_split("pg19", {"train": [a, b], "validation": []}, set(), set(), set())
    v = {**row("other", "v", split="validation"), "prompt": a["prompt"]}
    with pytest.raises(ValueError, match="Duplicate prompt"):
        audit_split("pg19", {"train": [a], "validation": [v]}, set(), set(), set())


def test_text_overlap_checks_across_different_books():
    words = " ".join(f"word{i}" for i in range(70))
    train = {**row("a", "a"), "prompt": "Intro. " + words, "reference_response": " ending."}
    valid = {**row("b", "b", split="validation"), "prompt": "FOREWORD: " + words.upper(), "reference_response": " other."}
    assert pg19_overlap([train], [valid]) == [("a", "b")]
    assert pg19_overlap([train], [row("c", "c", split="validation")]) == []


def test_shape_counts_skip_identical_local_prefixes_and_fit_positive_times():
    rows = [row("a", "a", context=512, response=8), row("b", "b", context=1024, response=8)]
    local = workload(shape(rows, local=True))
    assert local == {"forwards": 1, "causal_input_tokens": 519, "causal_attention_pairs": 134940,
                     "projected_supervised_positions": 8}
    features = np.array([[1, 1], [1, 2], [1, 3]])
    weights, rmse = fit_nonnegative(features, np.array([3., 5., 7.]))
    assert weights == pytest.approx([1, 2])
    assert rmse == pytest.approx(0)
