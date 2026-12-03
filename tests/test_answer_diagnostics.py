import pytest

from analysis.answer_diagnostics import correlation, diagnostics


def test_constant_values_have_no_defined_correlation():
    assert correlation([1, 1, 1], [2, 3, 4]) is None
    assert correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


def test_contrasts_pair_cells_within_the_same_family():
    rows = []
    for family, base in (("a", 10.), ("b", 100.)):
        for length, distance in ((1024, 128), (8192, 128), (8192, 4096), (8192, 7168)):
            value = base + (1 if length == 8192 else 0) + (2 if distance != 128 else 0)
            rows.append({"pair_id": family, "target_context_tokens": length,
                         "target_dependency_distance": distance,
                         "answer_token_count": 2,
                         "metrics": {key: value for key in ("draft_teacher_kl", "draft_teacher_token_agreement",
                             "teacher_all_tokens_correct_teacher_forced", "evidence_minus_irrelevant_kl")},
                         "local": {"128_reset": {"per_token_kl": [1., 2.]}},
                         "draft": {"per_token_kl": [2., 4.]},
                         "draft_teacher_token_agree": [True, False]})
    result = diagnostics(rows)
    length = result["paired_contrasts"]["length_8192_minus_1024_near"]["draft_teacher_kl"]
    distance = result["paired_contrasts"]["distance_7168_minus_128_at_8192"]["draft_teacher_kl"]
    assert length["mean"] == 1
    assert length["ci95_family_bootstrap"] == [1, 1]
    assert distance["mean"] == 2
