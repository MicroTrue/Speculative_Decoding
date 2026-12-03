import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.dataset_manifest import sha256
from distillation import kd_data
from distillation.kd_objective import forward_kl_per_token, kd_objective
from distillation.kd_weights import WeightConfig, fit_feature, freeze_weights
from distillation.sensitivity_weights import fit_statistics
from distillation.supervision_cache import FORMAT, SCHEMA, atomic_json, prepare_cache, publish_shard, shard_path
from distillation.supervision_sources import write_json


def test_forward_kl_direction_precision_and_gradients():
    teacher = torch.tensor([[0.8, 0.2]]).log().requires_grad_()
    student = torch.zeros((1, 2), dtype=torch.bfloat16, requires_grad=True)
    observed = forward_kl_per_token(student, teacher)
    assert observed.dtype == torch.float32
    assert observed.item() == pytest.approx(0.8 * math.log(1.6) + 0.2 * math.log(0.4))
    reverse = forward_kl_per_token(teacher.detach(), torch.tensor([[0.5, 0.5]]).log())
    assert abs(observed.item() - reverse.item()) > 0.02
    assert abs(forward_kl_per_token(teacher, teacher).item()) < 1e-7
    observed.sum().backward()
    assert teacher.grad is None
    torch.testing.assert_close(student.grad.float(), torch.tensor([[-0.3, 0.3]]), atol=0.002, rtol=0)


def test_weighted_reductions_masks_and_reference():
    teacher = torch.tensor([[[0.75, 0.25], [0.4, 0.6], [0.5, 0.5]]]).log()
    student = torch.tensor([[[0.0, 1.0], [2.0, 0.0], [100., -100.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    weight = torch.tensor([[1.5, 3., float("nan")]], requires_grad=True)
    result = kd_objective(student, teacher, weight, mask)
    direct = (teacher[mask].exp() * (teacher[mask] - student[mask].log_softmax(-1))).sum(-1)
    torch.testing.assert_close(result.per_token, direct)
    torch.testing.assert_close(result.weighted_numerator, (direct * weight[mask]).sum())
    assert result.weight_denominator.item() == 4.5 and result.supervised_token_count == 2
    torch.testing.assert_close(result.unweighted_numerator, direct.sum())
    torch.testing.assert_close(result.weighted_loss, kd_objective(student, teacher, weight * 0.1, mask).weighted_loss)
    torch.testing.assert_close(kd_objective(student, teacher, torch.ones_like(weight), mask).weighted_loss,
                               kd_objective(student, teacher, supervision_mask=mask).uniform_loss)
    result.weighted_loss.backward()
    assert weight.grad is None and torch.all(student.grad[0, 2] == 0)
    for bad in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="weights"):
            kd_objective(student, teacher, torch.tensor([[bad, 1., 1.]]), mask)
    with pytest.raises(ValueError, match="positive total"):
        kd_objective(student, teacher, torch.zeros((1, 3)), mask)
    with pytest.raises(ValueError, match="at least one"):
        kd_objective(student, teacher, supervision_mask=torch.zeros_like(mask))


def test_reduction_sums_reproduce_full_accumulated_gradient():
    teacher = torch.tensor([[0.8, 0.2], [0.4, 0.6], [0.3, 0.7]]).log()
    weights = torch.tensor([1.0, 3.0, 2.0])
    logits = torch.tensor([[0.3, 0.8], [0.4, -0.2], [0.6, -0.4]], requires_grad=True)
    full = kd_objective(logits, teacher, weights)
    microbatches = [
        kd_objective(logits[:1], teacher[:1], weights[:1]),
        kd_objective(logits[1:], teacher[1:], weights[1:]),
    ]
    aggregate = sum(m.weighted_numerator for m in microbatches) / sum(m.weight_denominator for m in microbatches)
    expected = torch.autograd.grad(full.weighted_loss, logits, retain_graph=True)[0]
    torch.testing.assert_close(aggregate, full.weighted_loss)
    torch.testing.assert_close(torch.autograd.grad(aggregate, logits)[0], expected)


def weight_inputs():
    index = [
        {"split": "train", "dataset": "retrieval", "context_category": 1024, "dependency_distance": 128,
         "positions": [4, 5], "teacher_entropy": [0., 2.], "draft_kl": [0., 2.]},
        {"split": "train", "dataset": "pg19", "context_category": 2048, "dependency_distance": None,
         "positions": [4, 5], "teacher_entropy": [0.5, 4.], "draft_kl": [1., 0.]},
    ]
    return index, np.array([0., .5, 1., .2]), np.array(["retrieval"] * 2 + ["pg19"] * 2), np.array([1024] * 2 + [2048] * 2)


def test_weight_families_and_matched_added_mass():
    index, sensitivity, datasets, contexts = weight_inputs()
    permutation = np.array([1, 0, 3, 2])
    mismatch = np.array([0., 2., 1., 0.])
    fit = fit_feature(index, "draft_kl")
    extras = {"permutation": permutation, "mismatch": mismatch, "mismatch_fit": fit}
    for mechanism in ("M3", "M3-Random", "M4", "M5", "M-Entropy"):
        config = WeightConfig(mechanism, match_added_mass=True)
        plan = freeze_weights(config, index, sensitivity, datasets, contexts, **extras)
        assert plan.statistics["added_weight"] == pytest.approx(sensitivity.sum())
        assert not plan.values.flags.writeable
        np.testing.assert_array_equal(
            plan.values, freeze_weights(config, index, sensitivity, datasets, contexts, **extras).values,
        )
        assert sum(x["total_share"] for x in plan.statistics["dataset_allocation"].values()) == pytest.approx(1)
    base = freeze_weights(WeightConfig(), index, sensitivity, datasets, contexts)
    off = freeze_weights(WeightConfig("M3", alpha=0), index, sensitivity, datasets, contexts)
    np.testing.assert_array_equal(base.values, off.values)
    shuffled = freeze_weights(WeightConfig("M3-Random"), index, sensitivity, datasets, contexts, **extras)
    np.testing.assert_array_equal(np.sort(shuffled.values), np.sort(1 + sensitivity))
    with pytest.raises(ValueError, match="permutation"):
        freeze_weights(WeightConfig("M3-Random"), index, sensitivity, datasets, contexts,
                       permutation=np.array([2, 1, 0, 3]))
    with pytest.raises(ValueError, match="frozen-draft"):
        freeze_weights(WeightConfig("M4"), index, sensitivity, datasets, contexts)
    bad = [{**index[0], "split": "validation"}, index[1]]
    with pytest.raises(ValueError, match="training cohort"):
        freeze_weights(WeightConfig("M-Entropy"), bad, sensitivity, datasets, contexts)
    with pytest.raises(ValueError, match="only be fitted"):
        fit_feature(bad, "teacher_entropy")
    with pytest.raises(ValueError, match="positive added mass"):
        freeze_weights(WeightConfig("M4", match_added_mass=True), index, sensitivity, datasets, contexts,
                       mismatch=np.zeros(4), mismatch_fit=fit)


@pytest.fixture
def small_cache(tmp_path, monkeypatch):
    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [ord(c) - 96 for c in text]

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    write_json(snapshot / "config.json", {"vocab_size": 7})
    target = {"id": "tiny-target", "revision": "target-revision"}
    identity = {"model": target, "tokenizer": target, "vocabulary_size": 7}
    sources = [{"split": "train", "dataset_manifest_sha256": "fixture-hash"}]
    examples = []
    for i, (prompt, reference) in enumerate((("ab", "cde"), ("abcde", "f"))):
        token_ids = Tokenizer().encode(reference)
        group = f"group-{i}"
        name = f"sample-{i}"
        source = {"prompt": prompt, "reference_response": reference, "response_token_ids": token_ids,
                  "sample_id": name, "split": "train", "pair_id": group, "group_id": group,
                  "context_tokens": len(prompt), "dataset_name": "retrieval",
                  "supervision_start": len(prompt), "supervision_end": len(prompt) + len(reference)}
        index = {"sample_id": name, "group_id": group, "dataset": "retrieval", "split": "train",
                 "context_tokens": len(prompt), "context_category": len(prompt), "dependency_distance": None,
                 "positions": list(range(source["supervision_start"], source["supervision_end"])),
                 "reference_ids": token_ids, "sensitivity": [0.2] * len(reference),
                 "teacher_entropy": [0.5] * len(reference), "dataset_manifest_sha256": "fixture-hash"}
        examples.append(SimpleNamespace(source=source, index=lambda index=index: index))
    records = [{"number": i, **example.index()} for i, example in enumerate(examples)]
    root = tmp_path / "cache"
    spec = {"schema_version": SCHEMA, "representation": FORMAT, "score_configuration": identity,
            "dataset_sources": sources, "examples": records}
    prepare_cache(root, spec)
    shards = [publish_shard(root, row, np.full((len(row["positions"]), 7), -np.log(7), dtype=np.float32), {})
              for row in records]
    atomic_json(root / "manifest.json", {"spec_sha256": sha256(root / "spec.json"), "shards": shards, "positions": 4})
    fit_path = tmp_path / "normalization.json"
    write_json(fit_path, {"schema_version": 1, "fit_split": "train", "training_sources": sources,
                          "score_configuration": identity, **fit_statistics([example.index() for example in examples])})
    monkeypatch.setattr(kd_data, "load_sources", lambda *_: (identity, sources, examples))
    monkeypatch.setattr(kd_data, "prepare_models", lambda **_: (Tokenizer(), {"target": target}))
    monkeypatch.setattr(kd_data, "snapshot_path", lambda _: snapshot)
    return root, fit_path, sources, examples, identity


def test_cache_dataset_batches_padded_causal_positions(small_cache):
    root, fit, *_ = small_cache
    cohort = kd_data.CachedKDCohort(root, [], fit)
    dataset = cohort.dataset(WeightConfig("M3", alpha=0.5))
    first = dataset[0]
    assert first.input_ids == (1, 2, 3, 4) and first.attention_mask == (1, 1, 1, 1)
    assert first.positions == (2, 3, 4) and first.reference_ids == (3, 4, 5)
    assert isinstance(first.teacher_logp, np.memmap) and not first.teacher_logp.flags.writeable
    batch = dataset.collate([first, dataset[1]])
    assert batch.attention_mask.tolist() == [[True] * 4 + [False], [True] * 5]
    assert batch.supervision_mask.tolist() == [[False, True, True, True, False], [False] * 4 + [True]]
    assert batch.logit_positions.tolist() == [1, 2, 3, 4]
    assert batch.reference_ids.tolist() == [3, 4, 5, 6]
    assert batch.weights.tolist() == [1.5] * 4 and batch.draft_kl is None
    torch.testing.assert_close(batch.teacher_logp[:3], torch.from_numpy(first.teacher_logp.copy()))
    logits = torch.arange(70).reshape(2, 5, 7)
    torch.testing.assert_close(batch.select_student_logits(logits), logits[[0, 0, 0, 1], [1, 2, 3, 4]])


def test_cache_dataset_rejects_corruption_and_changed_inputs(small_cache):
    root, fit, sources, examples, identity = small_cache
    cohort = kd_data.CachedKDCohort(root, [], fit)
    with pytest.raises(ValueError, match="permutation"):
        cohort.dataset(WeightConfig("M3-Random"))
    for method in ("M4", "M5"):
        with pytest.raises(ValueError, match="frozen-draft KL"):
            cohort.dataset(WeightConfig(method))
    examples[0].source["response_token_ids"] = [5, 4, 3]
    with pytest.raises(ValueError, match="boundary"):
        cohort.dataset()[0]
    examples[0].source["response_token_ids"] = [3, 4, 5]
    shard = shard_path(root, 0) / "logp.npy"
    with shard.open("ab") as handle:
        handle.write(b"damaged")
    with pytest.raises(ValueError, match="corrupted"):
        cohort.dataset()[0]
    shard.unlink()
    with pytest.raises(ValueError, match="corrupted"):
        cohort.dataset()[0]
    sources[0]["dataset_manifest_sha256"] = "changed"
    with pytest.raises(ValueError, match="dataset manifest"):
        kd_data.CachedKDCohort(root, [], fit)
    sources[0]["dataset_manifest_sha256"] = "fixture-hash"
    identity["model"] = {"id": "tiny-target", "revision": "changed"}
    with pytest.raises(ValueError, match="model revision"):
        kd_data.CachedKDCohort(root, [], fit)


def test_selected_cohort_keeps_original_shard_and_local_weights(small_cache):
    root, fit, *_ = small_cache
    cohort = kd_data.CachedKDCohort(root, [], fit)
    sample = cohort.index[1]["sample_id"]
    subset = cohort.dataset(WeightConfig("M3", alpha=0.5), [sample])
    assert len(subset) == 1 and subset[0].sample_id == sample
    assert subset[0].positions == (5,) and subset[0].weights.tolist() == [1.5]
    np.testing.assert_array_equal(subset[0].teacher_logp, cohort.dataset()[1].teacher_logp)
    with pytest.raises(ValueError, match="unique members"):
        cohort.dataset(sample_ids=[sample, sample])
