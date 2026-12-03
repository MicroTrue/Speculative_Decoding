import json
import math

import numpy as np
import pytest
import torch

from analysis.measure_sensitivity import load_rows, prepared_record, select_rows, store_distribution
from analysis.sensitivity_scoring import (
    Prediction, compare_logp, log_probabilities, logits_for, teacher_metrics,
)
from data.dataset_manifest import sha256


@pytest.fixture(scope="module")
def teacher():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    config = Qwen2Config(vocab_size=53, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=64, pad_token_id=0)
    return Qwen2ForCausalLM(config).eval()


def test_causal_positions_match_independent_forwards(teacher):
    p = Prediction((2, 4, 6, 8), (3, 7, 13))
    (joint,) = logits_for(teacher, (p,), "cpu")
    for i in range(len(p.labels)):
        prefix = torch.tensor([p.prompt + p.labels[:i]])
        with torch.inference_mode():
            expected = teacher(prefix, logits_to_keep=1, use_cache=False).logits[0, -1]
        torch.testing.assert_close(joint[i], expected, atol=2e-6, rtol=2e-6)
    (changed,) = logits_for(teacher, (Prediction(p.prompt, (3, 19, 21)),), "cpu")
    torch.testing.assert_close(joint[:2], changed[:2], atol=2e-6, rtol=2e-6)
    assert not torch.equal(joint[2], changed[2])


def test_padded_batches_preserve_positions_and_output_alignment(teacher):
    p = Prediction((2, 4, 6, 8, 10, 12), (3, 7, 13))
    q = Prediction((9, 1), (11,))
    local = p.local(3, "preserved")
    assert local == Prediction((8, 10, 12), p.labels, 3)
    assert p.local(3, "reset") == Prediction((8, 10, 12), p.labels, 0)
    assert q.local(3, "preserved") == q
    for pair in ((p, q), (local, q)):
        for prediction, score in zip(pair, logits_for(teacher, pair, "cpu")):
            (expected,) = logits_for(teacher, (prediction,), "cpu")
            torch.testing.assert_close(score, expected, atol=2e-6, rtol=2e-6)
    prefix = torch.tensor([local.prompt + local.labels[:-1]])
    with torch.inference_mode():
        expected = teacher(
            prefix, position_ids=torch.arange(3, 8)[None], logits_to_keep=3, use_cache=False,
        ).logits[0]
    (observed,) = logits_for(teacher, (local,), "cpu")
    torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-6)


def test_fp32_direction_tv_and_numeric_guards():
    p = torch.tensor([[0.8, 0.2]], dtype=torch.float32).log()
    q = torch.tensor([[0.5, 0.5]], dtype=torch.float32).log()
    measured = compare_logp(p, q, [1])
    assert measured["kl"][0] == pytest.approx(0.8 * math.log(1.6) + 0.2 * math.log(0.4))
    assert measured["kl"] != compare_logp(q, p, [1])["kl"]
    assert measured["tv"] == pytest.approx([0.3])
    assert measured["reference_probability_delta"] == pytest.approx([0.3])
    assert teacher_metrics(p, [1])["teacher_entropy"] == pytest.approx(
        [-0.8 * math.log(0.8) - 0.2 * math.log(0.2)],
    )
    assert compare_logp(p, p + 1e-8, [1])["kl"] == [0.0]
    with pytest.raises(FloatingPointError, match="negative"):
        compare_logp(p, p + 0.1, [1])
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        log_probabilities(torch.tensor([[1.0, float("inf")]]))
    with pytest.raises(ValueError, match="vocabulary"):
        log_probabilities(p, vocabulary=3)


def test_identical_short_context_scores_and_stored_logp(teacher, tmp_path):
    p = Prediction((5, 6, 2), (3, 1))
    (full,) = logits_for(teacher, (p,), "cpu")
    (local,) = logits_for(teacher, (p.local(128, "preserved"),), "cpu")
    full, local = log_probabilities(full), log_probabilities(local)
    assert compare_logp(full, local, p.labels)["kl"] == [0.0, 0.0]
    artifacts = {}
    store_distribution(tmp_path, "0-full", full, artifacts)
    reloaded = np.load(tmp_path / artifacts["0-full"], allow_pickle=False)
    np.testing.assert_array_equal(reloaded, full.numpy())
    np.testing.assert_allclose(np.exp(reloaded).sum(axis=-1), 1, atol=1e-6)


def test_frozen_validation_and_selection(tmp_path):
    class CharacterTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(map(ord, text))

    rows = [
        {"sample_id": f"item-{i}", "pair_id": str(i), "group_id": str(i), "split": split,
         "dataset_name": "pg19", "prompt": "abc", "reference_response": "de", "context_tokens": 3,
         "response_token_ids": [100, 101], "supervision_start": 3, "supervision_end": 5}
        for i, split in enumerate(("train", "train", "validation", "test", "train"))
    ]
    payload = tmp_path / "examples.jsonl"
    payload.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {"artifact": {"path": payload.name, "sha256": sha256(payload)},
                "source": {"type": "synthetic"}, "splits": {"train": {"examples": 3}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _, _, train = load_rows(tmp_path, "train")
    assert len(train) == 3
    selected = select_rows(train, per_length=2, seed=42)
    assert selected == select_rows(train, per_length=2, seed=42)
    assert len({row["group_id"] for row in selected}) == 2
    prediction, record = prepared_record(CharacterTokenizer(), selected[0])
    assert prediction.labels == (100, 101)
    assert record["prediction_positions"] == [3, 4]
    with pytest.raises(ValueError, match="Supervision"):
        prepared_record(CharacterTokenizer(), {**selected[0], "supervision_end": 6})
    with pytest.raises(ValueError, match="restricted"):
        load_rows(tmp_path, "test")
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest hash"):
        load_rows(tmp_path, "train")
