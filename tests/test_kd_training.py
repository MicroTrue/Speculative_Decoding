from dataclasses import asdict, replace
import json
import random

import numpy as np
import pytest
import torch

pytest.importorskip("peft")
from transformers import Qwen2Config, Qwen2ForCausalLM

from distillation import kd_training
from distillation.kd_checkpoint import restore_checkpoint, save_checkpoint
from distillation.kd_data import KDExample, collate_kd
from distillation.kd_objective import KDNonfiniteError, kd_objective
from distillation.kd_student import LoRASettings, initialization_id, lora_student, student_logits, trainable_parameters
from distillation.kd_training import TrainingSettings, TrainingState, accumulate_window, make_optimizer, train
from distillation.train_cached_kd import verify_projection
from evaluation.adapters import load_adapter


PAIR = {"draft": {"id": "local/test-draft", "revision": "tiny-draft"},
        "target": {"id": "local/test-target", "revision": "tiny-teacher"}}


def tiny_base():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10)
        return Qwen2ForCausalLM(Qwen2Config(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True, pad_token_id=0,
        ))


def tiny_adapter(dropout=0.0, seed=42, checkpointing=False):
    return lora_student(tiny_base(), PAIR["draft"], LoRASettings(2, 4, dropout), seed, checkpointing)


def example(sample_id, length, positions, weights):
    teacher = torch.arange(len(positions) * 16, dtype=torch.float32).reshape(-1, 16).mul(0.07).log_softmax(-1)
    tokens = tuple(range(1, length + 1))
    references = tuple(t + 1 for t in positions)
    zeros = np.zeros(len(positions))
    return KDExample(sample_id, "group", "retrieval" if length < 5 else "pg19", tokens, positions, references,
                     teacher.numpy(), zeros, zeros, np.asarray(weights, dtype=np.float64), None, zeros)


class Examples(list):
    def collate(self, examples):
        return collate_kd(examples, 0)


def examples():
    return Examples([example("a", 3, (3,), [1.0]), example("b", 6, (3, 5, 6), [2., 5., 3.]),
                     example("empty", 2, (), []), example("c", 4, (2, 4), [1., 3.]),
                     example("d", 7, (4, 7), [2., 1.])])


def test_projection_causality_and_gradients_with_checkpointing():
    model = tiny_adapter(checkpointing=True)
    data = examples()
    batch = data.collate(data[:3])
    model.eval()
    assert not model.config.use_cache and model.is_gradient_checkpointing
    logits = student_logits(model, batch)
    for i, (sample, position) in enumerate(zip(batch.sample_indices.tolist(), batch.positions.tolist())):
        prefix = batch.input_ids[sample:sample + 1, :position]
        expected = model(input_ids=prefix, use_cache=False).logits[0, -1]
        torch.testing.assert_close(logits[i], expected, atol=1e-6, rtol=1e-5)
    assert verify_projection(model, batch)["max_gradient_delta"] < 1e-6

    model.train()
    batch.teacher_logp.requires_grad_()
    exact = kd_objective(student_logits(model, batch), batch.teacher_logp, batch.weights)
    exact.weighted_loss.backward()
    assert batch.teacher_logp.grad is None
    for name, parameter in trainable_parameters(model).items():
        assert torch.isfinite(parameter.grad).all()
        assert bool(parameter.grad.count_nonzero()) == (".lora_B." in name)
    assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)


def test_adapter_initialization_and_targets():
    first, second, different_seed = tiny_adapter(), tiny_adapter(), tiny_adapter(seed=43)
    assert initialization_id(first) == initialization_id(second)
    assert initialization_id(first) != initialization_id(different_seed)
    parameters = trainable_parameters(first)
    assert len(parameters) == 16
    assert {name.split(".lora_")[0].split(".")[-1] for name in parameters} == {
        "q_proj", "k_proj", "v_proj", "o_proj",
    }


def test_unequal_accumulation_matches_combined_gradient():
    model, data = tiny_adapter(), examples()
    settings = TrainingSettings(1, accumulation_steps=3, gradient_clip=100.0)
    optimizer, _ = make_optimizer(model, settings)
    window, norm = accumulate_window(model, data, [0, 1, 2], settings, optimizer, pytest.fail)
    gradients = {name: parameter.grad.clone() for name, parameter in trainable_parameters(model).items()}
    combined, combined_norm = accumulate_window(model, data, [0, 1, 2], replace(settings, microbatch_size=3),
                                                 optimizer, pytest.fail)
    assert window.examples == combined.examples == 3
    assert window.empty_microbatches == 1
    assert window.supervised_tokens == combined.supervised_tokens == 4
    assert window.weight_denominator == combined.weight_denominator == 11.0
    assert window.weighted_numerator == pytest.approx(combined.weighted_numerator, abs=1e-6)
    assert norm == pytest.approx(combined_norm, abs=1e-6)
    for name, parameter in trainable_parameters(model).items():
        torch.testing.assert_close(parameter.grad, gradients[name], atol=1e-7, rtol=1e-5)
    empty, empty_norm = accumulate_window(model, data, [2], settings, optimizer, pytest.fail)
    assert empty.empty_windows == 1 and empty_norm is None
    assert all(parameter.grad is None for parameter in trainable_parameters(model).values())


def test_nonfinite_teacher_logs_failure_without_update():
    model, data = tiny_adapter(), examples()
    data[1].teacher_logp[0, 0] = np.nan
    settings = TrainingSettings(1, accumulation_steps=3)
    optimizer, scheduler = make_optimizer(model, settings)
    events = []
    state = TrainingState()
    with pytest.raises(KDNonfiniteError):
        train(model, data, [0, 1, 2], settings, optimizer, scheduler, state, log=events.append,
              on_update=pytest.fail, stop_after=1)
    assert state.updates == state.examples == 0 and state.nonfinite_events == 1
    assert events[0]["event"] == "nonfinite_loss" and not optimizer.state
    assert all(parameter.grad is None for parameter in trainable_parameters(model).values())


def test_nonfinite_gradient_aborts_before_update():
    model, data = tiny_adapter(), examples()
    parameter = next(iter(trainable_parameters(model).values()))
    parameter.register_hook(lambda gradient: torch.full_like(gradient, torch.nan))
    settings, events = TrainingSettings(1), []
    optimizer, scheduler = make_optimizer(model, settings)
    state = TrainingState()
    with pytest.raises(FloatingPointError, match="Nonfinite accumulated"):
        train(model, data, [0], settings, optimizer, scheduler, state, log=events.append,
              on_update=pytest.fail, stop_after=1)
    assert state.updates == 0 and state.nonfinite_events == 1 and not optimizer.state
    assert events[0]["event"] == "nonfinite_gradient"


def test_empty_windows_across_epochs_and_empty_cohort(monkeypatch):
    model, data = tiny_adapter(), examples()
    settings = TrainingSettings(2)
    optimizer, scheduler = make_optimizer(model, settings)
    monkeypatch.setattr(kd_training, "epoch_order", lambda indices, seed, epoch: list(indices)[::1 if epoch == 0 else -1])
    state = train(model, data, [0, 2], settings, optimizer, scheduler, TrainingState(), log=lambda _: None,
                  on_update=lambda _: None, stop_after=2)
    assert state.updates == 2 and state.examples == 4 and state.empty_windows == 2
    with pytest.raises(ValueError, match="entire training cohort"):
        train(model, data, [2], settings, optimizer, scheduler, TrainingState(), log=lambda _: None,
              on_update=pytest.fail, stop_after=1)


def test_frozen_epoch_orders_drive_optimizer_windows():
    model, data = tiny_adapter(), examples()
    settings = TrainingSettings(4, accumulation_steps=2)
    optimizer, scheduler = make_optimizer(model, settings)
    events = []
    orders = [[1, 3, 0], [3, 0, 1]]
    state = train(model, data, [0, 1, 3], settings, optimizer, scheduler, TrainingState(),
                  log=events.append, on_update=lambda _: None, stop_after=4, orders=orders)
    assert [event["sample_indices"] for event in events] == [[1, 3], [0], [3, 0], [1]]
    assert (state.updates, state.epoch, state.offset, state.examples) == (4, 2, 0, 6)
    assert state.supervised_tokens == 12 and state.weight_denominator == 30


def test_checkpoint_handoff_resume_and_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    settings = TrainingSettings(3, microbatch_size=2, accumulation_steps=2, scheduler="linear", warmup_updates=1)
    data = examples()
    initial = tiny_adapter(dropout=0.25)
    frozen = {name: parameter.clone() for name, parameter in initial.named_parameters() if not parameter.requires_grad}
    provenance = {
        "models": PAIR, "lora": {"rank": 2, "alpha": 4, "dropout": 0.25,
                                 "target_modules": list(LoRASettings.target_modules)},
        "initialization_id": initialization_id(initial), "training": asdict(settings), "versions": {"peft": "test"},
        "data_sources": [], "dataset_manifest_sha256": "test-dataset", "source_commit": "test-commit",
        "source_sha256": {}, "sample_ids": [row.sample_id for row in data], "weighting": {"mechanism": "M3"},
        "normalization": {}, "teacher_cache": {"manifest_sha256": "test-cache"},
    }

    def execute(model, stop, optimizer=None, scheduler=None, state=None):
        if optimizer is None:
            torch.manual_seed(42)
            random.seed(42)
            optimizer, scheduler = make_optimizer(model, settings)
        events = []
        state = train(model, data, list(range(len(data))), settings, optimizer, scheduler, state or TrainingState(),
                      log=events.append, on_update=lambda _: None, stop_after=stop)
        return state, optimizer, scheduler, events

    uninterrupted = tiny_adapter(dropout=0.25)
    final, full_optimizer, _, full_events = execute(uninterrupted, 3)
    partial, optimizer, scheduler, first = execute(initial, 1)
    assert partial.updates == 1 and partial.offset > 0
    folder = tmp_path / "step-1"
    save_checkpoint(folder, initial, optimizer, scheduler, partial, provenance)
    assert not (folder / "model.safetensors").exists()
    restored_for_eval, manifest = load_adapter(tiny_base(), folder, PAIR)
    assert manifest["training_tokens"] == partial.supervised_tokens
    assert manifest["tokenizer_revision"] == PAIR["target"]["revision"]
    batch = data.collate(data[:2])
    initial.eval()
    torch.testing.assert_close(student_logits(initial, batch), student_logits(restored_for_eval, batch), atol=0, rtol=0)

    resumed = tiny_adapter(dropout=0.25)
    other_optimizer, other_scheduler = make_optimizer(resumed, settings)
    torch.manual_seed(987)
    random.seed(987)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_checkpoint(folder, resumed, other_optimizer, other_scheduler, {**provenance, "normalization": {"changed": 1}})
    cursor = restore_checkpoint(folder, resumed, other_optimizer, other_scheduler, provenance)
    assert asdict(cursor) == asdict(partial)
    actual, _, _, rest = execute(resumed, 3, other_optimizer, other_scheduler, cursor)
    assert [event["sample_indices"] for event in first + rest] == [event["sample_indices"] for event in full_events]
    assert any(event["examples"] < 4 for event in full_events)
    processed = [data[i] for event in full_events for i in event["sample_indices"]]
    assert actual.updates == 3 and actual.examples == len(processed) == final.examples
    assert actual.input_tokens == sum(len(row.input_ids) for row in processed)
    assert actual.supervised_tokens == sum(len(row.positions) for row in processed)
    assert actual.weight_denominator == sum(row.weights.sum() for row in processed)
    for name, parameter in resumed.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter, dict(uninterrupted.named_parameters())[name], atol=0, rtol=0)
        else:
            torch.testing.assert_close(parameter, frozen[name], atol=0, rtol=0)
    for restored, direct in zip(other_optimizer.state.values(), full_optimizer.state.values()):
        for key in restored:
            torch.testing.assert_close(restored[key], direct[key], atol=0, rtol=0)
    assert initialization_id(resumed) != provenance["initialization_id"]
    config_path = folder / "adapter_config.json"
    config_path.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        restore_checkpoint(folder, resumed, other_optimizer, other_scheduler, provenance)
