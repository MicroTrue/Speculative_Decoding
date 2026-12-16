"""B8-A independent arithmetic and causal references. No weights or data required."""
from types import SimpleNamespace

import pytest
import torch

from analysis.sensitivity_scoring import Prediction, compare_logp, logits_for, log_probabilities, teacher_metrics
from decoding.optimized import decode
from distillation import kd_training as training


class CausalOracle:
    """Deliberately nonstationary positions so a reset cannot silently pass."""
    def __call__(self, input_ids, logits_to_keep, use_cache, attention_mask=None, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1])[None]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        signal = ((input_ids + 2*position_ids + 1) * attention_mask).cumsum(1) % 17
        values = torch.stack([signal / 4, -signal / 5, signal * 0 + .2], -1)
        return SimpleNamespace(logits=values[:, -logits_to_keep:])


def probabilities(record, i, start):
    # Reconstruct a fresh sequence ending immediately before label i.
    context = (record.prompt + record.labels[:i])[start:]
    z = sum(x + 2*j + 1 for j, x in enumerate(context, start)) % 17
    p = torch.tensor([z/4, -z/5, .2], dtype=torch.double).exp()
    return p / p.sum()


def test_causal_intervention_against_truncated_prefixes():
    inputs = [Prediction((2, 0, 1), (0, 1)), Prediction((1,)*514, (1, 2, 0))]
    short = [r.local(512, "preserved") for r in inputs]
    assert [r.first_position for r in short] == [0, 2]
    for sample, full, local in zip(inputs, logits_for(CausalOracle(), inputs, "cpu"),
                                   logits_for(CausalOracle(), short, "cpu")):
        lp, lq = map(log_probabilities, (full, local))
        actual = compare_logp(lp, lq, sample.labels)
        diagnostics = teacher_metrics(lp, sample.labels)
        for i, label in enumerate(sample.labels):
            p = probabilities(sample, i, 0)
            q = probabilities(sample, i, max(0, len(sample.prompt)-512))
            assert actual["kl"][i] == pytest.approx(float((p*(p/q).log()).sum()), abs=1e-6)
            assert actual["tv"][i] == pytest.approx(float(1-torch.minimum(p, q).sum()), abs=1e-6)
            assert diagnostics["teacher_entropy"][i] == pytest.approx(float(-(p*p.log()).sum()), abs=1e-6)
            assert diagnostics["teacher_reference_probability"][i] == pytest.approx(float(p[label]), abs=1e-6)
        for rec, output in ((sample, full), (sample.local(512, "preserved"), local)):
            torch.testing.assert_close(logits_for(CausalOracle(), [rec], "cpu")[0], output)


@pytest.mark.parametrize("w", [[1, 1, 1], [1, 1.25, 2], [2, 1.25, 1], [1.4, 1.35, 1.5]])
@pytest.mark.parametrize("limit", [.04, 10.])
def test_window_gradient_and_first_adamw_update(monkeypatch, w, limit):
    # Inject only the logit interface. Production window, KL, optimizer and clip are exercised.
    model = torch.nn.Module()
    model.adapter = torch.nn.Module()
    model.adapter.lora_A = torch.nn.Linear(2, 3, bias=False)
    param = model.adapter.lora_A.weight
    orig = torch.tensor([[.2, -.1], [.3, .6], [-.5, .7]], dtype=torch.double)
    param.data.copy_(orig)
    weights = torch.tensor(w, dtype=torch.double)
    x = torch.tensor([[1., 2], [-2, 3], [1, 0]], dtype=torch.double)
    teacher = torch.tensor([[.18, .72, .10], [.1, .4, .5], [.8, .1, .1]], dtype=torch.double)

    class Mini(list):
        @staticmethod
        def collate(items):
            i = items[0]
            return SimpleNamespace(attention_mask=torch.ones(1, len(x[i])), datasets=["a"],
                                   supervision_mask=torch.ones(1, len(x[i])), positions=x[i],
                                   teacher_logp=teacher[i].log().float(), weights=weights[i].float())

    monkeypatch.setattr(training, "student_logits",
                        lambda m, b, selective: m.adapter.lora_A(b.positions.float()))
    cfg = training.TrainingSettings(max_updates=1, accumulation_steps=2, gradient_clip=limit, learning_rate=.01)
    opt, _ = training.make_optimizer(model, cfg)
    totals, norm = training.accumulate_window(model, Mini([slice(1), slice(1, 3)]), [0, 1], cfg, opt, None)
    # Closed forms, no autodiff, log_softmax, kl_div, or second PyTorch optimizer.
    prob = (x @ orig.T).exp()
    prob /= prob.sum(1, keepdim=True)
    loss = weights @ (teacher*(teacher/prob).log()).sum(1) / weights.sum()
    grad = ((prob-teacher).T * weights) @ x / weights.sum()
    assert training.ratios(totals)["weighted_kd"] == pytest.approx(float(loss), abs=5e-7)
    assert norm == pytest.approx(float(grad.norm()), abs=5e-7)
    grad *= min(1., limit/(float(grad.norm()) + 1e-6))
    torch.testing.assert_close(param.grad.double(), grad, rtol=1e-5, atol=2e-7)
    expected = orig*(1-cfg.learning_rate*cfg.weight_decay) - cfg.learning_rate*grad/(grad.abs()+1e-8)
    opt.step()
    torch.testing.assert_close(param.detach().double(), expected, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("k", [1, 4, 8])
def test_all_paths_vs_independent_hf(k):
    from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(810)
    config = Qwen2Config(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    target, other = [Qwen2ForCausalLM(config).eval() for _ in range(2)]
    ids = torch.tensor([[1, 3, 8]])
    for budget in (1, 11):
        policy = GenerationConfig(max_new_tokens=budget, do_sample=False, eos_token_id=2,
                                  pad_token_id=0, use_cache=False)
        gold = target.generate(ids, attention_mask=torch.ones_like(ids), generation_config=policy)[0, 3:].tolist()
        for draft in (target, other):
            for v in ("V0", "V1", "V2", "V3", "V4"):
                assert decode(target, draft, ids, budget, k, 2, variant=v).token_ids == gold
