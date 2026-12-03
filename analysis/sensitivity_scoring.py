"""Causal teacher scoring and FP32 full-to-local distribution diagnostics."""

from dataclasses import dataclass

import torch

from analysis.answer_mismatch import answer_logits


NEGATIVE_KL_TOLERANCE = 1e-6
SHORT_KL_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Prediction:
    prompt: tuple
    labels: tuple
    first_position: int = 0

    def local(self, window, position_policy):
        offset = max(0, len(self.prompt) - window)
        start = self.first_position + offset if position_policy == "preserved" else 0
        return Prediction(self.prompt[offset:], self.labels, start)


@torch.inference_mode()
def logits_for(model, predictions, device):
    """Score a batch, returning only the positions that predict reference tokens."""
    if not predictions or any(not p.prompt or not p.labels for p in predictions):
        raise ValueError("Each prediction requires a nonempty prompt and reference")
    if len(predictions) == 1:
        record = predictions[0]
        prompt = torch.tensor([record.prompt], device=device)
        positions = None
        if record.first_position:
            positions = torch.arange(
                record.first_position, record.first_position + len(record.prompt) + len(record.labels) - 1,
                device=device,
            )[None]
        return (answer_logits(model, prompt, record.labels, position_ids=positions),)

    inputs = [p.prompt + p.labels[:-1] for p in predictions]
    width = max(map(len, inputs))
    keep = max(len(p.labels) for p in predictions)
    tokens = torch.zeros((len(inputs), width), dtype=torch.long, device=device)
    positions = torch.zeros_like(tokens)
    mask = torch.zeros_like(tokens)
    for i, (p, ids) in enumerate(zip(predictions, inputs)):
        tokens[i, -len(ids):] = torch.tensor(ids, device=device)
        positions[i, -len(ids):] = torch.arange(
            p.first_position, p.first_position + len(ids), device=device,
        )
        mask[i, -len(ids):] = 1
    logits = model(
        input_ids=tokens, attention_mask=mask, position_ids=positions,
        logits_to_keep=keep, use_cache=False,
    ).logits
    return tuple(row[-len(p.labels):] for row, p in zip(logits, predictions))


def log_probabilities(logits, vocabulary=None):
    if logits.ndim != 2 or (vocabulary is not None and logits.shape[-1] != vocabulary):
        raise ValueError("Teacher logits do not match the expected positions and vocabulary")
    result = logits.log_softmax(-1, dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite teacher log probabilities")
    return result


def teacher_metrics(logp, labels):
    if len(labels) != logp.shape[0]:
        raise ValueError("Teacher distributions and reference positions differ")
    labels = torch.tensor(labels, device=logp.device)
    argmax = logp.argmax(-1)
    entropy = torch.cat([-(part.exp() * part).sum(-1) for part in logp.split(32)])
    reference = logp.gather(-1, labels[:, None]).squeeze(-1).exp()
    return {"teacher_argmax": argmax.tolist(), "teacher_entropy": entropy.tolist(),
            "teacher_reference_probability": reference.tolist(),
            "teacher_correct": argmax.eq(labels).tolist()}


def compare_logp(full, local, labels):
    """Return forward KL(full || local), TV, and aligned prediction diagnostics."""
    if full.shape != local.shape or len(labels) != full.shape[0]:
        raise ValueError("Full/local positions or vocabularies differ")
    if full.dtype != torch.float32 or local.dtype != torch.float32:
        raise ValueError("Probability reductions require FP32 log probabilities")
    if not torch.isfinite(full).all() or not torch.isfinite(local).all():
        raise FloatingPointError("Nonfinite full/local log probabilities")
    kl, tv = [], []
    for p, q in zip(full.split(32), local.split(32)):
        probability = p.exp()
        term = (probability * (p - q)).sum(-1)
        if not torch.isfinite(term).all() or (term < -NEGATIVE_KL_TOLERANCE).any():
            raise FloatingPointError("Invalid or materially negative forward KL")
        kl.extend(term.clamp_min(0).tolist())
        tv.extend((0.5 * (probability - q.exp()).abs().sum(-1)).tolist())
    labels = torch.tensor(labels, device=full.device)
    local_argmax = local.argmax(-1)
    local_ref = local.gather(-1, labels[:, None]).squeeze(-1).exp()
    full_ref = full.gather(-1, labels[:, None]).squeeze(-1).exp()
    return {"kl": kl, "tv": tv, "top1_agreement": full.argmax(-1).eq(local_argmax).tolist(),
            "local_argmax": local_argmax.tolist(), "local_reference_probability": local_ref.tolist(),
            "reference_probability_delta": (local_ref - full_ref).tolist()}
