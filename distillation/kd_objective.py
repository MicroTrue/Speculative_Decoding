"""Exact temperature-one forward KL and accumulation-ready reductions."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


class KDNonfiniteError(ValueError):
    """An active teacher or student prediction was nonfinite."""


def forward_kl_per_token(student_logits, teacher_logp, supervision_mask=None):
    """Return the FP32 KL(teacher || student) for each active position, in row order."""
    if (student_logits.ndim < 2 or student_logits.shape != teacher_logp.shape
            or student_logits.shape[-1] == 0 or not student_logits.is_floating_point()
            or teacher_logp.dtype != torch.float32):
        raise ValueError("KD requires matched student logits and exact FP32 teacher log probabilities")
    teacher = teacher_logp.detach()
    if supervision_mask is not None:
        if supervision_mask.shape != student_logits.shape[:-1] or supervision_mask.dtype != torch.bool:
            raise ValueError("Supervision mask must be boolean and match the prediction dimensions")
        teacher = teacher[supervision_mask.to(teacher.device)]
        student_logits = student_logits[supervision_mask.to(student_logits.device)]
    if not student_logits.numel():
        raise ValueError("KD requires at least one supervised position")
    teacher = teacher.to(student_logits.device)
    student = F.log_softmax(student_logits, dim=-1, dtype=torch.float32)
    if not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
        raise KDNonfiniteError("Nonfinite teacher or student predictions at a supervised position")
    return F.kl_div(student, teacher, reduction="none", log_target=True).sum(
        dim=-1, dtype=torch.float32,
    ).reshape(-1)


@dataclass(frozen=True)
class KDReductions:
    per_token: torch.Tensor
    weighted_numerator: torch.Tensor
    weight_denominator: torch.Tensor
    unweighted_numerator: torch.Tensor
    supervised_token_count: int

    @property
    def weighted_loss(self):
        return self.weighted_numerator / self.weight_denominator

    @property
    def uniform_loss(self):
        return self.unweighted_numerator / self.supervised_token_count


def kd_objective(student_logits, teacher_logp, weights=None, supervision_mask=None):
    """Reduce all mechanisms with the same loss; expose sums for B3-B accumulation."""
    per_token = forward_kl_per_token(student_logits, teacher_logp, supervision_mask)
    unweighted = per_token.sum(dtype=torch.float32)
    count = per_token.numel()
    if weights is None:
        return KDReductions(per_token, unweighted, per_token.new_tensor(count), unweighted, count)
    if weights.shape != student_logits.shape[:-1]:
        raise ValueError("Weights must match the prediction dimensions")
    active = weights.detach()
    if supervision_mask is not None:
        active = active[supervision_mask.to(active.device)]
    active = active.reshape(-1).to(device=per_token.device, dtype=torch.float32)
    denominator = active.sum(dtype=torch.float32)
    if (not torch.isfinite(active).all() or (active < 0).any()
            or not torch.isfinite(denominator) or denominator <= 0):
        raise ValueError("Supervised weights must be finite, nonnegative, and have positive total mass")
    numerator = (per_token * active).sum(dtype=torch.float32)
    return KDReductions(per_token, numerator, denominator, unweighted, count)
