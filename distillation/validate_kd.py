"""Verify B3-A using existing teacher caches and fabricated student logits on CPU."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from data.dataset_manifest import sha256
from distillation.kd_data import CachedKDCohort
from distillation.kd_objective import kd_objective
from distillation.kd_weights import MECHANISMS, WeightConfig
from distillation.sensitivity_weights import ALPHAS
from distillation.supervision_sources import json_file


def validate(args):
    if args.output.exists():
        raise FileExistsError(f"Select a new output file: {args.output}")
    torch.set_num_threads(args.cpu_threads)
    started = time.perf_counter()
    profile = args.profile
    prior_path = args.b2c_statistics if profile == "pilot" else None
    cohort = CachedKDCohort.from_profile(args.raw_dir, profile, prior_path)
    cache = cohort.cache_dir
    uniform = cohort.dataset()
    checked = 0
    candidates = []
    for i, row in enumerate(cohort.index):
        sample = uniform[i]
        if not isinstance(sample.teacher_logp, np.memmap) or sample.teacher_logp.flags.writeable:
            raise ValueError("Cache read did not return a read-only mapped teacher array")
        checked += len(sample.positions)
        if row["dataset"] == "retrieval":
            candidates.append((i, row["context_tokens"], len(sample.positions)))
    if checked != cohort.offsets[-1]:
        raise ValueError("Did not verify every cached position")
    short = min(candidates, key=lambda row: (row[1], row[2]))
    long = max(candidates, key=lambda row: (row[2], row[1]))
    batch = uniform.collate([uniform[short[0]], uniform[long[0]]])
    if not batch.attention_mask[batch.sample_indices, batch.logit_positions].all():
        raise ValueError("A supervised prediction points to padding")

    teacher = batch.teacher_logp[:2]
    identical = kd_objective(teacher, teacher).per_token.abs().max().item()
    student = teacher.clone()
    student.scatter_add_(1, teacher.argmax(1, keepdim=True), torch.full((2, 1), 0.5))
    student.requires_grad_()
    weights = torch.tensor([1., 2.])
    reductions = kd_objective(student, teacher, weights)
    reference = (teacher.double().exp() *
                 (teacher.double() - torch.log_softmax(student.double(), -1))).sum(-1)
    error = (reductions.per_token - reference).abs().max().item()
    reductions.weighted_loss.backward()
    if identical > 1e-5 or error > 1e-5 or not torch.isfinite(student.grad).all():
        raise ValueError("Full-vocabulary KL numerical check failed")
    available = MECHANISMS if profile == "pilot" else ("M2", "M3", "M3-Random", "M-Entropy")
    fixed, matched = {}, {}
    for mechanism in available:
        base = cohort.dataset(WeightConfig(mechanism)).plan
        fixed[mechanism] = {"alpha": base.alpha, **base.statistics}
        if mechanism != "M2":
            plan = cohort.dataset(WeightConfig(mechanism, match_added_mass=True)).plan
            matched[mechanism] = {"alpha": plan.alpha, **plan.statistics}
    candidates = {}
    for alpha in ALPHAS:
        plan = cohort.dataset(WeightConfig("M3", alpha=alpha)).plan
        random = cohort.dataset(WeightConfig("M3-Random", alpha=alpha)).plan
        np.testing.assert_array_equal(np.sort(plan.values), np.sort(random.values))
        candidates[f"{alpha:g}"] = plan.statistics
        if alpha == 0:
            np.testing.assert_array_equal(plan.values, uniform.plan.values)

    target = matched["M3"]["added_weight"]
    np.testing.assert_allclose([v["added_weight"] for v in matched.values()], target, atol=1e-10, rtol=0)
    reproduction = None
    if prior_path:
        prior = json_file(prior_path)["weighting"]
        expected = {name: prior["candidates"][key]["alpha"] for name, key in (
            ("M3", "sensitivity"), ("M4", "mismatch"), ("M5", "combined"),
        )}
        reproduction = {name: abs(matched[name]["alpha"] - value) for name, value in expected.items()}
        np.testing.assert_allclose(list(reproduction.values()), 0, atol=1e-10, rtol=0)
        np.testing.assert_allclose(target, prior["target_extra_mass"], atol=1e-10, rtol=0)

    entropy = cohort.dataset(WeightConfig("M-Entropy")).plan.entropy_fit
    report = {
        "profile": profile, "samples": len(uniform), "positions": checked, "vocabulary": cohort.vocabulary,
        "cache_manifest_sha256": sha256(cache / "manifest.json"),
        "sensitivity_fit_sha256": cohort.normalization_sha256, "sources": cohort.sources,
        "b2c_statistics_sha256": sha256(prior_path) if prior_path else None,
        "fixed": fixed, "matched": matched, "sensitivity_candidates": candidates,
        "matched_reference_alpha_absolute_deltas": reproduction, "entropy_training_fit": entropy,
        "mismatch_training_fit": cohort.mismatch_fit, "mixed_batch_shape": list(batch.input_ids.shape),
        "mixed_batch_valid_tokens": batch.attention_mask.sum(1).tolist(),
        "mixed_batch_supervised_positions": batch.supervision_mask.sum(1).tolist(),
        "actual_teacher_identical_max_abs_kl": identical, "actual_teacher_fp64_reference_max_abs_error": error,
        "fabricated_student_gradient_finite": True, "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{profile}: verified {len(uniform)} mapped samples and {checked} positions; "
          f"max FP64 KL difference {error:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "smoke"), required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--b2c-statistics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.profile == "pilot" and not args.b2c_statistics:
        parser.error("Pilot validation requires the frozen B2-C statistics")
    validate(args)


if __name__ == "__main__":
    main()
