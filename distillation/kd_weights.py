"""Frozen B3-A weight plans for one ordered cohort of training positions."""

from dataclasses import dataclass

import numpy as np

from distillation.sensitivity_weights import dependency_weights, effective_sample_size, fit_statistics, normalize

MECHANISMS = ("M2", "M3", "M3-Random", "M4", "M5", "M-Entropy")
MISMATCH_METHODS = {"M4", "M5"}


@dataclass(frozen=True)
class WeightConfig:
    mechanism: str = "M2"
    alpha: float | None = None
    match_added_mass: bool = False
    sensitivity_alpha: float = 1.0


@dataclass(frozen=True)
class WeightPlan:
    config: WeightConfig
    alpha: float
    values: np.ndarray
    statistics: dict
    mismatch_fit: dict | None = None
    entropy_fit: dict | None = None


def fit_feature(index, name):
    """Use the B2 training-only fit on an aligned scalar feature."""
    rows = [{**row, "sensitivity": row[name]} for row in index]
    return fit_statistics(rows)


def expected_permutation(order, dataset, context):
    order = np.asarray(order)
    if (order.shape != dataset.shape or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), np.arange(len(dataset)))
            or not np.array_equal(dataset[order], dataset)
            or not np.array_equal(context[order], context)):
        raise ValueError("Random control must be a permutation within dataset and context groups")
    return order


def summarize_weights(values, datasets):
    total = values.sum()
    added = values - 1
    extra = added.sum()
    ess = effective_sample_size(values)
    mass = {}
    for name in np.unique(datasets):
        mask = datasets == name
        mass[name] = {
            "total_weight": float(values[mask].sum()),
            "total_share": float(values[mask].sum() / total),
            "added_weight": float(added[mask].sum()),
            "added_share": float(added[mask].sum() / extra) if extra else None,
        }
    return {"total_weight": float(total), "added_weight": float(extra),
            "minimum_weight": float(values.min()), "maximum_weight": float(values.max()),
            "effective_sample_size": ess, "relative_ess": ess / len(values), "dataset_allocation": mass}


def freeze_weights(config, index, sensitivity, datasets, contexts, permutation=None, mismatch=None,
                   mismatch_fit=None):
    if not index or any(row["split"] != "train" for row in index):
        raise ValueError("KD weight plans require a nonempty training cohort")
    if config.mechanism not in MECHANISMS:
        raise ValueError(f"Unknown KD weight mechanism: {config.mechanism}")
    total_positions = sum(len(row["positions"]) for row in index)
    if (sensitivity.shape != (total_positions,) or datasets.shape != sensitivity.shape
            or contexts.shape != sensitivity.shape):
        raise ValueError("Weight inputs must follow the supervised-position index")
    dependency_weights(sensitivity, 0.0)  # Validate even the uniform plan's common input.
    if not np.isfinite(config.sensitivity_alpha) or config.sensitivity_alpha < 0:
        raise ValueError("Reference sensitivity alpha must be finite and nonnegative")
    if config.match_added_mass and (config.alpha is not None or config.mechanism == "M2"):
        raise ValueError("Matched mass determines alpha and applies to nonuniform mechanisms")
    if config.mechanism == "M2" and config.alpha not in (None, 0):
        raise ValueError("M2 weight is always one")

    values = sensitivity
    entropy_fit = None
    if config.mechanism == "M3-Random":
        if permutation is None:
            raise ValueError("M3-Random requires an aligned B2-B permutation")
        values = sensitivity[expected_permutation(permutation, datasets, contexts)]
    elif config.mechanism in MISMATCH_METHODS:
        if mismatch is None or mismatch.shape != sensitivity.shape or mismatch_fit is None:
            raise ValueError(f"{config.mechanism} requires aligned frozen-draft KL and its training fit")
        draft, _ = normalize(mismatch, datasets, mismatch_fit, "global", "linear", 95)
        values = draft if config.mechanism == "M4" else sensitivity * draft
    elif config.mechanism == "M-Entropy":
        if any("teacher_entropy" not in row or len(row["teacher_entropy"]) != len(row["positions"])
               for row in index):
            raise ValueError("M-Entropy requires aligned teacher entropy")
        entropy_fit = fit_feature(index, "teacher_entropy")
        entropy = np.array([value for row in index for value in row["teacher_entropy"]])
        values, _ = normalize(entropy, datasets, entropy_fit, "global", "linear", 95)

    if config.match_added_mass:
        target = config.sensitivity_alpha * float(sensitivity.sum())
        feature_mass = float(values.sum())
        if target > 0 and not feature_mass:
            raise ValueError("Cannot match positive added mass with a zero-mass feature")
        alpha = target / feature_mass if feature_mass else 0.0
    elif config.mechanism == "M2":
        alpha = 0.0
    else:
        alpha = 1.0 if config.alpha is None else config.alpha
    weights = dependency_weights(values, alpha)
    weights.setflags(write=False)
    return WeightPlan(config, float(alpha), weights, summarize_weights(weights, datasets),
                      mismatch_fit if config.mechanism in MISMATCH_METHODS else None, entropy_fit)
