"""Regression coverage for FP32 budget auditing across sum implementations."""

import pytest

pytest.importorskip("peft")

from distillation.b4b_experiment import audit_metrics


def test_denominator_audit_accepts_fp32_roundoff_and_rejects_changed_mass():
    planned = 1034.3264999389648
    measured = 1034.3266220092773
    window = {"update": 6, "indices": list(range(10)), "examples": 10, "input_tokens": 40018,
              "supervised_positions": 936, "dataset_examples": {"pg19": 10}, "dataset_supervised": {"pg19": 936},
              "weight_denominators_fp32": {"1.0": {"M4": planned}}}
    metrics = {"event": "update", "updates": 6, "sample_indices": window["indices"], "examples": 10,
               "input_tokens": 40018, "supervised_tokens": 936, "exposure": {"pg19": {"examples": 10, "supervised_tokens": 936}},
               "nonfinite_events": 0, "weighted_numerator": 540.0, "weight_denominator": measured,
               "weighted_kd": 540.0 / measured, "unweighted_numerator": 444.0, "unweighted_kd": 444.0 / 936,
               "learning_rate": 0.0001, "gradient_norm": 0.8, "adapter_sha256": "1" * 64,
               "wall_seconds": 10.0, "cache_read_seconds": 0.6, "forward_backward_seconds": 9.0, "optimizer_seconds": 0.003}
    audit_metrics([metrics], [window], "M4", 0.0001)
    changed = measured + 0.01
    with pytest.raises(ValueError, match="update 6"):
        audit_metrics([{**metrics, "weight_denominator": changed, "weighted_kd": 540.0 / changed}], [window], "M4", 0.0001)
