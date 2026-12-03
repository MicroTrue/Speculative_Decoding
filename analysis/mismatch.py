"""Score full/local teacher sensitivity and draft disagreement on held-out prompts."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch

from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


def _kl(full_logits, local_logits):
    full_logp = torch.log_softmax(full_logits.float(), dim=-1)
    local_logp = torch.log_softmax(local_logits.float(), dim=-1)
    return float(torch.sum(full_logp.exp() * (full_logp - local_logp)).item())


def _mean_std(values):
    values = [float(value) for value in values]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    return {"mean": mean, "std": math.sqrt(variance), "count": len(values)}


def _aggregate(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["target_context_tokens"], row["target_dependency_distance"])].append(row)
    result = {}
    for cell, values in sorted(cells.items()):
        result[f"length_{cell[0]}_distance_{cell[1]}"] = {
            "target_context_tokens": cell[0],
            "target_dependency_distance": cell[1],
            "count": len(values),
            "teacher_accuracy": _mean_std([row["teacher_accuracy"] for row in values]),
            "draft_top1_agreement": _mean_std([row["draft_top1_agreement"] for row in values]),
            "draft_teacher_kl": _mean_std([row["draft_teacher_kl"] for row in values]),
            "position_control_kl": _mean_std([row["position_control_kl"] for row in values]),
            "position_control_top1_agreement_with_full": _mean_std([
                row["position_control_top1_agreement_with_full"] for row in values
            ]),
        }
    return result


@torch.inference_mode()
def run_mismatch(split="validation", windows=(128, 512, 1024), device="cuda",
                 dtype="float32", max_rows=None, output_dir=None):
    device, precision = runtime_options(device, dtype)
    if device != "cuda":
        raise ValueError("The mismatch pilot requires an allocated CUDA compute node")
    tokenizer, settings = prepare_models(weights="both", offline=True)
    target = load_role(settings, "target", device, precision)
    draft = load_role(settings, "draft", device, precision)
    data_path = ROOT / "data/generated/paired-retrieval/paired-retrieval.jsonl"
    source_rows = []
    for line in data_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == split:
            source_rows.append(row)
    if max_rows is not None:
        source_rows = source_rows[:max_rows]
    if not source_rows:
        raise ValueError(f"No rows available for split {split!r}")
    rows = []
    for index, source in enumerate(source_rows, start=1):
        input_ids = tokenizer(source["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        answer_ids = tokenizer.encode(source["reference_answer"], add_special_tokens=False)
        if not answer_ids:
            raise ValueError(f"Empty answer tokenization for {source['sample_id']}")
        full_target = target(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        full_draft = draft(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        control_prompt = source["prompt"].replace(source["evidence_text"], source["control_replacement"], 1)
        control_ids = tokenizer(control_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        control_target = target(input_ids=control_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        full_target_id = int(full_target.argmax().item())
        full_draft_id = int(full_draft.argmax().item())
        control_target_id = int(control_target.argmax().item())
        row = {
            "sample_id": source["sample_id"],
            "pair_id": source["pair_id"],
            "split": source["split"],
            "target_context_tokens": source["target_context_tokens"],
            "target_dependency_distance": source["target_dependency_distance"],
            "context_tokens": int(input_ids.shape[1]),
            "dependency_distance": source["dependency_distance"],
            "answer_first_token_id": answer_ids[0],
            "teacher_top1_id": full_target_id,
            "draft_top1_id": full_draft_id,
            "teacher_accuracy": float(full_target_id == answer_ids[0]),
            "draft_top1_agreement": float(full_target_id == full_draft_id),
            "position_control_context_tokens": int(control_ids.shape[1]),
            "position_control_top1_id": control_target_id,
            "position_control_kl": _kl(full_target, control_target),
            "position_control_top1_agreement_with_full": float(control_target_id == full_target_id),
            "teacher_entropy": float(-(torch.softmax(full_target.float(), -1) * torch.log_softmax(full_target.float(), -1)).sum().item()),
            "draft_teacher_kl": _kl(full_target, full_draft),
            "local": {},
        }
        for window in windows:
            if window <= 0:
                raise ValueError("Local windows must be positive")
            local_ids = input_ids[:, -window:]
            local_target = target(input_ids=local_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            local_id = int(local_target.argmax().item())
            row["local"][str(window)] = {
                "context_tokens": int(local_ids.shape[1]),
                "sensitivity_kl": _kl(full_target, local_target),
                "teacher_top1_id": local_id,
                "teacher_top1_agreement_with_full": float(local_id == full_target_id),
                "teacher_accuracy": float(local_id == answer_ids[0]),
            }
        rows.append(row)
        if index % 8 == 0:
            print(f"scored {index}/{len(source_rows)}", flush=True)
    report = {
        "schema_version": 1,
        "purpose": "validation_only_full_local_mismatch_pilot",
        "split": split,
        "rows": len(rows),
        "windows": list(windows),
        "device": device,
        "dtype": str(precision),
        "models": {role: settings[role] for role in ("target", "draft")},
        "source_data": "synthetic-key-value-retrieval-pilot-v3",
        "metrics": {
            "full": {
                "teacher_accuracy": _mean_std([row["teacher_accuracy"] for row in rows]),
                "draft_top1_agreement": _mean_std([row["draft_top1_agreement"] for row in rows]),
                "draft_teacher_kl": _mean_std([row["draft_teacher_kl"] for row in rows]),
                "position_control_kl": _mean_std([row["position_control_kl"] for row in rows]),
                "position_control_top1_agreement_with_full": _mean_std([
                    row["position_control_top1_agreement_with_full"] for row in rows
                ]),
            },
            "by_cell": _aggregate(rows),
            "local": {
                str(window): {
                    "sensitivity_kl": _mean_std([row["local"][str(window)]["sensitivity_kl"] for row in rows]),
                    "teacher_top1_agreement_with_full": _mean_std([
                        row["local"][str(window)]["teacher_top1_agreement_with_full"] for row in rows
                    ]),
                    "teacher_accuracy": _mean_std([row["local"][str(window)]["teacher_accuracy"] for row in rows]),
                }
                for window in windows
            },
        },
        "row_metrics": rows,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "mismatch.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/raw/mismatch-pilot")
    args = parser.parse_args()
    report = run_mismatch(**vars(args))
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
