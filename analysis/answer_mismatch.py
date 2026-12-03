"""Teacher-force complete retrieval answers with matched value-edit controls."""

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from analysis.retrieval_controls import replacement_controls
from evaluation.smoke import source_state
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def answer_logits(model, prompt_ids, answer_ids, position_ids=None):
    """Predict each answer token from the prompt and the same reference prefix.

    For A answer tokens, feed prompt + answer[:-1]. Its final A logits predict
    answer[0:A], including the prediction at the last prompt position.
    """
    if not answer_ids or prompt_ids.shape[1] == 0:
        raise ValueError("Prompt and answer must be nonempty")
    suffix = prompt_ids.new_tensor([answer_ids[:-1]])
    inputs = torch.cat((prompt_ids, suffix), dim=1)
    kwargs = {} if position_ids is None else {"position_ids": position_ids}
    return model(input_ids=inputs, use_cache=False, logits_to_keep=len(answer_ids),
                 **kwargs).logits[0].float()


def token_metrics(logits, answer_ids):
    labels = logits.new_tensor(answer_ids, dtype=torch.long)
    logp = logits.log_softmax(-1)
    correct = logits.argmax(-1).eq(labels)
    return {
        "first_token_correct": float(correct[0]),
        "token_accuracy": float(correct.float().mean()),
        "all_tokens_correct_teacher_forced": float(correct.all()),
        "mean_nll": float(-logp.gather(-1, labels[:, None]).mean()),
    }


def comparison(reference_logits, candidate_logits):
    full = reference_logits.log_softmax(-1)
    other = candidate_logits.log_softmax(-1)
    per_token = (full.exp() * (full - other)).sum(-1)
    return {"mean_kl": float(per_token.mean()), "first_token_kl": float(per_token[0]),
            "per_token_kl": per_token.tolist(),
            "token_agreement": float(reference_logits.argmax(-1).eq(candidate_logits.argmax(-1)).float().mean())}


def paired_family_interval(rows, metric, repetitions=2000):
    """Cluster bootstrap: resample complete families, retaining paired cells."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["pair_id"]].append(float(row["metrics"][metric]))
    means = np.array([np.mean(values) for values in groups.values()])
    rng = np.random.default_rng(42)
    samples = means[rng.integers(len(means), size=(repetitions, len(means)))].mean(1)
    return {"mean": float(means.mean()), "ci95_family_bootstrap": np.quantile(samples, [0.025, 0.975]).tolist(),
            "families": len(means), "rows": len(rows)}


def summarize(rows):
    keys = list(rows[0]["metrics"])
    cells = defaultdict(list)
    for row in rows:
        cells[f"l{row['target_context_tokens']}_d{row['target_dependency_distance']}"].append(row)
    correct = [row for row in rows if row["metrics"]["teacher_all_tokens_correct_teacher_forced"]]
    return {
        "all_examples": {key: paired_family_interval(rows, key) for key in keys},
        "teacher_correct_subset": {key: paired_family_interval(correct, key) for key in keys} if correct else {},
        "by_cell": {cell: {key: paired_family_interval(values, key) for key in keys}
                    for cell, values in sorted(cells.items())},
        "aggregation": "equal weight per example within each family, then equal weight per family; token means exclude EOS",
        "uncertainty": "2000 family bootstrap resamples, seed 42; descriptive pilot intervals",
    }


@torch.inference_mode()
def run(data_dir, output_dir, windows=(128, 512, 1024), families=20,
        attention_backend="sdpa", family_offset=0):
    if families < 1 or family_offset < 0 or not windows or any(window <= 0 for window in windows):
        raise ValueError("Positive family count and local windows are required")
    manifest_path = data_dir / "manifest.json"
    data_path = data_dir / "paired-retrieval.jsonl"
    manifest = json.loads(manifest_path.read_text())
    if digest(data_path) != manifest["jsonl_sha256"]:
        raise ValueError("Dataset does not match its manifest hash")
    available = [json.loads(line) for line in data_path.read_text().splitlines()]
    selected = sorted({row["seed"] for row in available if row["split"] == "validation"})[family_offset:family_offset + families]
    if len(selected) != families:
        raise ValueError("Not enough validation families; generate the larger dataset first")
    source_rows = [row for row in available if row["split"] == "validation" and row["seed"] in selected]
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device, precision = runtime_options("cuda", "float32")
    tokenizer, settings = prepare_models(weights="both", offline=True)
    torch.cuda.reset_peak_memory_stats()
    target = load_role(settings, "target", device, precision)
    draft = load_role(settings, "draft", device, precision)
    backend_checks = []
    if attention_backend != "eager":
        # Check short and long prediction prefixes on both pinned models before
        # using a different attention kernel for the expanded distribution pilot.
        probes = [source_rows[0], next(row for row in source_rows
                                      if row["target_context_tokens"] == 8192)]
        for role, model in (("target", target), ("draft", draft)):
            for source in probes:
                prompt = tokenizer(source["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                answer = tokenizer.encode(source["reference_answer"], add_special_tokens=False)
                model.set_attn_implementation("eager")
                eager = answer_logits(model, prompt, answer)
                model.set_attn_implementation(attention_backend)
                alternative = answer_logits(model, prompt, answer)
                compared = comparison(eager, alternative)
                check = {"role": role, "sample_id": source["sample_id"],
                         "max_absolute_logit_difference": float((eager - alternative).abs().max()),
                         "mean_kl": compared["mean_kl"],
                         "token_agreement": compared["token_agreement"]}
                backend_checks.append(check)
                print("attention_check " + json.dumps(check), flush=True)
                if compared["token_agreement"] != 1 or abs(compared["mean_kl"]) > 1e-5:
                    raise ValueError("Attention backend differs materially from eager; use --attention-backend eager")
    source_files = ["analysis/answer_mismatch.py", "analysis/retrieval_controls.py",
                    "data/generate_retrieval.py", "models/runtime.py", "models/prepare_models.py",
                    "configs/model-pair.json", "requirements-lock-linux.txt"]
    provenance = {
        "schema_version": 1, "purpose": "validation_complete_answer_teacher_forcing",
        "source": source_state(), "source_sha256": {path: digest(ROOT / path) for path in source_files},
        "dataset": manifest, "split": "validation", "selected_seeds": selected,
        "windows": list(windows), "device": device, "dtype": str(precision),
        "gpu": torch.cuda.get_device_name(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "models": {role: settings[role] for role in ("target", "draft")},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "huggingface_hub", "tokenizers", "numpy")},
        "python_version": platform.python_version(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "attention_backend": attention_backend, "attention_backend_checks": backend_checks,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "policy": "all reference answer tokens; no EOS; identical teacher-forced answer prefixes in every condition",
        "controls": "edit one value, retain its key; same novel replacement and equal token-span lengths; every unedited token ID unchanged",
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    start_time = time.monotonic()
    rows = []
    for index, source in enumerate(source_rows, 1):
        controls = replacement_controls(tokenizer, source)
        prompt = torch.tensor([controls["original_input_ids"]], device=device)
        if prompt.shape[1] != source["context_tokens"]:
            raise ValueError("Context count differs from source record")
        # Tokenization of prompt+answer must retain the exact prediction boundary.
        joined = tokenizer.encode(source["prompt"] + source["reference_answer"], add_special_tokens=False)
        if joined[:prompt.shape[1]] != controls["original_input_ids"]:
            raise ValueError("Answer tokenization changes the prompt boundary")
        answer = joined[prompt.shape[1]:]
        full = answer_logits(target, prompt, answer)
        draft_full = answer_logits(draft, prompt, answer)
        metrics = {f"teacher_{key}": value for key, value in token_metrics(full, answer).items()}
        metrics.update({f"draft_{key}": value for key, value in token_metrics(draft_full, answer).items()})
        draft_comparison = comparison(full, draft_full)
        metrics["draft_teacher_kl"] = draft_comparison["mean_kl"]
        metrics["draft_teacher_token_agreement"] = draft_comparison["token_agreement"]
        row = {key: source[key] for key in ("sample_id", "pair_id", "seed", "target_context_tokens",
                                           "target_dependency_distance", "context_tokens", "dependency_distance")}
        row.update({"answer_token_count": len(answer), "metrics": metrics, "controls": {}, "local": {},
                    "draft": draft_comparison,
                    "teacher_token_correct": full.argmax(-1).eq(full.new_tensor(answer, dtype=torch.long)).tolist(),
                    "draft_teacher_token_agree": full.argmax(-1).eq(draft_full.argmax(-1)).tolist()})
        for name in ("evidence", "irrelevant"):
            edit = controls[name]
            edited_ids = torch.tensor([edit["input_ids"]], device=device)
            edited_logits = answer_logits(target, edited_ids, answer)
            values = comparison(full, edited_logits)
            row["controls"][name] = {"span_start": edit["span_start"], "span_end": edit["span_end"],
                                      "context_tokens": len(edit["input_ids"]), **values}
            metrics[f"{name}_replacement_kl"] = values["mean_kl"]
        metrics["evidence_minus_irrelevant_kl"] = metrics["evidence_replacement_kl"] - metrics["irrelevant_replacement_kl"]
        for window in windows:
            local = prompt[:, -window:]
            positions = torch.arange(prompt.shape[1] - local.shape[1], prompt.shape[1] + len(answer) - 1,
                                     device=device).unsqueeze(0)
            for policy, position_ids in (("reset", None), ("preserved", positions)):
                local_logits = answer_logits(target, local, answer, position_ids)
                values = comparison(full, local_logits)
                row["local"][f"{window}_{policy}"] = values
                metrics[f"local_{window}_{policy}_kl"] = values["mean_kl"]
        rows.append(row)
        with (output_dir / "rows.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"scored {index}/{len(source_rows)} {source['sample_id']} answer_tokens={len(answer)} elapsed={time.monotonic()-start_time:.1f}s", flush=True)
    report = {**provenance, "rows": len(rows), "answer_tokens": sum(row["answer_token_count"] for row in rows),
              "scoring_elapsed_seconds": time.monotonic() - start_time,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "summary": summarize(rows)}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"]["all_examples"], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--families", type=int, default=20)
    parser.add_argument("--attention-backend", choices=("eager", "sdpa"), default="sdpa")
    parser.add_argument("--family-offset", type=int, default=0,
                        help="Skip this many sorted validation families for independent shards")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
