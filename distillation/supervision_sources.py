"""Validate the frozen B1 datasets and align B2-A score rows to their positions."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from analysis.sensitivity_report import read_run
from data.dataset_manifest import sha256
from models.prepare_models import MODEL_CONFIG, ROOT

DEFAULT_WINDOW = "512_preserved"


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass
class ScoredExample:
    source: dict
    scored: dict
    run: Path
    meta: dict
    window: str

    def index(self):
        row = self.scored
        return {
            "sample_id": row["sample_id"], "group_id": row["group_id"], "dataset": row["dataset"],
            "split": row["split"], "context_category": row["context_category"],
            "context_tokens": row["context_tokens"], "dependency_distance": row["target_dependency_distance"],
            "positions": row["prediction_positions"], "reference_ids": row["reference_token_ids"],
            "sensitivity": row["local"][self.window]["kl"], "teacher_entropy": row["teacher_entropy"],
            "dataset_manifest_sha256": self.meta["dataset_manifest_sha256"],
        }


def run_identity(meta, window):
    return {
        "model": meta["model"], "model_pair_sha256": meta["model_pair_sha256"],
        "tokenizer": {key: meta["tokenizer"][key] for key in ("id", "revision")},
        "vocabulary_size": meta["vocabulary_size"], "precision": meta["precision"],
        "window_policy": meta["window_policy"], "window": window,
        "attention_backend": meta["configuration"]["attention_backend"],
    }


def validate_alignment(source, row, window, vocabulary):
    positions = row["prediction_positions"]
    ids = row["reference_token_ids"]
    if (source["sample_id"] != row["sample_id"] or source["split"] != row["split"]
            or source["group_id"] != row["group_id"] or source["dataset_name"] != row["dataset"]
            or source["context_tokens"] != row["context_tokens"]
            or source.get("target_dependency_distance") != row["target_dependency_distance"]
            or positions != list(range(source["supervision_start"], source["supervision_end"]))
            or ids != source["response_token_ids"] or not positions or len(positions) != len(ids)
            or any(not isinstance(token, int) or not 0 <= token < vocabulary for token in ids)):
        raise ValueError(f"Score row is misaligned with its frozen example: {row['sample_id']}")
    raw = np.asarray(row["local"][window]["kl"], dtype=np.float64)
    entropy = np.asarray(row["teacher_entropy"], dtype=np.float64)
    argmax = row["teacher_argmax"]
    probability = np.asarray(row["teacher_reference_probability"], dtype=np.float64)
    if (any(x.shape != (len(ids),) or not np.isfinite(x).all() for x in (raw, entropy, probability))
            or np.any(raw < 0) or np.any(entropy < 0) or np.any((probability < 0) | (probability > 1))
            or len(argmax) != len(ids)
            or any(not isinstance(token, int) or not 0 <= token < vocabulary for token in argmax)):
        raise ValueError(f"Invalid score or teacher statistics: {row['sample_id']}")
    if row["local"][window]["identical_input"] and np.any(raw > 1e-6):
        raise ValueError(f"Identical prefixes have different distributions: {row['sample_id']}")


def load_sources(directories, window=DEFAULT_WINDOW):
    examples, fingerprints = [], []
    identity = None
    seen = set()
    pair = json_file(MODEL_CONFIG)
    for directory in map(Path, directories):
        meta, rows = read_run(directory)
        current = run_identity(meta, window)
        if (current["model"] != pair["target"] or current["model_pair_sha256"] != sha256(MODEL_CONFIG)
                or current["tokenizer"] != pair["target"] or current["precision"] != "float32"
                or identity is not None and identity != current):
            raise ValueError(f"Incompatible B2-A scoring configuration: {directory}")
        identity = current
        data_dir = ROOT / meta["configuration"]["data_dir"]
        manifest = data_dir / "manifest.json"
        dataset = json_file(manifest)
        artifact = data_dir / dataset["artifact"]["path"]
        if (sha256(manifest) != meta["dataset_manifest_sha256"]
                or sha256(artifact) != meta["dataset_payload_sha256"]
                or dataset["dataset_version"] != meta["dataset_version"]):
            raise ValueError(f"Frozen dataset files differ from their scoring provenance: {data_dir}")
        source_rows = {row["sample_id"]: row for row in json_lines(artifact)
                       if row["split"] == meta["configuration"]["split"]}
        fingerprints.append({
            "run": directory.name, "summary_sha256": sha256(directory / "summary.json"),
            "scores_sha256": meta["artifacts"]["rows.jsonl"]["sha256"],
            "dataset": dataset["dataset_name"], "dataset_version": dataset["dataset_version"],
            "dataset_manifest_sha256": meta["dataset_manifest_sha256"],
            "dataset_manifest_path": manifest.relative_to(ROOT).as_posix(),
            "split": meta["configuration"]["split"], "positions": meta["scored_positions"],
        })
        for row in rows:
            sample = row["sample_id"]
            if sample in seen or sample not in source_rows:
                raise ValueError(f"Duplicate or missing scored example: {sample}")
            seen.add(sample)
            source = source_rows[sample]
            validate_alignment(source, row, window, identity["vocabulary_size"])
            examples.append(ScoredExample(source, row, directory, meta, window))
    if not examples:
        raise ValueError("At least one validated supervision source is required")
    return identity, fingerprints, examples
