"""Lazy exact teacher supervision and causal batches for Phase B3."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from analysis.measure_sensitivity import prepared_record
from analysis.supervision_report import read_mismatch
from data.dataset_manifest import sha256
from distillation.kd_weights import WeightConfig, expected_permutation, fit_feature, freeze_weights
from distillation.sensitivity_weights import PRIMARY, labels_and_scores, normalize, permutation_index
from distillation.supervision_cache import open_cache, read_shard
from distillation.supervision_sources import DEFAULT_WINDOW, json_file, load_sources
from models.prepare_models import prepare_models, snapshot_path


class CachedKDCohort:
    """Verify metadata once, keeping teacher arrays on disk until requested."""

    @classmethod
    def from_profile(cls, raw_dir, profile, b2c_statistics=None):
        raw_dir = Path(raw_dir)
        if profile not in {"pilot", "smoke"}:
            raise ValueError("Expected a frozen pilot or smoke profile")
        b2a, b2b = raw_dir / "b2a", raw_dir / "b2b"
        runs = [b2a / f"{name}-{profile}" for name in ("retrieval", "pg19", "ultrachat")]
        return cls(b2b / f"cache-{profile}", runs, b2b / "fit" / "normalization.json",
                   random_dir=b2b / f"{profile}-weights", mismatch_dir=b2b / "pilot-mismatch" if profile == "pilot" else None,
                   b2c_statistics=b2c_statistics)

    def __init__(self, cache_dir, run_dirs, normalization, *, random_dir=None, mismatch_dir=None,
                 b2c_statistics=None):
        self.cache_dir = Path(cache_dir)
        self.identity, self.sources, self.examples = load_sources(run_dirs, DEFAULT_WINDOW)
        self.index = [example.index() for example in self.examples]
        if any(row["split"] != "train" for row in self.index):
            raise ValueError("Cached KD accepts only training positions")
        hashes = [source["dataset_manifest_sha256"] for source in self.sources]
        self.spec, self.manifest = open_cache(self.cache_dir, self.identity, hashes)
        if (self.spec["dataset_sources"] != self.sources
                or self.spec["examples"] != [{"number": i, **row} for i, row in enumerate(self.index)]):
            raise ValueError("Teacher cache and frozen B1 sample, position, or reference IDs differ")
        self.vocabulary = self.identity["vocabulary_size"]
        self.offsets = np.r_[0, np.cumsum([len(row["positions"]) for row in self.index])]
        if self.manifest["positions"] != self.offsets[-1]:
            raise ValueError("Teacher cache manifest has a different position count")

        self.normalization_sha256 = sha256(normalization)
        statistics = json_file(normalization)
        if (statistics["schema_version"] != 1 or statistics["fit_split"] != "train"
                or not statistics["training_sources"]
                or any(item["split"] != "train" for item in statistics["training_sources"])
                or statistics["score_configuration"] != self.identity):
            raise ValueError("Cached KD requires compatible training-only sensitivity normalization")
        self.raw, self.datasets, self.contexts, _ = labels_and_scores(self.index)
        self.sensitivity, _ = normalize(self.raw, self.datasets, statistics, "global", "linear", 95)

        self.tokenizer, pair = prepare_models(offline=True)
        model_vocabulary = json_file(snapshot_path(pair["target"]) / "config.json")["vocab_size"]
        if (pair["target"] != self.identity["model"] or pair["target"] != self.identity["tokenizer"]
                or model_vocabulary != self.vocabulary):
            raise ValueError("Cache revisions or vocabulary differ from the pinned tokenizer/model pair")
        self.permutation, self.random_seed = self._read_permutation(Path(random_dir)) if random_dir else (None, None)
        self.mismatch, self.mismatch_fit = None, None
        if b2c_statistics and not mismatch_dir:
            raise ValueError("B2-C mismatch statistics require the original diagnostic rows")
        if mismatch_dir:
            self._read_mismatch(Path(mismatch_dir), pair["draft"], b2c_statistics)

    def _read_permutation(self, directory):
        description = json_file(directory / "weights.json")
        if (description["score_configuration"] != self.identity or description["sources"] != self.sources
                or description["normalization_sha256"] != self.normalization_sha256
                or description["primary"] != PRIMARY):
            raise ValueError("B2-B random control provenance differs")
        for name in ("positions.json", "weights.npz"):
            if sha256(directory / name) != description["artifacts"][name]:
                raise ValueError(f"Damaged B2-B random-control artifact: {name}")
        if json_file(directory / "positions.json") != self.index:
            raise ValueError("B2-B random positions differ from the KD cohort")
        with np.load(directory / "weights.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive[PRIMARY], self.sensitivity):
                raise ValueError("B2-B random-control sensitivity differs")
            order = expected_permutation(archive["random_permutation"], self.datasets, self.contexts)
        seed = description["random"]["seed"]
        if not np.array_equal(order, permutation_index(self.datasets, self.contexts, seed)):
            raise ValueError("B2-B random permutation differs from its frozen seed")
        return order, seed

    def _read_mismatch(self, directory, draft, b2c_statistics):
        metrics, meta, rows = read_mismatch(directory)
        if (meta["draft"] != draft or meta["score_configuration"] != self.identity
                or meta["dataset_sources"] != self.sources
                or meta["cache_spec_sha256"] != sha256(self.cache_dir / "spec.json")
                or meta["cache_manifest_sha256"] != sha256(self.cache_dir / "manifest.json")
                or len(rows) != len(self.index)
                or any({key: measured[key] for key in expected} != expected
                       for measured, expected in zip(rows, self.index))):
            raise ValueError("Frozen-draft mismatch revisions, cache, or supervised positions differ")
        self.mismatch = metrics["kl"].astype(np.float64)
        self.mismatch_fit = fit_feature(
            [{**indexed, "draft_kl": measured["draft_kl"]} for indexed, measured in zip(self.index, rows)],
            "draft_kl",
        )
        if b2c_statistics:
            prior = json_file(b2c_statistics)
            q95 = prior["weighting"]["draft_kl_training_p95"]
            group = self.mismatch_fit["groups"]["all"]
            if (prior["score_configuration"] != self.identity or prior["sources"] != self.sources
                    or prior["normalization_sha256"] != self.normalization_sha256
                    or prior["mismatch_sha256"] != sha256(directory / "manifest.json")
                    or prior["cache_spec_sha256"] != meta["cache_spec_sha256"]
                    or not np.isclose(group["raw"]["p95"], q95, atol=1e-12, rtol=0)):
                raise ValueError("B2-C mismatch training normalization differs from this cohort")
            group["raw"]["p95"] = q95

    def dataset(self, config=WeightConfig(), sample_ids=None):
        if sample_ids is None:
            numbers = tuple(range(len(self.index)))
            plan = freeze_weights(config, self.index, self.sensitivity, self.datasets, self.contexts,
                                  self.permutation, self.mismatch, self.mismatch_fit)
        else:
            requested = set(sample_ids)
            numbers = tuple(i for i, row in enumerate(self.index) if row["sample_id"] in requested)
            if not numbers or len(numbers) != len(requested) or len(requested) != len(sample_ids):
                raise ValueError("Requested sample IDs must be unique members of the frozen training cohort")
            positions = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in numbers])
            datasets, contexts = self.datasets[positions], self.contexts[positions]
            permutation = permutation_index(datasets, contexts, self.random_seed) if self.random_seed is not None else None
            mismatch = self.mismatch[positions] if self.mismatch is not None else None
            plan = freeze_weights(config, [self.index[i] for i in numbers], self.sensitivity[positions], datasets,
                                  contexts, permutation, mismatch, self.mismatch_fit)
        return CachedKDDataset(self, plan, numbers)


@dataclass(frozen=True)
class KDExample:
    sample_id: str
    group_id: str
    dataset: str
    input_ids: tuple
    positions: tuple
    reference_ids: tuple
    teacher_logp: np.ndarray
    raw_sensitivity: np.ndarray
    normalized_sensitivity: np.ndarray
    weights: np.ndarray
    draft_kl: np.ndarray | None
    teacher_entropy: np.ndarray

    @property
    def attention_mask(self):
        return (1,) * len(self.input_ids)


class CachedKDDataset(Dataset):
    def __init__(self, cohort, plan, numbers):
        self.cohort, self.plan, self.numbers = cohort, plan, numbers
        self.index = [cohort.index[i] for i in numbers]
        self.offsets = np.r_[0, np.cumsum([len(row["positions"]) for row in self.index])]

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        cohort = self.cohort
        number = self.numbers[i]
        example = cohort.examples[number]
        record = cohort.spec["examples"][number]
        prediction, aligned = prepared_record(cohort.tokenizer, example.source)
        if (aligned["prediction_positions"] != record["positions"]
                or aligned["reference_token_ids"] != record["reference_ids"]
                or any(not 0 <= token < cohort.vocabulary for token in prediction.prompt)):
            raise ValueError(f"Tokenized input differs from teacher supervision: {record['sample_id']}")
        values, meta = read_shard(cohort.cache_dir, record, cohort.vocabulary)
        entry = cohort.manifest["shards"][number]
        if any(meta[key] != entry[key] for key in ("bytes", "sha256")):
            raise ValueError("Teacher shard differs from the completion manifest")
        span = slice(cohort.offsets[number], cohort.offsets[number + 1])
        plan_span = slice(self.offsets[i], self.offsets[i + 1])
        return KDExample(
            record["sample_id"], record["group_id"], record["dataset"],
            prediction.prompt + prediction.labels[:-1], tuple(record["positions"]), prediction.labels,
            values, cohort.raw[span].copy(), cohort.sensitivity[span].copy(), self.plan.values[plan_span],
            cohort.mismatch[span].copy() if cohort.mismatch is not None else None,
            np.asarray(record["teacher_entropy"], dtype=np.float64),
        )

    def collate(self, examples):
        return collate_kd(examples, self.cohort.tokenizer.pad_token_id)


@dataclass(frozen=True)
class KDBatch:
    sample_ids: tuple
    group_ids: tuple
    datasets: tuple
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    supervision_mask: torch.Tensor
    sample_indices: torch.Tensor
    positions: torch.Tensor
    reference_ids: torch.Tensor
    teacher_logp: torch.Tensor
    raw_sensitivity: torch.Tensor
    normalized_sensitivity: torch.Tensor
    weights: torch.Tensor
    draft_kl: torch.Tensor | None
    teacher_entropy: torch.Tensor

    @property
    def logit_positions(self):
        return self.positions - 1

    def select_student_logits(self, logits):
        if logits.ndim != 3 or logits.shape[:2] != self.input_ids.shape:
            raise ValueError("Expected full causal logits shaped [batch, sequence, vocabulary]")
        return logits[self.sample_indices.to(logits.device), self.logit_positions.to(logits.device)]


def collate_kd(examples, pad_token_id):
    if not examples or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError("A nonempty KD batch and an explicit pad token ID are required")
    width = max(len(example.input_ids) for example in examples)
    inputs = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(inputs, dtype=torch.bool)
    supervised = torch.zeros_like(attention)
    batch_indices, positions, reference = [], [], []
    vocabulary = examples[0].teacher_logp.shape[1]
    count = sum(len(example.positions) for example in examples)
    teacher = np.empty((count, vocabulary), dtype=np.float32)
    offset = 0
    for i, example in enumerate(examples):
        length = len(example.input_ids)
        size = len(example.positions)
        if (len(example.reference_ids) != size
                or any(not 1 <= t <= length for t in example.positions)
                or len(set(example.positions)) != size
                or example.teacher_logp.shape != (size, vocabulary)
                or example.teacher_logp.dtype != np.float32):
            raise ValueError(f"Invalid causal supervision for {example.sample_id}")
        inputs[i, :length] = torch.tensor(example.input_ids)
        attention[i, :length] = True
        supervised[i, torch.tensor(example.positions, dtype=torch.long) - 1] = True
        teacher[offset:offset + size] = example.teacher_logp
        offset += size
        batch_indices.extend([i] * size)
        positions.extend(example.positions)
        reference.extend(example.reference_ids)

    def flatten(key):
        values = [getattr(example, key) for example in examples]
        if any(value is None for value in values):
            if not all(value is None for value in values):
                raise ValueError(f"Partially missing {key} in a batch")
            return None
        if any(value.shape != (len(example.positions),) for value, example in zip(values, examples)):
            raise ValueError(f"Misaligned {key} in a batch")
        return torch.from_numpy(np.concatenate(values))

    return KDBatch(
        tuple(e.sample_id for e in examples), tuple(e.group_id for e in examples),
        tuple(e.dataset for e in examples), inputs, attention, supervised, torch.tensor(batch_indices, dtype=torch.long),
        torch.tensor(positions, dtype=torch.long), torch.tensor(reference, dtype=torch.long), torch.from_numpy(teacher),
        flatten("raw_sensitivity"), flatten("normalized_sensitivity"), flatten("weights"),
        flatten("draft_kl"), flatten("teacher_entropy"),
    )
