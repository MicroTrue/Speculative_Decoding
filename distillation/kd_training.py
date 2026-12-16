"""Single-device optimizer windows and exposure accounting for frozen KD data."""

from dataclasses import asdict, dataclass, field
import math
import time

import torch

from distillation.kd_objective import KDNonfiniteError, kd_objective
from distillation.kd_student import initialization_id, student_logits, trainable_parameters


SHORT_MAX_INPUT_TOKENS = 2048


@dataclass(frozen=True)
class TrainingSettings:
    max_updates: int
    microbatch_size: int = 1
    accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    scheduler: str = "constant"
    warmup_updates: int = 0
    seed: int = 42
    gradient_checkpointing: bool = False
    selective: bool = True
    trace_updates: bool = False
    profile_compute: bool = False

    def __post_init__(self):
        if (min(self.max_updates, self.microbatch_size, self.accumulation_steps) < 1
                or self.scheduler not in {"constant", "linear", "cosine"}
                or not 0 <= self.warmup_updates <= self.max_updates
                or not 0 <= self.seed < 2**63
                or not all(math.isfinite(x) for x in (self.learning_rate, self.weight_decay, self.gradient_clip))
                or min(self.learning_rate, self.gradient_clip) <= 0 or self.weight_decay < 0):
            raise ValueError("Invalid training, optimizer, or scheduling settings")


@dataclass
class TrainingState:
    updates: int = 0
    epoch: int = 0
    offset: int = 0
    examples: int = 0
    input_tokens: int = 0
    supervised_tokens: int = 0
    weighted_numerator: float = 0.0
    weight_denominator: float = 0.0
    unweighted_numerator: float = 0.0
    exposure: dict = field(default_factory=dict)
    short_long: dict = field(default_factory=dict)
    empty_microbatches: int = 0
    empty_windows: int = 0
    nonfinite_events: int = 0
    wall_seconds: float = 0.0
    cache_read_seconds: float = 0.0
    forward_backward_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    peak_gpu_allocated_bytes: int = 0
    peak_gpu_reserved_bytes: int = 0


def ratios(metrics):
    return {
        "weighted_kd": metrics.weighted_numerator / metrics.weight_denominator if metrics.weight_denominator else None,
        "unweighted_kd": metrics.unweighted_numerator / metrics.supervised_tokens if metrics.supervised_tokens else None,
    }


def record_exposure(totals, batch):
    for dataset, inputs, positions in zip(batch.datasets, batch.attention_mask.sum(1).tolist(),
                                         batch.supervision_mask.sum(1).tolist()):
        totals.examples += 1
        totals.input_tokens += inputs
        length_group = "short" if inputs <= SHORT_MAX_INPUT_TOKENS else "long"
        for group, key in ((totals.exposure, dataset), (totals.short_long, length_group)):
            row = group.setdefault(key, {"examples": 0, "input_tokens": 0, "supervised_tokens": 0})
            row["examples"] += 1
            row["input_tokens"] += inputs
            row["supervised_tokens"] += positions


def accumulate_window(model, dataset, indices, config, optimizer, log, trace=None):
    """Backpropagate each numerator, then normalize the full window's gradients."""
    totals = TrainingState()
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(indices), config.microbatch_size):
        read_start = time.perf_counter()
        examples = [dataset[i] for i in indices[start:start + config.microbatch_size]]
        totals.cache_read_seconds += time.perf_counter() - read_start
        batch = dataset.collate(examples)
        record_exposure(totals, batch)
        if not batch.positions.numel():
            totals.empty_microbatches += 1
            continue
        compute_start = time.perf_counter()
        try:
            outputs = kd_objective(student_logits(model, batch, selective=config.selective), batch.teacher_logp,
                                   batch.weights)
            numerator, denominator, unweighted = (value.detach().item() for value in (
                outputs.weighted_numerator, outputs.weight_denominator, outputs.unweighted_numerator,
            ))
            if not all(math.isfinite(value) for value in (numerator, denominator, unweighted)):
                raise KDNonfiniteError("Nonfinite KD reduction")
        except KDNonfiniteError as error:
            optimizer.zero_grad(set_to_none=True)
            log({"event": "nonfinite_loss", "sample_ids": list(batch.sample_ids), "message": str(error)})
            raise
        outputs.weighted_numerator.backward()
        if config.profile_compute:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            totals.forward_backward_seconds += time.perf_counter() - compute_start
        totals.weighted_numerator += numerator
        totals.weight_denominator += denominator
        totals.unweighted_numerator += unweighted
        totals.supervised_tokens += outputs.supervised_token_count
    if not totals.supervised_tokens:
        totals.empty_windows = 1
        return totals, None

    parameters = trainable_parameters(model)
    with torch.no_grad():
        for parameter in parameters.values():
            if parameter.grad is not None:
                parameter.grad.div_(totals.weight_denominator)
    norm = torch.nn.utils.clip_grad_norm_(parameters.values(), config.gradient_clip).item()
    if not math.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        log({"event": "nonfinite_gradient"})
        raise FloatingPointError("Nonfinite accumulated LoRA gradients")
    if trace is not None:
        names = list(parameters)
        probes = names[:2] + names[-2:]
        trace["clipped_gradient_probes"] = {
            name: parameters[name].grad.detach().flatten()[:8].cpu().tolist()
            for name in dict.fromkeys(probes) if parameters[name].grad is not None
        }
    return totals, norm


def make_optimizer(model, config):
    optimizer = torch.optim.AdamW(trainable_parameters(model).values(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)

    def learning_rate_factor(step):
        if step < config.warmup_updates:
            return (step + 1) / config.warmup_updates
        progress = (step - config.warmup_updates) / max(1, config.max_updates - config.warmup_updates)
        if config.scheduler == "linear":
            return max(0.0, 1 - progress)
        if config.scheduler == "cosine":
            return (1 + math.cos(math.pi * min(1, progress))) / 2
        return 1.0

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)


def epoch_order(indices, seed, epoch):
    generator = torch.Generator().manual_seed((seed + epoch) % 2**63)
    return [indices[i] for i in torch.randperm(len(indices), generator=generator).tolist()]


def merge_window(state, window):
    for key in ("examples", "input_tokens", "supervised_tokens", "weighted_numerator", "weight_denominator",
                "unweighted_numerator", "empty_microbatches", "empty_windows", "cache_read_seconds",
                "forward_backward_seconds", "optimizer_seconds"):
        setattr(state, key, getattr(state, key) + getattr(window, key))
    for total, part in ((state.exposure, window.exposure), (state.short_long, window.short_long)):
        for key, row in part.items():
            counts = total.setdefault(key, dict.fromkeys(row, 0))
            for field, value in row.items():
                counts[field] += value


def train(model, dataset, indices, config, optimizer, scheduler, state, *, log, on_update, stop_after, orders=None):
    if (not indices or not 0 <= state.offset < len(indices) or state.epoch < 0
            or not 0 <= state.updates < stop_after <= config.max_updates):
        raise ValueError("Invalid training order, cursor, or optimizer-update budget")
    model.train()
    device = next(model.parameters()).device
    capacity = config.microbatch_size * config.accumulation_steps
    order = orders[state.epoch] if orders is not None else epoch_order(indices, config.seed, state.epoch)
    epoch_had_update = state.offset > 0
    while state.updates < stop_after:
        started = time.perf_counter()
        next_offset = min(state.offset + capacity, len(order))
        window_indices = order[state.offset:next_offset]

        def log_failure(event):
            state.nonfinite_events += 1
            log({**event, "completed_updates": state.updates, "epoch": state.epoch, "offset": state.offset})

        trace = {} if config.trace_updates else None
        window, gradient_norm = accumulate_window(model, dataset, window_indices, config, optimizer, log_failure, trace)
        lr = optimizer.param_groups[0]["lr"]
        if gradient_norm is not None:
            optimizer_started = time.perf_counter()
            optimizer.step()
            scheduler.step()
            if config.profile_compute:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                window.optimizer_seconds = time.perf_counter() - optimizer_started
            if trace is not None:
                trace["adapter_sha256"] = initialization_id(model)
            state.updates += 1
            epoch_had_update = True

        merge_window(state, window)
        state.offset = next_offset
        finished_epoch = state.offset == len(order)
        if finished_epoch:
            state.epoch += 1
            state.offset = 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            state.peak_gpu_allocated_bytes = max(state.peak_gpu_allocated_bytes, torch.cuda.max_memory_allocated(device))
            state.peak_gpu_reserved_bytes = max(state.peak_gpu_reserved_bytes, torch.cuda.max_memory_reserved(device))
        seconds = time.perf_counter() - started
        state.wall_seconds += seconds
        event = {**asdict(window), **ratios(window), "event": "update" if gradient_norm is not None else "empty_window",
                 "updates": state.updates, "epoch": state.epoch, "offset": state.offset,
                 "sample_indices": window_indices, "learning_rate": lr, "gradient_norm": gradient_norm,
                 "peak_gpu_allocated_bytes": state.peak_gpu_allocated_bytes,
                 "peak_gpu_reserved_bytes": state.peak_gpu_reserved_bytes, "wall_seconds": seconds, **(trace or {})}
        log(event)
        if gradient_norm is not None:
            on_update(state)
        if finished_epoch:
            if not epoch_had_update:
                raise ValueError("An entire training cohort had no supervised positions")
            epoch_had_update = False
            if state.updates < stop_after:
                order = orders[state.epoch] if orders is not None else epoch_order(indices, config.seed, state.epoch)
    return state
