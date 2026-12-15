"""Batch-one KV-cached raw greedy decoding with speculative cache rollback.

No sampling or generation processors. GPU timings synchronize at request and
prefill boundaries; optional CUDA events profile forward passes without adding
per-forward synchronization. Cache synchronization work is included in decode.
"""

from dataclasses import dataclass, field
import time

import torch

from decoding.greedy import DecodeResult, _append, _eos_set, _validate


@dataclass
class CachedResult(DecodeResult):
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    total_seconds: float = 0.0
    prefill_tokens: int = 0
    rounds: list[dict] = field(default_factory=list)
    forward_seconds: dict = field(default_factory=dict)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class ForwardProfiler:
    def __init__(self, device, enabled):
        self.device, self.enabled = device, enabled
        self.records = []

    def forward(self, model, ids, cache=None, count=1, phase="decode"):
        if ids.shape[1] == 0:
            raise ValueError("Cached forward requires a nonempty uncached suffix")
        if self.enabled and self.device.type == "cuda":
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        elif self.enabled:
            begin = time.perf_counter()
        output = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=count)
        if self.enabled:
            if self.device.type == "cuda":
                end.record()
                self.records.append((phase, begin, end))
            else:
                self.records.append((phase, time.perf_counter() - begin))
        return output

    def finish(self):
        totals = {}
        for record in self.records:
            phase = record[0]
            duration = (record[1].elapsed_time(record[2]) / 1000
                        if self.device.type == "cuda" else record[1])
            totals[phase] = totals.get(phase, 0.0) + duration
        return totals


def _crop(cache, length):
    # Never attempt to extend an unprocessed draft cache after a bonus token.
    length = min(length, cache.get_seq_length())
    cache.crop(length)
    if cache.get_seq_length() != length:
        raise AssertionError("KV cache crop failed")


@torch.inference_mode()
def target_cached(model, input_ids, max_new_tokens, eos_token_ids=None, profile=False):
    _validate(input_ids, max_new_tokens, [model])
    result = CachedResult([], prefill_tokens=input_ids.shape[1])
    if max_new_tokens == 0:
        return result
    profiler = ForwardProfiler(input_ids.device, profile)
    eos = _eos_set(eos_token_ids)
    _sync(input_ids.device)
    start = time.perf_counter()
    output = profiler.forward(model, input_ids, phase="target_prefill")
    _sync(input_ids.device)
    prefilled = time.perf_counter()
    cache, logits = output.past_key_values, output.logits[0, -1]
    for index in range(max_new_tokens):
        token = int(logits.argmax())
        result.token_ids.append(token)
        if token in eos or index + 1 == max_new_tokens:
            break
        output = profiler.forward(model, input_ids.new_tensor([[token]]), cache,
                                  phase="target_decode")
        cache, logits = output.past_key_values, output.logits[0, -1]
    _sync(input_ids.device)
    end = time.perf_counter()
    result.prefill_seconds = prefilled - start
    result.decode_seconds = end - prefilled
    result.total_seconds = end - start
    result.forward_seconds = profiler.finish()
    return result


@torch.inference_mode()
def speculative_cached(target, draft, input_ids, max_new_tokens, draft_length=4,
                       eos_token_ids=None, profile=False, *, shared_vocab_size=None):
    _validate(input_ids, max_new_tokens, [target, draft])
    if draft_length <= 0:
        raise ValueError("draft_length must be positive")
    check_pair(target, draft, shared_vocab_size)
    result = CachedResult([], prefill_tokens=input_ids.shape[1])
    if max_new_tokens == 0:
        return result
    profiler = ForwardProfiler(input_ids.device, profile)
    eos = _eos_set(eos_token_ids)
    _sync(input_ids.device)
    start = time.perf_counter()
    target_output = profiler.forward(target, input_ids, phase="target_prefill")
    draft_output = profiler.forward(draft, input_ids, phase="draft_prefill")
    _sync(input_ids.device)
    prefilled = time.perf_counter()
    target_cache, draft_cache = target_output.past_key_values, draft_output.past_key_values
    target_next, draft_next = target_output.logits[0, -1], draft_output.logits[0, -1]
    prefix = input_ids
    while len(result.token_ids) < max_new_tokens:
        remaining = max_new_tokens - len(result.token_ids)
        proposal = []
        draft_prefix = prefix
        for _ in range(min(draft_length, remaining)):
            unseen = draft_prefix[:, draft_cache.get_seq_length():]
            if unseen.shape[1]:
                output = profiler.forward(draft, unseen, draft_cache, phase="draft_decode")
                draft_cache, draft_next = output.past_key_values, output.logits[0, -1]
            token = int(draft_next.argmax())
            proposal.append(token)
            draft_prefix = _append(draft_prefix, [token])
            if token in eos:
                break
        result.proposed_tokens += len(proposal)
        result.verification_rounds += 1
        # The first round has a fully prefetched target cache and its next-token
        # logits. Later rounds leave the last emitted correction/bonus pending
        # and verify it together with the proposals in one target forward.
        unseen = draft_prefix[:, target_cache.get_seq_length():]
        needed = len(proposal) + (target_next is None)
        output = profiler.forward(target, unseen, target_cache, count=needed,
                                  phase="target_verify")
        target_cache = output.past_key_values
        predictions = output.logits[0].argmax(-1).tolist()
        if target_next is not None:
            predictions = [int(target_next.argmax())] + predictions
        if len(predictions) != len(proposal) + 1:
            raise AssertionError("Verification predictions are misaligned")
        emitted = []
        accepted = 0
        correction = bonus = 0
        for index, token in enumerate(proposal):
            if token != predictions[index]:
                emitted.append(predictions[index])
                correction = 1
                break
            emitted.append(token)
            accepted += 1
            if token in eos:
                break
        else:
            if len(emitted) < remaining and emitted[-1] not in eos:
                emitted.append(predictions[-1])
                bonus = 1
        result.accepted_tokens += accepted
        result.correction_tokens += correction
        result.bonus_tokens += bonus
        result.rounds.append({"output_offset": len(result.token_ids), "proposed": len(proposal),
                              "accepted": accepted, "correction": correction, "bonus": bonus,
                              "rejection_index": accepted if correction else None})
        check_ids(emitted, shared_vocab_size)
        result.token_ids.extend(emitted)
        if emitted[-1] in eos or len(result.token_ids) == max_new_tokens:
            break
        prefix = _append(prefix, emitted)
        pending_length = prefix.shape[1] - 1
        _crop(target_cache, pending_length)
        _crop(draft_cache, pending_length)
        if target_cache.get_seq_length() != pending_length:
            raise AssertionError("Target cache is not aligned to the pending token")
        target_next = draft_next = None
    _sync(input_ids.device)
    end = time.perf_counter()
    if len(result.token_ids) != result.accepted_tokens + result.correction_tokens + result.bonus_tokens:
        raise AssertionError("Generated-token accounting failed")
    result.prefill_seconds = prefilled - start
    result.decode_seconds = end - prefilled
    result.total_seconds = end - start
    result.forward_seconds = profiler.finish()
    return result


def check_pair(target, draft, support):
    t, d = target.config.vocab_size, draft.config.vocab_size
    if support is None and t != d:
        raise ValueError("Draft and target vocabularies differ")
    if support is not None and not 0 < support <= d <= t:
        raise ValueError("Unsafe shared vocabulary dimensions")


def check_ids(tokens, support):
    # Raw target decisions must never be silently remapped or masked.
    if support is not None and any(x >= support or x < 0 for x in tokens):
        raise ValueError("Target selected an ID outside tokenizer support")
