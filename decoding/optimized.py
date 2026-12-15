"""Opt-in batch-one M0 ablations. The benchmark default remains cached.py."""
from dataclasses import dataclass
import time

import torch

from decoding import cached
from decoding.greedy import _append, _eos_set, _validate


@dataclass
class OptimizedResult(cached.CachedResult):
    terminal_tokens: int = 0  # AR-only tail outside speculative rounds


@torch.inference_mode()
def decode(target, draft, input_ids, max_new_tokens, draft_length=4,
           eos_token_ids=None, profile=False, *, variant="V0", shared_vocab_size=None):
    if variant == "V0":
        return cached.speculative_cached(target, draft, input_ids, max_new_tokens,
                                         draft_length, eos_token_ids, profile, shared_vocab_size=shared_vocab_size)
    if variant not in ("V1", "V2", "V3", "V4"):
        raise ValueError("Unknown decoding variant")
    device_ids = variant in ("V1", "V4")
    buffered = variant in ("V2", "V4")
    trim = variant in ("V3", "V4")
    _validate(input_ids, max_new_tokens, [target, draft])
    cached.check_pair(target, draft, shared_vocab_size)
    if draft_length <= 0:
        raise ValueError("Invalid draft length or vocabulary mismatch")
    prompt = input_ids.shape[1]
    result = OptimizedResult([], prefill_tokens=prompt)
    if not max_new_tokens:
        return result
    device = input_ids.device
    profiler = cached.ForwardProfiler(device, profile)
    eos = _eos_set(eos_token_ids)
    cached._sync(device)
    start = time.perf_counter()
    t = profiler.forward(target, input_ids, phase="target_prefill")
    if not trim or max_new_tokens > 1:
        d = profiler.forward(draft, input_ids, phase="draft_prefill")
        dc, draft_next = d.past_key_values, d.logits[0, -1]
    cached._sync(device)
    prefilled = time.perf_counter()
    tc, target_next = t.past_key_values, t.logits[0, -1]
    prefix = input_ids
    if buffered and not (trim and max_new_tokens == 1):
        prefix = input_ids.new_empty((1, prompt + max_new_tokens))
        prefix[:, :prompt].copy_(input_ids)
    end = prompt
    while end < prompt + max_new_tokens:
        remaining = prompt + max_new_tokens - end
        if trim and remaining == 1:
            if target_next is None:
                t = profiler.forward(target, prefix[:, end-1:end], tc, phase="target_tail")
                target_next = t.logits[0, -1]
            result.token_ids.append(int(target_next.argmax()))
            cached.check_ids(result.token_ids[-1:], shared_vocab_size)
            result.terminal_tokens = 1
            break

        limit = min(draft_length, remaining)
        work = prefix
        proposal = []
        first = target_next.argmax() if trim and target_next is not None else None
        if first is not None and not device_ids:
            first = int(first)
        stopped = False
        for i in range(limit):
            suffix = work[:, dc.get_seq_length():end+i]
            if suffix.shape[1]:
                d = profiler.forward(draft, suffix, dc, phase="draft_decode")
                dc, draft_next = d.past_key_values, d.logits[0, -1]
            token = draft_next.argmax()
            if not device_ids:
                token = int(token)
                proposal.append(token)
            if buffered:
                work[0, end+i] = token
            elif device_ids:
                work = torch.cat((work, token.view(1, 1)), dim=1)
            else:
                work = _append(work, [token])

            # A stop means the final candidate needs no successor logits.
            check_first = trim and i == 0 and first is not None
            if device_ids:
                stop = (token != first) if check_first else None
                if i + 1 < limit:
                    for e in eos:
                        stop = (token == e) if stop is None else stop | (token == e)
                stopped = stop is not None and bool(stop)
            else:
                stopped = token in eos or (check_first and token != first)
            if stopped:
                break

        m = i + 1
        # Omit the final input when no successor can be emitted. A rejection
        # retains at most m-1 candidates, so no continuing cache needs that KV.
        omit = trim and (m == remaining or stopped)
        suffix = work[:, tc.get_seq_length():end+m-int(omit)]
        width = suffix.shape[1]
        if width:
            t = profiler.forward(target, suffix, tc, count=width, phase="target_verify")
            tc = t.past_key_values
            preds = t.logits[0].argmax(-1)
        if not trim and target_next is not None:
            first = target_next.argmax()
        if device_ids:
            if first is not None:
                preds = torch.cat((first.view(1), preds)) if width else first.view(1)
            matches = preds[:m] == work[0, end:end+m]
            count = matches.long().cumprod(0).sum().view(1)
            # One transfer for both the branch decision and public output IDs.
            accepted, *values = torch.cat((count, preds)).tolist()
        else:
            values = preds.tolist() if width else []
            if first is not None:
                values.insert(0, int(first))
            accepted = next((j for j, x in enumerate(proposal) if x != values[j]), m)

        correction = int(accepted < m)
        bonus = int(not correction and m < remaining and values[m-1] not in eos)
        committed = accepted + correction + bonus
        emitted = values[:committed]
        if len(emitted) != committed:
            raise AssertionError("Missing target prediction")
        result.rounds.append(dict(output_offset=end-prompt, proposed=m, accepted=accepted,
                                  correction=correction, bonus=bonus,
                                  rejection_index=accepted if correction else None))
        result.proposed_tokens += m
        result.verification_rounds += 1
        result.accepted_tokens += accepted
        result.correction_tokens += correction
        result.bonus_tokens += bonus
        cached.check_ids(emitted, shared_vocab_size)
        result.token_ids.extend(emitted)
        if emitted[-1] in eos or committed == remaining:
            break
        if buffered:
            # Accepted IDs already occupy their slots. Overwrite the first
            # rejected ID (or append bonus). All stale slots stay beyond end.
            prefix[0, end+accepted] = preds[accepted] if device_ids else emitted[-1]
        elif device_ids:
            prefix = torch.cat((prefix, preds[:committed].view(1, -1)), dim=1)
        else:
            prefix = _append(prefix, emitted)
        end += committed
        cached._crop(tc, end-1)
        cached._crop(dc, end-1)
        if tc.get_seq_length() != end-1:
            raise AssertionError("Misaligned target cache")
        target_next = None

    cached._sync(device)
    finish = time.perf_counter()
    result.prefill_seconds = prefilled - start
    result.decode_seconds = finish - prefilled
    result.total_seconds = finish - start
    result.forward_seconds = profiler.finish()
    return result
