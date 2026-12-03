"""Uncached, batch-one raw greedy reference decoders for correctness checks.

These implementations deliberately recompute prefixes. They establish output
and accounting correctness, and must not be used to claim inference speedups.
The models must accept Qwen2's logits_to_keep argument. No sampling, repetition
penalties, or other generation processors are applied.
"""

from dataclasses import dataclass

import torch


@dataclass
class DecodeResult:
    token_ids: list[int]
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    verification_rounds: int = 0
    correction_tokens: int = 0
    bonus_tokens: int = 0


def _validate(input_ids, max_new_tokens, models):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty tokenized prompt")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    for model in models:
        if model.training:
            raise ValueError("Put models in eval mode before decoding")
        if model.device != input_ids.device:
            raise ValueError("Model and input must be on the same device")
        if input_ids.shape[1] + max_new_tokens > model.config.max_position_embeddings:
            raise ValueError("Prompt plus generation budget exceeds the model context limit")


def _eos_set(eos_token_ids):
    if eos_token_ids is None:
        return set()
    return {eos_token_ids} if isinstance(eos_token_ids, int) else set(eos_token_ids)


def _append(prefix, tokens):
    return torch.cat((prefix, prefix.new_tensor([tokens])), dim=1)


def _logits(model, prefix, count=1):
    return model(input_ids=prefix, use_cache=False, logits_to_keep=count).logits


@torch.inference_mode()
def target_greedy(model, input_ids, max_new_tokens, eos_token_ids=None):
    _validate(input_ids, max_new_tokens, [model])
    eos = _eos_set(eos_token_ids)
    prefix = input_ids
    result = DecodeResult([])
    for _ in range(max_new_tokens):
        token = int(_logits(model, prefix)[0, -1].argmax())
        result.token_ids.append(token)
        if token in eos:
            break
        prefix = _append(prefix, [token])
    return result


@torch.inference_mode()
def speculative_greedy(target, draft, input_ids, max_new_tokens, draft_length=4,
                       eos_token_ids=None):
    _validate(input_ids, max_new_tokens, [target, draft])
    if draft_length <= 0:
        raise ValueError("draft_length must be positive")
    if target.device != draft.device or target.device != input_ids.device:
        raise ValueError("Reference decoding requires both models and input on the same device")
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("Draft and target must share an output vocabulary")
    eos = _eos_set(eos_token_ids)
    prefix = input_ids
    result = DecodeResult([])
    while len(result.token_ids) < max_new_tokens:
        remaining = max_new_tokens - len(result.token_ids)
        proposal = []
        draft_prefix = prefix
        for _ in range(min(draft_length, remaining)):
            token = int(_logits(draft, draft_prefix)[0, -1].argmax())
            proposal.append(token)
            draft_prefix = _append(draft_prefix, [token])
            if token in eos:
                break
        result.proposed_tokens += len(proposal)
        result.verification_rounds += 1
        # Final k+1 positions predict the k draft proposals and a possible bonus.
        predictions = _logits(target, draft_prefix, len(proposal) + 1)[0].argmax(-1).tolist()
        emitted = []
        for index, token in enumerate(proposal):
            if token != predictions[index]:
                emitted.append(predictions[index])
                result.correction_tokens += 1
                break
            emitted.append(token)
            result.accepted_tokens += 1
            if token in eos:
                break
        else:
            if len(emitted) < remaining and emitted[-1] not in eos:
                emitted.append(predictions[-1])
                result.bonus_tokens += 1
        result.token_ids.extend(emitted)
        if emitted[-1] in eos:
            break
        prefix = _append(prefix, emitted)
    return result
