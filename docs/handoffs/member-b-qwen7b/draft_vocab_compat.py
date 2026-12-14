"""Align a draft's padded output dimension with a tokenizer-compatible target.

This helper is for the Qwen2.5-7B / Qwen2.5-0.5B diagnostic. It does not
change or save the draft checkpoint. Call it after both models are loaded and
after confirming their tokenizers have identical ID maps and chat templates.
"""

from __future__ import annotations

import torch


def align_draft_output_vocab(draft, target, tokenizer):
    """Resize the draft in memory and mask output rows with no tokenizer ID.

    The target logits remain untouched. The draft can still consume any token
    emitted by the target because its input embedding is resized to the target
    config width. Extra non-token input rows are zeroed; extra draft output
    rows are masked so they cannot be proposed.

    Returns metadata suitable for benchmark provenance.
    """
    draft_width = int(draft.config.vocab_size)
    target_width = int(target.config.vocab_size)
    token_count = len(tokenizer)
    vocab = tokenizer.get_vocab()
    expected_ids = set(range(token_count))
    if set(vocab.values()) != expected_ids:
        raise ValueError("Tokenizer IDs must be contiguous from zero")
    if draft_width < token_count or target_width < token_count:
        raise ValueError("A model output dimension is smaller than the tokenizer")
    if draft_width > target_width:
        raise ValueError("Draft output dimension exceeds target output dimension")

    if draft_width < target_width:
        draft.resize_token_embeddings(target_width, mean_resizing=False)
    if draft.config.vocab_size != target.config.vocab_size:
        raise ValueError("Draft and target output dimensions did not align")

    with torch.no_grad():
        draft.get_input_embeddings().weight[token_count:].zero_()

    def mask_non_token_logits(_module, _inputs, logits):
        if logits.shape[-1] != target_width:
            raise ValueError("Draft output width changed after compatibility setup")
        if token_count == target_width:
            return logits
        logits = logits.clone()
        logits[..., token_count:] = float("-inf")
        return logits

    handle = draft.get_output_embeddings().register_forward_hook(mask_non_token_logits)
    metadata = {
        "draft_original_config_vocab_size": draft_width,
        "target_config_vocab_size": target_width,
        "tokenizer_vocab_size": token_count,
        "draft_runtime_output_vocab_size": int(draft.config.vocab_size),
        "draft_non_token_logits_masked_from": token_count,
        "draft_vocab_resize_is_in_memory_only": True,
    }
    return metadata, handle
