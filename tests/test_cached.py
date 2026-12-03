from types import SimpleNamespace

import pytest
import torch
from transformers import GenerationConfig

from decoding.cached import speculative_cached, target_cached
from decoding.greedy import target_greedy
from evaluation.smoke import tiny_models


class TableCache:
    def __init__(self):
        self.tokens = None

    def get_seq_length(self):
        return 0 if self.tokens is None else self.tokens.shape[1]

    def crop(self, length):
        self.tokens = self.tokens[:, :length]


class StatefulTable(torch.nn.Module):
    """Prefix-dependent predictions; assert unseen inputs and real crop contents."""
    def __init__(self, kind="target"):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(vocab_size=11, max_position_embeddings=256)
        self.kind = kind
        self.eval()

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids, past_key_values=None, use_cache=False, logits_to_keep=1):
        cache = past_key_values if past_key_values is not None else TableCache()
        previous = cache.get_seq_length()
        all_ids = input_ids if previous == 0 else torch.cat((cache.tokens, input_ids), dim=1)
        # Every next prediction depends on the entire prefix, exposing stale KV.
        cumulative = all_ids.cumsum(1)
        prediction = (cumulative + torch.arange(all_ids.shape[1])[None] + 1) % 11
        if self.kind == "reject":
            prediction = (prediction + 1) % 11
        if self.kind == "partial":
            prediction = (prediction + (torch.arange(all_ids.shape[1])[None] % 3 == 1)) % 11
        logits = torch.full((1, all_ids.shape[1], 11), -10.)
        logits.scatter_(-1, prediction.unsqueeze(-1), 10.)
        if use_cache:
            cache.tokens = all_ids.clone()
            logits = logits[:, previous:]
        return SimpleNamespace(logits=logits[:, -logits_to_keep:], past_key_values=cache)


@pytest.mark.parametrize("kind", ["target", "partial", "reject"])
@pytest.mark.parametrize("budget", [0, 1, 2, 7, 31])
@pytest.mark.parametrize("k", [1, 2, 4, 16])
@pytest.mark.parametrize("eos", [None, [2, 8]])
def test_cached_rollbacks_eos_and_output_budgets(kind, budget, k, eos):
    target, draft = StatefulTable(), StatefulTable(kind)
    prompt = torch.tensor([[1, 5, 3]])
    expected = target_greedy(target, prompt, budget, eos).token_ids
    assert target_cached(target, prompt, budget, eos).token_ids == expected
    result = speculative_cached(target, draft, prompt, budget, k, eos)
    assert result.token_ids == expected
    assert result.accepted_tokens <= result.proposed_tokens
    assert sum(row['accepted'] for row in result.rounds) == result.accepted_tokens
    assert len(expected) == result.accepted_tokens + result.correction_tokens + result.bonus_tokens
    if kind == 'reject':
        assert result.accepted_tokens == result.bonus_tokens == 0
    if kind == 'target':
        assert result.accepted_tokens == result.proposed_tokens


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_tiny_cached_matches_uncached_and_hf(seed, backend):
    torch.manual_seed(seed)
    target, draft = tiny_models('cpu', torch.float32)
    target.set_attn_implementation(backend)
    draft.set_attn_implementation(backend)
    ids = torch.tensor([[1, 5, 7]])
    expected = target_greedy(target, ids, 24, [2]).token_ids
    policy = GenerationConfig(max_new_tokens=24, do_sample=False, eos_token_id=2,
                              pad_token_id=0, use_cache=True)
    assert target.generate(ids, generation_config=policy, attention_mask=torch.ones_like(ids))[0,3:].tolist() == expected
    assert target_cached(target, ids, 24, [2]).token_ids == expected
    for k in (1, 4, 8):
        assert speculative_cached(target, draft, ids, 24, k, [2]).token_ids == expected


def test_cached_validation_and_profile():
    model = StatefulTable()
    ids = torch.tensor([[1, 4]])
    with pytest.raises(ValueError):
        speculative_cached(model, model, ids, 8, 0)
    with pytest.raises(ValueError):
        target_cached(model, ids, 256)
    result = speculative_cached(model, model, ids, 8, 4, profile=True)
    assert result.total_seconds >= result.prefill_seconds > 0
    assert result.decode_seconds > 0
    assert 'target_verify' in result.forward_seconds
