from types import SimpleNamespace

import pytest
import torch

from decoding.greedy import speculative_greedy, target_greedy
from evaluation.smoke import run_smoke


class LookupModel(torch.nn.Module):
    """Known next-token table exercises accept, reject, EOS, and bonus paths."""

    def __init__(self, offset=1, wrong_at=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(vocab_size=7, max_position_embeddings=128)
        self.offset, self.wrong_at = offset, wrong_at
        self.eval()

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids, use_cache, logits_to_keep):
        assert use_cache is False
        ids = input_ids[:, -logits_to_keep:]
        next_ids = (ids + self.offset) % self.config.vocab_size
        if self.wrong_at is not None:
            next_ids = torch.where(ids == self.wrong_at, (next_ids + 1) % 7, next_ids)
        logits = torch.full((*ids.shape, 7), -10.0)
        logits.scatter_(-1, next_ids.unsqueeze(-1), 10.0)
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("draft_length", [1, 2, 4, 16])
@pytest.mark.parametrize("budget", [0, 1, 3, 8, 17])
@pytest.mark.parametrize("kind", ["identical", "reject", "partial"])
def test_matches_known_target_and_accounts_for_every_token(draft_length, budget, kind):
    target = LookupModel()
    draft = LookupModel(offset=2) if kind == "reject" else LookupModel(wrong_at=3 if kind == "partial" else None)
    prompt = torch.tensor([[1]])
    expected = [(2 + i) % 7 for i in range(budget)]
    result = speculative_greedy(target, draft, prompt, budget, draft_length)
    assert target_greedy(target, prompt, budget).token_ids == expected
    assert result.token_ids == expected
    assert result.accepted_tokens <= result.proposed_tokens
    assert len(result.token_ids) == result.accepted_tokens + result.correction_tokens + result.bonus_tokens
    if kind == "reject":
        assert result.accepted_tokens == result.bonus_tokens == 0
        assert result.correction_tokens == budget


@pytest.mark.parametrize("kind", ["identical", "reject", "partial"])
@pytest.mark.parametrize("eos", [2, 3, 4])
def test_eos_stops_accepted_correction_and_bonus_paths(kind, eos):
    target = LookupModel()
    draft = LookupModel(offset=2) if kind == "reject" else LookupModel(wrong_at=3 if kind == "partial" else None)
    prompt = torch.tensor([[1]])
    expected = target_greedy(target, prompt, 16, [eos]).token_ids
    for draft_length in (1, 4, 16):
        result = speculative_greedy(target, draft, prompt, 16, draft_length, [eos])
        assert result.token_ids == expected
        assert result.token_ids[-1] == eos
        assert len(result.token_ids) == result.accepted_tokens + result.correction_tokens + result.bonus_tokens


def test_invalid_inputs_and_context_budget():
    model = LookupModel()
    for prompt, budget in [(torch.tensor([1]), 1), (torch.empty((1, 0), dtype=torch.long), 1),
                           (torch.tensor([[1]]), -1), (torch.tensor([[1]]), 128)]:
        with pytest.raises(ValueError):
            target_greedy(model, prompt, budget)
    with pytest.raises(ValueError):
        speculative_greedy(model, model, torch.tensor([[1]]), 1, 0)
    with pytest.raises(ValueError):
        target_greedy(model.train(), torch.tensor([[1]]), 1)


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_real_tiny_qwen_matches_transformers_greedy(seed, tmp_path):
    report = run_smoke(mode="tiny", device="cpu", seed=seed, output_dir=tmp_path)
    assert report["output_equivalent"]
    assert (tmp_path / "tiny.json").is_file()
