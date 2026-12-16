import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from evaluation.b8_supervision import support_logp
from decoding.optimized import decode


def test_padding_conditioning():
    a=torch.tensor([[2.,1.,9.]])
    b=torch.tensor([[2.,1.,-3.,7.]])
    torch.testing.assert_close(support_logp(a,2),support_logp(b,2))
    assert torch.allclose(support_logp(a,2).exp().sum(),torch.tensor(1.))
    with pytest.raises(ValueError):
        support_logp(a,4)


def test_native_greedy():
    torch.manual_seed(42)
    def model(n):
        return Qwen2ForCausalLM(Qwen2Config(vocab_size=n,hidden_size=16,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,intermediate_size=32,
            max_position_embeddings=64,eos_token_id=None,pad_token_id=0)).eval()
    t,d=model(31),model(27)
    with torch.no_grad():
        t.lm_head.weight[24:]=0
        d.lm_head.weight[24:]=0
    ids=torch.tensor([[2,3,4]])
    ref=t.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=12,do_sample=False)[0,3:].tolist()
    with pytest.raises(ValueError):
        decode(t,d,ids,12)
    for v in ['V0','V1','V2','V3','V4']:
        assert decode(t,d,ids,12,variant=v,shared_vocab_size=24).token_ids==ref
        with pytest.raises(ValueError):
            decode(t,d,ids,12,variant=v,shared_vocab_size=1)
