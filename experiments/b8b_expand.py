"""Hold out ten additional validation prompts for a second parity check."""
import hashlib
import sys
import time

import torch

from experiments.b8b_cache import R,read,setup,inputs,atomic,peaks,teacher
from models.runtime import load_role
from decoding.cached import target_cached,speculative_cached


@torch.inference_mode()
def main(mode):
    start=time.monotonic()
    tok,cfg,data=setup('bf16')
    old=read(R/(mode+'-sdpa.json'))['cases']
    assert len(old)==21 and all(x['exact'] for x in old)
    seen={x['sample'] for x in old}
    groups={}
    for x in data.values():
        if x['split']!='validation' or x['sample_id'] in seen:
            continue
        c=x.get('target_context_tokens') or x.get('context_bucket') or x['context_tokens']
        groups.setdefault((x['dataset_name'],str(c)),[]).append(x)
    assert len(groups)==10
    dtype={'fp16':torch.float16,'fp32':torch.float32}[mode]
    target=teacher(cfg,mode) if mode=='fp32' else load_role(cfg,'target','cuda',dtype)
    draft=load_role(cfg,'draft','cuda',dtype)
    for m in (draft,target):
        m.set_attn_implementation('sdpa')
    eos=target.generation_config.eos_token_id
    cases=[]
    for (d,c),rows in sorted(groups.items()):
        x=min(rows,key=lambda r:hashlib.sha256(r['sample_id'].encode()).digest())
        ids=inputs(tok,x)['prompt'][None].cuda()
        ar=target_cached(target,ids,128,eos)
        for k in [8,4,1]:
            spec=speculative_cached(target,draft,ids,128,k,eos,shared_vocab_size=len(tok))
            cases.append(dict(sample=x['sample_id'],workload=d,bucket=c,k=k,ref=ar.token_ids,
                              spec=spec.token_ids,exact=spec.token_ids==ar.token_ids))
            print(d,c,k,cases[-1]['exact'],flush=True)
            atomic(R/(mode+'-extra.json'),dict(mode=mode,seconds=time.monotonic()-start,
                                                peaks=peaks(),budget=128,cases=cases))


if __name__=='__main__':
    main(sys.argv[1])
