"""Pass-three FP16 validation parity barrier, then optional clean measurements."""
from collections import Counter
import json
import sys
import time
from unittest.mock import patch

import torch
from decoding import cached
from evaluation import b8_train as pilot
from experiments.b8b_cache import R,read,setup,digest,inputs,atomic,peaks
from experiments.b8b_fit import METHODS


@torch.inference_mode()
def run(part,phase):
    start=time.monotonic()
    assert phase in ['parity','timing'] and part in [0,1]
    tok,cfg,data=setup('bf16')
    base=read(R/'fp16-sdpa.json')['cases']+read(R/'fp16-extra.json')['cases']
    assert len(base)==51 and all(r['ref']==r['spec'] for r in base)
    refs={r['sample']:r['ref'] for r in base}
    assert len(refs)==17
    if phase=='timing':
        for i in range(2):
            gate=read(R/f'parity{i}.json')
            assert gate['complete'] and all(r['exact'] for r in gate['rows'])
    target=pilot.load_role(cfg,'target','cuda',torch.float16)
    target.set_attn_implementation('sdpa')
    eos=target.generation_config.eos_token_id
    drafts={}
    for name in ['M0',*METHODS]:
        if name=='M0':
            draft=pilot.load_role(cfg,'draft','cuda',torch.float16)
        else:
            info=read(R/(name+'.json'))
            c=info['checkpoints'][2]
            path=R/name/c['file']
            assert c['step']==324 and c['sha256']==digest(path)
            draft=pilot.student(cfg)
            pilot.restore_initial_adapter(draft,path)
            assert pilot.initialization_id(draft)==c['fingerprint']
            draft=draft.eval().merge_and_unload().half().cuda()
        draft.set_attn_implementation('sdpa')
        drafts[name]=draft
    out=R/f'{phase}{part}.json'
    assert not out.exists()
    rows=[]
    def save(done=False):
        atomic(out,dict(complete=done,rows=rows,seconds=time.monotonic()-start,peaks=peaks(),
                        gpu=str(torch.cuda.get_device_properties()),precision='fp16',budget=128))
    for j,sample in enumerate(list(refs)[part::2]):
        x=data[sample]
        assert x['split']=='validation'
        ids=inputs(tok,x)['prompt'][None].cuda()
        ref=refs[sample]
        def call(name,k):
            if not k:
                return cached.target_cached(target,ids,128,eos)
            return cached.speculative_cached(target,drafts[name],ids,128,k,eos,shared_vocab_size=len(tok))
        tasks=[('AR',0)]+[(name,k) for name in drafts for k in [1,4,8]]
        if phase=='timing':
            assert call('AR',0).token_ids==ref and call('M0',4).token_ids==ref
        order=tasks if j%2==0 else tasks[::-1]
        for name,k in order:
            torch.cuda.reset_peak_memory_stats()
            counts=Counter()
            if phase=='parity':
                original=cached.ForwardProfiler.forward
                def record(self,m,t,cache=None,count=1,phase='decode'):
                    counts[phase]+=1
                    return original(self,m,t,cache,count,phase)
                with patch.object(cached.ForwardProfiler,'forward',record):
                    result=call(name,k)
            else:
                result=call(name,k)
            ok=result.token_ids==ref
            rows.append(dict(sample=sample,dataset=x['dataset_name'],method=name,k=k,exact=ok,
                       ids=result.token_ids,committed=len(result.token_ids),rounds=result.verification_rounds,
                       calls=dict(counts),accepted=result.accepted_tokens,proposed=result.proposed_tokens,
                       unaccepted=result.proposed_tokens-result.accepted_tokens,corrections=result.correction_tokens,
                       decode=result.decode_seconds,total=result.total_seconds,peak=peaks()))
            if not ok:
                print('mismatch',name,sample,k,flush=True)
                save()
                if phase=='timing':
                    raise RuntimeError('timed output mismatch')
        print(sample,len(rows),time.monotonic()-start,flush=True)
        save()
    save(True)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
