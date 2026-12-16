"""Separate kernel census on the first frozen PG-19 prompt."""
import json
from unittest.mock import patch
import torch
from torch.profiler import profile,ProfilerActivity
from experiments.b8c2 import OUT,read,setup,inputs,load,original,cached,Path,sync


@torch.inference_mode()
def main():
    tok,cfg,data=setup('bf16')
    rows=read(Path('runs/b8c1/timing0.json'))['rows']
    s=next(x['sample'] for x in rows if x['dataset']=='pg19')
    ids=inputs(tok,data[s])['prompt'][None].cuda()
    ref=next(x['ids'] for x in rows if x['sample']==s and x['method']=='AR')
    target=load(cfg,'T')
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]):
        torch.ones(16,device='cuda').sum()
        sync()
    for name in ['M0','M3']:
        draft=load(cfg,name)
        def call():
            out=cached.speculative_cached(target,draft,ids,128,4,target.generation_config.eos_token_id,
                                          shared_vocab_size=len(tok))
            assert out.token_ids==ref
        call()
        seen={}
        def instrument(self,m,x,cache=None,count=1,phase='decode'):
            length=0 if cache is None else int(cache.get_seq_length())
            key=phase
            if phase=='target_verify' and x.size(1)!=5 or phase=='draft_decode' and x.size(1)!=1:
                return original(self,m,x,cache,count,phase)
            if key in seen:
                return original(self,m,x,cache,count,phase)
            sync()
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                out=original(self,m,x,cache,count,phase)
                sync()
            events=[[e.name,e.device_time_total] for e in prof.events() if 'CUDA' in str(e.device_type)]
            seen[key]=dict(sample=s,past=length,width=x.size(1),kernels_us=events)
            print(name,key,len(events),flush=True)
            return out
        with patch.object(cached.ForwardProfiler,'forward',instrument):
            call()
            ar=cached.target_cached(target,ids,128,target.generation_config.eos_token_id)
            assert ar.token_ids==ref
        (OUT/f'kernels-{name}.json').write_text(json.dumps(seen))
        del draft
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
