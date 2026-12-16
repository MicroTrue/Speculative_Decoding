"""B8-C2-A. Forward measurements only, never use instrumented request times as clean timings."""
import gc
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
import torch
from decoding import cached
from evaluation import b8_train as pilot
from experiments.b8b_cache import R, read, setup, digest, inputs

OUT=Path('runs/b8c2')
original=cached.ForwardProfiler.forward
sync=torch.cuda.synchronize


def load(cfg,name):
    if name=='M3':
        c=read(R/'M3.json')['checkpoints'][0]
        path=R/'M3'/c['file']
        assert c['step']==108 and digest(path)==c['sha256']
        model=pilot.student(cfg)
        pilot.restore_initial_adapter(model,path)
        assert pilot.initialization_id(model)==c['fingerprint']
        model=model.eval().merge_and_unload().half().cuda()
    else:
        model=pilot.load_role(cfg,'target' if name=='T' else 'draft','cuda',torch.float16)
    model.set_attn_implementation('sdpa')
    return model


def history(model,ids,ref,check):
    f=cached.ForwardProfiler(ids.device,False)
    out=f.forward(model,ids,phase='prefill')
    preds=[out.logits[0,-1].argmax()]
    tokens=ids.new_tensor([ref])
    for i in range(len(ref)-1):
        out=f.forward(model,tokens[:,i:i+1],out.past_key_values,phase='step')
        preds.append(out.logits[0,-1].argmax())
    if check:
        assert torch.stack(preds).tolist()==ref


def measure(stream,s,ids,ref,name,res,k,model,target,expected):
    def call():
        if not k:
            history(model,ids,ref,name=='T')
            return
        result=cached.speculative_cached(target,model,ids,128,k,target.generation_config.eos_token_id,
                                         shared_vocab_size=151665)
        assert result.token_ids==ref
        assert (result.accepted_tokens,result.proposed_tokens,result.verification_rounds)==tuple(
            expected[key] for key in ('accepted','proposed','rounds'))
        return result
    call()
    sync()
    for rep in range(3):
        trace=[]
        def measured(self,m,x,cache=None,count=1,phase='decode'):
            length=0 if cache is None else int(cache.get_seq_length())
            block=x.tolist()[0] if phase=='target_verify' else None
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            b.record()
            sync()
            t=time.perf_counter()
            a.record()
            out=original(self,m,x,cache,count,phase)
            b.record()
            sync()
            wall=(time.perf_counter()-t)*1000
            trace.append([phase,length,x.shape[1],count,a.elapsed_time(b),wall,block])
            return out
        torch.cuda.reset_peak_memory_stats()
        with patch.object(cached.ForwardProfiler,'forward',measured):
            result=call()
        record=dict(sample=s,context=ids.size(1),tokens=len(ref),model=name,res=res,k=k,rep=rep,
                    peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                    trace=trace,rounds=result.rounds if k else [])
        print(json.dumps(record,separators=(',',':')),file=stream,flush=True)


@torch.inference_mode()
def run(part):
    assert __debug__ and torch.cuda.device_count()==1
    start=time.monotonic()
    tok,cfg,data=setup('bf16')
    rows=read(Path(f'runs/b8c1/timing{part}.json'))['rows']
    refs={r['sample']:r['ids'] for r in rows if r['method']=='AR'}
    expected={(r['sample'],r['method'],r['k']):r for r in rows}
    assert len(refs)==9-part and all(r['exact'] and r['ids']==refs[r['sample']] for r in rows)
    print(torch.__version__,torch.cuda.get_device_properties(),flush=True)
    with (OUT/f'raw{part}.jsonl').open('x') as stream:
        for pair in [('T',),('M0',),('M3',),('T','M0'),('T','M3')]:
            models={n:load(cfg,n) for n in pair}
            res='+'.join(pair)
            for s,ref in refs.items():
                assert data[s]['split']=='validation'
                ids=inputs(tok,data[s])['prompt'][None].cuda()
                for n in pair:
                    measure(stream,s,ids,ref,n,res,0,models[n],None,None)
                if len(pair)==2:
                    for k in [1,4,8]:
                        measure(stream,s,ids,ref,pair[1],res,k,models[pair[1]],models['T'],
                                expected[s,pair[1],k])
                print(res,s,round(time.monotonic()-start,1),flush=True)
            del models
            gc.collect()
            torch.cuda.empty_cache()
    print('complete',time.monotonic()-start,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
