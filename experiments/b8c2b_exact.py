"""B8-C2-B: frozen history ablation and uninstrumented V0 with a graph draft."""
from pathlib import Path
import gc,json,sys,time
import torch
from experiments.b8c2 import setup,read,load,inputs,cached,sync
from decoding.segmented_draft import SegmentedDraft as GraphDraft

OUT=Path('runs/b8c2b_exact')


def trace(model,ids,ref):
    out=model(input_ids=ids,logits_to_keep=1,use_cache=True)
    pred=[out.logits[0,-1].argmax()]
    tokens=ids.new_tensor([ref])
    ms=[]
    gpu=[]
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    b.record()
    for i in range(len(ref)-1):
        sync()
        t=time.perf_counter()
        a.record()
        out=model(input_ids=tokens[:,i:i+1],past_key_values=out.past_key_values,use_cache=True,logits_to_keep=1)
        b.record()
        sync()
        ms.append((time.perf_counter()-t)*1000)
        gpu.append(a.elapsed_time(b))
        pred.append(out.logits[0,-1].argmax())
    return dict(pred=torch.stack(pred).tolist(),wall=ms,event=gpu)


@torch.inference_mode()
def run(part):
    assert __debug__ and torch.cuda.device_count()==1
    start=time.monotonic()
    tok,cfg,data=setup('bf16')
    clean=read(Path(f'runs/b8c1/timing{part}.json'))['rows']
    refs={r['sample']:r['ids'] for r in clean if r['method']=='AR'}
    assert len(refs)==9-part
    target=load(cfg,'T')
    eos=target.generation_config.eos_token_id
    stream=(OUT/f'{part}.jsonl').open('x')
    def save(**kw):
        print(json.dumps(dict(**kw,elapsed=time.monotonic()-start)),file=stream,flush=True)
    for name in ['M0','M3']:
        base=load(cfg,name)
        sync()
        t=time.monotonic()
        draft=GraphDraft(base)
        draft.capture()
        sync()
        save(name=name,phase='setup',seconds=time.monotonic()-t,gpu=str(torch.cuda.get_device_properties()))
        for s,ref in refs.items():
            assert data[s]['split']=='validation'
            ids=inputs(tok,data[s])['prompt'][None].cuda()

            trace(draft,ids,ref)
            for variant in ['dynamic','graph']:

                model=base if variant=='dynamic' else draft
                trials=[trace(model,ids,ref) for _ in range(3 if variant=='graph' else 1)]
                save(name=name,s=s,phase=variant,trials=trials)
                if variant=='dynamic':
                    baseline=trials[0]['pred']
                    fixed=baseline
                if variant=='graph':
                    assert all(x['pred']==fixed for x in trials), (s,name)
            print(name,s,'draft differences',sum(a!=b for a,b in zip(baseline,fixed)),flush=True)
        del model,base,draft
        gc.collect()
        torch.cuda.empty_cache()
    for name in ['M0','M3']:
        draft=GraphDraft(load(cfg,name))
        draft.capture()
        for s,ref in refs.items():
            ids=inputs(tok,data[s])['prompt'][None].cuda()
            for rep in range(4):
                for k in ([0,1,4,8] if rep%2==0 else [8,4,1,0]):
                    torch.cuda.reset_peak_memory_stats()
                    result=(cached.speculative_cached(target,draft,ids,128,k,eos,shared_vocab_size=len(tok))
                            if k else cached.target_cached(target,ids,128,eos))
                    save(name=name,s=s,phase='generation',k=k,rep=rep,ids=result.token_ids,
                         proposed=result.proposed_tokens,accepted=result.accepted_tokens,
                         verify=result.verification_rounds,decode=result.decode_seconds,total=result.total_seconds,
                         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
                    assert result.token_ids==ref,(s,name,k)
                    if k:
                        orig=next(x for x in clean if x['sample']==s and x['method']==name and x['k']==k)
                        assert [result.proposed_tokens,result.accepted_tokens,result.verification_rounds]==[orig[f] for f in ['proposed','accepted','rounds']],(s,name,k)
            print('exact',name,s,time.monotonic()-start,flush=True)
        del draft
        gc.collect()
        torch.cuda.empty_cache()
    print('complete',flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
