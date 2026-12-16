"""Compare every verification input with B8-C2-A, outside timing runs."""
from experiments.b8c2b_exact import GraphDraft,load,setup,inputs,read,Path,torch,sys,cached,json,OUT
from unittest.mock import patch


@torch.inference_mode()
def run(part):
    tok,cfg,data=setup('bf16')
    target=load(cfg,'T')
    rows=read(Path(f'runs/b8c1/timing{part}.json'))['rows']
    refs={x['sample']:x['ids'] for x in rows if x['method']=='AR'}
    with open(f'runs/b8c2/raw{part}.jsonl') as f:
        cases=[r for r in map(json.loads,f) if r['k'] and r['rep']==0]
    original=cached.ForwardProfiler.forward
    with (OUT/f'blocks{part}.jsonl').open('x') as stream:
        for name in ('M0','M3'):
            model=GraphDraft(load(cfg,name))
            model.capture()
            for r in cases:
                if r['model']!=name:
                    continue
                blocks=[]
                def trace(self,m,x,cache=None,count=1,phase='decode'):
                    if phase=='target_verify':
                        blocks.append([cache.get_seq_length(),x.tolist()[0]])
                    return original(self,m,x,cache,count,phase)
                s=r['sample']
                ids=inputs(tok,data[s])['prompt'][None].cuda()
                with patch.object(cached.ForwardProfiler,'forward',trace):
                    y=cached.speculative_cached(target,model,ids,128,r['k'],target.generation_config.eos_token_id,
                                                 shared_vocab_size=len(tok))
                assert y.token_ids==refs[s]
                ref=[[x[1],x[6]] for x in r['trace'] if x[0]=='target_verify']
                print(json.dumps(dict(model=name,s=s,k=r['k'],blocks=blocks,exact=blocks==ref,
                                       rounds=y.rounds==r['rounds'])),file=stream,flush=True)
            del model
            torch.cuda.empty_cache()
    print('complete',flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
