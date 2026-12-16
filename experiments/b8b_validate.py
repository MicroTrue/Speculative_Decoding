"""Score one full validation response at a time against all 13 draft states."""
import json
import time
import sys
import numpy as np
import torch
from experiments.b8b_cache import R,read,setup,inputs,evaluate,teacher,peaks,digest,atomic
from experiments.b8b_fit import METHODS
from evaluation import b8_train as pilot


def metrics(logp,draft,row):
    z=pilot.logits(draft,row)[:,:151665]
    q=z.log_softmax(-1)
    p=logp.exp()
    pred=q.argmax(-1)
    mode=logp.argmax(-1)
    vals=torch.stack([(p*(logp-q)).sum(-1),.5*(p-q.exp()).abs().sum(-1),
                      (pred==mode).float(),q.gather(1,mode[:,None]).flatten().exp(),
                      (pred==row['response'].cuda()).float()])
    assert torch.isfinite(vals).all() and vals[0].min()>-1e-5
    return vals.tolist()


@torch.no_grad()
def validate(part):
    start=time.monotonic()
    tok,identity,data=setup('bf16')
    meta=read(R/'manifest.json')
    assert meta['identity']==identity
    draft=pilot.student(identity).eval()
    params=pilot.trainable_parameters(draft)
    states={}
    fingerprints={}
    for name in METHODS:
        info=read(R/(name+'.json'))
        assert info['manifest']==digest(R/'manifest.json') and len(info['checkpoints'])==3
        for i,c in enumerate(info['checkpoints'],1):
            path=R/name/c['file']
            assert digest(path)==c['sha256']
            pilot.restore_initial_adapter(draft,path)
            assert pilot.initialization_id(draft)==c['fingerprint']
            key=f'{name}-{i}'
            states[key]={k:p.detach().clone().cuda() for k,p in params.items()}
            fingerprints[key]=c['sha256']
    draft.cuda()
    params=pilot.trainable_parameters(draft)
    model=teacher(identity,'bf16')
    samples=[x for x in data.values() if x['split']=='validation'][part::2]
    root=R/f'val{part}'
    root.mkdir(exist_ok=True)
    count=0
    for i,x in enumerate(samples):
        path=root/f'{i:03}.json'
        if path.exists():
            r=read(path)
            assert r['sample']==x['sample_id'] and r['checkpoints']==fingerprints and r['identity']==identity
            count+=len(r['positions'])
            continue
        row=inputs(tok,x)
        scores=evaluate(model,row)
        if not i:
            direct=evaluate(model,row,True)
            torch.testing.assert_close(scores['logp'],direct['logp'],rtol=1e-5,atol=1e-5)
            del direct
        p=scores['logp'].cuda()
        with draft.disable_adapter():
            results={'M0':metrics(p,draft,row)}
        for key,state in states.items():
            for k,param in params.items():
                param.copy_(state[k])
            results[key]=metrics(p,draft,row)
        d=x['dataset_name']
        s=scores['sensitivity'].tolist()
        rec=dict(sample=x['sample_id'],group=x['group_id'],dataset=d,identity=identity,checkpoints=fingerprints,
                 context=x.get('target_context_tokens') or x.get('context_bucket') or x['context_tokens'],
                 positions=list(range(x['supervision_start'],x['supervision_end'])),labels=x['response_token_ids'],
                 s=s,entropy=scores['entropy'].tolist(),reference_p=scores['reference_p'].tolist(),
                 teacher=p.argmax(-1).tolist(),q=(1+np.searchsorted(meta['edges'][d],s,side='left')).tolist(),
                 metrics=results)
        atomic(path,rec)
        count+=len(s)
        del p,scores
        if i%10==0:
            print(part,i,count,time.monotonic()-start,peaks(),flush=True)
    atomic(R/f'validation{part}.json',dict(samples=len(samples),positions=count,seconds=time.monotonic()-start,
           peaks=peaks(),gpu=str(torch.cuda.get_device_properties()),
           hashes={p.name:digest(p) for p in sorted(root.glob('*.json'))}))
    print('complete',part,flush=True)


if __name__=='__main__':
    validate(int(sys.argv[1]))
