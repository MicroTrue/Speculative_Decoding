"""Post-pilot paired teacher diagnostics and optional historical adapter transfer."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from evaluation.b8_train import read_data, score, benchmark
from evaluation.adapters import load_adapter
from models.runtime import load_role
from models.prepare_models import MODEL_CONFIG


def corr(x,y):
    if len(x)<2 or not np.std(x) or not np.std(y):
        return None
    return float(np.corrcoef(x,y)[0,1])


def rank(x):
    return [sum(x<v)+.5*sum(x==v) for v in x]


def cat(rows, key):
    return np.concatenate([r[key] for r in rows])


def compare(root, transfer):
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,train,val,_=read_data(root)
    report=json.loads((root/'train.json').read_text())
    assert report['complete']
    run=report['variants']['M0']
    draft=load_role(cfg,'draft','cuda',torch.float32)
    draft.set_attn_implementation('sdpa')
    result={}
    ref=None
    for name,folder in [('7fp','fp32-split'),('7bf','cache'),('3fp','historical')]:
        rows=[torch.load(p,map_location='cpu',weights_only=True) for p in sorted((root/folder).glob('??.pt'))]
        assert len(rows)==len(train+val)
        for r,x in zip(rows,train+val):
            assert r['sample_id']==x['sample_id'] and torch.equal(x['prompt'],r['prompt']) and torch.equal(x['response'],r['response'])
        a,b=rows[:len(train)],rows[len(train):]
        q=max(1e-6,np.percentile(cat(a,'sensitivity').astype(float),95))
        extra={w:float(sum((r['sensitivity']/q).clip(0,1).sum() for r in a if r['workload']==w))
               for w in sorted({r['workload'] for r in a})}
        pred=[score(draft,x) for x in b]
        events=[(r['sensitivity'][e['offset']].item(),int(e['rejected']))
                for r,g in zip(b,run['generation']) for e in g['methods'].get('V0',{}).get('aligned',[])
                if not g['failures']]
        x=cat(b,'sensitivity')
        res=result[name]=dict(extra=extra,p95=q,entropy=float(cat(b,'entropy').mean()),
                              s=float(x.mean()),median=float(np.median(x)),
                              kl=float(cat(pred,'kl').mean()),agreement=float(cat(pred,'top1').mean()),
                              err_r=corr(x,1-cat(pred,'top1')),events=len(events),
                              rejection_r=corr(*zip(*events)) if events else None,
                              pad=max(r['padding'] for r in rows))
        if ref is None:
            ref=rows
        else:
            tv=torch.cat([.5*(r['logp'].exp()-f['logp'].exp()).abs().sum(-1) for r,f in zip(rows,ref)])
            diff=abs(cat(rows,'sensitivity')-cat(ref,'sensitivity'))
            top=torch.cat([r['logp'].argmax(-1)==f['logp'].argmax(-1) for r,f in zip(rows,ref)])
            res.update(rank_vs_7fp=corr(rank(x),rank(cat(ref[len(train):],'sensitivity'))),
                       mean_tv=tv.mean().item(),max_tv=tv.max().item(),same=int(top.sum()),n=len(top),
                       mean_abs_s=float(diff.mean()),max_abs_s=float(diff.max()))
    (root/'compare.json').write_text(json.dumps(result,indent=2))
    if transfer:
        old=json.loads(MODEL_CONFIG.read_text())
        assert old['draft']==cfg['draft']
        del draft
        target=load_role(cfg,'target','cuda',torch.bfloat16)
        target.set_attn_implementation('sdpa')
        for method in ('M2','M3'):
            base=load_role(cfg,'draft','cpu',torch.float32)
            model,meta=load_adapter(base,transfer/method/'step-000324',old,True)
            model.set_attn_implementation('sdpa')
            model.to('cuda')
            pred=[score(model,r) for r in val]
            model.bfloat16()
            gen=[benchmark(target,model,r,cfg['support'],8,4) for r in val]
            data=dict(hash=meta['verified_adapter_sha256'],generation=gen,
                      means={k:float(cat(pred,k).mean()) for k in ('kl','tv','top1','reference')})
            (root/f'transfer-{method}.json').write_text(json.dumps(data,indent=2))
            del model,base


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--transfer',type=Path)
    args=parser.parse_args()
    compare(args.root,args.transfer)
