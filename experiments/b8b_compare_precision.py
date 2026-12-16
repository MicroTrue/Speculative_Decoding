"""Recompute paired precision effects from the saved training probes."""
import json
from pathlib import Path
import numpy as np


def rank(x):
    _,i,n=np.unique(x,return_inverse=True,return_counts=True)
    return (n.cumsum()-n/2)[i]


def compare(root):
    a,b=[json.loads((root/(k+'.json')).read_text())['rows'] for k in ('fp32','bf16')]
    assert [r['id'] for r in a]==[r['id'] for r in b]
    ds=np.concatenate([[r['dataset']]*len(r['s']) for r in a])
    s,h,t=[np.array([np.concatenate([r[k] for r in rows]) for rows in [a,b]]) for k in ['s','h','top']]
    p=np.percentile(s,95,axis=1)
    q=np.percentile(h,95,axis=1)
    w=np.clip(s/p[:,None],0,1)
    e=np.clip(h/q[:,None],0,1)
    e*=w.sum(1)[:,None]/e.sum(1)[:,None]
    result=dict(samples=len(a),positions=len(ds),p95=p.tolist(),entropy95=q.tolist())
    for name in ['all']+sorted(set(ds)):
        m=ds==name if name!='all' else np.ones(len(ds),bool)
        result[name]=dict(n=int(m.sum()),spearman=np.corrcoef(*map(rank,s[:,m]))[0,1],
                          agreement=float((t[0,m]==t[1,m]).mean()))
        for key,v in [('M3',w),('entropy',e)]:
            diff=abs(v[0,m]-v[1,m])
            result[name][key]=dict(mae=diff.mean(),maximum=diff.max(),
                       share=((1+v[:,m]).sum(1)/(1+v).sum(1)).tolist(),
                       added=(v[:,m].sum(1)/v.sum(1)).tolist())
    return result


if __name__=='__main__':
    print(json.dumps(compare(Path('runs/b8b')),indent=2))
