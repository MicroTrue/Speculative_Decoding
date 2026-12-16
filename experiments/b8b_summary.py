"""Summarize complete validation partitions without accessing any reserved split."""
from collections import defaultdict
import csv
import json
import time

import numpy as np
from experiments.b8b_cache import R,C,read,digest,atomic
from experiments.b8b_fit import METHODS
from experiments.b8b_compare_precision import rank,compare
from evaluation.b4c_statistics import Stratum,METRICS


def table(name,rows):
    with (R/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def training():
    meta=read(R/'manifest.json')
    index=read(R/'index.json')
    assert digest(R/'index.json')==meta['index']
    old=read(C/'random-control/positions.json')
    for a,b in zip(index,old,strict=True):
        for k in ['positions','sample_id','group_id','reference_ids']:
            assert a[k]==b[k]
    ds=np.concatenate([[a['dataset']]*len(a['positions']) for a in index])
    s=np.array([np.concatenate([r['sensitivity'] for r in rows]) for rows in (old,index)])
    result={}
    for k in ['all',*sorted(set(ds))]:
        m=ds==k if k!='all' else np.ones(len(ds),bool)
        x=s[:,m]
        result[k]=dict(n=int(m.sum()),means=x.mean(1).tolist(),p95=np.percentile(x,95,axis=1).tolist(),
                       median=np.median(x,axis=1).tolist(),rho=np.corrcoef(*map(rank,x))[0,1])
    atomic(R/'historical-comparison.json',result)
    atomic(R/'precision-summary.json',compare(R))
    passes=[]
    updates=[]
    for method in METHODS:
        info=read(R/(method+'.json'))
        assert len(info['history'])==324 and info['manifest']==digest(R/'manifest.json')
        updates.extend(dict(method=method,**r) for r in info['history'])
        for i in range(3):
            h=info['history'][108*i:108*(i+1)]
            w=np.array([r['weight'] for r in h])
            assert np.isclose(w.sum(),meta['allocation'][method]['total_weight'],rtol=1e-6)
            passes.append(dict(method=method,epoch=i+1,train_kl=sum(r['kl']*r['n'] for r in h)/49987,
                   weighted_loss=np.average([r['loss'] for r in h],weights=w),
                   median_grad=np.median([r['grad'] for r in h]),max_grad=max(r['grad'] for r in h),
                   weight=w.sum(),checkpoint=info['checkpoints'][i]['sha256']))
    table('updates.csv',updates)
    table('passes.csv',passes)


def main():
    training()
    data={}
    for part in range(2):
        for name,h in read(R/f'validation{part}.json')['hashes'].items():
            path=R/f'val{part}'/name
            assert digest(path)==h
            r=read(path)
            assert r['sample'] not in data
            data[r['sample']]=r
    assert len(data)==521
    samples=list(data.values())
    meta=read(R/'manifest.json')
    strata=defaultdict(lambda:defaultdict(list))
    n=0
    for r in samples:
        d=r['dataset']
        g=d,r['group']
        assert r['identity']==meta['identity']
        assert r['q']==(np.searchsorted(meta['edges'][d],r['s'],side='left')+1).tolist()
        for q in r['q']:
            for label in ['all',d,d+':'+str(r['context']),f'Q{q}',f'{d}:Q{q}']:
                strata[label][g].append(n)
            n+=1
    assert n==57373 and len(strata['all'])==140
    matrix={key:np.concatenate([np.array(r['metrics'][key]).T for r in samples])
            for key in samples[0]['metrics']}
    assert len(matrix)==13 and all(a.shape==(57373,5) and np.isfinite(a).all() for a in matrix.values())
    for p in range(1,4):
        for a,b in [('M3','M2'),('M3','M3-Random'),('M3','M-Entropy'),('M2','M0')]:
            matrix[f'{a} minus {b}/{p}']=matrix[f'{a}-{p}']-matrix['M0' if b=='M0' else f'{b}-{p}']
    out=[]
    for label,members in strata.items():
        st=Stratum(members)
        for key,values in matrix.items():
            r=st.summarize(values)
            line=dict(stratum=label,variant=key,groups=r['groups'],positions=r['positions'])
            for metric in METRICS:
                m=r['metrics'][metric]
                line[metric]=m['token_weighted']
                line[metric+'_macro']=m['group_balanced']
                for name in ('token','group'):
                    for suffix,val in zip(['lo','hi'],m[name+'_ci95'] or [None,None]):
                        line[metric+'_'+name+'_'+suffix]=val
            out.append(line)
    table('validation.csv',out)
    print('validated',n,len(strata),len(out))


if __name__=='__main__':
    main()
