"""Verify every dense shard against the frozen cohort before fitting training-only weights."""
import time
import numpy as np
import torch
from distillation.kd_weights import WeightConfig,freeze_weights
from distillation.sensitivity_weights import labels_and_scores,normalize,fit_statistics
from experiments.b8b_cache import R,C,D,read,setup,inputs,digest,shard,atomic

METHODS=['M2','M3','M3-Random','M-Entropy']


def windows():
    plan=read(C/'windows.json')['interleaved']['windows']
    assert len(plan)==324
    for p in range(3):
        assert sorted(i for w in plan[108*p:108*(p+1)] for i in w['indices'])==list(range(1080))
    return [w['indices'] for w in plan]


def load(i):
    return torch.load(shard(i),map_location='cpu',weights_only=True,mmap=True)


def fit():
    start=time.monotonic()
    tok,identity,data=setup('bf16')
    for line in (C/'SHA256SUMS').read_text().splitlines():
        h,f=line.split()
        if f in ['initial.safetensors','experiments.json','cohort.json','windows.json','random-control/weights.npz']:
            assert digest(C/f)==h
    assert len(list(D.glob('*.pt')))==1080
    rows=read(C/'cohort.json')['rows']
    index=[]
    hashes=[]
    for i,r in enumerate(rows):
        path=shard(i)
        m=read(path.with_suffix('.json'))
        assert m['index']==i and m['sha256']==digest(path) and m['identity']==identity
        assert m['sample_id']==r['sample_id'] and m['positions']==r['positions']
        hashes.append(m['sha256'])
        a=load(i)
        x=data[r['sample_id']]
        assert x['split']=='train' and a['record']==r and a['identity']==identity
        for key,v in inputs(tok,x).items():
            assert torch.equal(a[key],v)
        p=a['logp']
        assert p.shape==(len(r['positions']),151665) and p.dtype==torch.float32
        assert p.logsumexp(-1).abs().max()<1e-4 and torch.isfinite(p).all()
        torch.testing.assert_close(a['entropy'],-(p.exp()*p).sum(-1))
        torch.testing.assert_close(a['reference_p'],p.gather(1,a['response'][:,None]).flatten().exp())
        index.append(dict(**r,split='train',sensitivity=a['sensitivity'].tolist(),
                          teacher_entropy=a['entropy'].tolist(),reference_p=a['reference_p'].tolist()))
        if i%100==0:
            print('checked',i,time.monotonic()-start,flush=True)
    raw,d,c,_=labels_and_scores(index)
    assert len(raw)==49987
    stats=fit_statistics(index)
    v=normalize(raw,d,stats,'global','linear',95)[0]
    perm=np.load(C/'random-control/weights.npz')['random_permutation']
    plan=windows()
    edges={k:np.percentile(raw[d==k],[20,40,60,80]).tolist() for k in np.unique(d)}
    ids=np.repeat(np.arange(len(index)),[len(r['positions']) for r in index])
    ranges=np.split(np.arange(len(raw)),np.flatnonzero(np.diff(ids))+1)
    buckets=np.char.add(np.char.add(d,':'),c)
    alloc={}
    values={}
    for name in METHODS:
        w=freeze_weights(WeightConfig(name,match_added_mass=name=='M-Entropy'),index,v,d,c,permutation=perm)
        values[name]=w.values
        a=alloc[name]=dict(**w.statistics,alpha=w.alpha,window={},buckets={})
        if w.entropy_fit:
            entropy=w.entropy_fit
        for k in np.unique(buckets):
            a['buckets'][k]=float(w.values[buckets==k].sum()/w.values.sum())
        for k in np.unique(d):
            fractions=[]
            for window in plan:
                j=np.concatenate([ranges[i] for i in window])
                fractions.append(float(w.values[j][d[j]==k].sum()/w.values[j].sum()))
            a['window'][k]=float(np.mean(fractions))
    np.testing.assert_allclose([values[k].sum() for k in METHODS[1:]],values['M3'].sum())
    np.savez(R/'weights.npz',**values)
    atomic(R/'index.json',index)
    atomic(R/'manifest.json',dict(identity=identity,hashes=hashes,weights=digest(R/'weights.npz'),
          index=digest(R/'index.json'),statistics=stats,entropy=entropy,edges=edges,allocation=alloc,
          primary_pass=3,seconds=time.monotonic()-start))
    print('ready',time.monotonic()-start,flush=True)


if __name__=='__main__':
    fit()
