"""Isolated, resumable B8-B teacher cache. Only training log probabilities persist."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from experiments.b8b_precision import R, C, teacher, PAIR, prepare_models, score, save
from models.prepare_models import snapshot_path

D=Path('/storage/spec_dec/b8b-recovery')
FILES=['496141bcc5dd8bf2f019296417e7e953731678b6851e3025e8691cfa60d54a55',
       '8cc1354655b546647de74ccf1bc61b61fe9a9b914b591d2814a2388ba33d4e9e',
       '38308f05dbe5b18019dd5a152f2de0e447a42709912891909ad237ca08aefb28',
       'a2401268af05c61368ac579698077f64dbeefe62d367913c3d3353bd5c218b63',
       '8c2f03a91841154b3794d1c9aec7798a377a5f7abd6ad8ba1ff5eb26a5fb8505',
       '97514d1489529f9efc5c0c53af62ec804ba50fae219a7920db68672add045f93']


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    save(tmp,obj)
    tmp.replace(p)


def setup(mode):
    assert __debug__ and torch.cuda.device_count() and all('5090' in torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    torch.backends.cuda.matmul.allow_tf32=False
    tok,pair=prepare_models('both',True,PAIR)
    assert all(read(R.parent/'b8a-5090/identity.json')[k]==v for k,v in pair.items())
    paths=[Path('data/processed/b5a1')/split/d/'examples.jsonl' for split in ['train','validation']
           for d in ['pg19','retrieval','ultrachat']]
    assert list(map(digest,paths))==FILES
    iden=dict(**pair,precision=mode,window=512,position_ids='absolute suffix plus response history',
              policy='shared-logsoftmax-v1',reductions='float32',backend='sdpa',
              tokenizer=digest(snapshot_path(pair['target'])/'tokenizer.json'),files=FILES,
              cohort=digest(C/'cohort.json'),windows=digest(C/'windows.json'))
    data={}
    groups=[]
    for split,n,m,g in [('train',1080,49987,226),('validation',521,57373,140)]:
        rows=[x for f in paths if f.parts[-3]==split for x in map(json.loads,f.read_text().splitlines())]
        assert len(rows)==n and sum(len(x['response_token_ids']) for x in rows)==m
        groups.append(set((x['dataset_name'],x['group_id']) for x in rows))
        assert len(groups[-1])==g
        for x in rows:
            assert x['split']==split and x['sample_id'] not in data
            data[x['sample_id']]=x
    assert not groups[0].intersection(groups[1])
    return tok,iden,data


def inputs(tok,x):
    ids=tok.encode(x['prompt'],add_special_tokens=False)
    y=x['response_token_ids']
    assert len(ids)==x['supervision_start']==x['context_tokens'] and len(ids)+len(y)==x['supervision_end']
    assert min(ids+y)>=0 and max(ids+y)<151665
    return dict(prompt=torch.tensor(ids),response=torch.tensor(y))


def evaluate(model,row,direct=False):
    a=score(model,row,151665,direct)
    p=a['logp']
    assert p.shape==(len(row['response']),151665) and p.dtype==torch.float32
    assert torch.isfinite(p).all() and p.logsumexp(-1).abs().max()<1e-4
    a['reference_p']=p.gather(1,row['response'][:,None]).flatten().exp()
    return a


def peaks():
    return [[torch.cuda.max_memory_allocated(i),torch.cuda.max_memory_reserved(i)] for i in range(torch.cuda.device_count())]


def shard(i):
    return D/f'{i:04}.pt'


def generate(mode,offset,stride):
    start=time.monotonic()
    tok,identity,data=setup(mode)
    D.mkdir(exist_ok=True)
    rows=read(C/'cohort.json')['rows']
    assert len(rows)==len(set(r['sample_id'] for r in rows))==1080
    available=shutil.disk_usage(D).free
    assert available>5*2**30+sum(len(r['positions'])*606660 for i,r in enumerate(rows) if not shard(i).exists())
    model=teacher(identity,mode)
    io=total=count=0
    for i in range(offset,len(rows),stride):
        r=rows[i]
        x=data[r['sample_id']]
        assert x['split']=='train' and x['group_id']==r['group_id'] and x['response_token_ids']==r['reference_ids']
        assert list(range(x['supervision_start'],x['supervision_end']))==r['positions']
        path=shard(i)
        meta=path.with_suffix('.json')
        if meta.exists():
            assert read(meta)['sha256']==digest(path) and read(meta)['identity']==identity
            continue
        row=inputs(tok,x)
        a=evaluate(model,row)
        if count==0:
            b=evaluate(model,row,True)
            for key in ('logp','sensitivity','entropy'):
                torch.testing.assert_close(a[key],b[key],atol=1e-5,rtol=1e-5)
            del b
        t=time.monotonic()
        tmp=path.with_suffix('.partial')
        torch.save(dict(**row,**a,record=r,identity=identity),tmp)
        tmp.replace(path)
        io+=time.monotonic()-t
        total+=path.stat().st_size
        count+=len(row['response'])
        atomic(meta,dict(identity=identity,sha256=digest(path),index=i,bytes=path.stat().st_size,
                         sample_id=r['sample_id'],positions=r['positions']))
        if (i-offset)//stride%25==0:
            print(i,count,time.monotonic()-start,peaks(),flush=True)
    atomic(R/f'score{offset}.json',dict(identity=identity,seconds=time.monotonic()-start,positions=count,
           free_start=available,bytes=total,write_seconds=io,peaks=peaks(),gpu=str(torch.cuda.get_device_properties())))
    print('finished',time.monotonic()-start,flush=True)


if __name__=='__main__':
    generate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
