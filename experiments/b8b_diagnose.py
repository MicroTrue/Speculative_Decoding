"""Replay the frozen PG-19 divergence and distinguish cache from width effects."""
import copy
import json
import sys
import time
from unittest.mock import patch

import torch
from decoding import cached
from experiments.b8b_precision import R, teacher, PAIR, prepare_models, load_role, save
from evaluation.b8_train import read_data


def summary(z):
    v,i=z.float().topk(4)
    return dict(winner=int(z.argmax()),top=i.tolist(),values=v.tolist(),
                pair=z[[264,537]].tolist())


def compare(a,b):
    layers=[]
    for x,y in zip(a.layers,b.layers,strict=True):
        kv=[]
        for p,q in [(x.keys,y.keys),(x.values,y.values)]:
            assert p.shape==q.shape
            delta=(p.float()-q.float()).abs()
            kv.append([delta.max().item(),delta.mean().item(),int(delta.count_nonzero())])
        layers.append(kv)
    return layers


def isolate(target,draft,row,eos,trace):
    ids=row['prompt'][None].cuda()
    ref=trace['reference']
    prefix=torch.cat([ids,ids.new_tensor([ref[:52]])],1)
    assert prefix.shape[1]==2100
    orig=cached.ForwardProfiler.forward
    saved={}
    def capture(self,m,x,cache=None,count=1,phase='decode'):
        if phase=='target_verify' and cache.get_seq_length()==2095:
            saved.update(cache=copy.deepcopy(cache),x=x.clone())
        out=orig(self,m,x,cache,count,phase)
        if phase=='target_verify' and saved.get('x') is not None and 'z' not in saved:
            saved['z']=out.logits[0,4].clone()
        return out
    with patch.object(cached.ForwardProfiler,'forward',capture):
        spec=cached.speculative_cached(target,draft,ids,128,8,eos,shared_vocab_size=151665)
    assert spec.token_ids==trace['actual']
    x=saved['x']
    assert x.size(1)==9 and torch.equal(x[:,:5],prefix[:,2095:])
    res=dict(actual=spec.token_ids,reference=ref,verified_block=x.tolist(),rounds=spec.rounds,
             frozen=ref[:52],views={},cache={})
    active={}
    def hook(module,args,kw):
        mask=kw.get('attention_mask')
        pos=kw.get('position_ids')
        cp=kw.get('cache_position')
        active.update(positions=pos[0,-10:].tolist() if pos is not None else None,
                      cache_position=cp[-10:].tolist() if cp is not None else None,
                      mask='implicit' if mask is None else list(mask.shape))
        if mask is not None:
            line=mask[0,0,active['index']]
            allowed=line if line.dtype==torch.bool else line==0
            active['causal_ok']=torch.equal(allowed,torch.arange(len(line),device=line.device)<2100)
    handle=target.model.layers[0].self_attn.register_forward_pre_hook(hook,with_kwargs=True)
    def view(name,block,cache,index):
        active.clear()
        active.update(index=index,past=0 if cache is None else int(cache.get_seq_length()),width=block.size(1))
        out=target(input_ids=block,past_key_values=cache,use_cache=True,logits_to_keep=block.size(1)-index)
        z=out.logits[0,0]
        res['views'][name]=dict(active,**summary(z),after=int(out.past_key_values.get_seq_length()))
        return z,out.past_key_values
    full,fullcache=view('full',prefix,None,2099)
    handle.remove()
    ar=target(input_ids=ids,use_cache=True,logits_to_keep=1).past_key_values
    for j in range(2048,2095):
        ar=target(input_ids=prefix[:,j:j+1],past_key_values=ar,use_cache=True,logits_to_keep=1).past_key_values
    fresh=target(input_ids=prefix[:,:2095],use_cache=True,logits_to_keep=1).past_key_values
    rolled=saved['cache']
    res['cache']['rolled_vs_ar']=compare(rolled,ar)
    res['cache']['fresh_vs_ar']=compare(fresh,ar)
    handle=target.model.layers[0].self_attn.register_forward_pre_hook(hook,with_kwargs=True)
    for name,cache in [('ar',ar),('fresh',fresh),('rolled',rolled)]:
        for width in (5,6,8,9):
            z,c=view(name+str(width),x[:,:width],copy.deepcopy(cache),4)
            if width==9 and name=='rolled':
                assert torch.equal(z,saved['z'])
        for j in range(4):
            _,cache=view(name+'step'+str(j),x[:,j:j+1],cache,0)
        for width in (1,2,4,5):
            z,c=view(name+'tail'+str(width),x[:,4:4+width],copy.deepcopy(cache),0)
            if width==1 and name=='ar':
                assert int(z.argmax())==ref[52]
                res['cache']['full_vs_ar']=compare(fullcache,c)
    handle.remove()
    return res


@torch.inference_mode()
def run(mode,backend):
    assert __debug__ and all('5090' in torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    start=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False
    tok,pair=prepare_models('both',True,PAIR)
    _,_,val,_=read_data(R.parent/'b8a-5090')
    trace=json.loads((R.parent/'b8b/gate.json').read_text())['cases'][1]
    val.sort(key=lambda r:r['sample_id']!=trace['sample'])
    dtype=dict(bf16=torch.bfloat16,fp16=torch.float16,fp32=torch.float32)[mode]
    target=teacher(pair,mode) if mode=='fp32' else load_role(pair,'target','cuda',dtype)
    draft=load_role(pair,'draft','cuda',dtype)
    for m in [target,draft]:
        m.set_attn_implementation(backend)
    eos=target.generation_config.eos_token_id
    name=mode+'-'+backend
    path=R/(name+'.json')
    report=dict(mode=mode,backend=backend,cases=[],budget=128,gpu=str(torch.cuda.get_device_properties()))
    def flush():
        report.update(seconds=time.monotonic()-start,peaks=[[torch.cuda.max_memory_allocated(i),
                      torch.cuda.max_memory_reserved(i)] for i in range(torch.cuda.device_count())])
        save(path,report)
    if name=='bf16-sdpa':
        report['isolation']=isolate(target,draft,val[0],eos,trace)
        flush()
    for row in val:
        ids=row['prompt'][None].cuda()
        ar=cached.target_cached(target,ids,128,eos)
        if name=='bf16-sdpa' and row is val[0]:
            assert ar.token_ids==trace['reference']
        for k in [8,4,1]:
            margins=[]
            original=cached.ForwardProfiler.forward
            def observe(self,m,x,cache=None,count=1,phase='decode'):
                out=original(self,m,x,cache,count,phase)
                if phase=='target_verify':
                    v=out.logits[0].topk(2).values
                    margins.append((v[:,0]-v[:,1]).min())
                return out
            with patch.object(cached.ForwardProfiler,'forward',observe):
                spec=cached.speculative_cached(target,draft,ids,128,k,eos,shared_vocab_size=151665)
            gap=float(torch.stack(margins).min())
            # Conservative whole-request AR replay if any verification row is ambiguous.
            replay=cached.target_cached(target,ids,128,eos) if gap<=0.25 else None
            actual=spec.token_ids
            mismatch=next((i for i,(a,b) in enumerate(zip(actual,ar.token_ids)) if a!=b),None)
            rec=dict(sample=row['sample_id'],workload=row['workload'],prompt=ids.size(1),k=k,
                     ref=ar.token_ids,spec=actual,exact=actual==ar.token_ids,first=mismatch,
                     min_gap=gap,ar_s=ar.total_seconds,instrumented_s=spec.total_seconds,
                     extra_calls=len(replay.token_ids) if replay else 0,extra_s=replay.total_seconds if replay else 0,
                     fallback_exact=(replay or spec).token_ids==ar.token_ids)
            report['cases'].append(rec)
            print(name,rec['sample'],k,rec['exact'],mismatch,gap,flush=True)
            flush()


if __name__=='__main__':
    run(*sys.argv[1:])
