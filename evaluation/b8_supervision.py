"""Isolated B8 supervision, native-head checks and paired precision probes."""
import argparse
import hashlib
import json
import time
import random
from pathlib import Path
import numpy as np
import torch
import transformers

from models.prepare_models import ROOT, MODEL_CONFIG, prepare_models
from models.runtime import load_role

PAIR = ROOT/'configs/model-pair-7b.json'


def support_logp(logits, size):
    if not 0 < size <= logits.shape[-1]:
        raise ValueError('Support exceeds output width')
    return logits[..., :size].float().log_softmax(-1)


def selection(tokenizer):
    groups = set()
    for split in ('train', 'validation'):
        for name, sizes in [('retrieval', [1024, 4096, 8192]), ('pg19', [2048, 8192]),
                            ('ultrachat', [256, 1024])]:
            source = ROOT/'data/processed/b5a1'/split/name/'examples.jsonl'
            rows = [json.loads(l) for l in source.read_text(encoding='utf8').splitlines()]
            random.Random(42).shuffle(rows)
            for size in sizes:
                candidates = [x for x in rows if (name,x['group_id']) not in groups and
                              (name!='retrieval' or size==1024 or x['dependency_distance']>1024)]
                x = min(candidates,key=lambda x:abs(x['context_tokens']-size))
                groups.add((name,x['group_id']))
                ids = tokenizer.encode(x['prompt'],add_special_tokens=False)
                assert x['split']==split and len(ids)==x['supervision_start']==x['context_tokens']
                yield dict(prompt=torch.tensor(ids), response=torch.tensor(x['response_token_ids'][:16]),
                           sample_id=x['sample_id'], group=x['group_id'], split=split, workload=name)


@torch.inference_mode()
def score(model, row, size, direct=False):
    x,y = row['prompt'],row['response']
    ids = torch.cat((x,y[:-1]))[None].cuda()
    def logits(offset):
        positions = torch.arange(offset,ids.size(1),device='cuda')[None]
        if direct:
            return model(input_ids=ids[:,offset:],position_ids=positions,use_cache=False,
                         logits_to_keep=len(y)).logits[0].float()
        h = model.model(input_ids=ids[:,offset:],position_ids=positions,use_cache=False).last_hidden_state
        return model.lm_head(h[0,-len(y):]).float()
    full = logits(0)
    short = logits(len(x)-512) if len(x)>512 else full
    p,q = support_logp(full,size),support_logp(short,size)
    s = (p.exp()*(p-q)).sum(-1)
    if not torch.isfinite(s).all() or s.min() < -1e-5:
        raise ValueError('Invalid sensitivity')
    return dict(logp=p.cpu(),sensitivity=s.clamp_min(0).cpu(), entropy=(-(p.exp()*p).sum(-1)).cpu(),
                padding=max(v.softmax(-1)[:,size:].sum(-1).max().item() for v in (full,short)))


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('mode',choices=['bf16','fp32','historical'])
    parser.add_argument('--old',type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or any('RTX 5090' not in torch.cuda.get_device_name(i)
                                            for i in range(torch.cuda.device_count())):
        raise RuntimeError('Bind only the assigned 5090 UUIDs before starting B8')
    root,mode=args.directory,args.mode
    old=mode=='historical'
    dtype=torch.bfloat16 if mode=='bf16' else torch.float32
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(42)
    tokenizer,cfg=prepare_models('both',True,MODEL_CONFIG if old else PAIR)
    support=len(tokenizer)
    rows=list(selection(tokenizer))
    out=root/('fp32-split' if mode=='fp32' else mode)
    out.mkdir(parents=True)
    report=dict(torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),free_total=torch.cuda.mem_get_info(),dtype=str(dtype),
                pair=cfg,probes=[],rows=[])
    identity=dict(cfg,precision=mode,policy='shared-logsoftmax-v1',window=512,
                  sample_ids=[x['sample_id'] for x in rows])
    if mode=='bf16':
        (root/'cache').mkdir()
        save(root/'identity.json',identity)
    if args.old:
        spec=json.loads((args.old/'spec.json').read_text())
        assert spec['score_configuration']['model']==cfg['target']
        records={x['sample_id']:x for x in spec['examples']}
    start=time.perf_counter()
    model=load_role(cfg,'target','cpu',dtype).eval()
    if mode=='fp32':
        from accelerate import dispatch_model
        devices={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1}
        devices.update({f'model.layers.{i}':int(i>=14) for i in range(len(model.model.layers))})
        model=dispatch_model(model,device_map=devices)
    else:
        model=model.to('cuda')
    gpus=range(2 if mode=='fp32' else 1)
    report['devices']=[str(torch.cuda.get_device_properties(i)) for i in gpus]
    report['loaded_per_gpu']=[torch.cuda.memory_allocated(i) for i in gpus]
    model.set_attn_implementation('sdpa')
    torch.cuda.synchronize()
    report.update(load_s=time.perf_counter()-start,loaded=torch.cuda.memory_allocated(),
                  load_peak=torch.cuda.max_memory_allocated(),head=model.lm_head.out_features)
    print('Loaded',report['loaded'],flush=True)
    path=out/'metrics.json'
    save(path,report)
    def measure(x):
        for i in gpus:
            torch.cuda.reset_peak_memory_stats(i)
        torch.cuda.synchronize()
        t=time.perf_counter()
        a=score(model,x,support)
        dt=time.perf_counter()-t
        return a,dict(context=len(x['prompt']),tokens=len(x['response']),seconds=dt,
                      allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                      peaks=[[torch.cuda.max_memory_allocated(i),torch.cuda.max_memory_reserved(i)] for i in gpus])
    if not old:
        long=max(rows,key=lambda r:len(r['prompt']))
        measure(dict(long,prompt=long['prompt'][:512]))
        for n in [512,1024,2048,4096,8192]:
            try:
                a,t=measure(dict(long,prompt=long['prompt'][:n]))
                report['probes'].append(t)
                torch.save(a,out/f'probe{n}.pt')
            except torch.cuda.OutOfMemoryError:
                report['probes'].append(dict(context=n,oom=True))
                torch.cuda.empty_cache()
            save(path,report)
    checksums={}
    for i,x in enumerate(rows):
        a,t=measure(x)
        dest=(root/'cache' if mode=='bf16' else out)/f'{i:02}.pt'
        torch.save(dict(x,**a,identity=identity),dest)
        checksums[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        saved=torch.load(dest,map_location='cpu',weights_only=True)
        direct=score(model,x,support,True)
        for key in ('logp','sensitivity','entropy'):
            torch.testing.assert_close(saved[key],direct[key],atol=1e-5,rtol=1e-5)
        t.update(sample=x['sample_id'],split=x['split'],workload=x['workload'],pad=a['padding'],
                 max_logp_error=(saved['logp']-direct['logp']).abs().max().item(),
                 sensitivity=a['sensitivity'].tolist(),entropy=a['entropy'].tolist())
        if args.old and x['split']=='train':
            rec=records[x['sample_id']]
            native=score(model,x,model.lm_head.out_features,True)
            hist=np.load(args.old/'shards'/f"{rec['number']:06}"/'logp.npy',mmap_mode='r')
            t['old_max_logp_error']=float(np.max(np.abs(hist[:len(x['response'])]-native['logp'].numpy())))
            t['old_max_s_error']=float(np.max(np.abs(np.array(rec['sensitivity'][:len(x['response'])])-native['sensitivity'].numpy())))
        report['rows'].append(t)
        save(path,report)
        print(i,t['sample'],flush=True)
    save(out/'checksums.json',checksums)


if __name__=='__main__':
    main()
