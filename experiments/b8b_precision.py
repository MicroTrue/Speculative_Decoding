"""Paired stratified training-only precision probe."""
import json, time, sys
from pathlib import Path
import numpy as np
import torch
from evaluation.b8_supervision import PAIR, prepare_models, load_role, score, save

R = Path('runs/recovery')
C = Path('configs/b5/training')


def teacher(cfg, precision):
    fp = precision=='fp32'
    model = load_role(cfg,'target','cpu',torch.float32 if fp else torch.bfloat16).eval()
    if fp:
        from accelerate import dispatch_model
        devices={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1}
        devices.update({f'model.layers.{i}':int(i>=14) for i in range(len(model.model.layers))})
        model=dispatch_model(model,device_map=devices)
    else:
        model=model.cuda()
    model.set_attn_implementation('sdpa')
    return model


def probe(mode):
    start=time.monotonic()
    assert __debug__ and all('5090' in torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    torch.backends.cuda.matmul.allow_tf32=False
    tok,cfg=prepare_models('both',True,PAIR)
    model=teacher(cfg,mode)
    rows=json.loads((C/'cohort.json').read_text())['rows']
    data={x['sample_id']:x for f in Path('data/processed/b5a1/train').glob('*/examples.jsonl')
          for x in map(json.loads,f.read_text().splitlines())}
    rng=np.random.default_rng(42)
    groups={}
    for r in rows:
        groups.setdefault((r['dataset'],str(r['context_category'])),[]).append(r)
    output=[]
    for (d,c),items in groups.items():
        for i in rng.choice(len(items),min(len(items),12 if d=='retrieval' else 3),replace=False):
            r=items[i]
            ids=tok.encode(data[r['sample_id']]['prompt'],add_special_tokens=False)
            a=score(model,dict(prompt=torch.tensor(ids),response=torch.tensor(r['reference_ids'])),len(tok))
            assert a['logp'].logsumexp(-1).abs().max()<1e-4
            output.append(dict(id=r['sample_id'],dataset=d,context=c,s=a['sensitivity'].tolist(),
                               h=a['entropy'].tolist(),top=a['logp'].argmax(-1).tolist()))
        print(d,c,len(output),time.monotonic()-start,flush=True)
    save(R/(mode+'.json'),dict(rows=output,seconds=time.monotonic()-start,
         peaks=[[torch.cuda.max_memory_allocated(i),torch.cuda.max_memory_reserved(i)] for i in range(torch.cuda.device_count())]))


if __name__=='__main__':
    probe(sys.argv[1])
