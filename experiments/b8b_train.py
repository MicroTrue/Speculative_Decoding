"""Train matched B8-B variants on the frozen B5 windows."""
import sys
import time
from dataclasses import asdict
import numpy as np
import torch
from evaluation import b8_train as pilot
from experiments.b8b_cache import R,C,read,setup,digest,atomic,peaks,shard
from experiments.b8b_fit import windows,load,METHODS


def train(name):
    assert name in METHODS
    start=time.monotonic()
    torch.use_deterministic_algorithms(True)
    _,identity,_=setup('bf16')
    meta=read(R/'manifest.json')
    assert meta['identity']==identity and meta['weights']==digest(R/'weights.npz')
    cfg=read(C/'experiments.json')
    settings=pilot.TrainingSettings(**cfg['training'])
    weights=np.load(R/'weights.npz')[name]
    rows=read(C/'cohort.json')['rows']
    slices=np.split(weights,np.cumsum([len(r['positions']) for r in rows])[:-1])
    model=pilot.student(identity)
    init=pilot.initialization_id(model)
    assert init==cfg['initial_adapter']['tensor_sha256']
    assert digest(C/'initial.safetensors')==cfg['initial_adapter']['sha256']
    pilot.restore_initial_adapter(model,C/'initial.safetensors')
    assert pilot.initialization_id(model)==init
    model.cuda().train()
    opt,scheduler=pilot.make_optimizer(model,settings)
    params=list(pilot.trainable_parameters(model).values())
    out=R/name
    out.mkdir()
    history=[]
    checkpoints=[]
    checked=set()
    for step,indices in enumerate(windows(),1):
        opt.zero_grad(set_to_none=True)
        num=den=kl=0.
        n=0
        for i in indices:
            if i not in checked:
                assert digest(shard(i))==meta['hashes'][i]
                checked.add(i)
            row=load(i)
            assert row['record']==rows[i] and row['identity']==identity
            w=torch.tensor(slices[i],dtype=torch.float32)
            loss=pilot.kd_objective(pilot.logits(model,row)[:,:151665],row['logp'],w)
            loss.weighted_numerator.backward()
            num+=loss.weighted_numerator.item()
            den+=loss.weight_denominator.item()
            kl+=loss.unweighted_numerator.item()
            n+=len(w)
            del loss,row
        for p in params:
            p.grad.div_(den)
        norm=torch.nn.utils.clip_grad_norm_(params,settings.gradient_clip,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        history.append(dict(step=step,n=n,loss=num/den,weight=den,kl=kl/n,grad=norm.item(),elapsed=time.monotonic()-start))
        if step%108==0:
            assert len(checked)==1080 and sum(t['n'] for t in history[-108:])==49987
            path=out/f'pass{step//108}.safetensors'
            pilot.save_initial_adapter(model,path)
            fingerprint=pilot.initialization_id(model)
            assert fingerprint!=init
            verification=pilot.student(identity)
            pilot.restore_initial_adapter(verification,path)
            assert pilot.initialization_id(verification)==fingerprint
            del verification
            checkpoints.append(dict(file=path.name,sha256=digest(path),fingerprint=fingerprint,step=step))
        if step==1 or step%4==0:
            print(name,step,history[-1],peaks(),flush=True)
            atomic(R/(name+'.json'),dict(method=name,init=init,manifest=digest(R/'manifest.json'),
                   training=asdict(settings),lora=asdict(pilot.LoRASettings()),history=history,
                   checkpoints=checkpoints,seconds=time.monotonic()-start,peaks=peaks(),
                   gpu=str(torch.cuda.get_device_properties())))
    print('complete',name,flush=True)


if __name__=='__main__':
    train(sys.argv[1])
