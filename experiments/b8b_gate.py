"""Run with python -m experiments.b8b_gate on one assigned 5090."""
import hashlib
import json
from pathlib import Path
import shutil

import torch
from transformers import GenerationConfig

from evaluation import b8_supervision as teacher, b8_train as pilot
from models.prepare_models import prepare_models, snapshot_path
from models.runtime import load_role


@torch.inference_mode()
def main():
    assert __debug__ and torch.cuda.device_count() == 1
    assert 'RTX 5090' in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path('runs/b8a-5090')
    out = Path('runs/b8b/gate.json')
    record = dict(gpu=str(torch.cuda.get_device_properties()), free=torch.cuda.mem_get_info(),
                  storage=shutil.disk_usage('/storage').free, cases=[], status='incomplete')

    def save():
        record.update(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        teacher.save(out, record)

    tokenizer, pair = prepare_models('both', True, teacher.PAIR)
    identity, train, val, hashes = pilot.read_data(root)
    assert all(identity[k] == v for k, v in pair.items())
    for role in ('draft','target'):
        path = snapshot_path(pair[role])/'tokenizer.json'
        record[role] = dict(**pair[role], tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert record['storage'] > 107360*151665*4 + 5*2**30
    for row, original in zip(train+val, teacher.selection(tokenizer), strict=True):
        assert row['sample_id'] == original['sample_id']
        for key in ('prompt','response'):
            assert torch.equal(row[key], original[key])
    for variant in ('M2','M3'):
        checkpoint = json.loads((root/variant/'metadata.json').read_text())
        draft = pilot.reload_student(root, variant, dict(identity=identity, shards=hashes))
        assert checkpoint['final'] != checkpoint['init'] and len(checkpoint['history']) == 3
        record[variant] = checkpoint['final']
        del draft
    errors, modes, tv = [], 0, []
    for i, row in enumerate(train+val):
        f = root/'fp32-split'/f'{i:02}.pt'
        assert hashlib.sha256(f.read_bytes()).hexdigest() == json.loads((f.parent/'checksums.json').read_text())[f.name]
        fp = torch.load(f,map_location='cpu',weights_only=True)
        assert row['sample_id'] == fp['sample_id']
        assert fp['logp'].logsumexp(-1).abs().max() < 1e-4
        errors.extend((fp['sensitivity']-row['sensitivity']).abs().tolist())
        modes += int((fp['logp'].argmax(-1)==row['logp'].argmax(-1)).sum())
        tv.extend(((fp['logp'].exp()-row['logp'].exp()).abs().sum(-1)/2).tolist())
    record.update(modes=modes, positions=len(tv), mean_tv=sum(tv)/len(tv), max_tv=max(tv),
                  max_s_error=max(errors), mean_s_error=sum(errors)/len(errors))
    save()
    target = load_role(pair,'target','cuda',torch.bfloat16).eval()
    target.set_attn_implementation('sdpa')
    rows = [json.loads(line) for split in ('train','validation')
            for line in Path(f'data/processed/b5a1/{split}/pg19/examples.jsonl').read_text().splitlines()]
    x = max(rows,key=lambda r:(r['response_tokens'],r['context_tokens']))
    long = dict(prompt=torch.tensor(tokenizer.encode(x['prompt'],add_special_tokens=False)),
                response=torch.tensor(x['response_token_ids']))
    assert len(long['response']) == 512
    for row in [long]+train+val:
        a = teacher.score(target,row,len(tokenizer),True)
        b = teacher.score(target,row,len(tokenizer)) if row is long else row
        for key in ('logp','sensitivity','entropy'):
            torch.testing.assert_close(a[key],b[key],rtol=1e-5,atol=1e-5)
    record.update(long_sample=x['sample_id'], long_prompt=len(long['prompt']), long_response=512,
                  direct_matches=15)
    save()
    draft = load_role(pair,'draft','cuda',torch.bfloat16).eval()
    draft.set_attn_implementation('sdpa')
    eos = target.generation_config.eos_token_id
    policy = GenerationConfig(do_sample=False,use_cache=True,eos_token_id=eos,
                              pad_token_id=target.config.pad_token_id or 0,
                              return_dict_in_generate=True,output_logits=True,max_new_tokens=128)
    for row in sorted(val,key=lambda r:r['workload']):
        ids = row['prompt'][None].cuda()
        hf = target.generate(ids,attention_mask=torch.ones_like(ids),generation_config=policy)
        ref = hf.sequences[0,ids.shape[1]:].tolist()
        for k in (0,8,4,1):
            def call():
                if not k:
                    return pilot.cached.target_cached(target,ids,128,eos)
                return pilot.decode(target,draft,ids,128,k,eos,variant='V0',shared_vocab_size=len(tokenizer))
            run = call()
            case = dict(sample=row['sample_id'], k=k, reference=ref, actual=run.token_ids,
                        prompt=len(row['prompt']), equal=ref==run.token_ids)
            record['cases'].append(case)
            print(case['sample'], k, len(ref), case['equal'],flush=True)
            if not case['equal']:
                record['status']='failed-greedy'
                save()
                case['diagnosis']=pilot.diagnose(call,ref,run.token_ids,ids.shape[1],hf.logits)
                save()
                raise RuntimeError('Greedy parity failed')
            save()
    record['status']='passed'
    save()


if __name__ == '__main__':
    main()
