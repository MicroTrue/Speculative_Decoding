"""Measure actual greedy proposal rejection and join aligned sensitivity scores."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

from decoding.cached import speculative_cached
from evaluation.smoke import source_state
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


def verified_positions(result, answer_ids):
    """Yield accepted/rejected proposals only where reference prefixes align.

    Proposals after the first rejection in a round were never verified and
    must not be counted as additional rejection observations.
    """
    observations = []
    for round_info in result.rounds:
        start = round_info['output_offset']
        count = round_info['accepted'] + round_info['correction']
        for offset in range(count):
            position = start + offset
            if position >= len(answer_ids):
                break
            if result.token_ids[:position] != answer_ids[:position]:
                break
            observations.append({'position': position, 'rejected': int(offset == round_info['accepted'])})
    return observations


def associations(rows):
    if not rows:
        return {}
    def corr(items, key):
        x=np.array([row[key] for row in items]); y=np.array([row['rejected'] for row in items])
        return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else None
    keys = sorted(key for key in rows[0] if key.startswith('sensitivity_'))
    families=sorted({row['pair_id'] for row in rows})
    groups={family:[row for row in rows if row['pair_id']==family] for family in families}
    result={}
    for key in keys:
        rng=np.random.default_rng(42); boot=[]
        for _ in range(2000):
            selected=[row for index in rng.integers(len(families),size=len(families)) for row in groups[families[index]]]
            value=corr(selected,key)
            if value is not None:
                boot.append(value)
        result[key]={'pearson_with_actual_rejection':corr(rows,key),
                     'ci95_family_bootstrap':np.quantile(boot,[0.025,0.975]).tolist() if boot else None}
    return result


@torch.inference_mode()
def run(data, scores_dir, output_dir, draft_length=4):
    score_summary=json.loads((scores_dir/'summary.json').read_text())
    score_rows={row['sample_id']:row for row in (json.loads(line) for line in (scores_dir/'rows.jsonl').read_text().splitlines())}
    data_bytes=data.read_bytes()
    if hashlib.sha256(data_bytes).hexdigest()!=score_summary['dataset']['jsonl_sha256']:
        raise ValueError('Sensitivity dataset differs from generation dataset')
    source=[json.loads(line) for line in data_bytes.splitlines()]
    source=[row for row in source if row['split']=='validation' and row['sample_id'] in score_rows]
    if len(source)!=len(score_rows):
        raise ValueError('Missing scored validation examples')
    output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False
    device,precision=runtime_options('cuda','float32')
    tokenizer,settings=prepare_models(weights='both',offline=True)
    target=load_role(settings,'target',device,precision); draft=load_role(settings,'draft',device,precision)
    target.set_attn_implementation('sdpa'); draft.set_attn_implementation('sdpa')
    if any(settings[role]!=score_summary['models'][role] for role in ('target','draft')):
        raise ValueError('Model revisions differ from the sensitivity run')
    provenance={'schema_version':1,'purpose':'actual_proposal_rejection_not_a_speed_benchmark',
                'source':source_state(),'job_id':os.environ.get('SLURM_JOB_ID'),
                'models':settings,'dtype':str(precision),'gpu':torch.cuda.get_device_name(),
                'data_sha256':hashlib.sha256(data_bytes).hexdigest(),
                'sensitivity_summary_sha256':hashlib.sha256((scores_dir/'summary.json').read_bytes()).hexdigest(),
                'draft_length':draft_length,'max_new_tokens':16,
                'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                                 ('evaluation/rejections.py','decoding/cached.py','models/runtime.py')}}
    (output_dir/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    observations=[]; examples=[]
    policy=GenerationConfig(do_sample=False,use_cache=True,max_new_tokens=16,
                            eos_token_id=target.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    for index,row in enumerate(source,1):
        ids=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt')['input_ids'].to(device)
        answer=tokenizer.encode(row['prompt']+row['reference_answer'],add_special_tokens=False)[ids.shape[1]:]
        hf=target.generate(ids,attention_mask=torch.ones_like(ids),generation_config=policy)[0,ids.shape[1]:].tolist()
        result=speculative_cached(target,draft,ids,16,draft_length,policy.eos_token_id)
        entry={key:row[key] for key in ('sample_id','pair_id','target_context_tokens','target_dependency_distance')}
        entry.update({'result':asdict(result),'output_equivalent':result.token_ids==hf,
                      'reference_answer_prefix_match':result.token_ids[:len(answer)]==answer})
        with (output_dir/'examples.jsonl').open('a') as handle:
            handle.write(json.dumps(entry)+'\n')
        if result.token_ids!=hf:
            raise AssertionError('Actual cached generation differs from HF target')
        score=score_rows[row['sample_id']]
        for item in verified_positions(result,answer):
            item.update({'sample_id':row['sample_id'],'pair_id':row['pair_id'],
                         'teacher_correct_whole_answer':bool(score['metrics']['teacher_all_tokens_correct_teacher_forced'])})
            for window in (128,512,1024):
                item[f'sensitivity_{window}']=score['local'][f'{window}_preserved']['per_token_kl'][item['position']]
            observations.append(item)
        examples.append(entry)
        print(f'acceptance scored {index}/{len(source)} {row["sample_id"]}',flush=True)
    proposed=sum(row['result']['proposed_tokens'] for row in examples)
    accepted=sum(row['result']['accepted_tokens'] for row in examples)
    rounds=sum(row['result']['verification_rounds'] for row in examples)
    cells=defaultdict(list)
    for row in examples:
        cells[f"l{row['target_context_tokens']}_d{row['target_dependency_distance']}"].append(row)
    correct=[row for row in observations if row['teacher_correct_whole_answer']]
    report={**provenance,'examples':len(examples),'families':len({row['pair_id'] for row in examples}),
            'proposed_tokens':proposed,'accepted_tokens':accepted,'acceptance_rate':accepted/proposed,
            'accepted_per_verification':accepted/rounds,'aligned_answer_proposals':len(observations),
            'aligned_rejections':sum(row['rejected'] for row in observations),
            'all_output_equivalent':True,'associations_all':associations(observations),
            'associations_teacher_correct_subset':associations(correct),
            'by_cell':{cell:{'examples':len(items),'acceptance_rate':sum(row['result']['accepted_tokens'] for row in items)/sum(row['result']['proposed_tokens'] for row in items),
                             'reference_answer_prefix_match':float(np.mean([row['reference_answer_prefix_match'] for row in items]))}
                       for cell,items in sorted(cells.items())},
            'interpretation':'Actual proposals only through first rejection in each round; answer-prefix-aligned observations only; excludes discarded proposals and EOS from sensitivity association.'}
    (output_dir/'observations.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in observations))
    (output_dir/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--scores-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--draft-length',type=int,default=4)
    run(**vars(parser.parse_args()))


if __name__=='__main__':
    main()
