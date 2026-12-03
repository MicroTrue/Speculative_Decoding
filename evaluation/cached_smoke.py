"""Compare cached decoders with uncached/HF references before benchmarking."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch
from transformers import GenerationConfig

from decoding.cached import speculative_cached, target_cached
from decoding.greedy import target_greedy
from evaluation.smoke import SMOKE_PROMPTS, source_state
from models.prepare_models import prepare_models
from models.runtime import load_role, runtime_options


@torch.inference_mode()
def run(output_dir, device='cpu', dtype='float32', max_new_tokens=24):
    output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False
    device, precision=runtime_options(device,dtype)
    tokenizer,settings=prepare_models(weights='both',offline=True)
    target=load_role(settings,'target',device,precision)
    draft=load_role(settings,'draft',device,precision)
    target.set_attn_implementation('sdpa'); draft.set_attn_implementation('sdpa')
    rows=[]
    for name,content in SMOKE_PROMPTS.items():
        text=tokenizer.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        ids=tokenizer(text,add_special_tokens=False,return_tensors='pt')['input_ids'].to(device)
        eos=target.generation_config.eos_token_id
        expected=target_greedy(target,ids,max_new_tokens,eos).token_ids
        policy=GenerationConfig(do_sample=False,use_cache=True,max_new_tokens=max_new_tokens,
                                eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
        hf=target.generate(ids,attention_mask=torch.ones_like(ids),generation_config=policy)[0,ids.shape[1]:].tolist()
        cached=target_cached(target,ids,max_new_tokens,eos).token_ids
        for k in (1,4,8):
            result=speculative_cached(target,draft,ids,max_new_tokens,k,eos)
            row={'prompt_case':name,'draft_length':k,'result':asdict(result),
                 'hf_token_ids':hf,'uncached_token_ids':expected,'target_cached_token_ids':cached,
                 'output_equivalent':expected==hf==cached==result.token_ids}
            rows.append(row)
            (output_dir/'checks.json').write_text(json.dumps(rows,indent=2)+'\n')
            if not row['output_equivalent']:
                raise AssertionError('Cached real-pair output differs from target reference')
            print(name,k,'passed',len(expected),'output tokens',flush=True)
    (output_dir/'summary.json').write_text(json.dumps({'device':device,'dtype':str(precision),
        'source':source_state(),'models':settings,'checks':len(rows),'all_output_equivalent':True},indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--dtype',choices=('float32','bfloat16'),default='float32')
    parser.add_argument('--max-new-tokens',type=int,default=24)
    run(**vars(parser.parse_args()))


if __name__=='__main__':
    main()
