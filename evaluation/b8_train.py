"""Small B8 teacher-cache pilot. Keep the original model pair and files intact."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import GenerationConfig

from decoding import cached
from decoding.optimized import decode
from distillation.kd_objective import kd_objective
from distillation.kd_student import (LoRASettings, initialization_id, lora_student,
                                    restore_initial_adapter, save_initial_adapter,
                                    trainable_parameters)
from distillation.kd_training import TrainingSettings, make_optimizer
from distillation.sensitivity_weights import dependency_weights
from models.runtime import load_role

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def read_data(root):
    identity = json.loads((root/'identity.json').read_text())
    support = identity['support']
    if (identity['target']['revision'] != 'a09a35458c702b33eeacc393d103063234e8bc28'
            or identity['draft']['revision'] != '7ae557604adf67be50417f59c2c2f167def9a775'
            or support != 151665):
        raise ValueError('Incorrect B8 teacher, draft or vocabulary')
    train, validation, hashes = [], [], {}
    expected=json.loads((root/'bf16/checksums.json').read_text())
    if identity.get('policy')!='shared-logsoftmax-v1' or identity.get('precision')!='bf16' or identity.get('window')!=512:
        raise ValueError('Unexpected score policy')
    seen = set()
    for path in sorted((root/'cache').glob('*.pt')):
        row = torch.load(path, map_location='cpu', weights_only=True)
        x, y, logp, s = (row[k] for k in ('prompt', 'response', 'logp', 'sensitivity'))
        if (row['identity'] != identity or row['sample_id'] in seen
                or row['split'] not in ('train', 'validation')
                or any(t.dtype != torch.long or t.ndim != 1 or not t.numel()
                       or t.min() < 0 or t.max() >= support for t in [x, y])
                or s.shape != y.shape or not torch.isfinite(s).all() or s.min() < -1e-5
                or logp.shape != (len(y), support) or logp.dtype != torch.float32
                or not torch.isfinite(logp).all()
                or logp.logsumexp(-1).abs().max() > 1e-4):
            raise ValueError(f'Invalid or incompatible shard {path}')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        seen.add(row['sample_id'])
        (train if row['split'] == 'train' else validation).append(row)
    if hashes!=expected or seen!=set(identity['sample_ids']):
        raise ValueError('Incomplete or altered supervision')
    if not validation:
        raise ValueError('Empty validation data')
    return identity, train, validation, hashes


def logits(model, row):
    y = row['response']
    ids = torch.cat([row['prompt'], y[:-1]])[None].to(DEVICE)
    return model(input_ids=ids, use_cache=False, logits_to_keep=len(y)).logits[0].float()


def student(identity):
    base = load_role(identity, 'draft', 'cpu', torch.float32)
    base.set_attn_implementation('sdpa')
    return lora_student(base, identity['draft'], LoRASettings(), 42, True)


def train_one(root, rows, meta, method, steps, shared_init):
    model = student(meta['identity'])
    init = initialization_id(model)
    if shared_init is not None and init != shared_init:
        raise ValueError('Different LoRA initialization')
    model.to(DEVICE).train()
    p95 = meta['p95']
    weights = [torch.tensor(dependency_weights(np.clip(r['sensitivity'].double().numpy()/p95,
                                                        0, 1), float(method == 'M3')),
                            dtype=torch.float32) for r in rows]
    cfg = TrainingSettings(max_updates=math.ceil(len(rows)/10)*steps,
                           accumulation_steps=10, gradient_checkpointing=True)
    opt, scheduler = make_optimizer(model, cfg)
    history = []
    for epoch in range(steps):
        for start in range(0, len(rows), cfg.accumulation_steps):
            opt.zero_grad(set_to_none=True)
            total = denom = 0.
            for i in range(start, min(len(rows), start+cfg.accumulation_steps)):
                t = rows[i]['logp']
                loss = kd_objective(logits(model, rows[i])[:, :t.size(1)], t, weights[i])
                loss.weighted_numerator.backward()
                total += loss.weighted_numerator.item()
                denom += loss.weight_denominator.item()
            params = list(trainable_parameters(model).values())
            for p in params:
                p.grad.div_(denom)
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            history.append(dict(epoch=epoch+1, loss=total/denom, norm=norm.item(), denominator=denom))
    directory = root/method
    directory.mkdir()
    checkpoint = directory/'adapter.safetensors'
    save_initial_adapter(model, checkpoint)
    fingerprint = initialization_id(model)
    if fingerprint == init:
        raise ValueError('No adapter change')
    info = dict(**meta, method=method, init=init, final=fingerprint, training=asdict(cfg),
                lora=asdict(LoRASettings()), history=history,
                allocation=[dict(sample_id=r['sample_id'], workload=r['workload'], n=len(w),
                                 added=(w-1).sum().item()) for r, w in zip(rows, weights)])
    (directory/'metadata.json').write_text(json.dumps(info, indent=2))
    return info


def reload_student(root, method, meta):
    if method == 'M0':
        return load_role(meta['identity'], 'draft', 'cpu', torch.float32)
    model = student(meta['identity'])
    info = json.loads((root/method/'metadata.json').read_text())
    if info['method'] != method or any(info[k] != v for k,v in meta.items()):
        raise ValueError('Wrong checkpoint metadata')
    restore_initial_adapter(model, root/method/'adapter.safetensors')
    if initialization_id(model) != info['final']:
        raise ValueError('Checkpoint mismatch')
    return model.eval().merge_and_unload()


@torch.no_grad()
def score(model, row):
    t = row['logp']
    output = logits(model, row)
    pad = output.softmax(-1)[:, t.size(1):].sum(-1)
    pred = output[:, :t.size(1)]
    kl = kd_objective(pred, t).per_token
    tv = (t.to(DEVICE).exp()-pred.softmax(-1)).abs().sum(-1)*.5
    top = pred.argmax(-1).cpu()
    teacher = t.argmax(-1)
    return dict(sample_id=row['sample_id'], workload=row['workload'], kl=kl.tolist(),
                tv=tv.tolist(), top1=(top == teacher).tolist(), reference=(top == row['response']).tolist(),
                draft_ids=top.tolist(), teacher_ids=teacher.tolist(), sensitivity=row['sensitivity'].tolist(),
                draft_pad_mass=pad.tolist())


def aligned_events(result, response, eos):
    stop = next((i for i, (a,b) in enumerate(zip(result.token_ids, response))
                 if a != b), len(response))
    events = []
    for r in result.rounds:
        for j in range(r['accepted']+r['correction']):
            pos = r['output_offset']+j
            if pos <= stop and pos < len(response) and result.token_ids[pos] not in eos:
                events.append(dict(offset=pos, rejected=(j == r['accepted'])))
    return events


def diagnose(call, reference, actual, length, hf):
    i = next((idx for idx,(a,b) in enumerate(zip(reference, actual)) if a != b),
             min(len(reference), len(actual)))
    data = dict(offset=i, actual=actual, expected=reference, verification=[])
    original = cached.ForwardProfiler.forward

    def top(logits):
        scores, ids = logits.float().topk(4)
        return dict(ids=ids.tolist(), scores=scores.tolist())

    if i < len(hf):
        data['hf'] = top(hf[i][0])

    def capture(self, model, ids, cache=None, count=1, phase='decode'):
        past = 0 if cache is None else cache.get_seq_length()
        output = original(self, model, ids, cache, count, phase)
        first = past + ids.shape[1] - count + 1 - length
        if phase.startswith('target') and first <= i < first + count:
            data['verification'].append(dict(phase=phase, past=past, width=ids.shape[1],
                                             **top(output.logits[0, i-first])))
        return output

    with patch.object(cached.ForwardProfiler, 'forward', capture):
        data['replay'] = call().token_ids
    return data


@torch.inference_mode()
def benchmark(target, model, row, support, budget, k):
    ids = row['prompt'][None].to(DEVICE)
    eos = target.generation_config.eos_token_id
    policy = GenerationConfig(do_sample=False, use_cache=True, eos_token_id=eos,
                              pad_token_id=target.config.pad_token_id or 0,
                              return_dict_in_generate=True, output_logits=True, max_new_tokens=budget)
    hf = target.generate(ids, attention_mask=torch.ones_like(ids), generation_config=policy)
    reference = hf.sequences[0, ids.shape[1]:].tolist()
    info = dict(sample_id=row['sample_id'], workload=row['workload'], prompt_tokens=ids.shape[1],
                reference=reference, methods={}, failures={})

    def call(v):
        if v == 'AR':
            return cached.target_cached(target, ids, budget, eos)
        return decode(target, model, ids, budget, k, eos, variant=v, shared_vocab_size=support)

    passed = []
    for v in ['AR', 'V0', 'V4']:
        run = call(v)
        if run.token_ids != reference:
            info['failures'][v] = diagnose(lambda: call(v), reference, run.token_ids,
                                            ids.shape[1], hf.logits)
            break
        entry = dict(rounds=run.rounds, accepted=run.accepted_tokens,
                     proposed=run.proposed_tokens, verifications=run.verification_rounds,
                     committed=len(reference)-getattr(run,'terminal_tokens',0),
                     aligned=aligned_events(run,row['response'].tolist(),cached._eos_set(eos)),
                     decode_s=[], total_s=[])
        if run.verification_rounds:
            entry.update(acceptance=run.accepted_tokens/run.proposed_tokens,
                         accepted_per_round=run.accepted_tokens/run.verification_rounds,
                         committed_per_round=entry['committed']/run.verification_rounds)
        info['methods'][v] = entry
        passed.append(v)

    for order in [passed, reversed(passed)]:
        for v in order:
            run = call(v)
            entry = info['methods'][v]
            if run.token_ids != reference or run.rounds != entry['rounds']:
                info['failures'][v] = diagnose(lambda: call(v),reference,run.token_ids,
                                                ids.shape[1],hf.logits)
                return info
            entry['decode_s'].append(run.decode_seconds)
            entry['total_s'].append(run.total_seconds)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variant', choices=['M0','all'], default='all')
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--budget', type=int, default=8)
    parser.add_argument('--k', type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or any('RTX 5090' not in torch.cuda.get_device_name(i)
                                            for i in range(torch.cuda.device_count())):
        raise RuntimeError('Bind only the assigned 5090 UUIDs before starting B8')
    if min(args.passes, args.budget, args.k) < 1:
        parser.error('Require positive budgets')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root
    path = root/('M0.json' if args.variant == 'M0' else 'train.json')
    if path.exists():
        raise FileExistsError(path)
    identity, train, validation, hashes = read_data(root)
    p95 = max(1e-6,float(np.percentile(torch.cat([r['sensitivity'] for r in train]).numpy(),
                                       95))) if train else None
    meta = dict(identity=identity, shards=hashes, p95=p95)
    versions = ['M0'] if args.variant == 'M0' else ['M0','M2','M3']
    report = dict(**meta, variants={}, k=args.k, budget=args.budget, decode_dtype='bfloat16',
                  training_dtype='float32', backend='sdpa', draft='merged',
                  gpu=torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu')

    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False))

    init = None
    for v in versions:
        stats = report['variants'][v] = {}
        if v != 'M0':
            if not train:
                raise ValueError('Missing training data')
            stats['checkpoint'] = train_one(root, train, meta, v, args.passes, init)
            init = stats['checkpoint']['init']
        draft = reload_student(root, v, meta).to(DEVICE).eval()
        draft.set_attn_implementation('sdpa')
        rows = stats['alignment'] = [score(draft,r) for r in validation]
        stats['means'] = {key:float(np.mean([x for r in rows for x in r[key]]))
                          for key in ['kl','tv','top1','reference','draft_pad_mass']}
        print(v, stats['means'],flush=True)
        del draft
        gc.collect()
        torch.cuda.empty_cache()
        save()
    target = load_role(identity,'target',DEVICE,torch.bfloat16)
    target.set_attn_implementation('sdpa')
    for v in versions:
        draft = reload_student(root,v,meta).to(device=DEVICE,dtype=torch.bfloat16).eval()
        draft.set_attn_implementation('sdpa')
        rows = report['variants'][v]['generation'] = []
        for row in validation:
            run = benchmark(target,draft,row,identity['support'],args.budget,args.k)
            rows.append(run)
            print(v,row['sample_id'],list(run['failures']),flush=True)
            save()
        del draft
        gc.collect()
        torch.cuda.empty_cache()
    report['complete'] = True
    report['all_equal'] = all(not row['failures'] for v in versions
                              for row in report['variants'][v]['generation'])
    save()


if __name__ == '__main__':
    main()
