"""Reproducible KV-cached greedy target-only/speculative inference benchmarks."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from transformers import GenerationConfig

from decoding.cached import speculative_cached, target_cached
from decoding.greedy import target_greedy
from evaluation.adapters import load_adapter
from evaluation.smoke import SMOKE_PROMPTS, source_state
from models.prepare_models import ROOT, prepare_models
from models.runtime import load_role, runtime_options


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_examples(tokenizer, data=None, split='validation', limit=None, families=None):
    if data is None:
        examples = []
        for case, content in SMOKE_PROMPTS.items():
            prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                                   tokenize=False, add_generation_prompt=True)
            examples.append({'sample_id': case, 'pair_id': case, 'workload': 'public_smoke',
                             'prompt': prompt, 'prompt_format': 'chat_formatted'})
    else:
        examples = [json.loads(line) for line in Path(data).read_text().splitlines() if line.strip()]
        examples = [row for row in examples if row.get('split') == split]
        if families is not None:
            ids = sorted({row['pair_id'] for row in examples})[:families]
            examples = [row for row in examples if row['pair_id'] in ids]
        if limit is not None:
            examples = examples[:limit]
        for row in examples:
            row.setdefault('workload', row.get('task_type', 'external'))
            # Native retrieval rows already include the final chat template.
            if 'prompt_format' not in row:
                if row.get('task_type') != 'retrieval':
                    raise ValueError('External data must declare prompt_format: raw_text or chat_formatted')
                row['prompt_format'] = 'chat_formatted'
            if row['prompt_format'] not in ('raw_text', 'chat_formatted'):
                raise ValueError('Unknown prompt_format; supply exact raw_text or chat_formatted prefixes')
    if not examples:
        raise ValueError('No matching examples; refusing an empty benchmark')
    if len({row['sample_id'] for row in examples}) != len(examples):
        raise ValueError('Duplicate sample IDs')
    return examples


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['workload'], row['method'])].append(row)
    output = {}
    for (workload, method), values in sorted(groups.items()):
        base = {(row['sample_id'], row['repeat']): row for row in rows
                if row['workload'] == workload and row['method'] == 'target'}
        families = defaultdict(list)
        for row in values:
            baseline = base[(row['sample_id'], row['repeat'])]
            families[row['pair_id']].append((baseline['total_seconds'], row['total_seconds'],
                                           baseline['decode_seconds'], row['decode_seconds']))
        arrays = [np.mean(group, axis=0) for group in families.values()]
        array = np.array(arrays)
        total = array.sum(0)
        rng = np.random.default_rng(42)
        bootstrap = array[rng.integers(len(array), size=(2000, len(array)))].sum(1)
        e2e = bootstrap[:, 0] / bootstrap[:, 1]
        decode = bootstrap[:, 2] / bootstrap[:, 3]
        unique = {row['sample_id']: row for row in values}
        proposed = sum(row['proposed_tokens'] for row in unique.values())
        accepted = sum(row['accepted_tokens'] for row in unique.values())
        rounds = sum(row['verification_rounds'] for row in unique.values())
        output[f'{workload}/{method}'] = {
            'examples': len(unique), 'families': len(families), 'timed_runs': len(values),
            'mean_prefill_seconds': float(np.mean([row['prefill_seconds'] for row in values])),
            'mean_decode_seconds': float(np.mean([row['decode_seconds'] for row in values])),
            'mean_total_seconds': float(np.mean([row['total_seconds'] for row in values])),
            'aggregate_decode_tokens_per_second': sum(row['output_tokens'] for row in values) / sum(row['decode_seconds'] for row in values),
            'aggregate_decode_seconds_per_token': sum(row['decode_seconds'] for row in values) / sum(row['output_tokens'] for row in values),
            'speedup_end_to_end': float(total[0] / total[1]),
            'speedup_end_to_end_ci95': np.quantile(e2e, [0.025, 0.975]).tolist(),
            'speedup_decode': float(total[2] / total[3]),
            'speedup_decode_ci95': np.quantile(decode, [0.025, 0.975]).tolist(),
            'proposed_unique_examples': proposed, 'accepted_unique_examples': accepted,
            'acceptance_rate': accepted / proposed if proposed else None,
            'accepted_per_verification': accepted / rounds if rounds else None,
            'output_tokens_unique_examples': sum(row['output_tokens'] for row in unique.values()),
            'peak_allocated_bytes': max(row['peak_allocated_bytes'] for row in values),
            'peak_reserved_bytes': max(row['peak_reserved_bytes'] for row in values),
            'all_output_equivalent': all(row['output_equivalent'] for row in values),
        }
    return output


def run(output_dir, data=None, split='validation', limit=None, families=None,
        max_new_tokens=64, draft_lengths=(1, 4, 8), warmup=1, repeats=3,
        dtype='float32', attention_backend='sdpa', profile=True, check_uncached=False,
        adapter=None, merge_adapter=False, target_only=False, no_eos=False):
    if warmup < 1 or repeats < 2 or max_new_tokens < 1 or any(k < 1 for k in draft_lengths):
        raise ValueError('Require warmup>=1, repeats>=2, positive token budgets and draft lengths')
    if adapter and target_only:
        raise ValueError('A target-only run cannot load a draft adapter')
    if len(set(draft_lengths)) != len(draft_lengths):
        raise ValueError('Duplicate draft lengths')
    if (limit is not None and limit < 1) or (families is not None and families < 1):
        raise ValueError('Positive limit/families required')
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    device, precision = runtime_options('cuda', dtype)
    tokenizer, settings = prepare_models(weights='both' if not target_only else 'none', offline=True)
    target = load_role(settings, 'target', device, precision)
    target.set_attn_implementation(attention_backend)
    draft = None
    adapter_info = None
    if not target_only:
        draft = load_role(settings, 'draft', device, precision)
        if adapter:
            draft, adapter_info = load_adapter(draft, adapter, settings, merge_adapter)
        draft.set_attn_implementation(attention_backend)
    examples = read_examples(tokenizer, data, split, limit, families)
    methods = ['target'] + ([] if target_only else [f'spec_k{k}' for k in draft_lengths])
    sources = ['decoding/cached.py', 'decoding/greedy.py', 'evaluation/benchmark.py',
               'evaluation/adapters.py', 'models/runtime.py', 'models/prepare_models.py',
               'configs/model-pair.json', 'requirements-lock-linux.txt']
    provenance = {
        'schema_version': 1, 'purpose': 'cached_greedy_systems_validation' if split == 'validation' else 'cached_greedy_heldout_evaluation',
        'source': source_state(), 'source_sha256': {path: sha256(ROOT / path) for path in sources},
        'models': settings, 'variant': adapter_info['variant'] if adapter_info else 'M0',
        'adapter': adapter_info, 'dtype': str(precision), 'attention_backend': attention_backend,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'python_version': platform.python_version(), 'gpu': torch.cuda.get_device_name(),
        'gpu_total_memory': torch.cuda.get_device_properties(0).total_memory,
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'tokenizers', 'huggingface_hub')},
        'seed': 42, 'warmup_per_method_per_example': warmup, 'repeats': repeats,
        'max_new_tokens': max_new_tokens, 'draft_lengths': list(draft_lengths), 'methods': methods,
        'split': split if data else None, 'data_sha256': sha256(data) if data else None,
        'data_manifest_sha256': sha256(Path(data).parent / 'manifest.json') if data and (Path(data).parent / 'manifest.json').exists() else None,
        'examples': len(examples), 'target_only_residency': target_only,
        'resident_weights_bytes': torch.cuda.memory_allocated(),
        'policy': 'raw greedy; same EOS and budgets; no processors; fresh request KV caches',
        'eos_disabled': no_eos,
        'timing': 'synchronized wall time excluding tokenization, loading, and output detokenization; total=prefill+decode; GPU forward profiling separate from timed runs',
        'prefill': 'target prompt pass for target-only; target plus draft prompt passes for speculative; first selection is in decode',
        'tpot': 'decode_seconds / generated_output_tokens; includes first token selection; not inter-token latency or TTFT',
        'memory': 'peak allocated/reserved per request after loading; paired runs keep both models resident for every method; target-only residency available separately',
        'confidence_intervals': '2000 family bootstrap resamples of mean paired repeated latencies; seed 42; exploratory',
        'co_tenants': 'scheduler allocates the GPU; other node workloads may share CPU, storage, and power',
    }
    (output_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    rows, profiles = [], []
    eos = None if no_eos else target.generation_config.eos_token_id
    start = time.monotonic()
    for example in examples:
        ids = tokenizer(example['prompt'], add_special_tokens=False, return_tensors='pt')['input_ids'].to(device)
        if 'context_tokens' in example and ids.shape[1] != example['context_tokens']:
            raise ValueError('Input token count differs from dataset manifest')
        if ids.shape[1] > settings['context_limit'] + 24:
            raise ValueError('Prompt exceeds the agreed experiment context range')
        policy = GenerationConfig(do_sample=False, use_cache=True, eos_token_id=eos,
                                  max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                  bos_token_id=target.config.bos_token_id)
        with torch.inference_mode():
            reference = target.generate(ids, attention_mask=torch.ones_like(ids), generation_config=policy)[0, ids.shape[1]:].tolist()
        if check_uncached:
            uncache = target_greedy(target, ids, max_new_tokens, eos).token_ids
            if uncache != reference:
                (output_dir / 'failure.json').write_text(json.dumps({'sample_id': example['sample_id'], 'stage': 'uncached_vs_hf', 'uncached': uncache, 'hf': reference}, indent=2))
                raise AssertionError('Uncached target differs from HF cached generation')

        def decode(method, profiling=False):
            if method == 'target':
                return target_cached(target, ids, max_new_tokens, eos, profiling)
            return speculative_cached(target, draft, ids, max_new_tokens, int(method[6:]), eos, profiling)

        def ensure_equal(result, method, stage):
            if result.token_ids != reference:
                (output_dir / 'failure.json').write_text(json.dumps({'sample_id': example['sample_id'], 'method': method,
                    'stage': stage, 'actual': result.token_ids, 'reference': reference, 'result': asdict(result)}, indent=2))
                raise AssertionError('Cached decoder differs from HF target; no speedup claim is valid')

        for method in methods:
            for _ in range(warmup):
                ensure_equal(decode(method), method, 'warmup')
        for repeat in range(repeats):
            order = methods[repeat % len(methods):] + methods[:repeat % len(methods)]
            for method in order:
                torch.cuda.reset_peak_memory_stats()
                result = decode(method)
                row = {key: example[key] for key in ('sample_id', 'pair_id', 'workload') if key in example}
                row.setdefault('pair_id', example['sample_id'])
                row.update({key: example[key] for key in ('target_context_tokens', 'target_dependency_distance', 'dependency_distance') if key in example})
                row.update({'method': method, 'repeat': repeat, 'context_tokens': ids.shape[1],
                            'output_tokens': len(result.token_ids), 'output_equivalent': result.token_ids == reference,
                            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved(), **asdict(result)})
                if 'reference_answer' in example:
                    text = tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
                    row['retrieval_exact_match'] = text == example['reference_answer']
                rows.append(row)
                with (output_dir / 'runs.jsonl').open('a') as handle:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
                ensure_equal(result, method, 'timed')
        if profile:
            for method in methods:
                result = decode(method, True)
                ensure_equal(result, method, 'profile')
                timed = [row['total_seconds'] for row in rows if row['sample_id'] == example['sample_id'] and row['method'] == method]
                profile_row = {'sample_id': example['sample_id'], 'method': method,
                               'forward_seconds': result.forward_seconds,
                               'profile_total_seconds': result.total_seconds,
                               'profile_over_timed_mean': result.total_seconds / float(np.mean(timed))}
                profiles.append(profile_row)
                with (output_dir / 'profiles.jsonl').open('a') as handle:
                    handle.write(json.dumps(profile_row) + '\n')
        print(f"finished {example['sample_id']} context={ids.shape[1]} output={len(reference)} elapsed={time.monotonic()-start:.1f}s", flush=True)
    report = {**provenance, 'summary': summarize(rows), 'elapsed_seconds': time.monotonic() - start,
              'all_output_equivalent': True, 'timed_runs': len(rows)}
    (output_dir / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--families', type=int)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--draft-lengths', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'), default='float32')
    parser.add_argument('--attention-backend', choices=('sdpa', 'eager'), default='sdpa')
    parser.add_argument('--no-profile', action='store_false', dest='profile')
    parser.add_argument('--check-uncached', action='store_true')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--merge-adapter', action='store_true')
    parser.add_argument('--target-only', action='store_true')
    parser.add_argument('--no-eos', action='store_true', help='Fixed output budget diagnostic only; not natural stopping')
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
