import hashlib
import json
import pytest

from evaluation.adapters import REQUIRED_TRAINING, adapter_manifest
from evaluation.benchmark import read_examples, summarize


def test_benchmark_summary_uses_paired_family_latency_ratios():
    rows = []
    for sample, family, scale in [('a', 'a', 1), ('b', 'b', 100)]:
        for repeat in range(3):
            for method, total in [('target', 2*scale), ('spec_k4', scale)]:
                rows.append({'sample_id': sample, 'pair_id': family, 'workload': 'retrieval',
                             'method': method, 'repeat': repeat, 'total_seconds': total,
                             'decode_seconds': total/2, 'prefill_seconds': total/2,
                             'output_tokens': 8, 'proposed_tokens': 8 if method != 'target' else 0,
                             'accepted_tokens': 6 if method != 'target' else 0,
                             'verification_rounds': 2 if method != 'target' else 0,
                             'peak_allocated_bytes': 10, 'peak_reserved_bytes': 20,
                             'output_equivalent': True})
    result = summarize(rows)['retrieval/spec_k4']
    assert result['speedup_end_to_end'] == 2
    assert result['speedup_end_to_end_ci95'] == [2, 2]
    assert result['proposed_unique_examples'] == 16  # Not counted again per repetition.
    assert result['accepted_per_verification'] == 3
    assert result['acceptance_rate'] == 0.75


def test_external_datasets_require_explicit_format_and_split(tmp_path):
    path = tmp_path / 'data.jsonl'
    path.write_text(json.dumps({'sample_id': 'a', 'split': 'validation', 'prompt': 'Text'})+'\n')
    with pytest.raises(ValueError, match='prompt_format'):
        read_examples(None, path)
    row = {'sample_id': 'a', 'split': 'validation', 'prompt': 'Text', 'prompt_format': 'raw_text'}
    path.write_text(json.dumps(row)+'\n')
    assert read_examples(None, path)[0]['prompt'] == 'Text'
    row['prompt_format'] = 'unknown'
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='Unknown prompt_format'):
        read_examples(None, path)
    with pytest.raises(ValueError, match='No matching'):
        read_examples(None, path, split='test')


def test_adapter_handoff_hash_and_revisions_are_required(tmp_path):
    settings = {'draft': {'id': 'Qwen/example', 'revision': 'draftrev'},
                'target': {'revision': 'tokrev'}}
    contract = {field: 'recorded' for field in REQUIRED_TRAINING}
    contract.update(base_model_id='Qwen/example', base_model_revision='draftrev', tokenizer_revision='tokrev')
    weights = tmp_path / 'adapter_model.safetensors'
    weights.write_bytes(b'test-header-only')
    contract['adapter_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (tmp_path/'handoff.json').write_text(json.dumps(contract))
    (tmp_path/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA', 'task_type':'CAUSAL_LM',
                                                          'base_model_name_or_path':'Qwen/example'}))
    assert adapter_manifest(tmp_path, settings)['verified_adapter_sha256'] == contract['adapter_sha256']
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA-256'):
        adapter_manifest(tmp_path, settings)
    weights.write_bytes(b'test-header-only')
    settings['draft']['revision'] = 'different'
    with pytest.raises(ValueError, match='revisions'):
        adapter_manifest(tmp_path, settings)
