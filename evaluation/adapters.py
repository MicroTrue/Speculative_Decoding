"""Strict local adapter handoff checks; PEFT is optional until B supplies one."""

import hashlib
import json
from pathlib import Path


REQUIRED_TRAINING = ('variant', 'base_model_id', 'base_model_revision', 'tokenizer_revision',
                     'dataset_manifest_sha256', 'training_tokens', 'short_long_exposure',
                     'optimizer', 'seed', 'scoring_gpu_hours', 'training_gpu_hours', 'source_commit')


def adapter_manifest(directory, settings):
    directory = Path(directory)
    contract = json.loads((directory / 'handoff.json').read_text())
    config = json.loads((directory / 'adapter_config.json').read_text())
    missing = [field for field in REQUIRED_TRAINING if field not in contract or contract[field] is None]
    if missing:
        raise ValueError('Missing adapter handoff fields: ' + ', '.join(missing))
    if (contract['base_model_id'] != settings['draft']['id'] or
            contract['base_model_revision'] != settings['draft']['revision'] or
            contract['tokenizer_revision'] != settings['target']['revision']):
        raise ValueError('Adapter base/tokenizer revisions differ from the evaluation model pair')
    if config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM':
        raise ValueError('Expected a causal-LM LoRA adapter')
    if config.get('base_model_name_or_path') != settings['draft']['id']:
        raise ValueError('Adapter config must identify the public base model ID')
    files = sorted(directory.glob('adapter_model*.safetensors'))
    if len(files) != 1:
        raise ValueError('Expected one adapter_model safetensors file')
    recorded_hash = contract.get('adapter_sha256')
    actual = hashlib.sha256(files[0].read_bytes()).hexdigest()
    if recorded_hash != actual:
        raise ValueError('Adapter SHA-256 differs from handoff.json')
    return {**contract, 'adapter_config': config, 'verified_adapter_sha256': actual}


def load_adapter(base_model, directory, settings, merge=False):
    manifest = adapter_manifest(directory, settings)
    try:
        from peft import PeftModel
    except ImportError as error:
        raise RuntimeError('Install the agreed PEFT version inside the project environment on a compute node before evaluating adapters') from error
    model = PeftModel.from_pretrained(base_model, Path(directory), is_trainable=False,
                                     local_files_only=True).eval()
    if merge:
        model = model.merge_and_unload().eval()
    manifest['merged_for_inference'] = merge
    return model, manifest
