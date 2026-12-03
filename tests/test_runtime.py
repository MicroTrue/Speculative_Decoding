import pytest
from safetensors.torch import save_file
import torch

from models import runtime


def test_weight_memory_uses_requested_runtime_precision(tmp_path):
    save_file({"weight": torch.zeros(3, 5)}, tmp_path / "model.safetensors")
    assert runtime.weight_memory_bytes(tmp_path, torch.float32) == 60
    assert runtime.weight_memory_bytes(tmp_path, torch.bfloat16) == 30
    with pytest.raises(FileNotFoundError):
        runtime.weight_memory_bytes(tmp_path / "missing", torch.float32)


def test_memory_guard_rejects_before_loading_weights(monkeypatch):
    monkeypatch.setattr(runtime, "weight_memory_bytes", lambda *args: 8 * 1024**3)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5 * 1024**3, 6 * 1024**3))
    def unexpected_load(*args, **kwargs):
        pytest.fail("Insufficient-memory path must fail before model allocation")
    monkeypatch.setattr(runtime.AutoModelForCausalLM, "from_pretrained", unexpected_load)
    settings = {"target": {"id": "example/target", "revision": "test"}}
    with pytest.raises(RuntimeError, match="Insufficient free GPU memory"):
        runtime.load_role(settings, "target", "cuda", torch.bfloat16)


def test_explicit_runtime_options(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.runtime_options() == ("cpu", torch.float32)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        runtime.runtime_options("cuda")
    with pytest.raises(ValueError):
        runtime.runtime_options("cpu", "float16")
