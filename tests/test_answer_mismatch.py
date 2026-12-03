import pytest
import torch

from analysis.answer_mismatch import answer_logits, comparison, paired_family_interval, token_metrics
from analysis.retrieval_controls import replacement_controls
from data.generate_retrieval import generate_family
from evaluation.smoke import tiny_models
from models.prepare_models import MODEL_CONFIG, snapshot_path


@pytest.mark.parametrize("answer", [[3], [3, 7, 9, 4]])
@pytest.mark.parametrize("offset", [0, 32])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_complete_answer_matches_serial_prediction_prefixes(answer, offset, backend):
    torch.manual_seed(3)
    model, _ = tiny_models("cpu", torch.float32)
    model.set_attn_implementation(backend)
    prompt = torch.tensor([[1, 5, 7]])
    positions = torch.arange(offset, offset + prompt.shape[1] + len(answer) - 1)[None]
    combined = answer_logits(model, prompt, answer, positions)
    with torch.inference_mode():
        for index in range(len(answer)):
            prefix = torch.cat((prompt, torch.tensor([answer[:index]], dtype=torch.long)), dim=1)
            expected = model(input_ids=prefix, use_cache=False, logits_to_keep=1,
                             position_ids=positions[:, :prefix.shape[1]]).logits[0, -1]
            torch.testing.assert_close(combined[index], expected, atol=1e-6, rtol=1e-5)


def test_complete_answer_metrics_do_not_confuse_first_token_and_all_tokens():
    logits = torch.tensor([[5., 0., 0.], [5., 0., 0.]])
    metrics = token_metrics(logits, [0, 1])
    assert metrics["first_token_correct"] == 1
    assert metrics["token_accuracy"] == 0.5
    assert metrics["all_tokens_correct_teacher_forced"] == 0
    assert comparison(logits, logits)["mean_kl"] == pytest.approx(0, abs=1e-7)


def test_family_bootstrap_retains_pairing():
    rows = [{"pair_id": family, "metrics": {"delta": value}}
            for family in ("a", "b", "c") for value in (1., 3.)]
    interval = paired_family_interval(rows, "delta")
    assert interval["mean"] == 2
    assert interval["ci95_family_bootstrap"] == [2, 2]
    assert interval["families"] == 3


def test_matched_replacements_change_only_values_and_preserve_all_other_tokens():
    import json
    from transformers import AutoTokenizer
    settings = json.loads(MODEL_CONFIG.read_text())
    snapshot = snapshot_path(settings["target"])
    if not (snapshot / "tokenizer.json").is_file():
        pytest.skip("Pinned tokenizer is not cached")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    source = next(generate_family(tokenizer, "validation", 2000, [(1024, 128)]))
    controls = replacement_controls(tokenizer, source)
    original = controls["original_input_ids"]
    assert controls["evidence"]["replacement_value"] == controls["irrelevant"]["replacement_value"]
    assert controls["evidence"]["original_value"] == source["reference_answer"]
    assert controls["irrelevant"]["original_value"] != source["reference_answer"]
    assert controls["evidence"]["replacement_value"] not in source["prompt"]
    for name in ("evidence", "irrelevant"):
        edit = controls[name]
        start, end = edit["span_start"], edit["span_end"]
        assert len(edit["input_ids"]) == len(original)
        assert edit["input_ids"][:start] == original[:start]
        assert edit["input_ids"][end:] == original[end:]
        assert edit["input_ids"][start:end] != original[start:end]
    assert controls["evidence"]["span_end"] - controls["evidence"]["span_start"] == controls["irrelevant"]["span_end"] - controls["irrelevant"]["span_start"]
