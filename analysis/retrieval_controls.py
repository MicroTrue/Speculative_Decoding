"""Deterministic value edits with exact token-position preservation."""

from bisect import bisect_left, bisect_right
import random
import re


RECORD = re.compile(r"R[0-9A-F]{6}: ([0-9A-F]{6})\n")


class UnmatchedControlError(ValueError):
    """No usable position-preserving replacement under the configured search budget."""


def replacement_controls(tokenizer, source, attempts=4096):
    """Return evidence/irrelevant edits; every unedited token stays identical.

    Both edits replace a value with the same novel six-hex-character value.
    Keys and separators remain unchanged. The irrelevant value is selected to
    have the same token-span length, as close to the evidence as feasible.
    """
    prompt = source["prompt"]
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    original = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    starts, ends = zip(*offsets)
    evidence_record = source["evidence_text"] + "\n"
    records = list(RECORD.finditer(prompt))
    evidence = next((record for record in records if record.group() == evidence_record), None)
    if evidence is None or sum(record.group() == evidence_record for record in records) != 1:
        raise ValueError("Expected exactly one evidence record")

    def span(record):
        start_char, end_char = record.span(1)
        start = bisect_right(ends, start_char)
        end = bisect_left(starts, end_char)
        if start >= end:
            raise ValueError("Value has no token span")
        return start, end

    evidence_start, evidence_end = span(evidence)
    size = evidence_end - evidence_start
    irrelevant = sorted(
        (record for record in records if record != evidence and span(record)[1] - span(record)[0] == size),
        key=lambda record: abs(record.start() - evidence.start()),
    )
    if not irrelevant:
        raise UnmatchedControlError("No irrelevant value with matched token-span length")
    rng = random.Random(f"value-control-v1-{source['seed']}")

    def edited(record, replacement):
        start_char, end_char = record.span(1)
        start, end = span(record)
        ids = tokenizer.encode(prompt[:start_char] + replacement + prompt[end_char:], add_special_tokens=False)
        if (len(ids) != len(original) or ids[:start] != original[:start]
                or ids[end:] != original[end:] or ids[start:end] == original[start:end]):
            return None
        return {"input_ids": ids, "span_start": start, "span_end": end,
                "original_value": record.group(1), "replacement_value": replacement}

    for _ in range(attempts):
        value = f"{rng.randrange(16 ** 6):06X}"
        if value in prompt:
            continue
        evidence_edit = edited(evidence, value)
        if evidence_edit is None:
            continue
        for record in irrelevant[:16]:
            irrelevant_edit = edited(record, value)
            if irrelevant_edit is not None:
                return {"original_input_ids": original, "evidence": evidence_edit,
                        "irrelevant": irrelevant_edit}
    raise UnmatchedControlError("Could not construct matched, position-preserving value edits")
