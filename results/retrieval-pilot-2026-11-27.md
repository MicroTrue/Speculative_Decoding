# Paired retrieval pilot v3 — November 27, 2026

The synthetic retrieval generator now separates added context from recent local
context. Within each family, all length and evidence-distance variants share the
same fixed suffix and deterministic padding. Length variants add records before
the evidence; distance variants move the evidence relative to that suffix. Each
row also includes an irrelevant replacement record with exactly matched
tokenized context length for the position-preserving control. The answer is a
six-character hexadecimal value without a constant leading marker.

The generated pilot contains 144 rows across 18 disjoint families and eight
length/distance cells:

- train: 32 rows from four families
- validation: 32 rows from four families
- test: 80 rows from ten families
- maximum context-length error: 7 tokens
- maximum dependency-distance error: 18 tokens
- fixed recent suffix: at least 128 tokens after tokenization
- JSONL SHA-256: `45b368962aa972f798481916b019837eaca937060b4429830640096d130116b5`

Validation checked tokenizer-measured final 128-token suffix equality within
every family, answer uniqueness, split separation, unique sample IDs, target
tolerances, and manifest hash consistency. The full project suite passed **78
tests** on the cluster after regeneration.

The data remains a controlled synthetic RULER-style pilot, not an official RULER
benchmark. Teacher accuracy, full/local sensitivity, draft disagreement, and
position-removal controls still need to be measured before training M2 or M3.
