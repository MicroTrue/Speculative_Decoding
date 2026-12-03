# Cached systems results — December 3, 2026

Slurm job 41551 completed with exit code 0, running December 2 from 21:28:57 to
22:13:57 Asia/Shanghai. It used one NVIDIA RTX 5880 Ada GPU, FP32/SDPA, pinned
Qwen2.5-3B target and Qwen2.5-0.5B untuned M0 draft. All 228 tests passed in
12.16 seconds. The completed suites cover three public prompts and 16 synthetic
retrieval prompts from two validation families; they are not final workload or
trained-checkpoint results.

## Correctness and timing

All FP32 warmup, timed, and profiling outputs matched the frozen target reference.
Each method used one warmup and three timed repetitions per example, with draft
lengths 1, 4, and 8. The public output budget was 64 tokens; retrieval used 16
and normal EOS stopping. Model-level total latency includes prefill and decode,
but excludes loading, tokenization, and detokenization.

| Workload | Draft length | End-to-end speed ratio | Decode speed ratio | Acceptance |
| --- | ---: | ---: | ---: | ---: |
| Public prompts | 1 | 0.911 | 0.925 | 75.0% |
| Public prompts | 4 | 0.791 | 0.796 | 56.3% |
| Public prompts | 8 | 0.622 | 0.619 | 40.3% |
| Retrieval | 1 | 0.752 | 0.742 | 88.2% |
| Retrieval | 4 | 0.757 | 0.836 | 70.5% |
| Retrieval | 8 | 0.760 | 0.952 | 63.2% |

A ratio below one is a slowdown: no end-to-end speedup was measured for M0 on
these pilot workloads. Retrieval answers are short, and draft prefill adds about
one second to a mean target-only prefill of 3.05 seconds. Acceptance alone does
not offset that cost here. The k=8 retrieval decode ratio interval is 0.877–1.058,
so the small pilot also does not establish a decode-only speedup. Confidence
intervals based on just two retrieval families must not be generalized to larger
workloads. Sustained PG-19 continuations remain necessary.

The separate target-only public process peaked at 11.52 GiB allocated. Paired
public runs kept both models resident and peaked around 13.36 GiB; long-context
retrieval runs peaked around 23.60 GiB. Paired target-only timing runs also retain
the draft weights, so their memory is not a target-only deployment estimate.

## Actual rejection validation

The separate k=4 analysis evaluated all 160 examples across 20 validation families.
All generated outputs matched HF cached target generation. It counted 1,392
proposals and 802 accepted proposals, giving 57.61% acceptance and 1.98 accepted
tokens per verification. This larger sample is distinct from the two-family
benchmark above.

The sensitivity join retained 715 actually verified, reference-prefix-aligned
answer proposals, including 137 rejected proposals. It excludes discarded
proposals after a round's first rejection, bonus tokens, and EOS positions.

| Local sensitivity window | Pearson correlation with actual rejection | 95% family-bootstrap interval |
| --- | ---: | --- |
| 128 | 0.105 | -0.040–0.272 |
| 512 | 0.284 | 0.203–0.367 |
| 1,024 | 0.248 | 0.161–0.347 |

On the teacher-correct subset, the 512-token correlation is 0.177 with interval
0.104–0.263. This modest positive association supports the provisional 512-token
scoring choice; it does not establish that weighted training improves acceptance
or speed. Retrieval acceptance is 61.0% at 8K/near evidence and 36.8% at 8K/4K
evidence distance; the curve is not monotonic across all distances.

## BF16 failure and overall job status

The isolated BF16 validity check failed on the explanation prompt at draft length
1 during warmup. Its actual token output differed from the target reference.
The benchmark wrote `bfloat16-validity/failure.json` and raised an assertion.
The enclosing batch deliberately records that optional validity failure and
continues the FP32 report and actual-rejection analysis. Therefore overall Slurm
exit code 0 does not mean BF16 passed. No BF16 speedup claim is valid from this run.

## Artifacts and next work

Raw artifacts remain local and ignored under `results/raw/systems/job-41551/`:
`report.md`, `speedup.svg`, `acceptance.svg`, per-suite `summary.json`,
`runs.jsonl`, `profiles.jsonl`, BF16 `failure.json`, and
`actual-rejections/summary.json`. Logs are `logs/systems_41551.out` and
`logs/systems_41551.err`; the batch exit marker records `exit_code=0`.

Next assess drafting/verification profiles and sustained-generation workloads,
then evaluate B's M2/M3 adapters under identical conditions. Frozen PG-19/UltraChat
manifests and trained checkpoints remain required for final comparisons. Preserve
the observed slowdown and reduced-precision failure in the final report.
