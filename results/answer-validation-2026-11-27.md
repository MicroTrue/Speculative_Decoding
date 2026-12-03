# Complete-answer validation — November 27, 2026

The expanded controlled pilot supports a small M2/M3 training smoke experiment.
Evidence-value edits affect the teacher much more than matched irrelevant-value
edits. A 512-token local-context sensitivity score has a modest positive
association with draft mismatch, including after accounting descriptively for
answer-token position. These are validation findings; no training improvement,
speculative acceptance gain, or speedup has been measured.

## Scope and reproducibility

The experiment scored 160 validation examples: seeds 2000–2019, each in all eight
length/distance cells, with 872 reference answer tokens. Existing train and test
seeds were retained in the separate expanded dataset; model scoring used only
validation rows. The original four-family pilot was preserved.

- Dataset: `synthetic-key-value-retrieval-pilot-v3`, expanded validation manifest.
- Dataset SHA-256: `4a6d81484b4ad5744c5ab0cef5b613577a360806bd3a5dac1963f76687659fd2`.
- Target: Qwen2.5-3B-Instruct, revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Draft: Qwen2.5-0.5B-Instruct, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`.
- Python 3.12.12; PyTorch 2.6.0+cu124; Transformers 4.57.3;
  the [Linux lock](../requirements-lock-linux.txt) records the full environment.
- Four independent one-GPU RTX 5880 Ada allocations: jobs 38511–38514, five
  disjoint families per allocation. Each requested four CPUs and 32 GiB RAM.
- FP32, TF32 disabled, matrix precision `highest`, SDPA attention, seed 42.
- Short and 8K eager/SDPA checks on both pinned models matched every checked
  answer-token argmax; absolute mean KL differences were below `1.6e-8`.
- Completed scoring used 0.371 GPU-hours, excluding setup, compatibility checks,
  tests, and the interrupted exploratory eager/SDPA runs. Peak allocated memory
  was 22.02 GiB, including loading and backend checks.
- Total allocated GPU time across the four jobs was approximately 0.669
  GPU-hours, including those setup, testing, and exploratory costs. All jobs
  completed with exit code 0; scheduler accounting is retained with the results.
- Source commit `c009ccb25266354652b612c1f07053f9e0094b36` with uncommitted
  implementation changes. Exact source hashes are in the raw provenance and
  were checked against the final scoring implementation.

The expanded-data audit verified disjoint families, unique examples, identical
recent 128-token suffixes within each family, and exact token-position preservation
for both edit controls. Maximum length error was 8 tokens and maximum distance
error was 20 tokens, within the documented tolerance of 24.

## Answer scoring and controls

For reference tokens `a[0:A]`, each condition receives its prompt followed by
`a[0:A-1]`. The final A logit positions predict all reference answer tokens from
identical teacher-forced prefixes. EOS is excluded. Whole-answer correctness
requires every reference token to be the argmax; it does not test trailing text
or EOS-terminated response formatting. Accuracy and agreement token means are
computed per example, then averaged equally within and across families.

Both replacement controls retain record keys and edit only a value. An
irrelevant value close to the evidence is selected with the same token-span
length, and both edits use the same novel six-hex-character replacement. Every
unedited token ID and the full tokenized context length must remain unchanged.
This is stricter than the earlier whole-record replacement control, which also
removed the queried key.

Local windows of 128, 512, and 1,024 prompt tokens are evaluated with reset and
original position IDs. Reference answer prefixes remain identical in both.
All KL values use `KL(full teacher || alternative distribution)` in nats.

## Complete-answer results

Intervals below use 2,000 complete-family bootstrap resamples, seed 42. They are
exploratory validation intervals, not multiplicity-adjusted confirmatory tests.

| Metric | Mean | 95% family-bootstrap interval |
| --- | ---: | --- |
| Teacher whole-answer correctness | 88.75% (142/160) | 83.13%–93.75% |
| Draft whole-answer correctness | 38.13% (61/160) | 26.25%–50.63% |
| Teacher answer-token accuracy | 97.95% | 96.89%–98.89% |
| Draft/teacher answer-token agreement | 83.82% | 79.71%–87.84% |
| Full teacher-to-draft KL | 0.633 | 0.470–0.812 |
| Evidence-value replacement KL | 8.180 | 7.477–8.909 |
| Matched irrelevant-value replacement KL | 0.067 | 0.011–0.148 |
| Paired evidence-minus-irrelevant KL | 8.113 | 7.414–8.843 |

The teacher-correct subset contains 142 examples from all 20 families. Its
family-balanced teacher-to-draft KL is 0.629 (interval 0.454–0.819). These KL
values average all answer positions and must not be interpreted as an improvement
relative to the earlier first-token-only pilot: neither model was trained.

## Distance and length contrasts

With target context held at 8K, moving evidence from about 128 to 4,096 tokens
away increases teacher-to-draft KL by 1.159 (interval 0.767–1.613) and reduces
answer-token agreement by 19.58 percentage points (interval 12.50–27.17).
Among the 12 families where the teacher answers both variants correctly, the KL
increase remains 1.291 (interval 0.735–1.944).

The 7,168-versus-128 distance contrast also increases KL: 0.533 (interval
0.258–0.864) overall and 0.551 (interval 0.259–0.903) among 14 teacher-correct
pairs. The distance curve is not monotonic; the 4K cell has the largest mismatch.

The 8K-versus-1K length contrast at near evidence increases KL by 0.240
(interval 0.074–0.404) overall. However, teacher whole-answer correctness falls
from 100% at 1K to 70% at 8K. Among 14 teacher-correct pairs the length-only KL
contrast is 0.166 with an interval spanning zero (-0.040–0.404). The length
result therefore needs more caution than the matched-distance result.

## Sensitivity alignment and position checks

| Local window | Mean sensitivity KL, positions retained | Pearson correlation with draft KL | Pearson correlation with draft disagreement |
| --- | ---: | --- | --- |
| 128 | 3.597 | 0.085 (-0.027–0.222) | 0.097 (-0.044–0.255) |
| 512 | 1.462 | 0.271 (0.218–0.326) | 0.276 (0.188–0.363) |
| 1,024 | 1.370 | 0.237 (0.183–0.296) | 0.244 (0.157–0.341) |

Correlations use all 872 scored answer positions, with whole-family bootstrap
intervals. Top-1 disagreement is a rejection proxy under teacher forcing, not
measured acceptance from a speculative decoder.

After subtracting the mean of each variable within answer-token position, the
512-token correlations remain positive: 0.208 with draft KL and 0.203 with draft
disagreement. Those centered estimates are descriptive and have no interval.
Thus the pooled correlation is not explained entirely by the first token being
harder, although the relationship remains modest.

Retaining original local position IDs changes aggregate mean sensitivity by
less than `0.00002` nats for every tested window. In this Qwen/RoPE experiment,
resetting absolute position IDs does not explain the observed full/local gap.
This does not establish invariance for other models or interventions.

## Decision and remaining requirements

Use a 512-token local window as a provisional setting for the next training
smoke, with 1,024 retained as a validation alternative. The 128-token score has
weak mismatch alignment and should not be chosen simply because its KL is large.

Next implement a tiny reloadable LoRA KD run. M2 and M3 must use identical
examples, answer-token masks, initialization, exposure, and optimizer budgets;
`alpha=0` must recover M2. Fit clipping/normalization from training scores and
select the weighting strength on validation data. Verify finite losses, a
reloadable adapter, and the cost of teacher scoring before scaling training.
A random-weight control and actual speculative acceptance measurements remain
necessary before attributing a benefit to dependency-aware weighting. PG-19,
UltraChat, optimized cached decoding, and timing evaluation are still pending.

## Artifacts

- `results/raw/answer-validation/validation20-complete/`: merged `summary.json`,
  `rows.jsonl`, `diagnostics-with-position-checks.json`, and source hashes.
- `results/raw/answer-validation/five-family-shards/`: complete shard reports,
  provenance, and logs for jobs 38511–38514.
- `results/raw/answer-validation/job-38511/`: tests, dataset/control audit, merge
  logs, and retained exploratory partial runs; these partial runs were excluded
  from the final result.
- `data/generated/paired-retrieval-validation20/`: expanded JSONL and manifest.

All raw artifacts stay local and ignored. See [data preparation](../data/README.md#expanded-complete-answer-validation)
for sequential and sharded reproduction. Final validation: **97 tests passed**.
