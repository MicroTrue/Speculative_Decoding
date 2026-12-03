# A's decoding and systems evaluation

The cached implementation is in `decoding/cached.py`; the uncached reference
remains in `decoding/greedy.py`. The cached target-only decoder prefills once and
feeds one new token per step. The speculative decoder caches target and draft
prefixes, verifies multiple proposals, discards rejected KV suffixes, and feeds
the emitted correction or bonus with the next verification block.

Cache rollback is tested with prefix-dependent synthetic models and tiny Qwen2
models. Tests cover all/partial/no acceptance, EOS in accepted/correction/bonus
paths, zero and bounded output budgets, vocabulary/context validation, and HF
cached/uncached equivalence. Real pair validation is separate from these tests.

## Run on compute nodes

All Python and tests must run in Slurm allocations. Keep environments, temporary
files, caches, logs, and results inside the project. Use [runtime setup](runtime-setup.md)
and keep Slurm's `CUDA_VISIBLE_DEVICES` unchanged.

```bash
# Login-node shell commands; Python executes only inside the submitted jobs.
mkdir -p logs
bash -n experiments/cached_tests.sbatch
sbatch experiments/cached_tests.sbatch
sbatch experiments/cached_pair_cpu.sbatch
sbatch experiments/systems_validation.sbatch
```

The CPU scripts request no GPUs and explicitly hide GPUs to avoid using another
job's device. `systems_validation.sbatch` requests one GPU and runs the public
smoke, two-family retrieval, isolated target-only memory, BF16 validity, and
actual-rejection analyses. It writes raw reports, tables, and SVG charts into
`results/raw/systems/job-JOB_ID/`. Inspect `exit-status.txt`, all `failure.json`
files, stdout/stderr, and the summary before interpreting results.

Within an allocated GPU shell:

```bash
.venv/linux/bin/python -m evaluation.benchmark \
  --output-dir results/raw/systems/example-public \
  --max-new-tokens 64 --draft-lengths 1 4 8 --warmup 1 --repeats 3 --check-uncached

.venv/linux/bin/python -m evaluation.benchmark \
  --data data/generated/paired-retrieval-validation20/paired-retrieval.jsonl \
  --families 2 --output-dir results/raw/systems/example-retrieval \
  --max-new-tokens 16 --draft-lengths 1 4 8 --warmup 1 --repeats 3
```

Use a fresh output directory; existing result directories are never overwritten.
The model and dataset hashes, dirty source state, precision, backend, EOS policy,
GPU, package versions, job ID, and source file hashes are recorded.

External PG-19/UltraChat manifests follow [B's handoff contract](member-b-handoff.md).
With those data in place the same evaluator handles them using `--data` and the
appropriate split/output budget. A real adapter can be loaded with
`--adapter checkpoints/VARIANT`; `--merge-adapter` makes the merge choice explicit.
Adapter handoff hashes/revisions are checked first. Adapter inference has not
been validated until an actual adapter is supplied.

## Timing and memory conventions

- Each method warms up independently. Timed repetitions rotate method order to
  reduce order bias. GPU synchronization brackets the whole request and the
  prefill/decode boundary, rather than every model forward.
- Target-only prefill is one target prompt pass. Speculative prefill includes
  target and draft prompt passes. The initial token selection occurs in decode.
- Total latency excludes model loading, tokenization, and detokenization. It is
  model-level request latency, not service/network latency or a serving SLA.
- Decode throughput is output tokens divided by decode wall seconds. TPOT is
  decode seconds divided by output tokens; it is not an inter-token-latency or
  time-to-first-token distribution.
- Every warmup, timed, and profiling output must match HF cached greedy target
  generation. `--check-uncached` adds the uncached reference check. Failed token
  equality writes diagnostic output and stops the benchmark; no speedup is valid.
- Optional GPU-event profiling is a separate set of requests. Phase timings cover
  target/draft prefill, draft decode/synchronization, and target verification.
  Wall latency includes cache rollback, host synchronization, and bookkeeping.
  `profile_over_timed_mean` records overhead/noise instead of assuming profiling
  is free.
- Peaks include resident model allocations and per-request KV/activation memory,
  but reset after loading. Paired timing keeps both models resident even for the
  target-only method. `--target-only` runs a separate process with no draft loaded
  to establish target-only deployment memory. Reserved-memory high-water marks
  can persist between requests; allocated and reserved memory are both logged.
- All methods use identical prompt IDs, stopping policy, precision, backend, and
  generation budget. Cache state is fresh for each request; allocator/file caches
  are warm after the initial checks.
- Confidence intervals resample complete families and preserve repeated pairs.
  The small public/two-family retrieval pilot is exploratory. Final workload
  claims require larger held-out samples and the training/scoring cost record.

## Actual rejection analysis

`evaluation.rejections` measures k=4 proposals on the same 20 validation families
as complete-answer sensitivity scoring. It compares actual output with HF cached
generation and joins only reference-prefix-aligned answer positions. Accepted
proposals and the first rejected proposal per round are observations; discarded
proposals after that rejection are not independently verified. EOS and bonus
tokens are excluded from the sensitivity/rejection join. All-example and
teacher-correct subset correlations use complete-family bootstrap intervals.

```bash
.venv/linux/bin/python -m evaluation.rejections \
  --data data/generated/paired-retrieval-validation20/paired-retrieval.jsonl \
  --scores-dir results/raw/answer-validation/validation20-complete \
  --output-dir results/raw/systems/example-actual-rejections
```

## Remaining external handoffs

B must provide frozen PG-19/UltraChat subsets and trained M2/M3 adapters with
cost/budget manifests. Those runs cannot be replaced by synthetic prompts or
first-token metrics. The [handoff document](member-b-handoff.md) specifies what
is available from A and what B should supply. Do not claim completion of the
trained-checkpoint or final workload evaluation until those artifacts are
actually evaluated.
