# Dynamic speculative decoding pilot

## Expanded batch-size / k pilot

The completed Qwen3-8B + EAGLE-3 H100 SXM pilot is in
`results/expanded-pilot-b32-k8-v1`. It covers batch sizes 1, 2, 4, 8, 16, and
32, every k from 0 through 8, and five randomized repetitions per candidate.
The 36 reconstructed states comprise one batch per size at checkpoints zero
and four in each train/validation/test split. All 1,620 measurements completed,
and every candidate had the requested number of verified drafts for every
request. See `expanded-cycles.jsonl` for measurements,
`expanded-cycles.states.jsonl` for resolved replay states, and `summary.json`
for medians and observed ranges. `expanded.log` preserves the run log.

The input manifest is `expanded-pilot-b32-k8-v1/manifest.json`: 32 tasks per
split, one batch per size, pinned SWE-bench and model revisions, and seed 42.
Only the first batch at each size was measured, so this is not a sweep of all
96 tasks or all possible batches. Members of different batch sizes can overlap
within a split. The larger `expanded-b32-k8-v1` configuration (128 tasks, 504
states) was prepared but has not been run.

On the test split, the median winners were:

| Batch | Checkpoint | Best k | k=0 tokens/s | Best tokens/s | Gain over k=0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 119.98 | 119.98 | 0.0% |
| 1 | 4 | 3 | 120.48 | 277.53 | 130.3% |
| 2 | 0 | 0 | 237.02 | 237.02 | 0.0% |
| 2 | 4 | 8 | 239.47 | 392.42 | 63.9% |
| 4 | 0 | 0 | 464.27 | 464.27 | 0.0% |
| 4 | 4 | 5 | 472.72 | 869.11 | 83.9% |
| 8 | 0 | 1 | 854.10 | 899.15 | 5.3% |
| 8 | 4 | 8 | 857.00 | 1357.45 | 58.4% |
| 16 | 0 | 2 | 1591.69 | 1639.93 | 3.0% |
| 16 | 4 | 4 | 1602.98 | 2154.90 | 34.4% |
| 32 | 0 | 1 | 3027.45 | 3159.70 | 4.4% |
| 32 | 4 | 3 | 3104.19 | 4147.67 | 33.6% |

These are descriptive two-step replay timings, not serving-throughput results.
k=0 won every initial checkpoint for batch sizes 1, 2, and 4. Larger k values
often won after four reference decode steps, but the exact argmax is unstable:
29 of 36 states had multiple candidates within 2% of the best median. Use
repeated measurements and near-tie-aware or efficiency-regression targets
rather than assuming each argmax is a reliable hard DNN label.

Thirty trials in two validation states have recorded greedy-output differences:
`validation-b16-0-s4` at k=7 (all five repeats), and
`validation-b32-0-s4` at k=0, 1, 2, 4, and 6 (all five repeats). These trials
are retained with `output_differences` for diagnosis but must be quarantined
from oracle labels until output equivalence is explained. Metadata,
reconstructed initial tokens, batch membership, and exact draft-count checks
still passed. Only k=8 had fused draft CUDA-graph coverage; intermediate k
values used a different execution path, which is another confound to equalize
before final label collection.

The partial `aborted-history-run/` and `aborted-token-check-run/` directories
preserve earlier attempts made with different collector behavior. Do not merge
them with the completed `expanded-cycles.jsonl` dataset.

## SWE-bench-derived pilot

The completed first pilot is in `results/swe-pilot-v1`: 1,750 measurements,
70 reconstructed states, all consistency checks passed, and full logs preserved.
Its manifest is `pilot-v1/manifest.json`. Median winner counts were k=0: 32,
k=2: 1, k=4: 37. However, 66 of 70 states had multiple candidates within 2%
of the best median. Do not treat these argmax values as reliable hard labels.
The measurements support further profiling and repeated sweeps, not a claim
that a learned dynamic policy improves serving performance.

Two implementation details matter when interpreting the timings: k=0 still
runs draft prefill in the target-dependent autoregressive speculator, and fused
draft CUDA graphs specialize only the configured lookup schedule's k values
(the default schedule contains max-k). Other k values can fall back to eager
execution. Both behaviors should be profiled before drawing general conclusions
about the best k. This pilot intentionally leaves the serving implementation
unchanged; it does not equalize graph coverage or disable the draft model at k=0.

`prepare_pilot.py --output-dir <new-directory>` downloads a pinned SWE-bench
Lite test split, shuffles tasks with seed 42, and selects 20 tasks whose
issue-only prompts fit 2048 tokens. It uses only repository names and issue text,
not solution patches, hints, or tests. This is an inference workload, not an
evaluation of SWE-bench issue resolution. The local experimental split is
12 training / 4 validation / 4 test tasks, unrelated to official benchmark splits.

Tasks are grouped within splits into batches of 1, 2, and 4, with checkpoints
at zero and four reference decode steps. This produces 70 states. Members of
different batches can overlap within a split; they never cross splits. The
manifest records selected tasks, skipped overlength tasks, and pinned model
and dataset revisions. CPU preparation requires pyarrow, transformers, and jinja2.

The collector generates each checkpoint with reference k=max-k, saves its token
prefixes and acceptance window in `<output>.states.jsonl`, and restores that
same history for all candidates. These states therefore follow one reference
policy's distribution, not all possible serving states. At checkpoint zero the
history contains no draft outcomes. Four steps supply only short history.

`summarize.py <cycles.jsonl> --output <new-summary.json>` rejects incomplete
sweeps from its summary and reports per-state medians, observed ranges, and
candidates within 2% of the highest median. That threshold is descriptive, not
a statistical confidence interval. Five repeats are a pilot, not strong evidence
of a stable oracle label. Inspect noise before scaling or training.

## Shared-engine two-step collector

`replay.py` requires this repository's controller commits, a CUDA GPU, and an
installed vLLM environment. It passed a one-request H100 SXM validation with
five repetitions for each k=0..4. See `results/h100-controller/cycles.jsonl` and
`states.jsonl`. All draft-count and token-consistency checks passed. This is
synthetic validation data, not a SWE-bench training dataset.

The run used source commit `e7681b0fe539ea286e26d27c00d0b260ddb7157f`
and precompiled artifacts from its upstream base
`d80ddaac73217770af1548f43e0cd7e68d4ec33d`. The archived source was installed
with `SETUPTOOLS_SCM_PRETEND_VERSION=0.33.1`, so the recorded version string is
an installation label, not evidence of a released vLLM version. Model revisions
were not pinned. Measurements and input tokens were saved completely; the
pod was deleted before the remaining diagnostic log transfers completed.

Median cycle efficiencies were 121.65, 181.39, 241.65, 300.39, and 363.69
tokens/s for k=0..4 respectively. Every attempted draft was accepted in this
short example. This validates the collector path and does not establish a
dynamic-policy speedup. The earlier H100 smoke test tested only
`rollout_runner.py` with released vLLM.

```bash
.venv/bin/python benchmarks/dynamic_sd/replay.py \
  --states states.jsonl --output cycles.jsonl --max-k 4 --repeats 5
```

Each state needs `state_id`, `source_group`, `split`, and
`replay.prompt_token_ids` (one token-prefix list per request). Split assignments
must be consistent within source groups. Prepare prefixes with the Qwen tokenizer
and an explicit chat/thinking mode. No SWE-bench examples are downloaded by this
command.

One synchronous, in-process engine uses the same EAGLE-3 maximum k throughout.
For each trial it reconstructs all prefixes with k=0 in an untimed prefill step.
The resulting first output token is part of the reconstructed state. Timing then
covers a target step that generates k drafts and a second step that verifies
those drafts while generating no new drafts. Useful tokens count both timed
steps, excluding the prefill output. Thus k=0 measures two ordinary decode steps.
The score is useful tokens per second over this complete two-step intervention,
not isolated drafter latency or steady-state serving throughput.

Each candidate and shape is warmed before repeated measurements. Completed
requests are aborted between trials; prefix caching is disabled. Trial order is
randomized, and all candidates use greedy sampling. The collector checks batch
membership, actual draft verification counts, reconstructed first tokens, and
common generated-token prefixes. Structural mismatches stop collection. Greedy
output differences are recorded per trial for later diagnosis, so label
generation must explicitly exclude or resolve affected trials. Results are
flushed after each successful trial; discard incomplete sweeps when deriving
labels.

Limitations: these are reconstructed decode states, not exact snapshots of KV
allocator state, GPU cache contents, or a production scheduler. Acceptance
history is captured from the reference rollout; no arrivals occur during the
cycle. Neither SWE-bench
task correctness nor performance gains are established. Before scaling, validate
one state across all k on the GPU, inspect the checks and repeated timing noise,
and pin model revisions and the code commit. The two-step objective must later
be validated against longer rollouts and serving metrics.

The older subprocess scaffold below collects external candidate measurements.
The subprocess collector does not construct or validate scheduler states.

## Qwen3-8B / EAGLE-3 rollout baseline

`rollout_runner.py` defaults to `Qwen/Qwen3-8B` with
`RedHatAI/Qwen3-8B-speculator.eagle3`, using one GPU and BF16. The pairing is
listed in the [official speculators documentation](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/algorithms/eagle3/).
A single-request H100 compatibility smoke test passed; see `results/h100-smoke`.

For this runner, put `prompt_token_ids` (a list of token-prefix lists) and
`output_tokens` (default 128) directly in each state's `replay` object. Tokenize
with the target tokenizer and choose the thinking/chat-template mode explicitly
when preparing prefixes. Run the collector with:

```bash
.venv/bin/python benchmarks/dynamic_sd/collect.py \
  --states states.jsonl --output rollout-measurements.jsonl \
  --ks 0 1 2 3 4 --repeats 5 \
  -- .venv/bin/python benchmarks/dynamic_sd/rollout_runner.py
```

This baseline times prefill plus a fixed output-token rollout after an untimed
warm-up. Prefix caching is disabled. Each candidate loads a fresh engine with
its own static k; k=0 disables speculation entirely. Startup is excluded, but
reloading weights for each trial makes collection expensive. Engine memory and
graph configuration may differ between candidates. These measurements compare
static configurations, not Varun's controller under a shared maximum k.

Compare output hashes across candidates and repetitions before interpreting
speed differences. Pin model revisions and record the repository commit before
formal experiments. This runner is a preliminary baseline and must NOT supply
per-step optimal-k labels. Use `replay.py` for the shared-engine experiment.

## State input

Supply JSONL with one saved decision state per line:

```json
{"state_id":"task-1-prefix-128","source_group":"repo/task-1","split":"train","features":{"context_lengths":[512,640],"max_k":4},"replay":{"artifact":"states/task-1-prefix-128.json"}}
```

Assign train/validation/test groups before sampling states. Keep all prefixes
from a task in one split; use repository-level splits to test generalization.
The replay artifact must contain actual token prefixes and all settings needed
to reconstruct the state, not just context lengths. Features must be available
at decision time. Do not include outcomes from candidate measurements.

## Measurement runner contract

The collector launches the supplied command for each trial. It sends one JSON
object on stdin containing `state`, `k`, and `seed`. The command must emit exactly
one JSON object on stdout containing `elapsed_seconds` and `useful_tokens`.
Send diagnostic logs to stderr. Include hardware, model revisions, speculative
method, software revision, execution settings, timing boundary, and output token
hashes in the measurement object for reproducibility and correctness checks.

The runner must restore equivalent prefixes and cache conditions for each
candidate, warm up outside timing, and synchronize appropriately around GPU
measurements. Measure draft generation AND subsequent verification, or a fixed
useful-token rollout. Exclude setup/prefill reconstruction consistently. A fresh
process is isolation, not a substitute for warm-up or equivalent state replay.
Keep batch membership controlled for the initial pilot. Validate k=0 support
for the chosen speculative method. Never compare sequentially advanced states
as though they were counterfactual runs of the same state.

```bash
.venv/bin/python benchmarks/dynamic_sd/collect.py \
  --states states.jsonl --output measurements.jsonl \
  --ks 0 1 2 3 4 --repeats 5 --seed 42 \
  -- .venv/bin/python path/to/gpu_replay_runner.py
```

Output files are created exclusively to prevent overwriting measurements.
Each result is flushed immediately; failed trials stop collection and preserve
earlier results. Candidate order is randomized within each repeat. The runner
uses the same generation seed for all candidates. Do not train on incomplete
candidate sweeps without explicitly accounting for missing measurements.

## Pilot and DNN

First verify that differences between candidate efficiencies exceed repeat
noise. Retain all repetitions; derive candidate scores and uncertainty before
assigning winning labels. Treat near ties explicitly.

Start with a small MLP producing one efficiency score per candidate k. Use batch
size, context-length summary statistics, and (when available) historical
per-position acceptance rates plus observation counts. Keep features identical
across the tree, linear, and DNN experiments. Fit normalization on training data
only. Select the best static k using validation data only.

Evaluate held-out efficiency regret, then serving throughput and latency with
controller overhead included. Local replay scores alone do not establish a
serving speedup. GPU collection remains pending selection of a target model,
draft method/model, and hardware.
