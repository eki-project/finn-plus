# NAS experiments: random sampling and the feasibility-aware search

The drivers live here, all started through the FINN+ CLI so that the environment and the
dependencies are set up:

- `sampling.py` (`finn nas sample`): uniform random samples of the search space through the
  oracle and the zero-cost proxies. Its feasibility rate and failure histogram are the
  baseline, its records the ground truth for the proxy study.
- `search.py` (`finn nas search`): the multi-objective search. NSGA-II over the grammar's
  genotypes with Optuna doing the bookkeeping (`finn.nas.search`), or random search with the
  same output format.

- `ground_truth.py` (`finn nas groundtruth`): trains a selection of feasible candidates and
  rank-correlates the zero-cost proxies with the validation accuracy.
- `front_training.py` (`finn nas train-fronts`): trains the Pareto fronts of the search arms
  by successive halving, the protocol behind every statement about trained accuracy
  ([below](#post-search-training-of-the-fronts)).
- `report.py` and its companions (`finn nas report`, `finn nas aggregate`): figures and tables
  of one pipeline and across seeds ([REPORT.md](REPORT.md)).

The central question of the search experiments is whether feasibility feedback lets the
search learn FINN's constraints: the variants below differ only in how an infeasible oracle
verdict reaches the algorithm.

## Commands

All runs share the oracle options of `finn nas eval` (`--fpga-part`/`--board`,
`--target-fps`, `--clk-period-ns`, ...) and write into `OUTPUT_DIR`; re-running with a larger
`--count`/`--budget` extends resp. resumes a run. `--workers` evaluation processes run in
parallel, each candidate has `--eval-timeout` seconds (and `--eval-grace` more before its
worker is killed, see [below](#time-limits-and-lost-workers)). With `--checkpoint-dir DIR` a
run can be continued by another job that starts with an empty `OUTPUT_DIR`
([Checkpoints](#checkpoints)).

```bash
DATA=../datasets/cifar10
ORACLE="--board Pynq-Z1 --target-fps 100"

# baseline: 1000 uniform random samples
finn nas sample runs/sampling -n 1000 $ORACLE --data-root $DATA --workers 8

# search variants, 1000 trials each, 50 per generation
finn nas search runs/nsga2_graded $ORACLE --data-root $DATA --workers 8 \
    --budget 1000 --population 50 --algorithm nsga2 --feasibility constraint --violation graded
finn nas search runs/nsga2_binary $ORACLE --data-root $DATA --workers 8 \
    --budget 1000 --population 50 --algorithm nsga2 --feasibility constraint --violation binary
finn nas search runs/nsga2_discard $ORACLE --data-root $DATA --workers 8 \
    --budget 1000 --population 50 --algorithm nsga2 --feasibility discard
finn nas search runs/random $ORACLE --data-root $DATA --workers 8 \
    --budget 1000 --population 50 --algorithm random
```

Further options: `--objectives proxy,LUT,BRAM,cycles` (any subset of `quality` (older name:
`proxy`), `LUT`, `BRAM`, `URAM`, `DSP`, `cycles`; the quality is maximized, the rest
minimized), `--quality` (the signal behind the quality objective: `proxy:<measure>`, `params`
or `train:<epochs>`, see below; default `proxy:<--proxy>`), `--proxy nwot` (the zero-cost
measure of the default quality signal and of the reports), `--proxies/--no-proxies` (compute
the zero-cost proxies of every candidate; on by default except with a `train:<epochs>`
quality, required for a proxy quality; needs `--data-root`), `--mutation-prob 0.3`,
`--crossover-prob 0.9`, `--seed`, `--space-config space.json` (`finn.nas.space.SpaceConfig` as
JSON; its `task` selects the dataset `--data-root` points to, e.g. `ci/nas/radioml.json` with
the RadioML directory, see the [NAS README](../README.md#radioml-task)). Use the same seed for all variants: generation 0 of every NSGA-II variant and the first
generation of the random run then draw the same genotypes, so differences only come from the
feedback.

### Training-guided search

With `--quality train:<epochs>` the quality objective is the best validation accuracy of a
short training instead of a zero-cost proxy:

```bash
finn nas search runs/graded_train3 $ORACLE --data-root $DATA --workers 12 \
    --budget 1000 --population 50 --quality train:3 --objectives quality,LUT,BRAM \
    --train-device cuda
```

Every feasible candidate that was not evaluated before is trained from scratch for that many
epochs, exactly as `finn nas groundtruth` trains one (same network construction, the training
defaults of the space's task), on `--train-device` (default: `cuda` if available, else `cpu`);
the dataset is loaded once onto that device from `--data-root`. Infeasible candidates are never
trained. The training runs in the main process as soon as the oracle verdict of a candidate
arrives, while the worker processes keep evaluating the rest of the generation, so a GPU node
needs fewer workers than a CPU-only run. The complete result of the training (per-epoch
validation accuracy and loss, seconds) is stored in the record (`training`). A training that
raises an error or diverges leaves the candidate feasible: the error is recorded and the
quality takes the sentinel of a missing value (see below). The zero-cost proxies are
independent of the quality signal: add `--proxies` to record them as well.

One training may take `--train-max-seconds` (default 1800, 0: no limit) of wall-clock time,
checked before every batch. A training over the limit is aborted and recorded with
`timed_out` and the error `time limit of N s exceeded after E of <epochs> epochs`; the
candidate stays feasible and its quality is the best validation accuracy of the epochs that
finished (the sentinel of a missing value if none did). Such a result is never taken over by
`finn nas train-fronts`, and whether a candidate near the limit is aborted depends on the
load of the machine, so choose the limit far above the usual training time.

### The loop

One round of the loop covers the rest of the current generation: all its trials are asked,
their genotypes are evaluated through `GenotypeEvaluator.evaluate_stream` (all submitted at
once, results taken as they finish, so no worker waits for the slowest candidate), and then
every trial is told in trial order. A run is therefore reproducible for its seed regardless of
the order in which the workers finish; the oracle and training seeds of a trial are
`seed * 100003 + trial number`.

While a generation is evaluated the log gets a status line every five minutes, so that a
stall can be attributed from the log alone:

```
generation 14 in progress: 37/50 oracle results, 21 trained; workers: 3 running (longest for
412 s), 10 queued, 1 killed at the deadline, 0 died so far; main process: training trial 687
(4f0c2a9e51b3d7aa) for 95 s
```

`main process: waiting for oracle results` means the search waits for the workers, whose
longest-running candidate is bounded by the deadline below. A training that is five minutes
over its time limit hangs inside one batch (the limit is checked between batches): the line
says so and the Python tracebacks of all threads are written to stderr once. Should the status
lines themselves stop for more than two intervals (the main process hangs in native code
without releasing the interpreter lock), `faulthandler` dumps the tracebacks from its own
watchdog thread (`finn nas search` only, `run_search(watchdog=True)`).

### Time limits and lost workers

`GenotypeEvaluator` (`finn.nas.evaluate`, on the worker pool of `finn.nas.pool`) never waits
indefinitely for a candidate:

- Inside the worker an alarm ends the evaluation after `--eval-timeout` seconds
  (`EvaluatorConfig.timeout_s`): `failure_category = timeout`, message `Evaluation exceeded N s.`
  A Python signal handler only runs between bytecodes, so a candidate that hangs inside native
  code (onnxruntime, torch, a C extension) never gets there.
- The parent therefore knows which candidate runs in which worker since when (it hands the
  tasks out itself, over one pipe per worker) and kills the worker process, with the process
  group it leads, `--eval-grace` seconds (`EvaluatorConfig.grace_s`, default 60) after the
  limit. The candidate is recorded as `timeout` at stage `worker` with the message `Worker
  killed by the parent after N s: ...`; a fresh worker takes the next candidate. No deadline
  with `--eval-timeout 0`.
- A candidate whose worker process dies on its own (out of memory, segmentation fault) is
  evaluated once more in a fresh worker and recorded as `internal_error` (`worker process died
  (exit code C) in 2 attempts`) when that one dies too.

Neither case touches the candidates in the other workers, and the order and indices of the
results are those of an undisturbed run. Timeouts and worker deaths are transient failures:
violation 1.0 under `graded`, like every failure of level 0. A worker whose initializer raises,
or three workers in a row that do not come up, end the run with an error.

### Arms of the CI

The search runs of the CI experiments are defined as data in
[ci/nas/arms.json](../../../../ci/nas/arms.json) (arm name -> algorithm, feasibility handling,
quality signal, cost model, objectives); `python3 ci/nas/arm_args.py ARM` prints the options of
an arm for this command.

## Full builds of exported candidates

The oracle estimates; whether the estimates and verdicts hold up in hardware is measured by
building a few candidates for real. `finn nas export` rebuilds, calibrates and exports them as
QONNX models and writes a `finn bench` config next to them:

```bash
# the Pareto front of a search run (--select front; auto picks the front when the run has one)
finn nas export runs/nsga2_graded exports/nsga2_graded
# 30 feasible random samples spread over the size range
finn nas export runs/sampling exports/sampling --select feasible --limit 30
# 40 front members / 60 feasible samples spread over logarithmic bins of the estimated LUTs
finn nas export runs/nsga2_graded exports/front40 --limit 40 --stratify LUT
finn nas export runs/sampling exports/sampling60 --select feasible --limit 60 --stratify LUT
# the bench config refers to the models under this prefix (when the exports are moved first)
finn nas export runs/nsga2_graded exports/front --model-path-prefix /share/nas/front
```

The output directory holds `<hash>.onnx` per candidate (with its `<hash>.onnx.data` weight file,
which has to stay next to it), `samples.jsonl` with their complete records (all estimates and
node features, so `finn nas groundtruth exports/front ...` trains exactly the front and
`finn nas rescore`/`fidelity` work on the export), `bench_config.yml` and
`export_summary.json` (which also carries the oracle configuration: device, clock, folding
target, budget, cost model). The bench config uses the `nas_candidate` DUT
(`src/finn/benchmarking/dut/nas_candidate.yml`) and sets, per candidate, the model path, the
oracle's board or part, clock, folding target and build knobs and the step list (the oracle's
flow, StreamlinePlus included, followed by the rest of the default flow), so the synthesized
design is the one the oracle estimated. `--limit` keeps the first candidates of a front and
candidates evenly spaced over the parameter count for feasible samples; `--stratify LUT`
spreads them over logarithmically spaced bins of the estimated LUTs instead (one per bin, the
rest from the fullest bins), `--stratify first|params` forces either of the other two.

The default `--generate-outputs` is what the fidelity study needs:
`estimate_reports,stitched_ip,out_of_context_synth,rtlsim_performance` (out-of-context
synthesis needs the stitched IP; no bitfile, the shell is not part of the estimates). With an
output that involves the stitched IP the config also sets `stitched_ip_gen_dcp`, which
synthesizes the stitched IP on its own and yields the per-instance resource report
(`post_synth_resources_dcp.json`); `--no-instance-report` leaves that out, and
`--generate-outputs estimate_reports,bitfile,...` restores a bitfile build.
Build locally with `finn bench --bench_config exports/front/bench_config.yml`
or on the CI as a manual bench run ([ci/nas/README.md](../../../../ci/nas/README.md)). The
exported weights are random (as during the evaluation), which only matters for the
weight-dependent part of the bit-width minimization; `finn nas fidelity` shows the effect as
the cost model `analytical@build` (the build's own analytical estimate).

## Cost model studies

Do better resource estimates guide the search better? Three commands produce the data; none
of them needs the compiler, the model sets need their own dependencies (TabPFN: the `tabpfn`
package, the staged checkpoint via `TABPFN_MODEL_CACHE_DIR` and preferably a GPU).

**Re-scoring** (`finn.nas.experiments.rescore`). Every candidate that reached the estimates
carries the QoR feature rows of its nodes, so any model set can be evaluated on finished runs:

```bash
finn nas rescore out/rescore --run runs/sampling --run runs/nsga2_graded \
    --set trees=$MODELS/trees --set transformer=$MODELS/transformer --set tabpfn=$MODELS/tabpfn \
    --set best=best:trees,transformer,tabpfn --device cuda
```

The distinct feature rows of all candidates are predicted once per (operator, resource) in
batches (`--batch-size` rows per call; TabPFN shares one forward pass per batch), and the
per-node values are put together with the analytical fallback under the rules of a build (no
model, uncovered variant, unseen categorical value; a model that cannot predict the recorded
rows at all, e.g. after a change of the feature specification, falls back as a whole and is
listed with its error). A set that cannot be loaded completely (missing dependency) is
skipped with the reason instead of being reported with analytical numbers under its name.
Output:

| File | Content |
|---|---|
| `rescored_<set>.jsonl` | one line per candidate (`run`, `hash`): `total`, `per_node`, `fallback` (node -> resources on the analytical estimate), `fallback_share` |
| `comparison.json` / `.md` | for every pair of cost models (analytical, the sets recorded during the run, the re-scored sets; a re-scored set with the name of a recorded one is `<name>@rescore`): Spearman and Kendall correlation of the total LUT and BRAM estimates over the feasible candidates, median/5th/95th percentile of their ratio; per search run the Pareto fronts recomputed under every cost model (the run's objectives, resource objectives replaced by that model's totals, candidates over the run's explicit budget under that model left out) and their overlap |
| `coverage.json` / `.md` | per operator: nodes, distinct rows, share of the analytical LUT estimate (node types without a feature specification in parentheses); per set, operator and resource: share of nodes with an unseen categorical value (and which), share outside the numeric training range per feature (`numeric_ranges` of newer model generations; `not recorded` otherwise) |
| `target_distribution/<operator>.csv` | the distinct feature rows of the candidates with `count` (nodes) and `candidates`: the configurations the search space produces, as a target distribution for sampling the microbenchmark database |
| `rescore_summary.json` | runs, sets (provenance, content hash, per-pair prediction account, skipped sets) |

**Fidelity** (`finn.nas.experiments.fidelity`). After the bench run of an export:

```bash
finn nas fidelity exports/front40 <bench results> out/fidelity \
    --rescored out/rescore/rescored_tabpfn.jsonl --budget LUT=20000,BRAM_18K=50
```

`<bench results>` is the directory that holds `runs_output/run_<id>/reports/` (directly or
below `build_artifacts/`, i.e. the exchange directory `CI_<pipeline>` of a bench pipeline or a
local `finn bench` working directory). Read per run: `metadata_bench.json` (the model path
`<hash16>.onnx` matches the candidate; status), `metadata_builder.json`,
`ooc_synth_and_timing.json` (totals of the placed and routed stitched IP, WNS),
`post_synth_resources_dcp.json` (per-instance resources; `post_synth_resources.json` of a
bitfile build as fallback), `rtlsim_performance.json`, `estimate_layer_resources.json`.
Written: `fidelity.json`/`.md`, `candidates.csv` and scatter plots (estimated against
synthesized LUT and BRAM per cost model, simulated against estimated interval).

Per cost model and resource (LUT, BRAM in 18K equivalents, DSP, URAM): MAPE, median signed
error, MAE and Spearman correlation against (a) the whole stitched IP, which contains FIFOs,
width converters and the bench flow's TLastMarker that the oracle does not estimate, (b) the
sum of the other instances (`layers`) and (c) per operator category (per-node estimates and
instances summed per category, so the comparison does not depend on node names matching one
to one). The false-feasible rate counts builds that failed before synthesis and synthesized
designs over the budget (of the exported oracle configuration, or `--budget`; checked against
the layers when instance numbers exist); per cost model it lists how many candidates
estimated within the budget are over it once synthesized. Timing (WNS >= 0) and the simulated
against the estimated interval (share slower than estimated, share missing the target) are
reported next to it.

## The variants

| Variant | Algorithm | Infeasible candidates |
|---|---|---|
| `nsga2 / constraint / graded` | NSGA-II | stay in the population as constraint-violating trials; violation decreases the further the candidate got through the oracle pipeline |
| `nsga2 / constraint / binary` | NSGA-II | as above with violation 1.0 for every infeasible candidate (feasible/infeasible is the only signal) |
| `nsga2 / discard` | NSGA-II | told to Optuna as failed trials: they never enter a population, the search gets no feedback about them |
| `random` | random search | evaluated and recorded like the others, no feedback by construction |

NSGA-II (Optuna's `NSGAIISampler`) selects the parent population of a generation by
constrained non-dominated sorting and crowding distance over the previous generation and its
parents: every feasible trial ranks above every infeasible one, infeasible ones rank among
themselves by violation, feasible ones by Pareto dominance. Parents are chosen by binary
tournament with the same constrained dominance; children are made by the grammar's
`crossover` (probability `crossover_prob`, first of the two children) followed by `mutate`
(probability `mutation_prob`, and always when the child equals one of its parents). Optuna's
own parameter-level crossover/mutation are not used because the genotypes are trees.

With `--feasibility discard` only completed (feasible) trials fill a generation, so a
generation lasts until `population_size` feasible candidates were found; the per-generation
rows of such a run are therefore longer than the population size (and the run may end inside
generation 0 if the feasibility rate is low). The budget counts every trial, failed and
duplicate ones included, so a run always stops.

### Violation

`feasible` candidates have violation 0. `binary`: 1.0 for every infeasible candidate.
`graded`: `1 - level / 6` with the level given by the oracle stage that failed (see
`STAGE_GROUPS` in `finn.nas.search`):

| level | failure | violation |
|---|---|---|
| 0 | export, timeout, internal/config error | 1.000 |
| 1 | `step_qonnx_to_finn`, `step_tidy_up`, `step_streamline` | 0.833 |
| 2 | `step_convert_to_hw`, `step_minimize_bit_width_initial`, `step_create_dataflow_partition`, `step_specialize_layers` | 0.667 |
| 3 | folding | 0.500 |
| 4 | `step_minimize_bit_width`, estimate | 0.333 |
| 5 | after the estimates: `RESOURCE_BUDGET_EXCEEDED`, `THROUGHPUT_TARGET_MISSED`, `CODEGEN_ASSERT` | 0.167 |

### Sentinels

Optuna needs a value per objective for every completed trial, so under `constraint` an
infeasible trial is told `proxy = -1e9` and `LUT/BRAM/URAM/DSP/cycles = 1e9`
(`INFEASIBLE_VALUE`). They never influence the ranking (constrained dominance looks at the
violation only) and are excluded from the hypervolumes. A *feasible* candidate whose proxy
score is missing or not finite (e.g. `nwot` is `-inf` for some networks) stays feasible and
gets `proxy = -1e8` (`MISSING_PROXY_VALUE`): it ranks last on the proxy axis but can still be
on the Pareto front through its resources. The same holds for every quality signal, e.g. a
`train:<epochs>` candidate whose training failed or diverged. Values with magnitude >= 1e8 are
sentinels, not measurements.

### Duplicates

A genotype that was already evaluated in the run (same `genotype_hash`, also within one
generation) is neither evaluated nor trained again: the trial is told the earlier values and
feasibility, the record is a copy (including `training`) with `seconds = 0` and carries
`meta.duplicate_of` (the earlier trial number). Duplicates count towards the budget and appear
in the population like any other trial.

### Resuming

The Optuna study is stored in `study.journal` (`JournalStorage` with a file backend); a run
with a larger `--budget` in the same directory continues the study and the generation it
stopped in. The state of the sampler's random generator is stored in the journal after every
told batch (study attribute `sampler_rng_state`), so the continuation proposes exactly the
trials an uninterrupted run would have (journals written before this was stored resume with a
re-seeded generator, as they did). Trials left running by an interrupted run are closed as
failed and are not counted: the records of a generation are written when all of its trials are
told, so an interruption loses the evaluations (and trainings) of the generation in progress.
The wall time of the run is kept in the journal and adds up over its sessions.

### Checkpoints

A run directory on a node-local disk is lost with its job. With `--checkpoint-dir DIR` (a
directory on a persistent file system; `run_search(checkpoint_dir=...)`,
`run_sampling(checkpoint_dir=..., checkpoint_every=...)`) the run copies its files there
whenever they are consistent with each other:

- a search after every told batch (the rest of a generation), when the records and the
  journal describe the same trials: `records.jsonl`, `study.journal`, `config.json`, and
  `summary.json` once the run finished;
- a sampling run every `--checkpoint-every` (default 200) new records and at the end:
  `samples.jsonl`, `config.json`, `summary.json`.

```
DIR/checkpoint.json     the pointer: current state, its files and sizes, and for the reader
                        kind (search/sampling), records, trials, budget or count, generation,
                        timestamp (UTC), run (what identifies the run)
DIR/state-000012/       the files of that state
```

A state is written to a temporary directory, renamed into place and made current by replacing
`checkpoint.json` atomically; the state before it is removed afterwards. A crash at any point
leaves the pointer on a complete state, and a reader never sees a records file that is ahead
of or behind the journal next to it. A checkpoint that cannot be written (full or unreachable
file system) is logged as a warning and skipped; the run goes on.

At its start a run restores `OUTPUT_DIR` from the checkpoint when the checkpoint holds more
records than `OUTPUT_DIR` (for a search also when it holds as many: the local journal may
contain the trials of the interrupted generation, the one of the checkpoint does not) and
then resumes as above. A search that was killed and resumed through its checkpoint therefore
produces the records of an uninterrupted run with the same seed, trial by trial; a sampling
run evaluates no genotype twice. A checkpoint of a different run (another search space, seed
or search configuration apart from the budget) is refused with an error instead of being mixed
in. `finn nas restore-checkpoint DIR OUTPUT_DIR` does the restore on its own (only when the
checkpoint is ahead), e.g. to analyse the partial results of a killed run.

## Files and formats

### Records (`samples.jsonl` for sampling, `records.jsonl` for search)

One `finn.nas.evaluate.CandidateEvaluation.to_dict()` per line: `genotype`, `hash`,
`result` (the complete `EvalResult`: `feasible`, `failure_category`, `failure_stage`,
`resources_total` with `LUT`/`BRAM_18K`/`URAM`/`DSP`, `max_cycles`, `est_fps`, `device_fit`,
...), `proxies` (`{"scores": {measure: value}, "errors": {measure: message}}` or null),
`training` (`finn.nas.train.TrainResult.to_dict()` of the in-loop training of a
`train:<epochs>` search: `val_acc` and `train_loss` per epoch, `best_val_acc`, `epochs_run`,
`seconds`, `diverged`, `error`, `timed_out` (aborted at the time limit; absent in older
records); null if the candidate was not trained), `params`, `nodes`,
`seconds` (of the oracle evaluation including the proxies, in a single-threaded worker),
`meta`.

`meta` of a sampling record: `{"index", "seed"}`. `meta` of a search record:

| key | meaning |
|---|---|
| `trial` | Optuna trial number (0-based, in order of proposal) |
| `generation` | generation the trial was proposed in (for `random`: `trial // population_size`) |
| `violation` | constraint violation (0 for feasible) |
| `values` | objective values told to Optuna in `objectives` order (sentinels for infeasible trials under `constraint`, null under `discard`) |
| `feasible` | the oracle verdict |
| `duplicate_of` | only on duplicates: trial number of the evaluation that was copied |

The same information is on the Optuna trials as user attributes (`genotype`, `hash`,
`generation`, `feasible`, `failure_category`, `failure_stage`, `resources`, `est_fps`,
`proxies`, `violation`, `params`, `nodes`, and `val_acc` for trained candidates) and the
violation as the trial constraint
`violation` (`FrozenTrial.constraints`), so the journal can be analysed with Optuna's tools
(`optuna.load_study(study_name="nas_search", storage=JournalStorage(JournalFileBackend(...)))`).

### `config.json`

Sampling: `space`, `evaluator`, `count`, `seed`, `n_workers`. Search: `space`, `evaluator`,
`search` (`finn.nas.search.SearchConfig.to_dict()`), `n_workers`, `train` (the
`finn.nas.train.TrainConfig` of the in-loop training, null without one; the seed is replaced
per trial, `max_seconds` is the time limit) and `train_device`. `evaluator.grace_s` is the
grace period of the parent-enforced deadline.

### `summary.json`

Sampling: `finn.nas.experiments.sampling.summarize` (count, feasibility rate, failure
histograms, timing, LUT/fps ranges of the feasible samples, proxy failures).

Search (`finn.nas.experiments.search.summarize_search`, computed from the records):

| key | content |
|---|---|
| `search` | the `SearchConfig` |
| `count`, `feasible`, `feasibility_rate`, `distinct_feasible`, `duplicates` | overall |
| `generations` | per generation: `trials`, `feasible`, `feasibility_rate`, `mean_violation`, `new_feasible_hashes` (feasible genotypes first seen in this generation), `duplicates` |
| `pareto_front`, `pareto_front_size` | non-dominated feasible trials (one entry per genotype): `trial`, `hash`, `values`, `resources`, `est_fps`, `proxy` (score of `SearchConfig.proxy`), `quality` (the configured quality signal), `val_acc` (in-loop training, else null), `params`, `nodes` |
| `hypervolume` | `objectives_2d` (proxy vs. LUT when both are objectives, else the first two), `reference_point` per objective, `per_generation_2d` and `per_generation_full`: hypervolume of the feasible trials up to and including each generation |
| `cost` | compute spent: `trials`, `evaluated` (non-duplicate), `trained`, `train_failed` (error or diverged), `train_timed_out` (those of them aborted at the time limit), `oracle_cpu_seconds` (sum of the evaluation times, each in a single-threaded worker), `train_seconds` (sum of the in-loop trainings), `wall_seconds` (of the run, over all its sessions), `n_workers`, `pool_utilization` (`oracle_cpu_seconds / (wall_seconds * n_workers)`), `train_device`, `train_device_name` (e.g. the GPU model). Wall time, workers and device are only known to the run itself (null when a summary is recomputed from the records) |
| `evaluations` | `summarize` of the non-duplicate records (failure histograms etc.) |

The reference point is `max(0, 1.1 * max loss)` per objective over all feasible trials of
the run (losses are the values with maximized objectives negated): 110 % of the largest
resource/cycle count seen and 0 for the proxy as long as the scores are positive; trials with
sentinel values are ignored when it is computed and contribute nothing to the hypervolume.
The 2-D hypervolume is computed exactly by the staircase formula. The full-dimensional one
uses `optuna._hypervolume.compute_hypervolume`, a private Optuna API: it is `null` when that
import or call fails (and equal to the 2-D value when there are only two objectives).

The reports do not use these raw hypervolumes (a product of a proxy score spanning ten
decades and a LUT count is not comparable between runs): they recompute a hypervolume on
normalized objectives from the records, see [REPORT.md](REPORT.md#normalized-hypervolume).

## Post-search training of the fronts

A search ranks candidates by a cheap quality signal; whether its picks are good is decided by
training them. `finn nas train-fronts` trains the fronts of all arms of one seed by successive
halving, so that every arm is judged by the same protocol and the long trainings are spent on
candidates that earned them:

```bash
finn nas train-fronts runs/train_fronts --data-root $DATA --device cuda \
    --run runs/search_graded_synflow --run runs/search_graded_train3 \
    --run runs/search_random_synflow --run runs/sampling \
    --epochs-all 3 --epochs-top 30 --top 100 [--epochs-final 150 --final 20]
```

- **Candidates**: the union of the Pareto fronts of the given search runs (`pareto_front` of
  each `summary.json`, recomputed from the records when the summary is missing or behind them),
  one per genotype hash, each remembering the arms it is on. An arm is named after its
  directory without the `search_` prefix; `--run NAME=DIR` names it explicitly (needed when runs
  of several seeds are trained together). A sampling run (a directory with `samples.jsonl`)
  contributes the arm `baseline`: `--baseline N` (default 100) of its feasible candidates,
  spread over the parameter-count range exactly as `finn nas groundtruth --selection
  stratified` selects them. The seed architectures of a seeded search run (records with
  `meta.seed_architecture` and a LUT estimate) form the arm `seed_architecture`, whether a
  front kept them or not. They are trained in every stage and appear as their own row of
  the outcome tables: the hand-designed reference under the protocol of the searched
  candidates.
- **Stage 1** (`--epochs-all`, default 3): every candidate. The in-loop training of a
  `train:<epochs>` arm is taken over instead of repeated when the record carries a `training`
  result without error of at least that many epochs with the same recipe (batch size, learning
  rate, warm-up, weight decay, label smoothing, logit scale, augmentation; a run that did not
  record its recipe is assumed to have used the task's defaults). `--no-reuse` trains everything.
- **Stage 2** (`--epochs-top`, default 30): per arm, and for the baseline, the best `--top`
  (default 100) candidates by stage-1 accuracy, spread over `--lut-bins` (default 10)
  log-spaced bins of the arm's estimated-LUT range: the best of every bin, then the second
  best of every bin, and so on (`front_training.stratified_top`). Selecting by accuracy alone
  would keep only the largest networks. A candidate chosen by several arms is trained once.
- **Stage 3** (`--epochs-final`, off by default): the best `--final` (default 20) of all
  stage-2 results by accuracy per cost: successive Pareto layers of accuracy against estimated
  LUTs (`front_training.pareto_top`). Only this stage evaluates the test split.
- Every stage is a **fresh training** from scratch with its own one-cycle schedule over its
  epoch count; the data and the recipe come from the task registry (`--task`, default: the task
  of the first run), `--lr`/`--batch-size` override it, `--seed` seeds the weights and the
  batch order. For a seed the run is deterministic.
- **Resumable** per candidate and stage: rows are appended as they finish, a re-run trains
  what is missing, and a later stage is always selected from the stored results of the stage
  before (an interrupted and resumed run trains the same candidates as an uninterrupted one).
  A training that fails (out of memory, a network that cannot be built) is recorded with its
  error and does not end the run; `--retry-failed` trains such candidates again.
- `--dry-run` only selects and counts (no data needed), `--limit N` caps the candidates per arm
  for smoke runs.

Output directory:

| path | content |
|---|---|
| `config.json` | `front_training` (the protocol, `FrontTrainingConfig.to_dict()`), `task`, `device`, `resource_budget` (the explicit budget of the runs, if any), `runs` (name, kind, directory, front size, quality signal) |
| `candidates.jsonl` | one line per candidate: `hash`, `arms`, `lut`, `params`, `inloop_arm` (arm whose in-loop training is reused) and `selected` (`{stage: [arms that selected it]}`); rewritten by every run and the reference for arm membership |
| `stage1/`, `stage2/`, `stage3/` | one `finn nas groundtruth`-style directory per stage: `training.jsonl`, `summary.json`, `config.json` (`config.train` is the recipe of the stage) |
| `summary.json` | per stage: epochs, selected (total and per arm), done, usable, reused, GPU seconds |

A stage directory is read by everything that reads a ground-truth directory (`finn nas report
--groundtruth runs/train_fronts/stage2`, `--outcome-front`, `--train-fidelity`). Its rows are
ground-truth rows (`hash`, `genotype`, `params`, `nodes`, `proxies`, `estimates`, `est_fps`,
`train`) extended by:

| key | meaning |
|---|---|
| `stage`, `epochs` | the stage and the epochs configured for this result (the in-loop epoch count for a reused one) |
| `arms` | arms the candidate belongs to when the row was written |
| `selected_for` | arms whose selection picked it for this stage |
| `gpu_seconds`, `device` | wall-clock seconds of this training on `device` (0 for a reused result: its time is part of the search) |
| `reused` | arm whose in-loop training the result was taken from, else null |
| `cost_model`, `estimates_by_model` | cost model behind `estimates` and the totals of every cost model the record carries |

When a candidate was trained again (`--retry-failed`) the last row of its hash counts. The
stage `summary.json` is the ground-truth summary (proxy correlations of the stage) plus
`stage`, `epochs`, `reused`, `gpu_seconds` and per-arm totals (`arms`).

`finn nas report --fronts runs/train_fronts` compares the arms per stage and
`finn nas aggregate` across seeds; see [REPORT.md](REPORT.md).

## Tests

`tests/nas/test_front_training.py` (`util`): the selection rules on hand-made items, the union
of the fronts and the baseline on synthetic run directories (records with and without the
newer fields), the stages, reuse, resume and failure handling with a stub training function,
and one tiny real run on CPU through a task of the registry.

`tests/nas/test_search.py`: configuration, violation ordering, the non-dominated filter and
hypervolumes on hand-made points, the whole loop on a real Optuna study with a stub oracle,
the training-guided loop with a stub and a tiny real training (accuracy reaches Optuna,
infeasible candidates untrained, failed trainings, trainings aborted at the time limit, the
heartbeat, independence of the completion order, resume, duplicates; all `util`), and small
real runs of the three feedback variants and of a `train:1` search through the oracle
(`fpgadataflow`, `slow`). `tests/nas/test_ci_config.py` checks the arms and the structure of
the CI pipeline and runs its shell helpers for partial results.

`tests/nas/test_pool.py` (`util`, task functions in `tests/nas/pool_tasks.py`): the worker
pool and the evaluator on it with stand-in tasks that hang with the alarm ignored, end their
process or raise: the hung one is killed and reported while the rest of the batch completes
with the right indices, a dying worker's task is retried once, the pool stays usable and no
process is left after `close()`. `tests/nas/test_checkpoint.py` (`util`): the checkpoint files
(crashes at every step of a save), searches of all three kinds killed and resumed through the
checkpoint against an uninterrupted run, the consistency of every checkpoint taken during a
run, and sampling resumed without re-evaluating.
