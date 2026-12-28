# NAS experiments on the CI

The NAS experiments (`src/finn/nas`, see its [README](../../src/finn/nas/README.md) and the
[experiments README](../../src/finn/nas/experiments/README.md)) run on the PC² cluster through
the GitLab mirror as a child pipeline (`ci/.gitlab-nas.yml`) of the regular pipeline. One
pipeline is one study on one **(search space config = task, seed)**: a snapshot of the QoR
model sets in use, the random-sampling baseline, one search run per selected **arm**, the export
of the Pareto fronts for full builds, the GPU trainings (proxy ground truth, long-training
study, the fronts), the offline re-scoring with further QoR model sets and the report. Several
seeds or tasks are several pipelines.

## Prerequisites (once, by a maintainer)

Project CI/CD variables point to directories on the cluster that are visible from the Slurm
nodes (nothing here is tracked with DVC):

| Variable | Content |
|---|---|
| `OTUS_NAS_DATASET_DIR` | Dataset directory on the cluster with one subdirectory per task (the `task` field of the search space config): `cifar10/` holds CIFAR-10 as torchvision lays it out (`cifar-10-batches-py/`, what `torchvision.datasets.CIFAR10(root)` downloads; the jobs do not rely on the download working on the nodes) and `radioml/data.hdf5` the RadioML 2018 dataset |
| `OTUS_NAS_RESULT_DIR_STORE` | Persistent result directory on a file system that is writable from the compute nodes (scratch); every pipeline writes a subdirectory `<date>_<sha>_<parent pipeline id>_<config>_s<seed>` with all records, the model snapshot (`qor_models/`), exported models, figures and tables (the GitLab artifacts expire, this copy does not; the models are only kept here) |
| `OTUS_QOR_MODEL_DIR_STORE` | The QoR model store of the benchmark pipelines; only needed when `NAS_QOR_SETS` / `NAS_RESCORE_SETS` refer to it |
| `TABPFN_MODEL_DIR` (pipeline variable with a default) | Staged TabPFN checkpoint, only for re-scoring with a set named `tabpfn` |

The jobs install the `nas` extra of the wheel (optuna, torchvision) on top of the regular CI
venv (`.setup_nas_2024_2` in `ci/.gitlab-setup.yml`). Training and re-scoring need a GPU node of
the Otus cluster (`NAS_GPU_PARTITION`, default `gpu_a40`, and `NAS_GPU_GRES`, default
`gpu:a40:1`; the plain `gpu` partition is deprecated). The GitLab timer of a job includes its
wait in the Slurm queue (1-2.5 h for an A40 so far, more when the partition is busy), so the
GPU jobs have a GitLab timeout of 72 h and the sampling and CPU search jobs one of 48 h; the
run itself is bounded by the Slurm wall time `SLURM_TIMEOUT` (one day by default, a pipeline
variable).

## Arms

An arm is one search run: algorithm, feasibility handling, quality signal and cost model. The
arms are data ([`arms.json`](arms.json)), `NAS_ARMS` selects the ones a pipeline runs (space
separated) and `ci/.gitlab-nas.yml` has one job `NAS Search: <arm>` per arm. All arms optimize
`quality,LUT,BRAM` (quality maximized) and record the zero-cost proxies of every candidate.

| Arm | Algorithm | Infeasible candidates | Quality | Cost model | Node |
|---|---|---|---|---|---|
| `graded_synflow` | NSGA-II | graded constraint violation | `proxy:synflow` | analytical | CPU |
| `binary_synflow` | NSGA-II | binary constraint violation | `proxy:synflow` | analytical | CPU |
| `discard_synflow` | NSGA-II | discarded (no feedback) | `proxy:synflow` | analytical | CPU |
| `random_synflow` | random search | recorded, no feedback | `proxy:synflow` | analytical | CPU |
| `graded_params` | NSGA-II | graded | `params` (parameter count) | analytical | CPU |
| `graded_train3` | NSGA-II | graded | `train:3` (validation accuracy after 3 epochs) | analytical | GPU |
| `graded_synflow_emp` | NSGA-II | graded | `proxy:synflow` | `emp` (empirical QoR models) | CPU |
| `graded_train3_emp` | NSGA-II | graded | `train:3` | `emp` | GPU |
| `graded_train3_seeded` | NSGA-II, generation 0 starts from the seed architectures of the task (`--seeded`) | graded | `train:3` | analytical | GPU |

`python3 ci/nas/arm_args.py ARM` prints the `finn nas search` options of an arm (standard
library only; `--list`, `--field NAME ARM`, `--check ARM...`). Arms with the cost model `emp`
need a model set named `emp` in `NAS_QOR_SETS`; their job fails at once without it. A misspelled
name in `NAS_ARMS` fails every job of the pipeline in its preamble.

To add an arm: add the entry to `arms.json` and a job `NAS Search: <arm>` to
`ci/.gitlab-nas.yml` that extends `.nas_search` (or `.nas_search_gpu` when the quality signal is
`train:<epochs>`), and list the job as an optional need of `NAS Export`, `NAS Train Fronts`,
`NAS Rescore` and `NAS Report`. `tests/nas/test_ci_config.py` fails until the two files agree.

## Launching a study

Trigger a pipeline on the branch with `NAS_CFG` set to the name of a search space config in this
directory (`default.json` is the built-in CIFAR-10 space, `finn.nas.space.SpaceConfig` as JSON;
its `task` field selects the dataset directory). Setting `NAS_CFG` replaces the test suite and
the benchmark child pipelines with the NAS child pipeline, so nothing else needs to be
deselected:

```bash
# dry run first (prints the ref, the plan and the variables), then --yes
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas baseline" \
    --var NAS_CFG=default
# smoke test of the pipeline itself: small counts and small Slurm allocations (they queue faster)
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas smoke" \
    --var NAS_CFG=default --var NAS_SAMPLE_COUNT=50 --var NAS_BUDGET=100 --var NAS_GT_COUNT=5 \
    --var NAS_CPU_CORES=16 --var NAS_MEM=48G --var NAS_WORKERS=12
```

The first smoke run (pipeline 164363) waited about two hours in the Slurm queue for its five
64-core allocations and then needed one minute of venv setup and five minutes of search per
job, so the queue is the dominant cost of a study.

### Pilot recipes

Pilot A (CIFAR-10 on the RFSoC part, both estimates recorded; one pipeline per seed). The model
set directories are written with the cluster's project variable in single quotes: it is expanded
on the cluster, not by the local shell. Name the model generation directory (`v2`) literally:
`$QOR_MODEL_SUBDIR` only exists in the child pipelines and is empty by the time a variable of
the trigger is forwarded.

```bash
MODELS='$OTUS_QOR_MODEL_DIR_STORE/v2'
for seed in 0 1; do
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas pilot A seed $seed" \
    --var NAS_CFG=default --var NAS_SEED=$seed \
    --var NAS_FPGA_PART=xczu28dr-ffvg1517-2-e --var NAS_CLK_PERIOD_NS=5 --var NAS_TARGET_FPS=1000 \
    --var NAS_RESOURCE_BUDGET=LUT=20000 --var NAS_THROUGHPUT_SWEEP=100,10000 \
    --var "NAS_ARMS=graded_synflow random_synflow graded_synflow_emp" \
    --var NAS_SAMPLE_COUNT=2000 --var NAS_BUDGET=2000 --var NAS_POPULATION=50 \
    --var "NAS_QOR_SETS=emp=$MODELS" \
    --var "NAS_RESCORE_SETS=emp=$MODELS transformer=$MODELS/transformer symbolic=$MODELS/symbolic tabpfn=$MODELS/tabpfn" \
    --var NAS_EXPORT_SAMPLES=60
done
```

Pilot B (quality signals: synflow, parameter count and 3-epoch training, with the long-training
validation study):

```bash
for seed in 0 1; do
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas pilot B seed $seed" \
    --var NAS_CFG=default --var NAS_SEED=$seed \
    --var NAS_RESOURCE_BUDGET=LUT=20000 --var NAS_THROUGHPUT_SWEEP=100,10000 \
    --var "NAS_ARMS=graded_synflow graded_params graded_train3" \
    --var NAS_SAMPLE_COUNT=2000 --var NAS_BUDGET=2000 --var NAS_POPULATION=50 \
    --var NAS_LONG_TRAIN_EPOCHS=100 --var NAS_LONG_TRAIN_COUNT=50
done
```

Pilot C (RadioML smoke test: the task works end to end; needs `ci/nas/radioml.json`):

```bash
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas pilot C radioml" \
    --var NAS_CFG=radioml --var NAS_SAMPLE_COUNT=1000 \
    --var "NAS_ARMS=graded_synflow random_synflow" --var NAS_GT_COUNT=50
```

The RFSoC part, the 5 ns clock and the strict 1000 fps target are the defaults; set
`NAS_TARGET_FPS` and `NAS_RESOURCE_BUDGET` per task (they are not derived from the task).

## Knobs

All are pipeline variables with defaults in `.gitlab-ci.yml` (the Slurm sizing and the export
limits in `ci/.gitlab-nas.yml`):

| Variable | Default | Meaning |
|---|---|---|
| `NAS_CFG` | (empty) | search space config `ci/nas/<NAS_CFG>.json`; its `task` selects `$OTUS_NAS_DATASET_DIR/<task>` |
| `NAS_SEED` | 0 | seed of sampling, search and training (one pipeline per seed) |
| `NAS_ARMS` | `graded_synflow random_synflow` | search arms to run (space separated, see above; empty: sampling only) |
| `NAS_SAMPLE_COUNT` | 1000 | random samples through the oracle |
| `NAS_BUDGET`, `NAS_POPULATION` | 1000, 50 | trials per search arm, trials per generation |
| `NAS_FPGA_PART`, `NAS_CLK_PERIOD_NS` | `xczu28dr-ffvg1517-2-e`, 5 | oracle target part and clock |
| `NAS_TARGET_FPS` | 1000 | throughput target of the folding; strict (`--require-target-met`): a candidate that misses it is infeasible |
| `NAS_RESOURCE_BUDGET` | (empty) | explicit budget, e.g. `LUT=20000,BRAM_18K=50`; empty: none (or the board's, see `NAS_BOARD`) |
| `NAS_BOARD` | (empty) | optional board of `finn.util.platforms` for a board-derived budget (capacity x utilization) |
| `NAS_THROUGHPUT_SWEEP` | (empty) | further throughput targets recorded for every candidate, e.g. `100,10000` |
| `NAS_QOR_SETS` | (empty) | empirical QoR model sets estimated and recorded for every candidate, `NAME=DIR ...`, e.g. `emp=$OTUS_QOR_MODEL_DIR_STORE/v2`; empty: analytical only |
| `NAS_RESCORE_SETS` | (empty) | model sets of the offline re-scoring on a GPU node, same format (transformer, symbolic, tabpfn sets); empty: no re-scoring |
| `NAS_GT_COUNT`, `NAS_GT_EPOCHS` | 50, 10 | feasible random samples trained for the proxy ground truth, epochs each |
| `NAS_LONG_TRAIN_EPOCHS`, `NAS_LONG_TRAIN_COUNT` | (empty), 50 | long-training study: that many candidates at 3, 10 and `NAS_LONG_TRAIN_EPOCHS` epochs; empty: off |
| `NAS_FRONT_TRAIN_EPOCHS_ALL`, `NAS_FRONT_TRAIN_EPOCHS_TOP`, `NAS_FRONT_TRAIN_TOP` | 3, 30, 100 | post-search training: epochs for every front member, epochs for the best members, how many per arm get the longer training |
| `NAS_EVAL_TIMEOUT` | 300 | seconds per candidate evaluation; a worker that does not react is killed 60 s later and the candidate recorded as a timeout |
| `NAS_TRAIN_MAX_SECONDS` | 1800 | wall-clock limit of one in-loop training of a `train:<epochs>` arm (0: none); an aborted training counts with the epochs it finished |
| `NAS_WORKERS`, `NAS_CPU_CORES`, `NAS_MEM` | 48, 64, 160G | oracle worker processes of the sampling and CPU search jobs and their node (about 2 GB per worker) |
| `NAS_GPU_WORKERS`, `NAS_GPU_CPU_CORES`, `NAS_GPU_MEM` | 12, 16, 64G | oracle workers of a GPU search arm (the training runs in the main process) and the GPU node |
| `NAS_EXPORT_SAMPLES`, `NAS_EXPORT_FRONT_LIMIT` | 60, 40 | feasible random samples and front members per arm exported for full builds, spread over the estimated-LUT range (0: the whole front) |
| `NAS_FRONT_TRAIN_BASELINE` | 100 | feasible random samples trained with the fronts as the baseline arm of the outcome comparison |

The model sets of `NAS_QOR_SETS` and `NAS_RESCORE_SETS` are copied into
`<result dir>/qor_models/<NAME>` by the first job, and every later job reads that snapshot (the
store is overwritten by every fit of the benchmark pipelines). A name listed in both variables
has to point to the same directory.

## Jobs of the child pipeline

| Job | Node | Command | Output (under `nas_artifacts/`) |
|---|---|---|---|
| `NAS Snapshot` (only with model sets) | CPU, small | `finn nas snapshot-models` | `qor_models/<NAME>/` in the result store only |
| `NAS Sample` | CPU, `NAS_CPU_CORES` cores | `finn nas sample` (analytical cost model, all sets of `NAS_QOR_SETS` recorded), checkpointed to `partial/sampling/` in the result store | `sampling/` (`samples.jsonl`, `summary.json`, `config.json`) |
| `NAS Search: <arm>` | CPU, or GPU for `train:<epochs>` arms; one job per arm of `NAS_ARMS` | `finn nas search` with the options of the arm, checkpointed to `partial/search_<arm>/` | `search_<arm>/` (`records.jsonl`, `study.journal`, `summary.json` with the cost block) |
| `NAS Export` | CPU, small | `finn nas export` | `export/<arm>/` (Pareto front) and `export/sampling/` (feasible samples): `samples.jsonl`, `bench_config.yml`, `export_summary.json`; the models `<hash>.onnx` (+ `.onnx.data`) go to the result store only (hundreds of MB per front) |
| `NAS Ground Truth` | GPU | `finn nas groundtruth` on the sampling run | `groundtruth/` |
| `NAS Long Training` (only with `NAS_LONG_TRAIN_EPOCHS`) | GPU | `finn nas groundtruth` three times on the same candidates | `long_train/epochs_3/`, `epochs_10/`, `epochs_<N>/` |
| `NAS Train Fronts` | GPU | `finn nas train-fronts` on every search run | `train_fronts/` |
| `NAS Rescore` (only with `NAS_RESCORE_SETS`) | GPU | `finn nas rescore` on the sampling and search runs | `rescore/` |
| `NAS Report` | CPU, small | `finn nas report` on whatever finished, then copies `nas_artifacts/` to the result store | `report/` (figures, `summary.md`) and the result store directory |

Export, the GPU jobs and the report run even when earlier jobs failed (partial results are
still reported and kept, see [below](#long-runs-checkpoints-retries-partial-results)) and
work on the search runs that exist, whatever subset of the arms ran. The per-candidate build directories (`work/`) of a run are not kept. Sampling and the
searches are independent, so they run in parallel; `summary.json` of a search reports its
compute (`cost`: oracle CPU seconds, training seconds, wall time, pool utilization, device).

## Long runs: checkpoints, retries, partial results

A sampling or search run writes to the node-local work directory, which is lost with the job.
Both therefore checkpoint to the result store, `<result dir>/partial/<run name>/` (`sampling`,
`search_<arm>`; `--checkpoint-dir`, see the
[experiments README](../../src/finn/nas/experiments/README.md#checkpoints)): a search after
every generation, sampling every 200 records. `checkpoint.json` in that directory shows how far
a run is (records, generation, time).

- **Retrying a job resumes it.** GitLab's "retry" creates a new job of the same pipeline that
  runs the same script; the result directory name does not depend on the job, so the new job
  finds the checkpoint, restores its (empty) run directory from it and continues with the next
  generation resp. the genotypes that are still missing. A resumed search proposes exactly the
  trials the killed one would have. Only the generation in progress (a search) or the records
  since the last checkpoint (sampling) are evaluated again. Use it for a job that hit the Slurm
  wall time or the GitLab timeout, lost its node or failed for a transient reason; a search
  that needs more than one Slurm wall time is finished by retrying it (or raise
  `SLURM_TIMEOUT` when triggering). A *new pipeline* has a new result directory and starts
  from scratch.
- **Partial results reach the report.** When the command of a job ends, successfully or not,
  the job copies its run directory to the artifacts and, if the checkpoint holds more records
  than that (the command failed before it restored anything, or the run directory is
  missing), the files of the checkpoint (`finn nas restore-checkpoint`). A job that was killed
  at a time limit cannot do that; the later jobs (export, the GPU jobs, the report) therefore
  pick up every checkpoint under `partial/` whose run is missing from, or behind, the
  artifacts they received, so the report covers the trials that were finished. Such a run has
  no `summary.json`: it is reported and its front trained, but not exported. After retrying a
  search job to completion, retry the later jobs as well.
- **A job that succeeds removes its checkpoint.** `partial/` only holds the runs that are not
  finished, and a retry of a job that had succeeded starts from scratch as before.

What a stalled job would look like in the log is described in the
[experiments README](../../src/finn/nas/experiments/README.md#the-loop): a status line every
five minutes while a generation is evaluated, hung oracle workers killed at
`NAS_EVAL_TIMEOUT` + 60 s, in-loop trainings aborted at `NAS_TRAIN_MAX_SECONDS`.

## Full builds of exported candidates

`NAS Export` writes one `bench_config.yml` per exported set whose `model_path` entries point into
the result store, so the synthesis of a Pareto front (estimate-versus-synthesis fidelity of the
oracle) is a manual bench run of that file with `dut: nas_candidate`
(`src/finn/benchmarking/dut/nas_candidate.yml`: the oracle's flow, StreamlinePlus included; the
exports stop after out-of-context synthesis and the performance simulation by default).
`MANUAL_CFG_PATH` is joined onto `LOCAL_CFG_DIR`, so an absolute path works; set `PARALLEL_JOBS`
to the number of candidates in the file. The designs are small, so a quarter of the regression
allocation is enough:

```bash
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas front synthesis" \
    --var MANUAL_CFG_PATH=<OTUS_NAS_RESULT_DIR_STORE>/<result dir>/export/graded_synflow/bench_config.yml \
    --var PARALLEL_JOBS=<number of candidates> --var TEST_SUITE=none \
    --var BENCH_CPU_CORES=16 --var BENCH_FINN_WORKERS=16 --var MEM_BENCH=64G
```

The candidates are built without DVC experiments (the collection job recognizes the path
`*/export/*/bench_config.yml`); their reports stay in the exchange directory of the bench child
pipeline for `EXCHANGE_RETENTION_DAYS` (14). Within that time, compare them with the oracle's
estimates: a pipeline with `NAS_FIDELITY` runs `finn nas fidelity` for every listed pair of an
export directory (below the result store) and the id of the bench *child* pipeline that built
it, writes `<result dir>/fidelity/<set>/` into the store and keeps the tables and figures as
job artifacts. Estimates of re-scored model sets (`<result dir>/rescore/`) are included.

```bash
python3 scripts/gitlab_ci.py trigger --ref feature/nas_oracle --name "nas fidelity" \
    --var "NAS_FIDELITY=<result dir>/export/sampling=<bench child id> <result dir>/export/graded_synflow=<bench child id>" \
    --var TEST_SUITE=none
```

## Adding a search space config

Copy `default.json`, change the field values (`finn.nas.space.SpaceConfig`; unknown keys are
rejected) and trigger with `NAS_CFG=<file name without .json>`. The `task` field has to name a
task of `finn.nas.tasks` with a dataset directory `$OTUS_NAS_DATASET_DIR/<task>`. `default.json`
is checked against the code's defaults by `tests/nas/test_ci_config.py`; regenerate it after
changing a default (`json.dumps(SpaceConfig().to_dict(), indent=2)`).
