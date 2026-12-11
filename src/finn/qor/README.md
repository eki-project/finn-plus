# Empirical QoR estimation

Learned (empirical) estimation of post-synthesis resources and measured power for FINN
dataflow graphs. Regression models are fitted on the CI microbenchmark database and applied
per node during `step_generate_estimate_reports`, next to the analytical FINN and HLS
estimates.

## Flow

```
CI microbenchmarks  ──collect.py──▶  microbenchmark DB  ──ci/qor/fit_estimators.py──▶  model dir
                                     ($FINN_MICROBENCHMARK_DATABASE)                 ($FINN_QOR_MODEL_DIR)
                                                                                           │
finn build ──step_generate_estimate_reports──▶  estimate_layer_resources_empirical.json  ◀──┘
                                               estimate_power_empirical.json
                                                     │
                            ci/qor/end2end_report.py ┴─▶ figures/tables vs. post-synth results
```

| Environment variable          | Used by                                   | Meaning                                                      |
|-------------------------------|-------------------------------------------|--------------------------------------------------------------|
| `FINN_MICROBENCHMARK_DATABASE` | `fit_estimators.py`, `finn.qor.database`  | Directory with one subfolder per operator holding the JSON files written by `ci/collect/collect.py` |
| `FINN_QOR_MODEL_DIR`          | `fit_estimators.py`, `step_generate_estimate_reports` | Directory with fitted models (`<operator>__<target>.pkl` + `.json` sidecar). If unset or empty, no empirical reports are generated. In CI this is the `QOR_MODEL_SUBDIR` subdirectory (see `ci/.gitlab-bench.yml`) of the model store: the pickles reference `finn.qor` classes, so every incompatible model generation gets its own directory and older checkouts keep loading theirs. |

## Package layout

- `features.py` – per-operator feature specification (`OperatorFeatureSpec`), the single
  source of truth for the feature columns used both when fitting on the database and when
  mapping a node of a dataflow graph to features. Pure helpers (`parse_datatype`,
  `datatype_features`, `split_ints`, `broadcast_kind`) derive columns on both sides.
- `database.py` – loading, filtering and deduplication of the microbenchmark database.
- `estimator.py` – `QoREstimator` (sklearn pipeline, fit/predict/save/load), the regressor
  grid, cross-validated model selection and learning-curve evaluation.
- `evaluation.py` – plots and tables (regressor comparison, estimator accuracy, end2end
  resource breakdowns).
- `models/` – additional scikit-learn compatible regressors: log-target gradient boosting
  and MLP (always available), `TabTransformerRegressor` (FT-Transformer style tabular
  transformer, needs torch), `SymbolicRegressor` (PySR symbolic regression; needs pysr +
  Julia to fit, only sympy to predict) and `TabPFNRegressor` (pre-trained TabPFN foundation
  model; needs tabpfn + torch and staged weights). `available_regressor_grid()` adds those
  whose dependencies are importable to the base grid.
- `finn.analysis.fpgadataflow.empirical_qor_estimation` – node-to-feature extractors
  (registered per operator with `@register_node_features`) and the analysis passes
  `empirical_res_estimation` / `empirical_power_estimation` (these are the only parts that
  import FINN/QONNX).
- `finn.benchmarking.dut.microbench_base` – base class of the single-operator microbenchmark
  DUTs (`finn.benchmarking.dut.<operator>`), which generate the training data.

Everything in `finn.qor` only depends on pandas, numpy, scikit-learn and matplotlib, so the
CI scripts run outside the FINN environment (`ci/qor/*.py` add `src/` to `sys.path`).

## Supported operators and targets

| Operator (`dut`) | Node types | Microbenchmark DUT | Notes |
|---|---|---|---|
| `mvau` | `MVAU_hls`, `MVAU_rtl` | `dut/mvau.py` | folding via `sf`/`nf` (-1 = max), weight sparsity options. The distributed-arithmetic core (`MVAU_rtl` with `mem_mode: internal_embedded`, fully unrolled) can be built by grid configs (`ci/cfg/microbenchmark_da*.yml`) but is neither sampled nor in the database, so builds keep its analytical estimate (`uncovered_variant` in the analysis module) |
| `thresholding` | `Thresholding_hls`, `Thresholding_rtl` | `dut/thresholding.py` | `mem_mode`/`ram_style` hls only, depth triggers rtl only |
| `swg` | `ConvolutionInputGenerator_rtl` | `dut/swg.py` | default and parallel-window implementation, 1D and 2D |
| `vvau` | `VVAU_hls`, `VVAU_rtl` | `dut/vvau.py` | RTL variant requires a Versal part (not measurable on the RFSoC CI boards) |
| `fifo` | `StreamingFIFO_rtl` | `dut/fifo.py` | requested `ram_style` (auto/srl/block/distributed/ultra) and the style `fifo.sv` actually elaborates |
| `dwc` | `StreamingDataWidthConverter_hls`, `_rtl` | `dut/dwc.py` | any width ratio (integer ratio is a feature) |
| `pool` | `Pool_hls` | `dut/pool.py` | MaxPool and QuantAvgPool |
| `fmpadding` | `FMPadding_rtl` | `dut/fmpadding.py` | |
| `eltwise` | `ElementwiseAdd_hls/_rtl`, `ElementwiseMul_hls/_rtl` | `dut/eltwise.py` | constant (rhs) operand only; RTL variant requires Versal and at least one FLOAT32 operand |

Targets (one model per operator and target, `RESOURCE_TARGETS` in `estimator.py`):

| Target column | Meaning | Selection scoring |
|---|---|---|
| `metrics.synth.resources.LUT` | post-synthesis LUTs of the operator | MAPE |
| `metrics.synth.resources.DSP` | post-synthesis DSP slices | MAE |
| `metrics.synth.resources.BRAM_18K_equiv` | BRAM in 18K-block equivalents (`BRAM_18K + 2 * BRAM_36K`, derived at load time; maps onto the analytical `BRAM_18K`) | MAE |
| `metrics.synth.resources.URAM` | post-synthesis URAMs | MAE |
| `power` | measured PL/PS rail power minus baseline, in mW (old and new measurement report schemas are combined, see `POWER_COLS`) | R² |

DSP/BRAM/URAM are zero for most configurations, so their models are selected by the mean
absolute error (a relative error is undefined for zero targets; MAPE is reported over the
nonzero samples only) and are only fitted if the target has enough signal
(`has_enough_signal`: at least 10 nonzero and 3 distinct values); otherwise the analytical
estimate (and a previously stored model) is kept. Any target with fewer than `--min-samples`
datapoints (default 20) is skipped as well, e.g. an operator that only has its smoke-test runs
in the database. Resource predictions are clipped at zero and rounded.
A new model replaces the stored one only if its cross-validated score is at least as good as
that of the stored model's pipeline (same regressor and hyperparameters) re-fitted and
cross-validated on the current database with the same folds; the score recorded when the
stored model was saved refers to the database of that day and is only reported
(`previous_cv_score_recorded` in `summary.json`). `--force` stores the new model regardless.

Resource types and nodes without a fitted model fall back to the analytical
`node_res_estimation`; nodes without a power model are reported as 0. A node whose
categorical feature values (backend, memory mode, ...) never occurred in the training data
also falls back (`QoREstimator.covers`), so models are never silently extrapolated to e.g.
Versal-only backends or two-stream elementwise operations.

### Microbenchmark conventions

- Every DUT is a `MicrobenchDUT` subclass with a pure `validate(params)` (also used by the
  random sampler), a declarative `param_space()` and `make_model(params, part)`.
  `validate()` says what can be built; a DUT can additionally narrow what the sampler draws
  with `sampling_constraint(params)` (the MVAU keeps the weight tile of sampled HLS
  configurations within the HLS integer width for every memory mode, the bound the database
  was sampled under, while grid configs may build larger embedded tiles).
- New operators take the folding directly as `pe`/`simd` (the MVAU keeps `sf`/`nf` for
  compatibility with the existing database).
- Parameters that do not apply to the selected backend/variant must be `null` (strings) or
  `0` (numbers), e.g. `ram_style: null` for RTL thresholding. The database deduplicates on all
  `params.*` columns, so inapplicable values would create spurious duplicates.
- The DUT writes `report/dut_info.json` with derived facts about the generated node
  (`dut_node_name`, `dut_op_type`, `dut_backend` plus the operator-specific keys listed in
  `OperatorFeatureSpec.dut_info_keys`). `collect.py` uses `dut_node_name` to pick the DUT's
  hierarchy level from `post_synth_resources.json` and logs the resources of any other
  (unexpectedly inserted) nodes under `synth/resources_extra/`.
- Stream widths are limited to 1024 bits by the instrumentation shell, and the padded output
  word must be a multiple of the number of elements it carries (its checksum slices words
  into equal subwords), see `output_words_ok`. Both only apply to runs that are built into a
  bitfile (`uses_instrumentation`): a grid run whose `generate_outputs` stops at
  out-of-context synthesis is not wrapped in the shell.
- Frames are limited to `MAX_FRAME_CYCLES` (2^22) expected cycles; resources and power do not
  depend on the loop bound.
- Every external tool call of a microbenchmark build (Vitis HLS, Vivado) is limited to
  `TOOL_TIMEOUT_S` (1 h; config parameter `tool_timeout_s`, 0 disables). The usual call takes
  minutes and successful runs finish within 45 min at the 99th percentile, but a legal sample
  can make HLS run for a day (an MVAU_hls with 128 PEs and 255 thresholds each did), which
  would otherwise block its whole Slurm array task and the runs behind it. A run that hits
  the limit fails like any other build failure and the batch continues. The mechanism is
  `FINN_TOOL_TIMEOUT_S`, read by `launch_process_helper`, so it can also be set by hand for
  other builds.
- Microbenchmark builds request a small Slurm allocation per array task (pipeline variables
  `MICROBENCH_CPU_CORES`, `MICROBENCH_MEM`, `MICROBENCH_FINN_WORKERS`, defaults 16 cores,
  64 GB, 16 workers; the regression models keep `BENCH_CPU_CORES`/`MEM_BENCH`): a
  single-operator build needs a few GB and one HLS thread, so the small request packs many
  more tasks on a node and is scheduled sooner. Keep the worker count equal to the cores:
  it is also the number of parallel Vivado synthesis runs of the stitched IP
  (`launch_runs -jobs`), and 4 workers doubled the build time of every operator. The runs
  of a task are built one after another, so size `PARALLEL_JOBS` for about eight runs per
  task. A retried `Measurement` job resumes after the runs it already measured.
- The board measures a microbenchmark with a 3 s idle and a 3 s load phase sampled at 5 Hz
  (`ci/experiments/instrument_only_default.json`); interval and latency come from the
  instrumentation counters and do not depend on the duration, only the power averages do.
  The fixed cost per package is kept small: `ci/measure.py` keeps one experiment manager
  process (`experiment_manager.py --serve`) for the whole job instead of starting Python,
  PYNQ and the power library per package, unpacks packages and writes reports in RAM
  (`/dev/shm`, override with `FINN_BENCH_SCRATCH_DIR`) because single file operations on the
  board's SD card stalled for tens of seconds, loads the overlay once per package for both
  experiments, and writes the power recordings as json only (`PAF.save_xlsx: true` restores
  the xlsx export). The Measurement trace carries one summary line per package with the
  durations of its steps (overlay load, phases); the full `[EM +<s>]`/`[DRV +<s>]` stamps are
  printed for failed packages, or for all with `FINN_BENCH_MEASURE_VERBOSE=1` (GitLab cuts
  job logs at 4 MB, which the full output of 1800 packages exceeds).
- Microbenchmarks run no RTL simulation and no Vivado power estimation (both simulated whole
  frames for hours per build): the build steps are codegen, IP generation, stitched IP,
  out-of-context synthesis, bitfile, driver and deployment package. A grid run that lists
  `rtlsim_performance` in `generate_outputs` gets the performance simulation back.
- All microbenchmarks are synthesized for and run at 200 MHz (`synth_clk_period_ns: 5`, a
  fixed parameter of every sampled run and of the smoke config). The shell's clocking wizard
  follows this value, so the board runs at the synthesized frequency. The clock period is a
  feature of every operator (`clk_period_ns`, from `params.synth_clk_period_ns`; older runs:
  10 ns), and the
  post-route WNS is recorded (`synth/timing/WNS`, `met`); runs that missed timing are dropped
  by the database loader (`drop_timing_failures`). The loader also drops RTL MVAU runs with
  PE=1 collected before 2025-10-17: until the instrumentation checksum fix (PR #124) their
  wrapper degenerated (unconnected output stream), so measurements and resources were invalid.
- Power: the measurement records the `0V85` (PL/PS core) and `1V2_PL` rails of the RFSoC 2x2
  per experiment (`measurement/power/<experiment>/avg_<rail>`, `total_power` is their sum;
  the rails come from `ci/experiments/*.json`); the flat `avg_<rail>` names carry the load
  experiment and `dyn_<rail>` the load minus the idle experiment of the same run, which is the
  preferred power target (runs without an idle measurement fall back to a dataset-wide
  baseline).
- URAM memories (`ram_style: ultra`) of MVAU, VVAU, Thresholding_hls and the elementwise
  operators need Versal parts or runtime-writeable weights, which the microbenchmarks do not
  exercise; `validate()` rejects them on the CI boards. The FIFO (`ultra`) and the RTL
  thresholding (`depth_trigger_uram`) provide the URAM datapoints instead.
- `validate()` encodes every operator rule found so far; the DUT export step additionally
  checks the generated node (HLS integer width, output word layout, frame length) and
  marks a run as skipped instead of failing the build.

## Model zoo

`fit_estimators.py` evaluates every regressor of `available_regressor_grid()` by cross-validated
grid search and records, per regressor, the score, fold-wise MAPE/MAE/RMSE, out-of-fold
per-sample errors (`*_oof_predictions.csv`), the full `cv_results_` (`*_cv_results.csv`) and
the cost (fit time, grid-search time, single-prediction latency), so accuracy and cost can be
compared fairly. `--regressors`/`--skip-regressors` select models by name, `--list-regressors`
shows what is available, `--set REGRESSOR.param=JSON` overrides a grid list.

| Regressor | Dependencies | Notes |
|---|---|---|
| KNN, DecisionTree, RandomForest, GradientBoosting, HistGradientBoosting | scikit-learn | base grid |
| `LogTargetHGBRegressor`, `LogTargetMLPRegressor` | scikit-learn | fitted on the sign-preserving log of the target (log-space MSE ≈ relative error); the MLP is the tuned neural baseline |
| `TabTransformerRegressor` | torch (CPU is enough) | one token per preprocessed column, CLS pooling, early stopping; the pickle stores the weights as numpy arrays, so it is torch-version independent. `torch_threads=1` avoids oversubscription under GridSearchCV. Runs as `preferred_n_jobs=None` (process parallel). |
| `SymbolicRegressor` | pysr + Julia (fit), sympy (predict) | PySR 2.x with `deterministic=True` (serial); numeric inputs are fed raw so the formula is in feature units, one-hot columns as 0/1 variables; `relative_weights` approximates a relative-error objective. Only the selected expression (sympy `srepr`) and the Pareto front are kept, so inference needs no Julia. The model sidecar gets an `equation` entry (variables, sympy, LaTeX, PySR form, Pareto front) and the fitting job writes `*_equation.md/.tex` and `*_pareto.png`. |
| `TabPFNRegressor` | tabpfn + torch, staged checkpoint | Prior Labs' pre-trained tabular transformer (default: TabPFN-3.5, 220 M parameters): `fit` only stores the training rows as in-context examples, `predict` is one forward pass over context plus query rows. Grid: ensemble size `n_estimators` {1, 8} and `target_transform` {none, log1p}; the grid replaces the pipeline's preprocessing by raw numeric features and ordinal-encoded categoricals (declared via `categorical_features_indices`, Prior Labs discourages one-hot encoding and scaling). Serial (`preferred_n_jobs=1`, every worker would load the weights). The pickle holds the context, not the weights; after loading, the first prediction re-fits with `fit_mode="fit_with_cache"` (context encoded once, then tens of milliseconds per row). |

Symbolic regression runs in the separate manual CI job `QoR Symbolic Regression` (hours;
Julia depot cached on the runner in `LOCAL_QOR_JULIA_DEPOT`; the interpreter selected by
`LOCAL_QOR_PYTHON` must have a shared `libpython`, which PySR's embedded Julia loads), overall and per backend
(`--subset params.backend=hls`); the overall fit is stored as the model set `symbolic/`
(see below). The tabular transformer runs in the manual job `QoR Transformer`, stored as the
set `transformer/`: a single fit on ~6000 MVAU samples takes 3 to 9 minutes on one CPU core,
and its grid needs 80 fits per target. The regular
`QoR Model Fitting` job therefore skips both and needs neither torch nor PySR; all jobs use
the same cross-validation splits, so their `*_selection.csv` tables are comparable.

TabPFN runs in the manual job `QoR TabPFN`, the only QoR job on the cluster: a Slurm job with
one GPU (pipeline variables `QOR_GPU_SLURM_PARTITION`/`QOR_GPU_SLURM_GRES`, default one
NVIDIA A40; the job prints `nvidia-smi` and the resolved device). Inference cost grows with
the square of the context size, so the cross-validated grid over all targets takes a day on
CPUs but well under an hour on one GPU. The job leaves its models in its artifacts and the
follow-up job `QoR TabPFN Store` copies them into the set `tabpfn/` from a login node, because
the model store is read-only on the compute nodes. Builds never load that set, for two reasons: the TabPFN-3.5 weights are licensed by Prior Labs
for non-commercial research only (the TabPFN-2 weights are Apache-licensed with attribution),
and the pickles hold only the context rows, so predicting needs the checkpoint on every
machine that loads them. The weights are
never downloaded by CI: obtain the checkpoint `tabpfn-v3.5-20260909.safetensors` from Prior
Labs (their license flow) and copy it into the directory named by the pipeline variable
`TABPFN_MODEL_DIR` (default: a `tabpfn_models/` subdirectory of the microbenchmark database,
so it travels with the data); the job exports it as `TABPFN_MODEL_CACHE_DIR`, the tabpfn
package's own setting, and fails early if the file is missing. Locally, set
`TABPFN_MODEL_CACHE_DIR` and `pip install tabpfn` to run the same evaluation
(`--regressors TabPFNRegressor --no-store`) or the smoke tests in `tests/qor/test_tabpfn.py`
(skipped without the package or the weights).

**Model sets and the offline end2end evaluation.** Builds load the models of the base model
directory only (`FINN_QOR_MODEL_DIR`, the `v2/` subdirectory of the model store in CI), which
the `QoR Model Fitting` job fills with the best tree-based model per operator and target
under the store rule above. The advanced regressors live in their own subdirectories,
`transformer/`, `symbolic/` and `tabpfn/`, which their manual jobs overwrite with the latest
fit (`--model-dir ... --force`, no comparison), so each set is always one fit per operator
and target and never reaches a build. To compare them on real designs, every build writes
`qor_node_features.json` next to its estimate reports: the op_type, backend, operator and the
feature row of every hardware node, exactly as the models see it. The manual job
`QoR End2End Models` of a regression pipeline (on the cluster, where the TabPFN checkpoint is;
`QoR End2End Models Store` then copies the report to the benchmark data store from a login
node) loads all four sets, predicts the resources and power of every node from those rows and
compares them with the post-synthesis resources and the measured power, per node grouped by
operator (`node_errors_<RES>.md`) and per design (`results_table.md`, the same layout as the
build-time report), together with the provenance of every model (`model_sets.md`: regressor,
fit date, samples). It evaluates whatever the store holds when it is played, so play it after
the fitting jobs of interest; on a re-collection pipeline it evaluates older builds. The
automatic `QoR End2End Report` keeps showing what a build actually got from the base set.

Future work: a graph neural network over the whole dataflow graph (cross-layer effects,
shell overhead) needs graph-level ground truth beyond the handful of end2end builds and is
not part of the per-operator zoo.

## Growing the database: random sampling and the artifact exchange

**Sampling.** Instead of enumerating parameter grids, a config entry with `mode: sample` draws
`num_samples` configurations at random from the DUT's declarative parameter space
(`MicrobenchDUT.param_space()`, see `finn.benchmarking.param_space`), rejects invalid ones via
`validate()` and, with `skip_existing: true`, skips configurations that are already in the
database (`$FINN_MICROBENCHMARK_DATABASE`, key = the run's parameter set, shared with the
database deduplication in `finn.qor.params_key`). See `ci/cfg/microbenchmark_sample_*.yml`;
`space:` overrides individual dimensions, other keys fix parameters:

```yaml
- mode: sample
  dut: mvau
  num_samples: 200
  seed: 1234              # default: $SAMPLE_SEED, else the CI pipeline id
  skip_existing: true     # false | true (runs with status ok) | "all"
  space: {mw: {type: pow2, lo: 16, hi: 1024}, idt: {type: choice, values: [INT2, INT4]}}
  board: RFSoC2x2
```

The expansion is deterministic per seed; on the cluster the first SLURM array task publishes
its expansion in the exchange directory and the others follow it. `sampling_stats.json`
(build artifact) reports attempts and rejection reasons. Locally: `finn bench --sample mvau:20`.
In CI, launch the manual bench pipeline with `MANUAL_CFG_PATH=microbenchmark_sample_<dut>`;
`SAMPLE_COUNT` / `SAMPLE_SEED` override the config. Every push to `dev` runs
`microbenchmark_sample_all` with 20 samples per operator automatically (`Bench (Extended)`):
the seed is the pipeline id and existing configurations are skipped, so each run exercises
the flow end to end on new configurations and adds them to the database. The fixed grids
(`microbenchmark_basic`, `microbenchmark_da`, `microbenchmark_da_baseline`) are started by
hand with `MANUAL_CFG_PATH=<config name>`. Sampled runs are new by construction, so
the result collection does not require a reference experiment for them. Microbenchmarks
run without DVC experiment tracking altogether (`store_results_in_dvc_experiment: false` in
`sample_defaults()` and in `microbenchmark_basic.yml`): the database on the share is the
only input of the model fitting, the per-run experiments of the regression flow cost one
git commit per run plus a push of all of them, and the collection job skips the DVC pull,
the experiment fetch and the push for microbenchmark configs. Consequently there is no
`ci_known_good` reference comparison for microbenchmarks; the smoke config checks that
the flow builds and measures, the database tells whether the numbers moved. The
distributed-arithmetic grids are the exception in how they store results: they stay out of
the database (`store_results_in_dvc_data: false`) and keep their DVC experiments, which the
collector compares without enforcing anything (`collect.py --no-enforce-comparison`).
Microbenchmark samples also set `save_local_artifacts: on_failure`: a bench run normally copies
its complete build output and a zip of the FINN tmp dir into the local artifact directory of
the pipeline (about 180 files and 100 MB per microbenchmark run, nothing downstream reads
them); with this setting only failed runs leave that debugging material behind. The other
values are `always` (default for regression runs) and `never`.

**Artifact exchange.** Per-run artifacts (reports, `deploy.zip` bitstream packages) are
exchanged between the build (cluster), measurement (board) and collection runners through a
directory on the cluster fileshare instead of GitLab artifacts (`finn.benchmarking.exchange`,
stdlib only). Each job exports `FINN_BENCH_EXCHANGE_DIR` from its runner-specific project
variable (`OTUS_EXCHANGE_DIR`, `BOARD_EXCHANGE_DIR`, `LOCAL_EXCHANGE_DIR`); the build job also
reads the database via `OTUS_BENCHMARK_DIR_STORE`. Layout:

```
<exchange>/CI_<pipeline id>/CREATED
    build_artifacts[_followup]/runs_output/run_<id>/{reports/, deploy.zip, DONE}, TASK_<k>_DONE
    measurement_artifacts[_followup]/runs_output/run_<id>/{reports/, DONE}
```

`DONE` markers signal completed runs; GitLab artifacts only carry configs, summaries and
`run_index.json`. If the variable is unset, everything falls back to `build_artifacts/` in the
working directory as before. The `Exchange Cleanup` job deletes the pipeline's bitstreams
(unless `KEEP_EXCHANGE_DEPLOY=1`) once the measurement jobs have passed, so a failed or
cancelled `Measurement` can still be retried on them, and pipeline directories older than
`EXCHANGE_RETENTION_DAYS` (default 14). Prerequisite on the share: the exchange root must be
writable from all three runners.
`ci/exchange_cleanup.py --dry-run` previews what would be removed.

**Re-collecting.** `Result Collection` can be re-run on the exchange directory of an earlier
bench child pipeline without repeating its builds and measurements: start a manual pipeline
with the same `MANUAL_CFG_PATH` and `COLLECT_PIPELINE_ID=<id>` (the number of the `CI_<id>`
directory, i.e. the bench *child* pipeline). `FINN Build` and `Measurement` are skipped,
the collector reads `CI_<id>` (`FINN_BENCH_EXCHANGE_PIPELINE`) and the database file records
the builds' pipeline id and commit (from the runs' `DONE` markers) plus `collected_by`
(regression configs, which do track experiments, name them `CI_<id>_<run>` so a
re-collection overwrites the first attempt).
The QoR fitting follows as usual. Use it after fixing a collector crash or when a metric
is added to the collector.

## Adding an operator

1. Add an `OperatorFeatureSpec` in `features.py` (feature columns, derived columns via the
   pure helpers, `irrelevant_param_cols` for loop bounds, `dut_info_keys`) and register it in
   `SPECS`.
2. Register the node feature extractor in the analysis module with
   `@register_node_features("<name>")`; it must produce exactly the spec's columns from the
   node attributes (use the same helpers as the spec).
3. Add a `MicrobenchDUT` subclass in `finn.benchmarking.dut.<name>` (`NAME` == spec name ==
   `dut` config parameter == database subfolder) and register it in `MICROBENCH_DUTS`.
4. Add a case to `tests/qor/test_node_features.py`; the parity test asserts that database
   and node features agree for the generated model.
5. Add a smoke configuration to `ci/cfg/microbenchmark_basic.yml`.

## Local usage

```bash
# Fit models (reduced grid for a quick check) and inspect the selection results
FINN_MICROBENCHMARK_DATABASE=/path/to/db FINN_QOR_MODEL_DIR=/path/to/models \
    python ci/qor/fit_estimators.py --quick --output-dir qor_fit_artifacts

# Use the models in a build
FINN_QOR_MODEL_DIR=/path/to/models finn build my_config.yaml my_model.onnx

# Evaluate a benchmark pipeline's artifacts
python ci/qor/end2end_report.py --artifacts-dir /path/with/build_artifacts --output-dir qor_e2e

# Run the (synthesis-free) tests
finn test --batch --variant custom --args "tests/qor"
```
