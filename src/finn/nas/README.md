# FINN+ in the loop for NAS

`finn.nas` lets a neural architecture search (NAS) use FINN+ as a fast oracle: for each
candidate network it answers *"is this FINN-compatible?"* with a machine-readable reason and
returns the analytical resource, cycle and throughput estimates of the folded dataflow
accelerator. Only the cheap graph-transformation part of the build flow is executed (up to
`step_minimize_bit_width` plus the estimate analyses); no Vivado/HLS is involved.

```python
from finn.nas import FinnOracle, FoldingSpec, OracleConfig

oracle = FinnOracle(
    OracleConfig(
        board="Pynq-Z1",                       # or fpga_part="xc7z020clg400-1"
        synth_clk_period_ns=10.0,
        folding=FoldingSpec(target_fps=3000),  # SetFolding towards this throughput
        cache_path="oracle_cache.sqlite",      # memoize by architecture hash
        isolation="process",                   # spawn + timeout per candidate
        timeout_s=300,
    )
)
res = oracle.evaluate(brevitas_module, input_shape=(1, 3, 32, 32))
if res.feasible:
    print(res.resources_total, res.est_fps, res.device_fit)
else:
    print(res.failure_category, res.failure_stage, res.failure_op_type, res.failure_message)
```

## Command line

`finn nas eval` runs the oracle on an exported (Q)ONNX model inside the regular FINN+ CLI
environment:

```bash
finn nas eval model.onnx --board Pynq-Z1 --target-fps 3000 -o result.json
finn nas eval model.onnx --fpga-part xc7z020clg400-1 --folding-config folding.json --strict-codegen
```

`finn nas sample OUTPUT_DIR -n 1000 --board Pynq-Z1 --target-fps 100 --data-root ../datasets/cifar10`
draws random networks from the search space and evaluates them in parallel worker processes
(oracle verdict, estimates and zero-cost proxies per network, written as JSON lines; re-running
with a larger count extends the run). A candidate has `--eval-timeout` seconds inside its
worker; one that does not react to that limit (it hangs in native code) has its worker killed
by the parent `--eval-grace` seconds later and is recorded as a `TIMEOUT`, and one whose worker
dies is evaluated once more (see the
[experiments README](experiments/README.md#time-limits-and-lost-workers)).

`finn nas eval` prints a summary (compatibility, failure reason, resource table, throughput and
latency estimates) and optionally writes the complete `EvalResult` as JSON (`-o`). Exactly one of
`--target-fps` and `--folding-config` is required, as is one of `--board` and `--fpga-part`.
`--timeout SECONDS` evaluates in a separate, killable worker process. The exit code is 0 for a
compatible model, 1 for an incompatible one and 3 if the evaluation itself failed (timeout,
misconfiguration, internal error), so the command can gate scripts.

Experiment scripts that use the Python API should also be started through the CLI
(`finn run script.py`), so that the environment and external dependencies are set up.

`finn nas export RUN_DIR OUTPUT_DIR` turns the candidates of a sampling or search run (the Pareto
front, or feasible samples) into QONNX models plus a `finn bench` config that builds them with
the oracle's flow through to synthesis, and `finn nas report` renders the figures; see the
[experiments README](experiments/README.md).

### Running the experiments on the CI

A complete study on one (task, seed) (snapshot of the QoR model sets, sampling baseline, one
search per selected arm of `ci/nas/arms.json`, export of the fronts, trainings and re-scoring
on GPU nodes, report) runs on the cluster as the `NAS (Manual)` child pipeline of the GitLab
CI: trigger a pipeline with `NAS_CFG=<search space config in ci/nas/>` and
`NAS_ARMS=<arm names>`. Set-up, knobs, arms, jobs and how to synthesize the exported fronts are
described in [ci/nas/README.md](../../../ci/nas/README.md).

## Result (`EvalResult`)

| Field | Meaning |
|---|---|
| `feasible` | all cheap build steps succeeded and the configured checks passed |
| `failure_category` | one of `FailureCategory` (see `result.py`); coarse on purpose so a search can learn from it |
| `failure_stage`, `failure_node`, `failure_op_type`, `failure_message` | where/what failed |
| `resources_total`, `resources_per_node` | `LUT`, `BRAM_18K`, `URAM`, `DSP` from `res_estimation` (no analytical `FF` model exists) |
| `cycles_per_node`, `max_cycles`, `critical_path_cycles`, `est_fps`, `est_latency_ns` | from `exp_cycles_per_layer` / `dataflow_performance` |
| `device_fit` | `total / (board capacity * max_utilization)` per resource, if `board` is known to `finn.util.platforms` |
| `folding` | PE/SIMD/ram_style/... per node as chosen by the folding policy |
| `throughput_target_missed`, `unmapped_boundary_nodes`, `warnings`, `timings_s` | diagnostics |

Results of category `TIMEOUT`, `INTERNAL_ERROR` and `CONFIG_ERROR` are never cached.

## Cost models, budget, throughput

- **Cost models** (`finn.nas.cost`): every candidate is estimated with FINN's analytical models
  and with each empirical QoR model set listed in `OracleConfig.qor_model_dirs` (name ->
  directory of fitted `finn.qor` estimators; `--qor-model-dir NAME=DIR`). All of them are stored
  in `EvalResult.estimates` (`{cost model: {"total": ..., "per_node": ...}}`); the one named by
  `OracleConfig.cost_model` (`--cost-model`, default `analytical`) provides `resources_total`,
  i.e. what a search optimizes and what the budget is checked against. `node_features` holds
  the QoR feature row of every hardware node (the layout of a build's
  `qor_node_features.json`), so a recorded candidate can be re-scored with any model set later.
  The entry of an empirical cost model also lists where the analytical fallback applied
  (`fallback`: node -> resource types the model did not serve: no model, uncovered variant or
  an unseen categorical value).
- **Composite cost models** (`OracleConfig.cost_composites`, `CompositeCost`): several model
  sets with one choice per (operator, resource),
  `--qor-model-dir NAME=POLICY:SET[,SET...]` where every `SET` is the name of another
  `--qor-model-dir` or `MEMBER=DIR` (a set used inside the composite only). `best` takes the
  model with the best recorded cross-validation score (`cv_score` of the sidecars; only
  scores of the same scoring are compared, models without one rank last in the listed order)
  and fails if that model cannot be loaded; `best_fast` does the same among the models that
  can run in a worker: it passes over the sets of its exclusion list (default `tabpfn`, a
  third `:`-separated part replaces it), models whose runtime dependencies are missing
  (`QoREstimator.check_runtime`) and, with `max_predict_ms`, models whose sidecar records a
  slower single prediction. The scores were measured on the database of the day each set was
  fitted, so they are comparable only as far as the fit dates and sample counts are.
  A fourth part assigns single resource types to sets (`CompositeCost.sources`):
  `RESOURCE=SET[+SET...][,RESOURCE=...]` with the resource types `LUT`, `DSP`, `BRAM_18K` and
  `URAM` and `analytical` for the analytical model. The policy then chooses among the named
  sets only, and a set named there is used although the exclusion list has it. For example
  `mix=best:tabpfn=$MODELS/tabpfn::LUT=tabpfn,BRAM_18K=analytical` takes the LUTs from the
  TabPFN set and the BRAMs from the analytical model (the third part is empty: nothing
  excluded).

  ```bash
  finn nas sample runs/sampling --fpga-part xczu28dr-ffvg1517-2-e --clk-period-ns 5 --target-fps 1000 \
      --qor-model-dir trees=$MODELS/trees --qor-model-dir transformer=$MODELS/transformer \
      --qor-model-dir fast=best_fast:trees,transformer,symbolic=$MODELS/symbolic --cost-model fast
  ```
- **Provenance**: `finn.nas.cost.cost_model_provenance(oracle_config)` tells for every cost
  model which set, regressor, fit date, sample count and score serves each (operator,
  resource), whether the model loads here, the content hash of every set directory and the
  snapshot it belongs to. The sampling and search drivers store it as `cost_models` in the
  run's `config.json`.
- **Model snapshots** (`finn.nas.snapshot`): the model store is overwritten by every fit.
  `finn nas snapshot-models OUT --set NAME=DIR [--set ...]` copies the model files (pickles
  and sidecars only) into `OUT/<NAME>/` and writes `OUT/snapshot.json` with a content hash per
  set and overall, the file list and the provenance of every model; it needs none of the
  models' dependencies. Running it again verifies the existing snapshot instead of copying
  (and reports sets whose source has changed since). Point `--qor-model-dir` at
  `OUT/<NAME>` and the run's `cost_models` record names the snapshot hash.
- **Offline re-scoring, comparison, coverage** (`finn nas rescore`) and **fidelity against
  synthesis** (`finn nas fidelity`): see
  [experiments/README.md](experiments/README.md#cost-model-studies).
- **Budget**: `OracleConfig.resource_budget` (`--resource-budget LUT=20000,BRAM_18K=50`) is an
  explicit budget for the listed resources; without it the budget is the capacity of the
  configured board times `max_utilization`. `device_fit` is the share of the budget used.
- **Throughput**: `FoldingSpec.target_fps` is a minimum on the estimated frame rate
  (`max_cycles <= target_cycles`). With `require_target_met` a miss is infeasible
  (`THROUGHPUT_TARGET_MISSED`); a faster folding is neither rejected nor rewarded.
  `OracleConfig.throughput_sweep` (`--throughput-sweep 100,10000`) folds and estimates every
  candidate for further targets as extra data (`EvalResult.throughput_sweep`); the verdict and
  `resources_total` always belong to the configured target.
- **Tasks** (`finn.nas.tasks`): a search space names its task (`SpaceConfig.task`); the task
  provides the dataset loader and training defaults to all experiment drivers. Registered:
  `cifar10` and `radioml` (see [RadioML](#radioml-task)).
- **Quality signal of a search** (`SearchConfig.quality`, `--quality`): `proxy:<measure>`,
  `params` or `train:<epochs>` behind the `quality` objective (older name: `proxy`). With
  `train:<epochs>` the search trains every feasible candidate for a few epochs on
  `--train-device` and optimizes its validation accuracy; the summary of a search reports the
  compute it spent (`cost`: oracle CPU seconds, training seconds, wall time). See the
  [experiments README](experiments/README.md).

## RadioML task

`radioml` is modulation classification on RadioML 2018.01A (24 classes, I/Q frames of 1024
samples), comparable to FINN's VGG-10 reference. Its networks are one-dimensional: the input
is `(2, 1, 1024)` and all windows are `(1, k)` (see the
[space README](space/README.md#one-dimensional-tasks-sequences)). The search space is
`ci/nas/radioml.json`, the seed `seed_genotypes("radioml")["vgg10_like"]`.

```bash
ORACLE="--fpga-part xczu28dr-ffvg1517-2-e --clk-period-ns 5 --target-fps 3000"
finn nas sample runs/radioml --count 1000 $ORACLE --space-config ci/nas/radioml.json \
    --data-root ../datasets/radioml --workers 8
finn nas groundtruth runs/radioml runs/radioml_gt --data-root ../datasets/radioml --device cuda
```

- **Data** (`finn.nas.data.load_radioml`): `--data-root` is the HDF5 file or a directory
  containing `data.hdf5` or `GOLD_XYZ_OSC.0001_1024.hdf5`. Used is a fixed, seeded, stratified
  subset: per (modulation, SNR) cell with SNR >= 0 dB (16 levels) 256 training, 64 validation
  and 64 test frames, disjoint, i.e. 98,304 / 24,576 / 24,576 frames stored as
  `(N, 2, 1, 1024)` float tensors (0.8 + 0.2 + 0.2 GB on the device). Sizes, SNR threshold and
  seed are parameters of the loader. Assembling the subset reads 384 cells of the 20 GB file
  once; it is then cached as one tensor file in `$FINN_NAS_DATA_CACHE` (default: the system's
  temporary directory; the dataset directory may be read-only), named after the subset
  parameters and the size and modification time of the source file. Needs `h5py` (extra `nas`).
- **Input**: the frame scaled by 1/2 and clipped to the Q1.7 range `[-1, 127/128]` of the
  candidates' input quantizer (the VGG-10 reference quantizes `[-2, 2]` to 8 bits); no
  augmentation. The proxy and calibration minibatch is drawn from the training subset.
- **Training defaults**: batch size 1024, no augmentation, otherwise the shared recipe
  (`TrainConfig`: AdamW, one-cycle, peak learning rate 2e-3).
- **Metrics**: `val_acc` is the accuracy on the whole validation subset (all SNRs >= 0 dB).
  A dataset may assign its validation and test samples to groups (`ImageDataset.val_group`,
  here the SNR level); `TrainResult.extra` then holds the accuracy per group of the final
  network: `val_acc_by_snr_db` (`{"0": ..., ..., "30": ...}`) and `val_acc_snr_db_30`, the
  accuracy at +30 dB that the VGG-10 reference reports (with `eval_test` also `test_acc_...`).
  `extra` is empty for datasets without groups and absent from older records.
- **Reference points** of the seed `vgg10_like` (analytical estimates, `xczu28dr-ffvg1517-2-e`,
  5 ns): 10.9k LUT / 43 BRAM at 1,000 frames/s, 19.4k / 60 at 3,000, 31.1k / 86 at 5,000 and
  54.7k / 140 at 10,000; the fastest folding `SetFolding` reaches is 16.3k frames/s (the SIMD
  of its 4-bit convolutions is capped by `mvau_wwidth_max`). With the default recipe it reaches
  57 % validation accuracy after 3 epochs and 68 % (72 % at +30 dB) after 10.

## How failures are classified

FINN+ signals incompatibility in different ways: typed node errors (`FINNUnsupportedOpError`
with the `unmapped_layer_report` of every unmapped node and its position, `FINNFoldingError`
with the folding violations), other `FINNUserError`s, plain `Exception`s with a known
message, bare `assert`s, or a logged warning. `classify.py` prefers the typed errors and maps
them:

| Signal | Category |
|---|---|
| export raised | `EXPORT_FAILED` |
| `step_qonnx_to_finn` / `step_tidy_up` / `step_streamline` raised | `FRONTEND_FAILED` |
| unmapped node between HW layers of an op with no HW conversion (`Sin`, `LeakyRelu`, `AveragePool`, ...), or "has no hw implementation variant" | `UNSUPPORTED_OP` |
| a `Quant`/`Trunc`/`MultiThreshold` that FINN did not convert (bit width above `max_multithreshold_bit_width`, unsupported signedness, ...), unquantized weights, or non-integer data (float ReLU, missing input quantizer) feeding a layer | `DATATYPE_UNSUPPORTED` |
| a float scale/shift that streamlining could not absorb (`ElementwiseMul`/`Add` with a float constant: unabsorbed BatchNorm, residual branches with different or non-unit scales) in front of an unmapped layer or on an interior HW node, or a leftover `Transpose`/`Reshape` between HW layers | `STREAMLINE_INCOMPLETE` |
| other unmapped-layer / multi-partition errors | `UNMAPPED_LAYER` |
| `SetFolding` raised, left an op type unhandled (`fail_on_unhandled_op`), the `folding_violations` analysis run right after folding reports a layer that cannot be implemented with its `PE`/`SIMD` (`check_folding`), or a HW layer rejects its folding later | `FOLDING_INFEASIBLE` |
| throughput target missed and `require_target_met` | `THROUGHPUT_TARGET_MISSED` |
| `strict_codegen` and `step_hw_codegen` raised an assertion or `FINNUserError` | `CODEGEN_ASSERT` |
| `device_fit` > 1 for any resource | `RESOURCE_BUDGET_EXCEEDED` |

When FINN lists several unmapped nodes, only those between HW layers are considered and the
most likely root cause among them is blamed: an unsupported op first, then an unconverted
quantizer, then the producer of non-integer data that starves a convertible layer (`MatMul`,
`Im2Col`, ...), then leftover streamlinable ops. The original FINN message is kept in
`failure_message` after the diagnosis.

Nodes at the graph boundary that FINN leaves to the host (position `start`/`end` in the
`unmapped_layer_report`) are listed in `unmapped_boundary_nodes`. Pure layout ops there (the NCHW -> NHWC `Transpose` in front of
every CNN) are harmless. Anything else means the estimates do not cover the whole network:
a `QuantLinear`/`QuantConv2d` without an input quantizer runs its *entire first layer* on the
host and the oracle would still report `feasible=True` if `boundary_unmapped_is_failure` were
off. It is therefore on by default: the boundary nodes are classified like interior ones
(missing input quantizer -> `DATATYPE_UNSUPPORTED`, float op -> `UNSUPPORTED_OP`). Set it to
False only when host-side pre/post-processing is intended.

Feasibility is weakly weight-dependent: a freshly initialized BatchNorm is a uniform scale
that streamlining moves like a scalar, so `conv -> BN -> conv` passes with untrained
statistics and fails with per-channel ones. Candidates should be evaluated with BatchNorm
statistics that look trained (see `randomize_batchnorm` in `finn.nas.evaluate`). Likewise,
Brevitas' statistics-initialized activation quantizers export a degenerate scale until the
network has run in train mode: `finn.nas.calibrate.calibrate` runs a few forward passes
without gradients, which `finn.nas.evaluate` does before every export.

### Streamlining

`OracleConfig.streamline` selects the streamlining of the frontend. The default `"plus"`
runs FINN+'s exhaustive `StreamlinePlus` (`finn.nas.streamline.step_streamline_plus`, the
builder's `step_streamline` with `StreamlinePlus` in place of `Streamline`), which also moves
scale factors past forks and joins and makes concat joins mappable; `"default"` is the
builder's own step. The stage is reported as `step_streamline` either way. Networks with
learned per-tensor scales at a fork or join are only mappable with `"plus"`.

### Strict code generation

Some constraints of the custom ops are only checked when HLS/RTL code is generated.
`strict_codegen=True` runs `step_hw_codegen` after the estimates to surface those as
`CODEGEN_ASSERT` with the offending node. The folding constraints of the matrix-vector unit are
not among them any more: `PE`/`SIMD` divisibility and the `SIMD >= MW / 1024` minimum of the HLS
implementation are part of the folding legality check that runs right after folding
(`FOLDING_INFEASIBLE`), and `SetFolding` never picks a SIMD below that minimum (it used to for
wide layers at low throughput targets, which made 11 of 26 "feasible" random candidates fail
their real build). Code generation only writes source files: it starts no Vivado/Vitis HLS process, needs
no licence and no external dependencies (the finn-hlslib path is merely written into the
generated Tcl script). It costs 10-20 ms for tiny networks and grows with the weight memory
that has to be written (about 0.4 s for a 2048x8 layer, 3 s for a 192-channel CNN). It is
recommended whenever `FoldingSpec(kind="fixed")` is used, since illegal `SIMD` values are not
caught by the estimate flow at all. It does not catch everything (e.g. `PE` of a pooling
layer not dividing the channel count passes).

## Broken candidate classes covered by the tests

`tests/nas/test_broken_candidates.py` evaluates one network per defect
(`tests/nas/broken_models.py`) and asserts the category, stage and blamed node:

| Defect | Category (stage) | Blamed node |
|---|---|---|
| `torch.sin`, `LeakyReLU` between layers | `UNSUPPORTED_OP` (partition) | the op |
| float `AvgPool2d` | `UNSUPPORTED_OP` (partition) | `AveragePool` |
| `nn.Upsample` (`Resize`) | `UNMAPPED_LAYER` (partition) | `Resize` |
| BatchNorm between two convs (trained statistics) | `STREAMLINE_INCOMPLETE` (partition) | `ElementwiseMul` (the BN) |
| residual add with different scales | `STREAMLINE_INCOMPLETE` (partition) | `ElementwiseMul` (branch scale) |
| residual add with equal, non-unit scales | `STREAMLINE_INCOMPLETE` (partition) | `ElementwiseMul` (scale at the fork) |
| float `nn.ReLU` | `DATATYPE_UNSUPPORTED` (partition) | `ElementwiseMax` (the ReLU) |
| float `nn.Linear` / `nn.Conv2d` | `DATATYPE_UNSUPPORTED` (partition) | the `MatMul` (unquantized weights) |
| 16-bit activation | `DATATYPE_UNSUPPORTED` (partition) | the `Quant` |
| 1-bit unsigned `QuantReLU` | `DATATYPE_UNSUPPORTED` (`step_convert_to_hw`) | the `MultiThreshold` |
| kernel larger than the input | `EXPORT_FAILED` (export) | - |
| grouped (non-depthwise) conv | `FRONTEND_FAILED` (`step_streamline`) | the `Conv` |
| no input quantizer, float op after the last layer | `DATATYPE_UNSUPPORTED` / `UNSUPPORTED_OP` (default); feasible with boundary nodes listed if `boundary_unmapped_is_failure=False` | the layer / the op |
| too wide for `board="Pynq-Z1"` | `RESOURCE_BUDGET_EXCEEDED` (estimate) | - |
| `SIMD` not dividing the layer width (fixed folding) | feasible without, `CODEGEN_ASSERT` with `strict_codegen` | the `MVAU_hls` |
| `PE` not dividing the layer height (fixed folding) | `FOLDING_INFEASIBLE` (`step_minimize_bit_width`) | the `MVAU_hls` |

Accepted although one might expect otherwise: two convs without an activation in between
(the second consumes the wide accumulator), overlapping `MaxPool2d(3, stride=2)`, a residual
add whose branches both have scale 1, and the untrained-BatchNorm case above.

## Package layout

- `oracle.py` – `FinnOracle.evaluate` / `evaluate_many`: export, hash, cache, dispatch, cleanup.
- `pipeline.py` – `run_pipeline`: the in-process step loop (`FRONTEND_STEPS`, i.e. the builder's
  estimate-only flow up to folding -> folding policy ->
  `step_minimize_bit_width` -> estimate analyses -> optional `step_hw_codegen`).
- `classify.py` – exception/warning -> `FailureCategory`, node and op type extraction.
- `folding.py` – `TargetFpsFolding` (FINN `SetFolding`) and `FixedFolding` (folding JSON).
- `worker.py` – spawn-isolated execution with timeout and stage heartbeat.
- `evaluate.py` / `pool.py` – `GenotypeEvaluator`: genotypes through the oracle (and the
  proxies) in a pool of worker processes whose per-candidate deadline the parent enforces.
- `hashing.py` / `cache.py` – structural hash of the exported QONNX graph; SQLite or
  JSON-directory cache.
- `export.py` – Brevitas `export_qonnx`; the only module importing torch (lazily).
- `cli.py` – summary printing and exit codes behind `finn nas eval` (the command itself is
  defined in `finn.interface.run_finn`).
- `logcapture.py` – collects FINN log warnings during an evaluation.
- `space/` – the grammar-based search space (genotypes, shape inference, sampling, mutation,
  crossover, seeds, Brevitas module construction); see its README.
- `zc/` – zero-cost proxies vendored from NASLib and adapted to Brevitas networks (see its
  README for provenance, per-measure notes and the default measure list).
- `search.py` – NSGA-II over genotypes on top of Optuna (sampler subclass, constrained dominance,
  Pareto/hypervolume helpers); `experiments/` – the drivers behind `finn nas sample|search|groundtruth`.
- `data.py` / `train.py` – CIFAR-10 and the RadioML subset as device tensors and a short QAT
  training loop with a robust default recipe, for proxy ground truth and for training selected
  candidates; `tasks.py` – the task registry.

Tests: `tests/nas/`, run from the repository root with
`finn test --batch --variant custom --args "$PWD/tests/nas"`. They do not run synthesis and
need no Xilinx tools beyond what the `finn` CLI itself requires to start.
