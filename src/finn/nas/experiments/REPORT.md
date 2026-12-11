# NAS experiment report: figures and tables

`finn nas report` turns the outputs of the experiment drivers (`finn nas sample`, `finn nas
search`, `finn nas groundtruth`, `finn nas train-fronts`) into the figures and markdown tables
of the write-up, and `finn nas aggregate` does the same across the pipelines of several seeds
and tasks. Both only read the experiment directories, need nothing but matplotlib, and can be
run while an experiment is still going: a running experiment is rendered on its partial
records (the summary is recomputed from the records whenever `summary.json` is missing or
behind them), and a finished run is refreshed by re-running the command.

```bash
finn nas report runs/report --sampling runs/sampling \
    --search runs/search_graded_synflow --search runs/search_binary_synflow \
    --search runs/search_discard_synflow --search runs/search_random_synflow \
    --groundtruth runs/groundtruth \
    --fronts runs/train_fronts \
    --train-fidelity runs/groundtruth_e3 --train-fidelity runs/groundtruth_e10 \
    --train-fidelity runs/groundtruth_e100

finn nas aggregate runs/aggregate --result seed0=results/p1 --result seed1=results/p2
```

Any subset of `--sampling`, `--search` (repeatable), `--groundtruth`, `--fronts`,
`--train-fidelity` (two or more) and the older pair `--outcome-random`/`--outcome-front` is
rendered. The sampling run doubles as the baseline of the search figures (feasibility rate,
cumulative feasible candidates, background points of the Pareto plot). The tables are printed
and all files are written into `OUTPUT_DIR`; `summary.md` concatenates the tables of the
rendered reports. Options that apply to several sections:

| option | effect |
|---|---|
| `--cost-model NAME` | resource axes (normalized hypervolume, outcome per arm) use the totals of `result.estimates[NAME]` instead of each record's own `resources_total`, so fronts found under one cost model are re-read under another; a candidate without that estimate keeps its own and is counted in the note under the table |
| `--rescore DIR` | output of `finn nas rescore` (`rescored_<cost model>.jsonl`): its totals are available to `--cost-model` in the outcome per arm |
| `--reference-lut N` | upper LUT bound of the normalized hypervolume and reference of the outcome hypervolume; default: the explicit `resource_budget` recorded in the run configurations, else the largest candidate (the note under each table says which) |
| `--normalization FILE` | `normalization.json` written by `finn nas aggregate`: fixes the bounds of the normalized hypervolume, so the single-run reports of several seeds are comparable |
| `--lut-budgets 1000,2000,...`, `--floor-lut N` | LUT budgets of the outcome per arm (default 1k/2k/5k/10k/20k/50k) and the lower end of its log-scaled hypervolume (default 100) |

Python API (`finn.nas.experiments.report`): `render_sampling(dir, out)`,
`render_search(dirs, out, baseline=None, normalization=None, reference_lut=None,
cost_model=None)`, `render_groundtruth(dir, out)`, `render_outcome(random_dir, front_dir, out)`
and `render_all(out, sampling=..., search=[...], groundtruth=..., outcome=(random, front),
fronts=..., fidelity=[...], ...)`; `report_fronts.render_fronts`,
`train_fidelity.render_fidelity` and `aggregate.render_aggregate` for the newer sections.
Each returns the list of written files. The individual `fig_*` functions, the loaders
(`load_sampling`, `load_groundtruth`, `report_search.load_search`,
`report_fronts.load_front_training`, `aggregate.load_result`) and the metrics
(`finn.nas.experiments.metrics`) are importable for custom figures.

## Files

Every figure is written as `<name>.pdf` (vector) and `<name>.png` (200 dpi). Sizes are
single-column (3.4 in wide) unless the figure has two panels (7 in).

### Sampling (`--sampling`)

| file | content |
|---|---|
| `sampling_failure_histogram` | oracle verdict of the samples: feasible plus one bar per failure category, counts and percentages of all samples at the bar ends |
| `sampling_failure_op_types` | the twelve op types blamed most often, stacked by failure category |
| `sampling_feasibility_vs_size` | feasibility rate per node-count bin (width 4) and per `log10(parameters)` bin (width 0.5), the number of samples per bin above each bar |
| `sampling_estimates_lut_fps` | feasible samples: estimated LUTs (log) vs. estimated throughput (log), color = `log10(parameters)` |
| `sampling_estimates_bram_lut` | feasible samples: estimated BRAM (18K blocks) vs. LUTs (log) |
| `sampling_proxy_availability` | fraction of the feasible candidates with a finite score per zero-cost proxy (a proxy counts as missing when it is in `proxies.errors` or its score is not finite) |
| `sampling_summary.md` | headline numbers (count, feasible, rate, mean seconds, mean nodes, median LUTs and fps of the feasible samples), the failure categories with their share of the samples and of the failures, the five most blamed op types |

### Search (`--search`, one directory per variant)

A variant (arm) is named after its directory (`search_` stripped); `config.json` provides the
algorithm, feasibility handling and violation kind for the legend label. The standard arms
have a pinned color and marker, so a figure with any subset of them keeps the same encoding;
further arms take the next free slots:

| arm | color, marker | older directory name with the same encoding |
|---|---|---|
| `graded_synflow` | blue circle | `nsga2_graded` |
| `binary_synflow` | orange square | `nsga2_binary` |
| `discard_synflow` | aqua triangle (up) | `nsga2_discard` |
| `random_synflow` | yellow diamond | `random` |
| `graded_params` | magenta triangle (down) | |
| `graded_train3` | green plus | |
| `graded_synflow_emp` | violet cross | |
| `graded_train3_emp` | red star | |

The random feasible candidates of the outcome comparison (`baseline`) are muted gray circles.

| file | content |
|---|---|
| `search_feasibility_per_generation` | feasibility rate per generation, one line per variant, the sampling rate as a dashed reference: the key figure (does feedback let the search learn the constraints?) |
| `search_cumulative_feasible` | distinct feasible genotypes vs. trials spent (duplicates and failures included); the sampling run as a dashed reference |
| `search_hypervolume` | [normalized hypervolume](#normalized-hypervolume) (quality x LUT) of the feasible trials up to each generation; one panel per quality signal, since hypervolumes of different signals are not comparable |
| `search_pareto_fronts` | the final Pareto fronts (entries of `pareto_front` with a real quality value) as estimated LUTs (log) vs. quality, the feasible baseline samples as faint background points; the plane is that of the quality signal most variants optimize, fronts of variants with another objective are projected onto it by looking the value up in their records |
| `search_violation_per_generation` | mean constraint violation per generation of the `constraint` variants (all variants if none uses constraints); only the graded violation says more than the feasibility rate |
| `search_summary.md` | per variant: quality signal, feasible/trials, rate, generations, rate of the last generation, Pareto front size, final normalized hypervolume (quality x LUT, and with BRAM as third objective), distinct feasible genotypes, duplicates, oracle CPU hours and in-loop training GPU hours; plus a baseline row and the bounds of the normalization |

Compute columns: `oracle_cpu_seconds` and `train_seconds` of the search summary when the run
recorded them; otherwise the evaluation seconds of the non-duplicate trials (every evaluation
runs in one single-threaded worker) and the seconds of the recorded in-loop trainings.

Notes: generations of a `discard` run are longer than the population size (a generation
lasts until `population_size` feasible candidates were found), so its per-generation lines
have fewer points and are ahead of the others at equal generation. Trials with sentinel values
(`|value| >= 1e8`) never appear in the Pareto plot or in a hypervolume. The hypervolume axis
is autoscaled rather than anchored at zero because the first feasible generation already
covers most of the volume; the figure compares the progress of the variants.

#### Normalized hypervolume

The hypervolume in a search's `summary.json` is computed on raw objective values with a
reference point of that run (for synflow x LUT it spans 1e15 to 1e18) and stays there for
reference only. The reports compute their own from the records (`metrics.py`,
`report_search.normalized_hypervolume`):

- quality: for a proxy objective and for `params` the log10 of the positive score, mapped to
  [0, 1] between the smallest and the largest value of all runs in the report (per quality
  signal); for `train:<epochs>` the validation accuracy itself;
- LUT: log10, from the smallest feasible candidate of all runs to the reference (see
  `--reference-lut`); BRAM: log10(1 + BRAM) from 0 to the BRAM budget or the largest value;
- every objective is turned into a loss (0 ideal, 1 nadir); the hypervolume is measured
  against the nadir (1, 1), so 1 means the whole box. Feasible trials only; trials with a
  missing, sentinel or non-positive quality value contribute nothing, as do trials beyond the
  reference.

The curve and the first table column are the 2-D hypervolume (quality, LUT), the second
column adds BRAM as third objective (exact, by slicing). Numbers are comparable between runs
that share the bounds: the arms of one report, or everything rendered with the same
`--normalization` file. Arms with different quality signals are never comparable by
hypervolume; compare them by the outcome after training.

### Ground truth (`--groundtruth`)

| file | content |
|---|---|
| `groundtruth_correlations` | Spearman and Kendall correlation of every proxy (and the size statistics `params`, `estimated_lut`) with the best validation accuracy, sorted, `n` per proxy at the right |
| `groundtruth_proxy_scatter` | the three proxies with the largest absolute Spearman correlation and the parameter count against the best validation accuracy (log or symlog x-axis when the values span decades) |
| `groundtruth_accuracy` | histogram of the best validation accuracies (5 % bins) and accuracy vs. estimated LUTs |
| `groundtruth_summary.md` | trained/usable counts, median accuracy and the correlation table (proxy, n, Spearman, p, Kendall, p) sorted by absolute Spearman correlation |

Rows whose training raised an error are excluded (as in the driver). With fewer than three
usable rows no correlation exists; the figures then show placeholders.

### Outcome (`--outcome-random DIR --outcome-front DIR`)

The two-series form of the outcome comparison (one front, no stages; superseded by `--fronts`
for new studies). Does the search's Pareto front reach better trained accuracy per LUT than
random feasible candidates? Both inputs are `finn nas groundtruth` directories: the trained feasible
candidates of the sampling run ("random feasible") and the trained Pareto front of a search
run ("search Pareto front"). Rows with a training error are excluded.

| file | content |
|---|---|
| `outcome_accuracy_vs_lut` | left: best validation accuracy vs. estimated LUTs (log), right: vs. estimated throughput (log); both series as points plus their upper envelope as a step line (the best accuracy reachable with at most *x* LUTs resp. at least *x* frames/s). Random candidates take the muted color of the background samples, the front a series color no variant is pinned to |
| `outcome_summary.md` | per series: n, median and maximum accuracy, median LUTs, the envelope accuracy within 1k/2k/5k/10k LUTs, and the hypervolume of (accuracy, LUTs) with the reference point (0 %, largest LUT count of both series), raw (percent points x LUTs) and normalized by 100 % x reference LUTs |

### Outcome per arm (`--fronts DIR`)

The generalization of the outcome comparison to any number of arms and training stages; the
input is the output of `finn nas train-fronts` ([README.md](README.md#post-search-training-of-the-fronts)).
`--search` and `--sampling` provide the compute spent per arm (without them the runs recorded
by the driver are used where they still exist).

| file | content |
|---|---|
| `fronts_outcome_stage<k>` | per stage: best validation accuracy vs. estimated LUTs (log) and vs. estimated throughput, one series per arm as points plus its upper envelope as a step line |
| `fronts_outcome_summary.md` | per stage and arm: n, median and maximum accuracy, median LUTs, the best accuracy within each LUT budget, two hypervolumes, and the compute: oracle CPU hours and in-loop training GPU hours of the search, hours of post-search training |
| `fronts_outcome.json` | the numbers behind the table |

A candidate counts for every arm whose front it is on (membership from `candidates.jsonl`).
`HV` is the area under the accuracy-vs-LUT envelope up to the reference LUT count as a share
of 100 % x reference; `HV (log LUT)` is the same on a log10 LUT axis from `--floor-lut` to the
reference, which weighs every decade of cost equally instead of the largest networks.
Candidates above the reference contribute nothing. Post-search training hours are cumulative
over the stages (a stage-2 row includes stage 1), count a shared candidate for each of its
arms and include failed trainings; results taken over from a search's in-loop training count
as that search's training time. The arms are thereby compared as accuracy gained per compute
spent.

### Training fidelity (`--train-fidelity DIR`, two or more)

Does the ranking after a short training agree with the ranking after a long one? The inputs
are training directories of the same candidates with different epoch budgets: `finn nas
groundtruth` runs of one sampling run with the same `--seed`, `--selection` and `--count`
(the selection depends on the records, the count and the mode only, never on `--epochs`), or
stage directories of a front training. The epoch budget of a directory is read from its
`config.json`; candidates are matched by hash and every pair of runs is compared on the
candidates both trained without error.

| file | content |
|---|---|
| `train_fidelity_correlation_matrix` | Spearman correlation of the best validation accuracy between all epoch budgets as a heat map |
| `train_fidelity_accuracy_scatter` | accuracy after each shorter training against the accuracy after the longest |
| `train_fidelity_signals` | Spearman correlation of every cheaper signal (shorter trainings, zero-cost proxies, size statistics) with the longest training |
| `train_fidelity_summary.md` | the runs, the Spearman and the Kendall matrix, and per signal against the longest training: n, both correlations and the top-k overlap (how many of the best k by the signal are among the best k by the long training, k = 5, 10, 20) |
| `train_fidelity_summary.json` | the numbers |

The proxies are those recorded with the longest training and their correlations are the ones
of its ground-truth report. A proxy that correlates negatively is read in that direction for
the top-k overlap.

### Aggregate over seeds (`finn nas aggregate OUTPUT_DIR --result NAME=DIR ...`)

Every `--result` is the result directory of one pipeline (one task and seed): `sampling/`,
`search_<arm>/`, `groundtruth/` and a `train-fronts` output (any sub-directory with its
`config.json`); a result of the first studies with `groundtruth/` and `groundtruth_front/` is
read as one training stage. Results are grouped by task (`space.task` of the run
configurations, `cifar10` when absent) and arm. The older directory names are translated for
grouping (`nsga2_graded` with a synflow objective is `graded_synflow`). Records are read
without their per-node content, so dozens of runs fit in memory. The totals of a `rescore/`
sub-directory (`finn nas rescore`) are added to the records as further cost models for
`--cost-model`. Options: `--cost-model`,
`--reference-lut`, `--lut-budgets`, `--floor-lut` as above and `--band minmax|iqr`.

| file | content |
|---|---|
| `aggregate_<task>_feasibility_per_generation` | feasibility rate per generation: per arm the median over the seeds and a band (range or quartiles); the sampling rate as reference (median dashed, range shaded) |
| `aggregate_<task>_cumulative_feasible` | distinct feasible candidates vs. trials, same aggregation |
| `aggregate_<task>_hypervolume` | [normalized hypervolume](#normalized-hypervolume) per generation, median and band, one panel per quality signal; the bounds are fixed per task over all aggregated runs |
| `aggregate_<task>_attainment` | empirical attainment surfaces of the final fronts in the LUT/quality plane, one panel per quality signal: per arm the median surface over the band between the worst and the best |
| `aggregate_<task>_outcome_<stage>` | per training stage: attainment of trained accuracy vs. LUTs per arm (median envelope over the seeds, band between worst and best) |
| `aggregate_summary.md` | per task: search table (per arm median [min, max] over the seeds of feasibility rate, rate of the last generation, distinct feasible, front size, both normalized hypervolumes, oracle CPU hours, in-loop training GPU hours), one outcome table per training stage (n, median/max accuracy, best accuracy within the LUT budgets, both outcome hypervolumes, post-search training hours) and the proxy correlations of the `groundtruth/` runs (median and range of Spearman and Kendall per proxy) |
| `aggregate_summary.json` | every number behind the tables and curves, per seed |
| `normalization.json` | the bounds per task, for `finn nas report --normalization` |

Curves of several seeds are cut to their common length (search runs can differ in their
number of generations), so every point is a statistic over all seeds. The attainment
surfaces are the standard grid-based empirical attainment function of two objectives
(`metrics.attainment_surface`): at every cost that occurs in any seed, the k-th best of the
seeds' best qualities within that cost; k = 1 is the best surface (the front of the union),
k = n the worst (what every seed reached), and the median is k = ceil(n / 2), i.e. reached by
at least half of the seeds (with two seeds it equals the best). With a handful of seeds these
are descriptive statistics, not significance tests.

## Design

- One palette for every figure (the categorical series order blue, orange, aqua, yellow,
  magenta, green, violet, red; a one-hue blue ramp for magnitudes), identity never rests on
  color alone (markers per variant, direct labels on bars, legends underneath the axes so they
  never cover data), hairline grid and axes, 8 pt text. Bands over seeds are translucent fills
  in the color of their arm.
- Figures are built as `matplotlib.figure.Figure` objects, never through `pyplot`, so
  rendering has no global state and the tests need no backend configuration.
- Records files are read line by line and a line that does not parse (the last line of a
  running experiment, caught mid-write) is skipped.
- Directories with zero feasible candidates (or no records at all) render every file; the
  affected axes carry a placeholder text.
- Records written before a field existed (cost models, in-loop training, tasks, the recorded
  compute) are read with the documented fallbacks.

## Tests

`tests/nas/test_report.py` (`util`) builds small synthetic sampling, search and ground-truth
directories in `tmp_path` with the documented record formats and checks that every figure and
table is produced and that the headline numbers in the tables are right, including the
zero-feasible and empty-directory cases, the summary recomputation when `summary.json` is
missing or stale, the normalized hypervolume on a hand-checkable run and the pinned styles.
`tests/nas/test_metrics.py` covers the normalization, the unit-box hypervolumes (against a
cell count) and the attainment surfaces on hand-made point sets, `test_report_fronts.py` the
outcome per arm, `test_train_fidelity.py` the fidelity statistics and `test_aggregate.py` the
aggregation over two synthetic seeds and two tasks. The real experiment directories are not
needed.
