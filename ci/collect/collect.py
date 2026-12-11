"""Collect and log benchmark results to DVC."""

import argparse
import collect_fn
import json
import matplotlib.pyplot as plt
import os
import shutil
import subprocess
import sys
import time
import yaml
from collections.abc import Callable, Iterable
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from dvc.repo import Repo
from dvclive import Live
from pathlib import Path
from typing import Any, ClassVar, cast

# Metric selection/aggregation config, shipped next to this script
COLLECT_CFG_PATH = Path(__file__).resolve().parent / "collect.yaml"

from finn.benchmarking import exchange  # noqa: E402


def delete_dir_contents(directory: str | Path) -> None:
    """Delete all contents of a directory."""
    for entry in Path(directory).iterdir():
        try:
            if entry.is_file() or entry.is_symlink():
                entry.unlink()
            elif entry.is_dir():
                shutil.rmtree(entry)
        except Exception as e:  # noqa: PERF203  (one failure must not stop the cleanup)
            print(f"Failed to delete {entry}. Reason: {e}")


def artifact_reports_dir(kind, id, is_followup=False):
    """Reports directory of one run in the build or measurement artifacts (see
    finn.benchmarking.exchange for where these live)."""
    return exchange.run_dir(kind, id, is_followup) / "reports"


def retry(fn: Callable[[], Any], description: str, attempts: int = 4, base_delay: int = 10) -> Any:
    """Call fn() and retry with exponential backoff if it raises (transient network errors).

    Args:
        fn: Zero-argument callable to run.
        description: What fn does, used in the retry warning.
        attempts: Total number of attempts before the last exception is re-raised.
        base_delay: Delay in seconds before the first retry, doubled after each retry.

    Returns:
        The return value of the first successful fn() call.
    """
    delay = base_delay
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: PERF203
            if attempt >= attempts:
                raise
            print(
                f"WARNING: {description} failed (attempt {attempt}/{attempts}): {e}, "
                f"retrying in {delay}s"
            )
            time.sleep(delay)
            delay *= 2
    return None


def open_json_report(run_id: int, report_name: str, is_followup: bool = False) -> dict | None:
    """Open JSON report from build or measurement artifacts."""
    for kind in ("build", "measurement"):
        path = artifact_reports_dir(kind, run_id, is_followup) / report_name
        if path.is_file():
            with open(path, "r") as f:
                return json.load(f)
    return None


def classify_run(params: dict) -> str:
    """Classify a run as a standard build, a live FIFO-sizing build or its follow-up build, or
    a build with one of the model-based FIFO sizing strategies (abstract_sim, milp)."""
    if params.get("auto_fifo_strategy") in ("abstract_sim", "milp"):
        return "model_fifo"
    if params.get("auto_fifo_strategy") != "live_fifo":
        return "standard"
    # The follow-up build reuses the params of the live FIFO-sizing run with sizing disabled
    if params.get("auto_fifo_depths"):
        return "live_fifo"
    return "live_fifo_followup"


def generate_metric_plots(metric_reports: dict, file: str) -> None:
    """Render the comparison bar charts for all collected metric reports."""
    _bar_palette = ["steelblue", "orange", "green", "purple", "brown", "pink"]

    def _is_numeric_key(key: str) -> bool:
        """Return True if any report has a numeric (int/float) value for this key."""
        for report in metric_reports.values():
            result = report["metrics"].get(key)
            if result is None:
                continue
            for k in ("current", "compare"):
                v = result.get(k)
                if v is not None:
                    return isinstance(v, (int, float))
        return False

    all_plot_keys = sorted(
        {
            key
            for report in metric_reports.values()
            for key, result in report["metrics"].items()
            if result.get("plot", False)
        }
    )

    numeric_plot_keys = [k for k in all_plot_keys if _is_numeric_key(k)]
    table_plot_keys = [k for k in all_plot_keys if not _is_numeric_key(k)]

    has_table = bool(table_plot_keys)

    duts = sorted(metric_reports.keys())
    n_rows = len(duts)
    n_cols = len(numeric_plot_keys) + (1 if has_table else 0)

    if n_rows == 0 or n_cols == 0:
        return

    col_widths = [4] * len(numeric_plot_keys) + ([6] if has_table else [])
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(sum(col_widths), 4 * n_rows),
        squeeze=False,
        gridspec_kw={"width_ratios": col_widths},
    )

    for row_idx, dut in enumerate(duts):
        report = metric_reports[dut]
        meta = report.get("meta", {})
        bar_entries = [(k, f"{v[0]} ({v[1]}) \n {v[2]}") for k, v in meta.items()]

        for col_idx, key in enumerate(numeric_plot_keys):
            ax = axes[row_idx][col_idx]
            result = report["metrics"].get(key)

            ax.set_title(key, fontsize=8, fontweight="bold")

            if result is None:
                ax.axis("off")
                continue

            status = result.get("status", "ok")
            delta = result.get("delta")
            uncertainty = result.get("allowed_uncertainty")

            labels = [label for _, label in bar_entries]
            values = [result.get(k) for k, _ in bar_entries]
            bar_vals = [v if v is not None else 0 for v in values]
            bar_colors = [_bar_palette[i % len(_bar_palette)] for i in range(len(bar_entries))]
            bars = ax.bar(labels, bar_vals, color=bar_colors)
            ax.tick_params(axis="x", labelsize=7)

            for i, (internal_key, _) in enumerate(bar_entries):
                if internal_key == "current" and status == "not ok":
                    bars[i].set_color("red")

            for bar, val in zip(bars, values, strict=True):
                if val is not None:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val,
                        f"{val:.4f}".rstrip("0").rstrip("."),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                    )
                else:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        0,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="red",
                        style="italic",
                    )

            delta_str = f"Δ={delta:.1%}" if isinstance(delta, float) else "Δ=N/A"
            unc_str = f" (±{uncertainty:.1%})" if uncertainty is not None else ""
            ax.set_xlabel(f"{delta_str}{unc_str}", fontsize=8)
            ax.set_ylabel(dut, fontsize=8)
            ax.grid(axis="y", alpha=0.3)

            valid_vals = [v for v in values if v is not None]
            if valid_vals and max(abs(v) for v in valid_vals) > 0:
                ax.set_ylim(0, max(valid_vals) * 1.2)

        if has_table:
            ax = axes[row_idx][-1]
            ax.axis("off")
            ax.set_title("Non-numeric Metrics", fontsize=9, fontweight="bold")

            col_labels = ["Metric"] + [label for _, label in bar_entries]
            cell_text = []
            cell_colors = []
            for key in table_plot_keys:
                result = report["metrics"].get(key)
                if result is None:
                    cell_text.append([key] + ["N/A"] * len(bar_entries))
                    cell_colors.append(["#e8e8e8"] + ["#f9f9f9"] * len(bar_entries))
                else:
                    status = result.get("status", "ok")
                    data_color = "#ffcccc" if status == "not ok" else "#f9f9f9"
                    cell_text.append(
                        [key]
                        + [
                            str(result.get(k)) if result.get(k) is not None else "N/A"
                            for k, _ in bar_entries
                        ]
                    )
                    cell_colors.append(["#e8e8e8"] + [data_color] * len(bar_entries))

            table = ax.table(
                cellText=cell_text,
                colLabels=col_labels,
                cellColours=cell_colors,
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.auto_set_column_width(list(range(len(col_labels))))
            table.scale(1, 2.2)

            for col_idx in range(len(col_labels)):
                cell = table[0, col_idx]
                cell.set_facecolor("#4472c4")
                cell.set_text_props(color="white", fontweight="bold")

            ax.set_ylabel(dut, fontsize=8)

    fig.suptitle("Metric Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(file, dpi=150, bbox_inches="tight")
    plt.close()


# Wrapper around DVC Live object
class DVCLoggerHelper:
    """Wrapper around DVC Live for logging experiments."""

    def __init__(
        self,
        experiment_name: str,
        experiment_msg: str,
        id: int,
        params: dict,
        is_followup: bool = False,
        dvc_experiments: bool = True,
    ) -> None:
        """Initialize DVC logger with experiment details.

        ``dvc_experiments=False`` (``--no-dvc-experiments``) disables the DVC experiment of
        every run regardless of its ``store_results_in_dvc_experiment`` parameter, e.g. when
        re-collecting runs built before microbenchmarks stopped tracking experiments."""
        self.id = id
        self.is_followup = is_followup
        self.experiment_name = experiment_name

        # extract logging settings from params
        self.store_as_experiment = dvc_experiments and params["params"].get(
            "store_results_in_dvc_experiment", True
        )
        self.store_as_data = params["params"].get("store_results_in_dvc_data", False)

        if self.store_as_experiment:
            # Start DVC Live experiment session
            # TODO: cache images once we switch to a cache provider that works with DVC Studio
            self.live = Live(
                exp_name=experiment_name, exp_message=experiment_msg, cache_images=False
            )
        else:
            self.live = None

        if self.store_as_data:
            self.data_dict = {}
        else:
            self.data_dict = None

        self.log_params(params)

    def __enter__(self) -> "DVCLoggerHelper":  # noqa: PYI034
        """Enter context manager."""
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Exit context manager and end DVC session."""
        if self.store_as_experiment:
            # End DVC Live experiment session
            self.live.end()

    def log_params(self, params: dict) -> None:
        """Log parameters to DVC."""
        if self.store_as_experiment:
            self.live.log_params(params)
        if self.store_as_data:
            self.data_dict.update(params)

    def log_metric(self, prefix: str, name: str, value: float | str) -> None:
        """Log a single metric to DVC."""
        # sanitize '/' in name because DVC uses it to nest metrics (which we do via prefix)
        name = name.replace("/", "-")

        if self.store_as_experiment:
            self.live.log_metric(prefix + name, value, plot=False)
        if self.store_as_data:
            # store in nested dictionary structure based on prefix
            if "metrics" not in self.data_dict:
                self.data_dict["metrics"] = {}
            _dict = self.data_dict["metrics"]

            for key in prefix.split("/"):
                if key:
                    if key not in _dict:
                        _dict[key] = {}
                    _dict = _dict[key]
            _dict[name] = value

    def log_image(self, image_name: str, image_path: str) -> None:
        """Log an image artifact to DVC."""
        if self.store_as_experiment:
            self.live.log_image(image_name, image_path)

    def log_artifact(self, artifact_path: str) -> None:
        """Log an artifact to DVC."""
        if self.store_as_experiment:
            self.live.log_artifact(artifact_path)

    def log_all_metrics_from_report(self, report_name: str, prefix: str = "") -> None:
        """Log all metrics from a JSON report."""
        report = open_json_report(self.id, report_name, self.is_followup)
        if report:
            for key in report:
                self.log_metric(prefix, key, report[key])

    def log_metrics_from_report(self, report_name: str, keys: list[str], prefix: str = "") -> None:
        """Log specific metrics from a JSON report."""
        report = open_json_report(self.id, report_name, self.is_followup)
        if report:
            for key in keys:
                if key in report:
                    self.log_metric(prefix, key, report[key])

    def log_nested_metrics_from_report(
        self, report_name: str, key_top: str, keys: list[str], prefix: str = ""
    ) -> None:
        """Log nested metrics from a JSON report."""
        report = open_json_report(self.id, report_name, self.is_followup)
        if report and key_top in report:
            for key in keys:
                if key in report[key_top]:
                    self.log_metric(prefix, key, report[key_top][key])


class ExperimentMetricsLogger:
    """Aggregate the per-iteration measurement reports selected by the "Metrics" config section.

    Aggregation happens at log time, so the selected keys and their "fn" are baked into the
    experiment: changing them only affects future runs, never experiments already pushed.
    """

    def __init__(self, dvc_logger: "DVCLoggerHelper", collect_cfg_path: Path) -> None:
        """Initialize with a DVC logger and the collection config path."""
        self.dvc_logger = dvc_logger
        with collect_cfg_path.open() as f:
            self.collect_cfg = yaml.safe_load(f)

    def retrieve_experiment_reports(self, report_path: Path) -> dict:
        """Return the experiment reports found under the given path, keyed by file name."""
        metrics = self.collect_cfg.get("Metrics", {})
        experiment_files = list(metrics.keys())
        exp_reports: dict[str, list[Path]] = {exp: [] for exp in experiment_files}

        if not report_path.is_dir():
            return {k: [] for k in exp_reports}

        for folder in report_path.iterdir():
            exp_itr_dirs = [
                d for d in folder.iterdir() if d.is_dir() and d.name.startswith("exp_itr_")
            ]
            for exp_itr_dir in exp_itr_dirs:
                for file in exp_itr_dir.iterdir():
                    if file.name in experiment_files:
                        exp_reports[file.name].append(file)

        return {k: [json.loads(p.read_text()) for p in v] for k, v in exp_reports.items()}

    def _extract_fn_from_cfg(self, metric: dict, path: list | None = None) -> tuple[dict, list]:
        """Return a map of metric path -> aggregation function from the config."""
        if path is None:
            path = []
        cleaned = {}
        functions = []
        for key, value_list in metric.items():
            current_path = [*path, key]
            cleaned_sub = []
            for item in value_list:
                if isinstance(item, dict) and list(item.keys()) == ["fn"]:
                    functions.append((current_path, item["fn"]))
                elif isinstance(item, str):
                    cleaned_sub.append(item)
                elif isinstance(item, dict):
                    sub_cleaned, sub_fns = self._extract_fn_from_cfg(item, current_path)
                    functions.extend(sub_fns)
                    for k, v in sub_cleaned.items():
                        cleaned_sub.append({k: v} if v else k)
            cleaned[key] = cleaned_sub
        return cleaned, functions

    def _filter_report(self, report: dict, cleaned_metrics: list) -> dict:
        """Return only the metrics of ``report`` named in ``cleaned_metrics``."""
        filtered = {}
        for metric in cleaned_metrics:
            if isinstance(metric, str):
                if metric in report:
                    filtered[metric] = report[metric]
            elif isinstance(metric, dict):
                for key, sub_metrics in metric.items():
                    if key in report:
                        if sub_metrics:
                            sub_filtered = self._filter_report(report[key], sub_metrics)
                            if sub_filtered:
                                filtered[key] = sub_filtered
                        else:
                            filtered[key] = report[key]
        return filtered

    def _merge_reports_and_apply_fn(self, report_list: list[dict], fn_map: dict) -> dict:
        """Merge several reports, applying the configured function per metric."""
        if not report_list:
            return {}
        merged = {}
        all_keys = {k for r in report_list for k in r}
        for key in all_keys:
            values = [r[key] for r in report_list if key in r]
            fn_name = fn_map.get((key,))
            if fn_name:
                merged[key] = getattr(collect_fn, fn_name)(values)
            elif all(isinstance(v, dict) for v in values):
                sub_fn_map = {
                    path[1:]: fn for path, fn in fn_map.items() if len(path) > 1 and path[0] == key
                }
                merged[key] = self._merge_reports_and_apply_fn(values, sub_fn_map)
            else:
                # If no function, just use first value
                merged[key] = values[0]
        return merged

    def remove_ignored_metrics_and_apply_fn(self, exp_reports: dict) -> dict:
        """Drop ignored metrics and apply the configured aggregation function."""
        metrics = self.collect_cfg.get("Metrics", {})
        result = {}
        for report_file, report_list in exp_reports.items():
            valid_metrics = metrics.get(report_file, [])
            all_functions = []
            cleaned_metrics = []
            for metric in valid_metrics:
                if isinstance(metric, str):
                    cleaned_metrics.append(metric)
                elif isinstance(metric, dict):
                    cleaned, functions = self._extract_fn_from_cfg(metric)
                    all_functions.extend(functions)
                    for k, v in cleaned.items():
                        cleaned_metrics.append({k: v} if v else k)

            filtered_list = [self._filter_report(r, cleaned_metrics) for r in report_list]
            fn_map = {tuple(path): fn_name for path, fn_name in all_functions}
            result[report_file] = self._merge_reports_and_apply_fn(filtered_list, fn_map)
        return result

    def _log_nested(self, data: dict, prefix: str) -> None:
        """Recursively log a nested metric dict under the given prefix."""
        for key, value in data.items():
            if isinstance(value, dict):
                self._log_nested(value, prefix + key + "/")
            else:
                self.dvc_logger.log_metric(prefix, key, value)

    def log_metrics(self, metrics: dict, prefix: str = "measurement/") -> None:
        """Log every metric in the given report dict under the given prefix.

        Yields keys of the form "measurement/<report file stem>/<metric>", which is how they
        have to be referenced in the "Compare" config section.
        """
        for report_file, report_data in metrics.items():
            file_stem = Path(report_file).stem
            self._log_nested(report_data, prefix + file_stem + "/")


class ExperimentComparator:
    """Compare the current run against the newest matching experiment of the compare tag.

    Comparison reads the raw metric values of the reference experiment, so tolerances and
    required/plot flags from the "Compare" config section apply retroactively. Metrics that did
    not exist yet when the reference experiment ran cannot be backfilled.
    """

    # Params that are allowed to differ between the current run and its comparison reference
    # (they affect only how/where results are stored, not the DUT configuration itself).
    # validation_dataset is one of them: it does not influence the build, only which data the
    # accuracy is measured on. A run that gains a dataset is still compared in everything else
    # (the reference has no accuracy to compare with), and a run whose dataset changes shows up
    # as a deviation of the required accuracy metric.
    _IGNORED_PARAM_KEYS: ClassVar[set[str]] = {
        "store_results_in_dvc_experiment",
        "store_results_in_dvc_data",
        # legacy key of old microbenchmark configs that never had an effect
        "dut_duplication",
        # which reports/artifacts a build writes does not change the implementation (same
        # as finn.qor.params_key.IRRELEVANT_PARAMS)
        "generate_outputs",
        # time limit per tool call of a microbenchmark build
        "tool_timeout_s",
        "validation_dataset",
        # selects the experiments measured on the board, not what is built
        "experiments_config",
    }

    # Additional params ignored when matching a live FIFO-sizing run (or its follow-up) against
    # a standard reference. Live FIFO-sizing intentionally differs from the regression build of
    # the same DUT in exactly these: it selects the sizing flow, derives its own folding/FIFO
    # config (the follow-up build even points at generated files that no reference can match),
    # drops target_fps and estimate reports, and skips verification. Everything that identifies
    # the DUT itself (dut, model_path, specialize_layers_config_file, board,
    # synth_clk_period_ns, microbenchmark params, ...) must still match.
    _LIVE_FIFO_IGNORED_PARAM_KEYS: ClassVar[set[str]] = {
        "auto_fifo_depths",
        "auto_fifo_strategy",
        "fifo_config_file",
        "folding_config_file",
        "target_fps",
        "generate_outputs",
        "verify_steps",
        # provenance of a follow-up build (original run id and selected search)
        "followup_of_run",
        "followup_search",
    }

    # A build with a model-based FIFO sizing strategy (e.g. the regression suite run with
    # BENCH_PARAM_OVERRIDES selecting abstract_sim) differs from its standard reference only
    # in the sizing method; it is compared against that reference.
    _MODEL_FIFO_IGNORED_PARAM_KEYS = frozenset({"auto_fifo_depths", "auto_fifo_strategy"})

    def __init__(self, dvc_logger: "DVCLoggerHelper", collect_cfg_path: Path) -> None:
        """Initialize with a DVC logger and the collection config path."""
        self.dvc_logger = dvc_logger
        with collect_cfg_path.open() as f:
            self.collect_cfg = yaml.safe_load(f)

    def _normalize_params(
        self, metadata: dict | None, extra_ignored_keys: Iterable[str] = frozenset()
    ) -> dict:
        """Return the bench params of a run, stripped of keys irrelevant to matching.

        Used to compare the full DUT configuration (e.g. idt/wdt/nhw/... for microbenchmarks
        like "mvau"), not just the DUT name, so that e.g. two "mvau" runs with different data
        types are never mistaken for one another when picking a comparison reference.

        Args:
            metadata: DVC params of the run (the bench params are under its "params" key).
            extra_ignored_keys: Relaxes the match further, see _LIVE_FIFO_IGNORED_PARAM_KEYS.

        Returns:
            A copy of the bench params without the ignored keys.
        """
        params = dict((metadata or {}).get("params", {}) or {})
        for key in set(self._IGNORED_PARAM_KEYS) | set(extra_ignored_keys):
            params.pop(key, None)
        return params

    def _get_experiment_data(self) -> dict:
        """Return the DVC experiment data for the configured comparison tag."""
        tag = self.collect_cfg.get("Compare").get("compare_tag")
        print(f"Using compare_tag: {tag}")
        try:
            tag_commit = subprocess.run(
                ["git", "rev-parse", f"{tag}^{{commit}}"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            print(f"compare_tag {tag} points to commit: {tag_commit}")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Could not resolve compare_tag {tag} to a commit: {e.stderr.strip()}")
        git_remote = "git@github.com:eki-project/finn-plus.git"

        with Repo(".") as repo:
            remote_exp_map = retry(
                lambda: repo.experiments.ls(git_remote=git_remote, rev=tag),
                f"listing experiments on {git_remote}",
            )
            remote_exps = set()
            for exps in remote_exp_map.values():
                remote_exps.update(a for a, b in exps)

            if not remote_exps:
                print(f"ERROR: No experiments found with tag {tag}")
                return {}

            exp_data = {}
            for exp_state in repo.experiments.show(revs=tag):
                for exp_range in exp_state.experiments or []:
                    for exp_rev in exp_range.revs or []:
                        if exp_rev.name and exp_rev.data:
                            # The full metric dump of the reference run, not its metric_report.json
                            exp_data[exp_rev.name] = {
                                "metrics": exp_rev.data.metrics["dvclive/metrics.json"]["data"],
                                "params": exp_rev.data.params["dvclive/params.yaml"]["data"],
                                "date": exp_rev.data.timestamp,
                            }

            exp_data = {
                k: v for k, v in exp_data.items() if v.get("metrics", {}).get("status") != "failed"
            }

        return {
            name: data for name, data in exp_data.items() if self._is_valid_reference(name, data)
        }

    @staticmethod
    def _is_valid_reference(exp_name: str, exp_data: dict) -> bool:
        """Return whether an experiment of the compare tag may serve as comparison reference.

        Live FIFO-sizing runs size their FIFOs from a live measurement and their follow-up runs
        build from the generated config, so their results are not a regression baseline for any
        run - not even for another live FIFO-sizing run, which is compared against the standard
        build of the same DUT instead.
        """
        kind = classify_run((exp_data.get("params") or {}).get("params", {}) or {})
        return kind == "standard" and "_followup_" not in exp_name

    def _flatten_metrics_dict(self, d: dict, prefix: str = "") -> dict:
        """Flatten a nested metrics dict into slash-separated keys.

        DVC nests metrics on '/', undo that to get the keys used in the "Compare" config section.
        """
        flat = {}
        for k, v in d.items():
            key = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(self._flatten_metrics_dict(v, key))
            else:
                flat[key] = v
        return flat

    def aggregate_metrics_across_reports(self) -> list | None:
        """Return the current and comparison metric sets across matching experiments."""
        experiment_data = self._get_experiment_data()

        # live is None unless results are stored as a DVC experiment (the caller catches the error)
        live = cast("Live", self.dvc_logger.live)
        current_metrics = live.summary
        current_params = live._params  # noqa: SLF001

        matching_exps = {}
        current_model_name = self.extract_model_name(current_params)
        # Live FIFO-sizing runs and their follow-ups are compared against the standard
        # regression build of the same DUT (the reference pool contains standard runs only),
        # so the params that the sizing flow changes by design must not block the match.
        current_run_kind = classify_run((current_params or {}).get("params", {}) or {})
        if current_run_kind == "standard":
            extra_ignored_keys = frozenset()
        elif current_run_kind == "model_fifo":
            extra_ignored_keys = self._MODEL_FIFO_IGNORED_PARAM_KEYS
        else:
            extra_ignored_keys = self._LIVE_FIFO_IGNORED_PARAM_KEYS
        if extra_ignored_keys:
            print(
                f"Run kind '{current_run_kind}': relaxing param matching, ignoring "
                f"{', '.join(sorted(extra_ignored_keys))}"
            )
        current_full_params = self._normalize_params(current_params, extra_ignored_keys)

        for exp_name, exp_data in experiment_data.items():
            exp_model_name = self.extract_model_name(exp_data.get("params"))
            if exp_model_name != current_model_name:
                continue
            # The model_name alone is not specific enough to disambiguate microbenchmark
            # configs that share the same DUT but differ in other params (e.g. "mvau" runs
            # with different idt/wdt/nhw/...), so compare the full param set as well.
            if self._normalize_params(exp_data.get("params"), extra_ignored_keys) != (
                current_full_params
            ):
                continue
            matching_exps[exp_name] = exp_data

        # Get newest matching experiment
        newest_exp = None
        newest_date = None
        if matching_exps:
            for exp_name, exp_data in matching_exps.items():
                exp_date = exp_data.get("date")
                if exp_date and (newest_date is None or exp_date > newest_date):
                    newest_date = exp_date
                    newest_exp = (exp_name, exp_data)
        else:
            # Only standard and model-based FIFO sizing runs enforce the comparison, so do not
            # cry ERROR for the others
            level = "ERROR" if current_run_kind in ("standard", "model_fifo") else "WARNING"
            print(
                f"{level}: No matching experiments found with model_name {current_model_name} "
                "and matching params"
            )
            return None

        if extra_ignored_keys:
            # Make it visible which of the relaxed params the chosen reference actually
            # differs in, e.g. the derived folding config of a follow-up build.
            current_raw = (current_params or {}).get("params", {}) or {}
            compare_raw = (newest_exp[1].get("params") or {}).get("params", {}) or {}
            unset = "<unset>"
            differing = {
                key: (current_raw.get(key, unset), compare_raw.get(key, unset))
                for key in sorted(extra_ignored_keys)
                if current_raw.get(key, unset) != compare_raw.get(key, unset)
            }
            if differing:
                differing_str = ", ".join(
                    f"{k}: {cur!r} vs {ref!r}" for k, (cur, ref) in differing.items()
                )
                print(
                    f"Comparing against '{newest_exp[0]}' despite differing params "
                    f"(current vs reference): {differing_str}"
                )

        compare = {
            "name": "Comparison",
            "experiment_name": newest_exp[0],
            "dut": self.extract_model_name(newest_exp[1].get("params")),
            "metrics": self._flatten_metrics_dict(newest_exp[1].get("metrics")),
            "params": newest_exp[1].get("params"),
            "date": newest_exp[1].get("date"),
        }

        current = {
            "name": "Current",
            "experiment_name": self.dvc_logger.experiment_name,
            "dut": current_model_name,
            "metrics": self._flatten_metrics_dict(current_metrics),
            "params": current_params,
            "date": date.today(),
        }

        return [current, compare]

    def compare_metrics_across_reports(self, aggregated_metrics: list) -> dict:
        """Compare aggregated metrics and return a per-metric pass/fail report."""
        compare_cfg = self.collect_cfg.get("Compare")
        global_uncertainty = compare_cfg.get("allowed_uncertainty", 0.0)
        metrics_cfg = compare_cfg.get("Metrics", {})
        current_entry = next((m for m in aggregated_metrics if m["name"] == "Current"), None)
        compare_entry = next((m for m in aggregated_metrics if m["name"] == "Comparison"), None)
        current = current_entry["metrics"]
        compare = compare_entry["metrics"]

        results = {}
        all_keys = set(current.keys()) | set(compare.keys())

        for key in sorted(all_keys):
            # Metrics not listed in the config fall back to the global tolerance and are never
            # required, i.e. they are reported but cannot fail the job
            metric_cfg = metrics_cfg.get(key, {})
            if isinstance(metric_cfg, dict) and "allowed_uncertainty" in metric_cfg:
                uncertainty = metric_cfg["allowed_uncertainty"]
            else:
                uncertainty = global_uncertainty

            if uncertainty is None:
                continue

            is_required = isinstance(metric_cfg, dict) and metric_cfg.get("required", False)
            is_plotted = isinstance(metric_cfg, dict) and metric_cfg.get("plot", False)

            current_val = current.get(key)
            compare_val = compare.get(key)

            if current_val is None or compare_val is None:
                # A required metric that the current run lacks is a failure. One that only the
                # reference lacks (e.g. the accuracy of a model whose validation dataset was
                # added later) has nothing to be compared with and must not fail the run.
                if is_required and current_val is not None:
                    print(f"Required metric {key} has no reference value, not compared")
                elif is_required:
                    results[key] = {
                        "current": current_val,
                        "compare": compare_val,
                        "delta": None,
                        "allowed_uncertainty": uncertainty,
                        "status": "not ok",
                        "required": is_required,
                        "plot": is_plotted,
                    }
                continue

            if not isinstance(current_val, (int, float)) or not isinstance(
                compare_val, (int, float)
            ):
                results[key] = {
                    "current": current_val,
                    "compare": compare_val,
                    "delta": None,
                    "allowed_uncertainty": uncertainty,
                    "status": "ok" if current_val == compare_val else "not ok",
                    "required": is_required,
                    "plot": is_plotted,
                }
                continue

            current_num = float(current_val)
            compare_num = float(compare_val)

            if compare_num != 0:
                delta = (current_num - compare_num) / abs(compare_num)
            else:
                delta = 0.0 if current_num == 0 else float("inf")

            status = "ok" if abs(delta) <= uncertainty else "not ok"

            results[key] = {
                "current": current_num,
                "compare": compare_num,
                "delta": delta,
                "allowed_uncertainty": uncertainty,
                "status": status,
                "required": is_required,
                "plot": is_plotted,
            }

        return {
            "meta": {
                "current": (
                    current_entry["name"],
                    current_entry["date"].strftime("%Y-%m-%d"),
                    current_entry.get("experiment_name"),
                ),
                "compare": (
                    compare_entry["name"],
                    compare_entry["date"].strftime("%Y-%m-%d"),
                    compare_entry.get("experiment_name"),
                ),
            },
            "metrics": results,
        }

    def extract_model_name(self, metadata: dict) -> str | None:
        """Return the model name for a run, derived from its metadata."""
        dut_name = metadata.get("params").get("dut")
        if dut_name == "bnn-pynq":
            model_path = metadata.get("params", {}).get("model_path", "")
            if model_path:
                # Extract filename from path and remove suffix
                model_filename = Path(model_path).name
                # Remove _qonnx.onnx or similar suffixes
                model_name = model_filename.replace("_qonnx.onnx", "").replace(".onnx", "")
                return model_name
        elif dut_name == "transformer":
            model_path = metadata.get("params", {}).get("model_path", "")
            if model_path and "finn-transformers/" in model_path:
                # Extract directory name after "finn-transformers/"
                # e.g., "models/transformer/finn-transformers/benchmark/streamlined.onnx"
                # -> "benchmark"
                parts = model_path.split("finn-transformers/")
                if len(parts) > 1:
                    # Get the next directory name
                    model_name = parts[1].split("/")[0]
                    return "T_" + model_name
        return dut_name


if __name__ == "__main__":
    """Go through all runs found in the artifacts and log their results to DVC."""

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Collect and log benchmark results to DVC.")
    parser.add_argument(
        "--followup",
        action="store_true",
        help="Indicate this is a follow-up run (prevents generating new follow-up configs)",
    )
    parser.add_argument(
        "--no-dvc-experiments",
        action="store_true",
        help="Save no DVC experiments (and compare nothing), whatever the runs' "
        "store_results_in_dvc_experiment says; the CI passes it for the microbenchmark "
        "configs that feed the QoR database (sampling and smoke configs)",
    )
    parser.add_argument(
        "--no-enforce-comparison",
        action="store_true",
        help="Compare against the reference experiments where they exist, but never fail on "
        "a deviation or a missing reference; the CI passes it for microbenchmark grids that "
        "keep their results as DVC experiments and have no known-good reference",
    )
    args = parser.parse_args()

    print(exchange.describe())
    print(
        "Looking for runs in build artifacts (%s)" % exchange.artifacts_dir("build", args.followup)
    )
    # only runs the build job marked as complete (old trees without markers: all runs)
    run_ids = exchange.list_run_ids("build", args.followup)
    print("Found %d runs" % len(run_ids))

    follow_up_bench_cfg = list()
    microbench_result_data = dict()
    metric_reports = dict()
    run_index = dict()
    fail = False
    fail_missing_comparison = False

    # id of the pipeline that built the runs (differs from CI_PIPELINE_ID when re-collecting)
    pipeline_id = collect_fn.collected_pipeline_id()
    if pipeline_id != os.environ.get("CI_PIPELINE_ID", ""):
        print("Re-collecting the runs of pipeline %s" % pipeline_id)
    build_commit = None

    for run_id in run_ids:
        print("Processing run %d" % run_id)
        if args.followup:
            experiment_name = "CI_" + pipeline_id + "_followup_" + str(run_id)
        else:
            experiment_name = "CI_" + pipeline_id + "_" + str(run_id)
        experiment_msg = (
            "[CI] "
            + os.environ.get("CI_PIPELINE_NAME")
            + " ("
            + pipeline_id
            + "_"
            + str(run_id)
            + ")"
        )

        # initialize logging wrapper with input parameters logged by benchmarking infrastructure
        metadata_bench = open_json_report(run_id, "metadata_bench.json", args.followup)
        params = {"params": metadata_bench["params"]}
        run_kind = "live_fifo_followup" if args.followup else classify_run(metadata_bench["params"])
        # Standard builds and builds with a model-based FIFO sizing are held against the
        # regression tolerances of the compare tag; live FIFO-sizing runs are informational.
        # Randomly sampled microbenchmark configurations are new by construction, so there is
        # no reference experiment they could be compared against.
        is_sampled = "sampling" in metadata_bench
        enforce_comparison = (
            run_kind in ("standard", "model_fifo")
            and not is_sampled
            and not args.no_enforce_comparison
        )
        print(
            "Run %d classified as '%s'%s (enforce_comparison=%s)"
            % (run_id, run_kind, ", randomly sampled" if is_sampled else "", enforce_comparison)
        )
        with DVCLoggerHelper(
            experiment_name,
            experiment_msg,
            run_id,
            params,
            is_followup=args.followup,
            dvc_experiments=not args.no_dvc_experiments,
        ) as dvc_logger:
            # optional metadata logged by builder
            metadata_builder = open_json_report(run_id, "metadata_builder.json", args.followup)
            if metadata_builder:
                metadata = {
                    "metadata": {
                        "tool_version": metadata_builder["tool_version"],
                    }
                }
                dvc_logger.log_params(metadata)

            # optional dut_info.json (additional information generated during model generation)
            dut_info_report = open_json_report(run_id, "dut_info.json", args.followup)
            if dut_info_report:
                dut_info = {"dut_info": dut_info_report}
                dvc_logger.log_params(dut_info)

            # METRICS
            # TODO: make all logs consistent (at generation), e.g., BRAM vs BRAM18 vs BRAM36)
            # Note: the build-side reports below are logged with a hardcoded key selection, they
            # do not go through the "Metrics" section of collect.yaml and are not aggregated
            # (unlike the measurement reports handled by ExperimentMetricsLogger further down).

            # status
            status = metadata_bench["status"]
            if status == "ok" and metadata_builder:
                # mark as failed if either bench or builder indicates failure
                status_builder = metadata_builder["status"]
                if status_builder == "failed":
                    status = "failed"
            dvc_logger.log_metric("", "status", status)
            run_index["run_%d" % run_id] = {
                "status": status,
                "dut": metadata_bench["params"].get("dut"),
                "build_dir": str(exchange.run_dir("build", run_id, args.followup)),
                "measurement_dir": str(exchange.run_dir("measurement", run_id, args.followup)),
                "measured": exchange.is_done(
                    exchange.run_dir("measurement", run_id, args.followup)
                ),
            }

            # verification steps
            if "output" in metadata_bench and "builder_verification" in metadata_bench["output"]:
                dvc_logger.log_metric(
                    "",
                    "verification",
                    metadata_bench["output"]["builder_verification"]["verification"],
                )

            # estimate_layer_resources.json
            dvc_logger.log_nested_metrics_from_report(
                "estimate_layer_resources.json",
                "total",
                [
                    "LUT",
                    "DSP",
                    "BRAM_18K",
                    "URAM",
                ],
                prefix="estimate/resources/",
            )

            # estimate_layer_resources_hls.json
            dvc_logger.log_nested_metrics_from_report(
                "estimate_layer_resources_hls.json",
                "total",
                [
                    "LUT",
                    "FF",
                    "DSP",
                    "DSP48E",
                    "DSP58E",  # TODO: aggregate/unify DSP reporting
                    "BRAM_18K",
                    "URAM",
                ],
                prefix="hls_estimate/resources/",
            )

            # estimate_layer_resources_empirical.json / estimate_power_empirical.json
            # (only present if fitted QoR models were available during the build)
            dvc_logger.log_nested_metrics_from_report(
                "estimate_layer_resources_empirical.json",
                "total",
                [
                    "LUT",
                    "DSP",
                    "BRAM_18K",
                    "URAM",
                ],
                prefix="empirical_estimate/resources/",
            )
            dvc_logger.log_nested_metrics_from_report(
                "estimate_power_empirical.json",
                "total",
                ["power"],
                prefix="empirical_estimate/power/",
            )

            # estimate_network_performance.json
            dvc_logger.log_metrics_from_report(
                "estimate_network_performance.json",
                [
                    "critical_path_cycles",
                    "max_cycles",
                    "max_cycles_node_name",
                    "estimated_throughput_fps",
                    "estimated_latency_ns",
                ],
                prefix="estimate/performance/",
            )

            # rtlsim_performance.json
            dvc_logger.log_metrics_from_report(
                "rtlsim_performance.json",
                [
                    "N",
                    "TIMEOUT",
                    "latency_cycles",
                    "cycles",
                    "fclk[mhz]",
                    "throughput[images/s]",
                    "stable_throughput[images/s]",
                    # add INPUT_DONE, OUTPUT_DONE, number transactions?
                ],
                prefix="rtlsim/performance/",
            )

            # fifo_sizing.json
            dvc_logger.log_metrics_from_report(
                "fifo_sizing.json", ["total_fifo_size_kB"], prefix="fifosizing/"
            )

            # stitched IP DCP synth resource report
            dvc_logger.log_nested_metrics_from_report(
                "post_synth_resources_dcp.json",
                "(top)",
                [
                    "LUT",
                    "FF",
                    "SRL",
                    "DSP",
                    "BRAM_18K",
                    "BRAM_36K",
                    "URAM",
                ],
                prefix="synth(dcp)/resources/",
            )

            # stitched IP DCP synth resource breakdown
            # TODO: generalize to all build flows and bitfile synth
            layer_categories = ["MAC", "Eltwise", "Thresholding", "FIFO", "DWC", "SWG", "Other"]
            for category in layer_categories:
                dvc_logger.log_nested_metrics_from_report(
                    "res_breakdown_build_output.json",
                    category,
                    [
                        "LUT",
                        "FF",
                        "SRL",
                        "DSP",
                        "BRAM_18K",
                        "BRAM_36K",
                        "URAM",
                    ],
                    prefix="synth(dcp)/resources(breakdown)/" + category + "/",
                )

            # ooc_synth_and_timing.json (OOC synth / step_out_of_context_synthesis)
            dvc_logger.log_metrics_from_report(
                "ooc_synth_and_timing.json",
                [
                    "LUT",
                    "LUTRAM",
                    "FF",
                    "DSP",
                    "BRAM",
                    "BRAM_18K",
                    "BRAM_36K",
                    "URAM",
                ],
                prefix="synth(ooc)/resources/",
            )
            dvc_logger.log_metrics_from_report(
                "ooc_synth_and_timing.json",
                [
                    "WNS",
                    "fmax_mhz",
                    # add TNS? what is "delay"?
                ],
                prefix="synth(ooc)/timing/",
            )

            # post_synth_resources.json (shell synth / step_synthesize_bitfile)
            # special handling for microbenchmarks to extract only the DUT node: the DUT
            # writes its node name/op_type into dut_info.json (legacy artifacts: op_type
            # substring per DUT name)
            synth_resources = ["LUT", "FF", "SRL", "DSP", "BRAM_18K", "BRAM_36K", "URAM"]
            report_hierarchy_level = "(top)"
            dut_name = metadata_bench["params"]["dut"]
            dut_node_name = (dut_info_report or {}).get("dut_node_name")
            dut_op_type = (dut_info_report or {}).get(
                "dut_op_type"
            ) or collect_fn.LEGACY_DUT_OPTYPE.get(dut_name)
            if dut_node_name or dut_op_type:
                resource_report = open_json_report(
                    run_id, "post_synth_resources.json", args.followup
                )
                if resource_report:
                    found = collect_fn.find_dut_hierarchy(
                        resource_report, dut_node_name, dut_op_type
                    )
                    dvc_logger.log_metric(
                        prefix="synth/", name="dut_hierarchy_found", value=int(found is not None)
                    )
                    if found is None:
                        print(
                            "ERROR: DUT node %s (%s) not found (or ambiguous) in "
                            "post_synth_resources.json, resources not logged"
                            % (dut_node_name, dut_op_type)
                        )
                        fail = True
                        report_hierarchy_level = None
                    else:
                        report_hierarchy_level = found
                        # everything else (expected: only the TLastMarker) is logged
                        # separately as a detector for unexpectedly inserted nodes
                        extra = collect_fn.sum_extra_hierarchies(
                            resource_report, found, synth_resources
                        )
                        for name, value in extra.items():
                            dvc_logger.log_metric(
                                prefix="synth/resources_extra/", name=name, value=value
                            )

            if report_hierarchy_level is not None:
                dvc_logger.log_nested_metrics_from_report(
                    "post_synth_resources.json",
                    report_hierarchy_level,
                    synth_resources,
                    prefix="synth/resources/",
                )

            # post route timing of the whole design: Vivado writes the bitfile even with
            # negative slack, so record it (the QoR database drops runs that missed timing)
            wns = collect_fn.parse_wns(
                os.path.join(
                    str(artifact_reports_dir("build", run_id, args.followup)),
                    "post_route_timing.rpt",
                )
            )
            if wns is not None:
                dvc_logger.log_metric(prefix="synth/timing/", name="WNS", value=wns)
                dvc_logger.log_metric(prefix="synth/timing/", name="met", value=int(wns >= 0))

            # power estimation (microbenchmarks no longer run this step)
            dvc_logger.log_all_metrics_from_report(
                "power_estimate_summary.json", prefix="vivado_estimate/power/"
            )

            # power measurement
            experiment_reports_path = artifact_reports_dir("measurement", run_id, args.followup)
            # rails as recorded (ci/experiments/*.json: 0V85 + 1V2_PL plus their total)
            power = collect_fn.generate_power_report(None, experiment_reports_path)
            if power:
                for name, value in collect_fn.power_metrics(power).items():
                    prefix, _, metric = name.rpartition("/")
                    prefix = "measurement/power/" + (prefix + "/" if prefix else "")
                    dvc_logger.log_metric(prefix=prefix, name=metric, value=value)

            # measurement metric logging
            exp = ExperimentMetricsLogger(dvc_logger, COLLECT_CFG_PATH)
            exp_reports = exp.retrieve_experiment_reports(experiment_reports_path)
            exp_metrics = exp.remove_ignored_metrics_and_apply_fn(exp_reports)
            exp.log_metrics(exp_metrics)

            # time_per_step.json
            dvc_logger.log_all_metrics_from_report("time_per_step.json", prefix="time/")

            # ARTIFACTS
            # Log build reports as they come from GitLab artifacts,
            # but copy them to a central dir first so all runs share the same path
            run_report_dir1 = str(artifact_reports_dir("build", run_id, args.followup))
            run_report_dir2 = str(artifact_reports_dir("measurement", run_id, args.followup))
            dvc_report_dir = "reports"
            Path(dvc_report_dir).mkdir(parents=True, exist_ok=True)
            delete_dir_contents(dvc_report_dir)
            for run_report_dir in (run_report_dir1, run_report_dir2):
                if os.path.isdir(run_report_dir):
                    shutil.copytree(run_report_dir, dvc_report_dir, dirs_exist_ok=True)
            dvc_logger.log_artifact(dvc_report_dir)

            if build_commit is None:
                done_info = (
                    exchange.read_done(exchange.run_dir("build", run_id, args.followup)) or {}
                )
                build_commit = done_info.get("commit") or os.environ.get("CI_COMMIT_SHA")
            # Save microbenchmark results in a list per DUT for later aggregation
            dut = params["params"]["dut"]
            if dut not in microbench_result_data:
                # Initialize data dict for this DUT
                microbench_result_data[dut] = []
            microbench_result_data[dut].append(dvc_logger.data_dict)

        # Prepare benchmarking config for follow-up runs after live FIFO-sizing
        if run_kind == "live_fifo":
            # Choose the cheapest result among the searches of the run. The searches write
            # <strategy>/<stop condition>/fifo_sizing_report.json; results of the "both" stop
            # condition are preferred (the research matrices run both), the others are used
            # when a run has no "both" search (e.g. an interval-only comparison). The cost is
            # the primitive cost of the configuration, which every search reports when the
            # build exported the cost tables, whatever cost model it minimised; the realized
            # storage (fifo_size_total_kB) otherwise.
            lfs_base_dir = (
                Path(artifact_reports_dir("measurement", run_id))
                / "experiment_fifosizing"
                / "exp_itr_1"
            )
            candidates = []
            if lfs_base_dir.is_dir():
                for report_path in sorted(lfs_base_dir.glob("*/*/fifo_sizing_report.json")):
                    with report_path.open() as f:
                        sizing_report = json.load(f)
                    candidates.append(
                        {
                            "dir": report_path.parent,
                            "primitives": (sizing_report.get("primitive_cost") or {}).get("scalar"),
                            "kB": sizing_report.get("fifo_size_total_kB", float("inf")),
                        }
                    )
            candidates = [c for c in candidates if c["dir"].name == "both"] or candidates
            use_primitives = bool(candidates) and all(
                c["primitives"] is not None for c in candidates
            )
            selected_dir = None
            best_cost = float("inf")
            for c in candidates:
                cost = c["primitives"] if use_primitives else c["kB"]
                if cost < best_cost:
                    best_cost, selected_dir = cost, c["dir"]

            if selected_dir is None:
                print(
                    "ERROR: No valid search strategy with fifo_sizing_report.json found in "
                    f"{lfs_base_dir}."
                )
            else:
                unit = "primitive cost" if use_primitives else "fifo_size_total_kB"
                print(
                    f"Selecting search '{selected_dir.parent.name}/{selected_dir.name}' with "
                    f"{unit}={best_cost:.2f}"
                )
                followup_inputs_dir = Path("followup_inputs") / f"run_{run_id}"
                followup_inputs_dir.mkdir(parents=True, exist_ok=True)
                # str: the paths go into the JSON follow-up config
                folding_config_path = str(followup_inputs_dir / "folding_config.json")
                fifo_config_path = str(followup_inputs_dir / "fifo_config.json")
                # A missing config file fails the copy loudly, which is preferred over a
                # follow-up run that is silently dropped
                shutil.copy(selected_dir / "folding_config.json", folding_config_path)
                shutil.copy(selected_dir / "fifo_config.json", fifo_config_path)
                print(
                    f"Creating follow-up experiment config using folding config "
                    f"{folding_config_path} "
                    f"and FIFO config {fifo_config_path}"
                )

                # Create benchmarking config
                configuration = {}
                for key in metadata_bench["params"]:
                    # wrap in list
                    configuration[key] = [metadata_bench["params"][key]]
                # overwrite FIFO-related params
                configuration["auto_fifo_depths"] = [False]
                configuration["target_fps"] = ["None"]
                configuration["folding_config_file"] = [folding_config_path]
                configuration["fifo_config_file"] = [fifo_config_path]
                # The follow-up build has real FIFOs and a normal driver: it must not inherit
                # the live FIFO sizing experiment config of the measured run (the default
                # experiment config applies to a build without auto FIFO sizing).
                configuration.pop("experiments_config", None)
                # Provenance for the analysis scripts: the follow-up runs are numbered on their
                # own, and the selected search is otherwise only visible in this job's log
                # (unknown keys are not build options and are ignored by the build)
                configuration["followup_of_run"] = [run_id]
                configuration["followup_search"] = [
                    f"{selected_dir.parent.name}/{selected_dir.name}"
                ]

                follow_up_bench_cfg.append(configuration)

        # Always aggregate/compare/plot metrics, but only enforce the result for standard builds
        if not dvc_logger.store_as_experiment:
            # The comparison runs on DVC experiments (current and ci_known_good references).
            # Runs without experiment tracking (microbenchmarks, store_results_in_dvc_experiment
            # false) only feed the database, so there is nothing to compare and nothing to enforce.
            print("Run %d: no DVC experiment tracking, skipping the reference comparison" % run_id)
            metrics = None
            enforce_comparison = False
        else:
            try:
                comp = ExperimentComparator(dvc_logger, COLLECT_CFG_PATH)
                metrics = comp.aggregate_metrics_across_reports()
            except Exception as e:
                print("ERROR: Metric aggregation raised an exception for run %d: %s" % (run_id, e))
                metrics = None
        if metrics is None and not dvc_logger.store_as_experiment:
            pass
        elif metrics is None:
            print(
                f"{'ERROR' if enforce_comparison else 'WARNING'}: No comparison point found for "
                f"run {run_id} (kind '{run_kind}')"
            )
            if enforce_comparison:
                fail_missing_comparison = True
        else:
            report = comp.compare_metrics_across_reports(metrics)
            report["enforced"] = enforce_comparison
            report["run_kind"] = run_kind
            if args.followup:
                name = metrics[0].get("dut") + f"_followup_r{run_id}"
            else:
                name = metrics[0].get("dut") + f"_r{run_id}"
            metric_reports[name] = report

    # Save microbenchmark results as (DVC-tracked? TODO) JSON for each DUT
    for dut in microbench_result_data:
        if None not in microbench_result_data[dut]:
            # dut_dir = os.path.join("ci", "benchmark_data", dut) TODO
            dut_dir = Path(os.environ.get("LOCAL_BENCHMARK_DIR_STORE")) / dut
            dut_dir.mkdir(parents=True, exist_ok=True)
            dut_json_path = dut_dir / (
                date.today().strftime("%Y-%m-%d")
                + "_"
                + (build_commit or os.environ.get("CI_COMMIT_SHA") or "")[:8]
                + "_"
                + pipeline_id
                + "_"
                + str(len(microbench_result_data[dut]))
                + ".json"
            )
            dut_json = {
                "dut": dut,
                "date": date.today().strftime("%Y-%m-%d"),
                "commit": build_commit or os.environ.get("CI_COMMIT_SHA"),
                "pipeline_id": pipeline_id,
                "pipeline_name": os.environ.get("CI_PIPELINE_NAME"),
                "runs": microbench_result_data[dut],
            }
            if pipeline_id != os.environ.get("CI_PIPELINE_ID", ""):
                dut_json["collected_by"] = {
                    "pipeline_id": os.environ.get("CI_PIPELINE_ID"),
                    "commit": os.environ.get("CI_COMMIT_SHA"),
                }
            print("Saving microbenchmark results for %s to %s" % (dut, dut_json_path))
            with open(dut_json_path, "w") as f:
                json.dump(dut_json, f, indent=2)

    # Save aggregated benchmarking config for follow-up job to working dir
    # It is forwarded to the follow-up job via GitLab CI artifact
    if follow_up_bench_cfg:
        followup_artifact_path = "followup_bench_config.json"
        print(f"Saving follow-up bench config as artifact: {followup_artifact_path}")
        with Path(followup_artifact_path).open("w") as f:
            json.dump(follow_up_bench_cfg, f, indent=2)

    # Save an index of all runs (status and where their artifacts live) as artifact
    with open("run_index%s.json" % ("_followup" if args.followup else ""), "w") as f:
        json.dump(run_index, f, indent=2)

    # Save metric comparison report as JSON
    report_name = "metric_report.json" if not args.followup else "metric_report_followup.json"
    print(f"Saving metric report as artifact: {report_name}")
    with Path(report_name).open("w") as f:
        json.dump(metric_reports, f, indent=2)

    # Plot comparisons
    plot_name = (
        "metric_report_plots.png" if not args.followup else "metric_report_plots_followup.png"
    )
    generate_metric_plots(metric_reports, plot_name)

    # Fail collect if any required metric is not ok
    for dut, report in metric_reports.items():
        if not report.get("enforced", True):
            continue
        for metric, result in report["metrics"].items():
            if result.get("required") and result.get("status") != "ok":
                fail = True
                print(f"Required metric {metric} for DUT {dut} is not ok: {result}")

    if fail:
        print("FAIL: One or more required metrics were compared and are not ok")
    if fail_missing_comparison:
        print("FAIL: One or more runs could not be compared due to missing reference experiments")
    if fail or fail_missing_comparison:
        sys.exit(1)

    print("Done")
