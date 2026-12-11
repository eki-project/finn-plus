#!/usr/bin/env python3
"""Compare the FIFO sizing methods of a ``live_fifosizing_compare.yml`` CI run.

Every DUT is built once per method: SimFIFO (``distributed_sim``), TEG-Sim (``abstract_sim``),
TEG-MILP (``milp``) and LiveFIFO (``live_fifo``). The first three are complete builds that are
measured directly; LiveFIFO builds the design with virtual FIFOs, sizes them on the board in
the measurement job and is rebuilt with real FIFOs in the follow-up build. The script joins
the reports of all four job trees and prints, per DUT and method, the FIFO cost (predicted by
the method and of the built FIFOs), the measured performance of the final design and two
times:

* **Effective FIFO sizing time**: everything needed from scratch to obtain the depths.
  SimFIFO, TEG-Sim, TEG-MILP: the build steps before ``step_generate_hardware`` (frontend,
  streamlining, folding, estimates), HLS code generation and synthesis, and the sizing itself
  (for SimFIFO including the compilation of the node simulations). LiveFIFO: the complete
  virtual-FIFO build (up to the deployment package the board needs) plus the search on the
  board (seed, lower bounds and search; the bitstream load and the target measurement, a few
  seconds, are not recorded).
* **End-to-end build time**: from scratch to the bitstream of the sized accelerator. SimFIFO,
  TEG-Sim, TEG-MILP: their build up to ``step_synthesize_bitfile``. LiveFIFO: effective sizing
  time plus the follow-up build up to its bitstream. ``e2e cached`` assumes the follow-up
  reuses the earlier build: it leaves out the follow-up's steps before
  ``step_generate_hardware`` and its HLS code generation and synthesis (the same for the other
  methods, which have no second build).

Inputs are the ``runs_output`` trees of the four jobs, i.e. ``<tree>/run_<n>/reports/...`` (the
exchange directory of the pipeline, or the Result Collection artifacts). Files read per run:
``metadata_bench.json``, ``metadata_builder.json``, ``time_per_step.json``,
``time_per_substep.json``, ``fifo_sizing.json``, ``fifo_sizing_<strategy>.json``,
``post_synth_resources.json`` (builds); ``instrumentation_experiment/exp_itr_1/
report_experiment_instrumentation.json`` and ``experiment_fifosizing/exp_itr_1/*/*/
fifo_sizing_report.json`` (measurements).

Usage::

    python scripts/compare_fifo_sizing_methods.py \\
        --build-runs build_artifacts/runs_output \\
        --measurement-runs measurement_artifacts/runs_output \\
        --followup-build-runs build_artifacts_followup/runs_output \\
        --followup-measurement-runs measurement_artifacts_followup/runs_output \\
        --output fifo_sizing_methods.md --json fifo_sizing_methods.json
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

#: Method names of the thesis per auto_fifo_strategy, in table order
METHODS = {
    "distributed_sim": "SimFIFO",
    "abstract_sim": "TEG-Sim",
    "milp": "TEG-MILP",
    "live_fifo": "LiveFIFO",
}

#: Sizing report of a build per strategy (in its reports directory)
SIZING_REPORTS = {
    "distributed_sim": "fifo_sizing_distributed_sim.json",
    "abstract_sim": "fifo_sizing_abstract_sim.json",
    "milp": "fifo_sizing_milp.json",
}

#: Resource columns of the synthesized FIFOs (post_synth_resources.json rows of the FIFO nodes)
SYNTH_RESOURCES = ("LUT", "SRL", "FF", "BRAM_18K", "BRAM_36K", "URAM")

#: Substeps of step_generate_hardware that every method needs before it can size FIFOs
HLS_SUBSTEPS = ("hw_codegen", "mlo_stitch", "hw_ipgen")

FIRST_HW_STEP = "step_generate_hardware"
BITFILE_STEP = "step_synthesize_bitfile"


def load_json(path):
    """Parsed JSON file, or ``None`` if it does not exist or cannot be parsed."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with path.open() as f:
            return json.load(f)
    except json.JSONDecodeError:
        return None


def run_index(path):
    """Numeric run id of a ``run_<n>`` directory name."""
    m = re.search(r"run_(\d+)", path.name)
    return int(m.group(1)) if m else -1


def reports(tree, run_id):
    """Reports directory of run ``run_id`` in a ``runs_output`` tree (``None`` without tree)."""
    return None if tree is None else Path(tree) / f"run_{run_id}" / "reports"


def run_params(tree, run_id):
    """Benchmark parameters of a run from its metadata_bench.json, or ``{}``."""
    if tree is None:
        return {}
    for c in (
        Path(tree) / f"run_{run_id}" / "metadata_bench.json",
        Path(tree) / f"run_{run_id}" / "reports" / "metadata_bench.json",
    ):
        data = load_json(c)
        if data is not None:
            return data.get("params", {})
    return {}


def dut_name(params, run_id):
    """Readable DUT name: dut plus the model name for DUTs with several models."""
    dut = params.get("dut")
    if dut is None:
        return f"run_{run_id}"
    model = params.get("model_path")
    if dut in ("bnn-pynq", "transformer") and model:
        stem = Path(model).stem.replace("_qonnx", "")
        if stem == "streamlined":
            stem = Path(model).parent.name
        return f"{dut}/{stem}"
    return dut


def build_times(report_dir):
    """Times of one build from time_per_step.json and time_per_substep.json, or ``None``.

    ``pre_hw``: steps before step_generate_hardware; ``hls``: HLS code generation and
    synthesis inside it; ``sizing``: the FIFO sizing inside it (``fifo_sizing``; a follow-up
    build applies a config instead, ``fifo_config``); ``to_bitstream``: all steps up to and
    including step_synthesize_bitfile; ``total``: all steps.
    """
    if report_dir is None:
        return None
    steps = load_json(report_dir / "time_per_step.json")
    if not steps:
        return None
    sub = load_json(report_dir / "time_per_substep.json") or {}
    names = [k for k in steps if k != "total_build_time"]
    pre_hw, to_bitstream, seen_hw, seen_bit = 0.0, 0.0, False, False
    for name in names:
        if name == FIRST_HW_STEP:
            seen_hw = True
        if not seen_hw:
            pre_hw += steps[name]
        if not seen_bit:
            to_bitstream += steps[name]
        if name == BITFILE_STEP:
            seen_bit = True
    return {
        "pre_hw": pre_hw,
        "hls": sum(sub.get(k, 0.0) for k in HLS_SUBSTEPS) if sub else None,
        "sizing": sub.get("fifo_sizing") if sub else None,
        "build_simulation": sub.get("fifo_sizing.build_simulation"),
        "post_sizing": sub.get("post_sizing"),
        "hw_step": steps.get(FIRST_HW_STEP),
        "to_bitstream": to_bitstream if seen_bit else None,
        "total": steps.get("total_build_time", sum(steps[n] for n in names)),
    }


def synthesized_fifo_resources(post_synth):
    """Sum of the synthesis resources of all FIFO nodes, or ``None``."""
    if post_synth is None:
        return None
    total = dict.fromkeys(SYNTH_RESOURCES, 0)
    found = False
    for name, row in post_synth.items():
        if "StreamingFIFO" in name and isinstance(row, dict):
            found = True
            for r in SYNTH_RESOURCES:
                total[r] += int(row.get(r, 0))
    return total if found else None


def built_fifos(report_dir):
    """Cost of the FIFOs of a finished build: fifo_sizing.json and the synthesis resources."""
    if report_dir is None:
        return {}
    sizing = load_json(report_dir / "fifo_sizing.json") or {}
    return {
        "cost": sizing.get("total_fifo_cost"),
        "primitives": sizing.get("total_fifo_primitives"),
        "effective_kiB": sizing.get("total_fifo_size_effective_kiB"),
        "num_fifos": len(sizing.get("fifo_depths", {})) or None,
        "synth": synthesized_fifo_resources(load_json(report_dir / "post_synth_resources.json")),
    }


def measured(report_dir):
    """Interval and minimum latency measured on the board, or ``{}``."""
    if report_dir is None:
        return {}
    rep = load_json(
        report_dir
        / "instrumentation_experiment"
        / "exp_itr_1"
        / "report_experiment_instrumentation.json"
    )
    if not rep:
        return {}
    return {"interval": rep.get("interval_cycles"), "min_latency": rep.get("min_latency_cycles")}


def live_search_report(report_dir, selected=None):
    """The search report of a live sizing run: the one the follow-up was built from.

    ``selected`` is ``<strategy>/<stop condition>`` from the follow-up parameters; without it
    the choice of the collector is repeated (cheapest primitive cost, ``both`` preferred).
    """
    if report_dir is None:
        return None, None
    base = report_dir / "experiment_fifosizing" / "exp_itr_1"
    found = {
        f"{p.parent.parent.name}/{p.parent.name}": load_json(p)
        for p in sorted(base.glob("*/*/fifo_sizing_report.json"))
    }
    found = {k: v for k, v in found.items() if v}
    if not found:
        return None, None
    if selected in found:
        return found[selected], selected
    keys = [k for k in found if k.endswith("/both")] or list(found)

    def cost(key):
        """Primitive cost of a search result, its realized storage without cost tables."""
        prim = found[key].get("primitive_cost") or {}
        value = prim.get("scalar", found[key].get("fifo_size_total_kB"))
        return value if value is not None else math.inf

    best = min(keys, key=cost)
    return found[best], best


def followup_map(tree):
    """Original run id -> (follow-up run id, its params) for every follow-up build run."""
    out = {}
    if tree is None:
        return out
    for run_dir in sorted(Path(tree).glob("run_*"), key=run_index):
        fid = run_index(run_dir)
        params = run_params(tree, fid)
        orig = params.get("followup_of_run")
        if orig is None:
            m = re.search(r"followup_inputs/run_(\d+)/", str(params.get("fifo_config_file", "")))
            orig = int(m.group(1)) if m else None
        if orig is not None:
            out[int(orig)] = (fid, params)
    return out


def add(*values):
    """Sum, or ``None`` if any part is missing."""
    if any(v is None for v in values):
        return None
    return float(sum(values))


def collect_rows(args):
    """One record per (DUT, method)."""
    rows = []
    followups = followup_map(args.followup_build_runs)
    for run_dir in sorted(Path(args.build_runs).glob("run_*"), key=run_index):
        rid = run_index(run_dir)
        params = run_params(args.build_runs, rid)
        strategy = params.get("auto_fifo_strategy")
        if strategy not in METHODS:
            continue
        build_dir = reports(args.build_runs, rid)
        builder = load_json(build_dir / "metadata_builder.json") or {}
        times = build_times(build_dir)
        row = {
            "run": rid,
            "dut": dut_name(params, rid),
            "method": METHODS[strategy],
            "strategy": strategy,
            "build_status": builder.get("status", "missing"),
            "times": {"build": times},
        }
        if strategy != "live_fifo":
            sizing = load_json(build_dir / SIZING_REPORTS[strategy]) or {}
            row["predicted_cost"] = (sizing.get("cost") or {}).get("total_cost")
            row["target_interval"] = sizing.get("target_interval_cycles")
            if strategy == "milp":
                row["milp"] = {
                    k: sizing.get(k)
                    for k in ("proven_optimal", "optimal_over", "solver_status", "error")
                }
            row["built"] = built_fifos(build_dir)
            row["measured"] = measured(reports(args.measurement_runs, rid))
            if times:
                eff = add(times["pre_hw"], times["hls"], times["sizing"])
                e2e = times["to_bitstream"]
                row["times"].update({"sizing": eff, "e2e": e2e, "e2e_cached": e2e})
        else:
            fid, fparams = followups.get(rid, (None, {}))
            search, selected = live_search_report(
                reports(args.measurement_runs, rid), fparams.get("followup_search")
            )
            s = (search or {}).get("search", {})
            prim = (search or {}).get("primitive_cost") or {}
            row["predicted_cost"] = prim.get("scalar")
            row["target_interval"] = (search or {}).get("target_interval_cycles")
            row["live"] = {
                "search": selected,
                "evaluations": s.get("num_evaluations"),
                "optimal_proven": s.get("optimal_proven"),
                "budget_exhausted": s.get("budget_exhausted"),
                "virtual_interval": (search or {}).get("final_interval_cycles"),
            }
            fu_dir = reports(args.followup_build_runs, fid) if fid is not None else None
            fu_times = build_times(fu_dir)
            row["followup_run"] = fid
            row["built"] = built_fifos(fu_dir)
            row["measured"] = measured(
                reports(args.followup_measurement_runs, fid) if fid is not None else None
            )
            board = s.get("duration_s")
            row["times"].update({"followup_build": fu_times, "board_search": board})
            if times:
                # the virtual-FIFO build has to produce the driver and deployment package too
                eff = add(times["total"], board)
                row["times"]["sizing"] = eff
                if fu_times:
                    row["times"]["e2e"] = add(eff, fu_times["to_bitstream"])
                    row["times"]["e2e_cached"] = add(
                        eff,
                        fu_times["to_bitstream"],
                        -fu_times["pre_hw"],
                        None if fu_times["hls"] is None else -fu_times["hls"],
                    )
        rows.append(row)
    order = list(METHODS.values())
    return sorted(rows, key=lambda r: (r["dut"], order.index(r["method"])))


def fmt(x, digits=0):
    """Number or ``-``."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:,.{digits}f}"
    return str(x)


def fmt_h(seconds):
    """Duration in hours (minutes below one hour)."""
    if seconds is None:
        return "-"
    return f"{seconds / 60:.0f} min" if seconds < 3600 else f"{seconds / 3600:.2f} h"


def status(row):
    """Short outcome of a run: build failure, MILP proof, LiveFIFO search outcome."""
    if row["build_status"] != "ok":
        return f"build {row['build_status']}"
    if row["method"] == "TEG-MILP":
        milp = row.get("milp") or {}
        return "optimal" if milp.get("proven_optimal") else "not proven"
    if row["method"] == "LiveFIFO":
        live = row.get("live") or {}
        if row.get("followup_run") is None:
            return "no follow-up"
        if live.get("optimal_proven"):
            return "optimal"
        return "budget" if live.get("budget_exhausted") else "done"
    return "ok"


def markdown(rows):
    """Per-DUT table plus totals over the DUTs that every method completed."""
    header = [
        "DUT",
        "method",
        "status",
        "predicted cost",
        "built cost",
        "FIFO LUT",
        "FIFO BRAM18",
        "FIFO URAM",
        "target",
        "interval",
        "min latency",
        "sizing",
        "e2e",
        "e2e cached",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        synth = (r.get("built") or {}).get("synth") or {}
        bram = None
        if synth:
            bram = synth.get("BRAM_18K", 0) + 2 * synth.get("BRAM_36K", 0)
        meas = r.get("measured") or {}
        t = r["times"]
        lines.append(
            "| "
            + " | ".join(
                [
                    r["dut"],
                    r["method"],
                    status(r),
                    fmt(r.get("predicted_cost")),
                    fmt((r.get("built") or {}).get("cost")),
                    fmt(synth.get("LUT")),
                    fmt(bram),
                    fmt(synth.get("URAM")),
                    fmt(r.get("target_interval")),
                    fmt(meas.get("interval")),
                    fmt(meas.get("min_latency")),
                    fmt_h(t.get("sizing")),
                    fmt_h(t.get("e2e")),
                    fmt_h(t.get("e2e_cached")),
                ]
            )
            + " |"
        )
    by_dut = {}
    for r in rows:
        by_dut.setdefault(r["dut"], {})[r["method"]] = r

    def finished(x):
        """Whether a run has a built FIFO cost and all times."""
        t = x["times"]
        return bool((x.get("built") or {}).get("cost")) and None not in (
            t.get("sizing"),
            t.get("e2e"),
            t.get("e2e_cached"),
        )

    complete = [
        d
        for d, m in by_dut.items()
        if len(m) == len(METHODS) and all(finished(x) for x in m.values())
    ]
    lines += ["", f"DUTs every method completed: {len(complete)} of {len(by_dut)}"]
    if complete:
        lines += [
            f"({', '.join(complete)})",
            "",
            "| method | built cost | sizing | e2e | e2e cached |",
            "|---|---|---|---|---|",
        ]
        for method in METHODS.values():
            sel = [by_dut[d][method] for d in complete]
            lines.append(
                f"| {method} | {fmt(sum(x['built']['cost'] for x in sel))} | "
                f"{fmt_h(sum(x['times']['sizing'] for x in sel))} | "
                f"{fmt_h(sum(x['times']['e2e'] for x in sel))} | "
                f"{fmt_h(sum(x['times']['e2e_cached'] for x in sel))} |"
            )
    lines += [
        "",
        "Cost in LUT equivalents of the target device (primitive cost of fifo.sv). Predicted: "
        "what the method's search reported; built: the FIFOs of the final build "
        "(fifo_sizing.json). Interval and minimum latency in cycles, measured on the board on "
        "the final build (LiveFIFO: the follow-up build). Sizing = effective FIFO sizing time, "
        "e2e = end-to-end build time to the bitstream, e2e cached = without the follow-up "
        "build's frontend steps and HLS synthesis (see the script docstring).",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-runs", required=True, type=Path)
    parser.add_argument("--measurement-runs", type=Path)
    parser.add_argument("--followup-build-runs", type=Path)
    parser.add_argument("--followup-measurement-runs", type=Path)
    parser.add_argument("--output", type=Path, help="Markdown table (stdout if omitted)")
    parser.add_argument("--json", type=Path, help="all collected values per run")
    args = parser.parse_args(argv)
    rows = collect_rows(args)
    if not rows:
        print("no runs with a known auto_fifo_strategy found", file=sys.stderr)
        return 1
    text = markdown(rows)
    if args.output:
        args.output.write_text(text)
    else:
        print(text)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
