# Copyright (C) 2026, Paderborn University
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""End-to-end FIFO sizing of the regression models with the TEG strategies.

The models, folding and specialisation configs are the ones of the CI regression benchmark
(``ci/cfg/regression_small.yml``: ``models/bnn-pynq/*``; ``regression_large.yml``:
``models/mobilenetv1``, ``models/resnet18``; DVC-managed; build recipes from
``src/finn/benchmarking/dut/*.yml``). The references are the ``fifo_sizing.json`` reports
of the ``distributed_sim`` strategy from a regression pipeline (``baselines/``: PR #334
pipeline 168645, DVC experiments ``CI_168648_2``/``_5`` and ``CI_168649_0``/``_1``), so this
test does not re-run the RTL-based sizing. The build runs the flow up to and including
``step_generate_hardware`` (HLS synthesis of every node plus the sizing) and compares the
total FIFO cost of the resulting ``fifo_sizing.json`` with the reference.
"""

import pytest

import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.util.basic import make_build_dir

pytestmark = [
    pytest.mark.fpgadataflow,
    pytest.mark.fifo_model,
    pytest.mark.vivado,
    pytest.mark.slow,
]

BASELINES = Path(__file__).resolve().parent / "baselines"


def models_root() -> Path:
    """Directory holding the DVC-managed ``models/`` tree of the checkout.

    The tests may run from the installed ``finn-plus-tests`` wheel (CI), where the
    repository is only available through ``CI_PROJECT_DIR``; ``FINN_MODELS_DIR`` overrides.
    """
    candidates = [
        os.environ.get("FINN_MODELS_DIR"),
        (os.environ.get("CI_PROJECT_DIR") or "")
        and str(Path(os.environ["CI_PROJECT_DIR"]) / "models"),
        str(Path(__file__).resolve().parents[3] / "models"),
        str(Path.cwd() / "models"),
    ]
    for c in candidates:
        if c and (Path(c) / "bnn-pynq").is_dir():
            return Path(c)
    return Path(candidates[2])


MODELS = models_root()


def ensure_model(path: Path) -> str:
    """Pull a missing DVC-managed model into the checkout (``dvc pull <file>.dvc``).

    Returns the DVC output (empty when nothing was attempted). Concurrent test workers
    serialise on a lock file next to the model.
    """
    # the model file itself or, for a DVC directory import (models/transformer/
    # finn-transformers.dvc), the nearest tracked ancestor directory
    dvc_file = next(
        (
            p.with_name(p.name + ".dvc")
            for p in (path, *path.parents)
            if p.with_name(p.name + ".dvc").is_file()
        ),
        path.with_name(path.name + ".dvc"),
    )
    dvc = shutil.which("dvc")
    if path.is_file() or not dvc_file.is_file() or dvc is None:
        return ""
    repo_root = next((p for p in path.parents if (p / ".dvc").is_dir()), None)
    if repo_root is None:
        return "no .dvc directory above the model"
    # next to the .dvc file: the model's own directory does not exist before a directory
    # import has been pulled
    lock = dvc_file.with_name(dvc_file.name + ".teg.lock")
    with lock.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if path.is_file():
            return ""
        proc = subprocess.run(
            [dvc, "pull", str(dvc_file.relative_to(repo_root))],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    return f"dvc pull rc={proc.returncode}: {(proc.stdout + proc.stderr).strip()[-400:]}"


def describe_missing(path: Path) -> str:
    """Explain why a DVC-managed model file is not usable (for the skip message)."""
    parts = []
    try:
        parts.append(f"lexists={path.is_symlink() or path.exists()}")
        if path.is_symlink():
            target = path.readlink()
            parts.append(f"symlink -> {target} (target exists: {target.exists()})")
        path.stat()
    except OSError as exc:
        parts.append(f"stat: {exc}")
    try:
        parts.append(f"dir: {sorted(q.name for q in path.parent.iterdir())[:24]}")
    except OSError as exc:
        parts.append(f"listdir: {exc}")
    for var in ("FINN_MODELS_DIR", "CI_PROJECT_DIR", "CI_DVC_CACHE_DIR"):
        parts.append(f"{var}={os.environ.get(var)!r}")
    return "; ".join(parts)


#: relative margin by which the TEG sizing may cost more than the distributed_sim reference
COST_TOLERANCE = 0.05

BNN_PYNQ_STEPS = [
    "finn.builder.custom_step_library.general.add_preproc_divide_by_255",
    "finn.builder.custom_step_library.general.add_postproc_top1",
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "step_convert_to_hw",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_generate_hardware",
]
MOBILENET_STEPS = [  # dut/mobilenetv1.yml
    "finn.builder.custom_step_library.mobilenet.step_mobilenet_streamline",
    "finn.builder.custom_step_library.mobilenet.step_mobilenet_lower_convs",
    "finn.builder.custom_step_library.mobilenet.step_mobilenet_convert_to_hw_layers_separate_th",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_generate_hardware",
]
RESNET_STEPS = [  # dut/resnet18.yml
    "step_qonnx_to_finn",
    "step_tidy_up",
    "finn.builder.custom_step_library.resnet.step_resnet_tidy",
    "finn.builder.custom_step_library.resnet.step_resnet_streamline",
    "step_convert_to_hw",
    "finn.builder.custom_step_library.resnet.step_resnet_convert_to_hw",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_generate_hardware",
]


def _bnn_pynq(name: str) -> dict:
    return {
        "model": MODELS / "bnn-pynq" / f"{name}_qonnx.onnx",
        "folding": MODELS / "bnn-pynq" / f"{name}_folding_config.json",
        "specialize": MODELS / "bnn-pynq" / f"{name}_specialize_layers.json",
        "steps": BNN_PYNQ_STEPS,
        "extra": {},
    }


#: build recipes of the regression models (board and clock: the CI defaults, RFSoC2x2 / 10 ns)
DUTS: dict[str, dict] = {
    "tfc-w1a1": _bnn_pynq("tfc-w1a1"),
    "cnv-w1a1": _bnn_pynq("cnv-w1a1"),
    "mobilenetv1": {
        "model": MODELS / "mobilenetv1" / "mobilenetv1-w4a4_pre_post_tidy_opset-11.onnx",
        "folding": MODELS / "mobilenetv1" / "ZCU102_folding_config_live_fifo.json",
        "specialize": MODELS / "mobilenetv1" / "ZCU102_specialize_layers.json",
        "steps": MOBILENET_STEPS,
        "extra": {},
    },
    "resnet18": {
        "model": MODELS / "resnet18" / "resnet18_w3a3_cifar100.onnx",
        "folding": MODELS / "resnet18" / "resnet18_folding_config.json",
        "specialize": MODELS / "resnet18" / "resnet18_specialize_layers.json",
        "steps": RESNET_STEPS,
        "extra": {"standalone_thresholds": True},
    },
}


def load_baseline(name: str) -> dict:
    """The ``fifo_sizing.json`` report of the distributed_sim baseline."""
    with (BASELINES / f"{name}_fifo_sizing_distributed_sim.json").open() as f:
        return json.load(f)


def build_with_strategy(name: str, strategy: str) -> tuple[dict, dict, float]:
    """Run the build flow up to hardware generation and return (``fifo_sizing.json``, the
    strategy's report, time)."""
    dut = DUTS[name]
    model_path = Path(dut["model"])
    pulled = ensure_model(model_path)
    if not model_path.is_file():
        pytest.skip(f"{model_path} not available: {describe_missing(model_path)}; {pulled}")
    out_dir = Path(make_build_dir(f"teg_e2e_{name}_{strategy}_"))
    cfg = build_cfg.DataflowBuildConfig(
        output_dir=str(out_dir),
        board="RFSoC2x2",
        synth_clk_period_ns=10.0,
        folding_config_file=str(dut["folding"]),
        specialize_layers_config_file=str(dut["specialize"]),
        auto_fifo_depths=True,
        auto_fifo_strategy=build_cfg.AutoFIFOSizingMethod(strategy),
        teg_milp_fallback_to_abstract_sim=False,
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
        steps=dut["steps"],
        **dut["extra"],
    )
    t0 = time.time()
    build.build_dataflow_cfg(str(model_path), cfg)
    dt = time.time() - t0
    with (out_dir / "report" / "fifo_sizing.json").open() as f:
        sizing = json.load(f)
    report_name = {"abstract_sim": "fifo_sizing_abstract_sim.json", "milp": "fifo_sizing_milp.json"}
    with (out_dir / "report" / report_name[strategy]).open() as f:
        report = json.load(f)
    return sizing, report, dt


def compare_to_baseline(name: str, sizing: dict, baseline: dict) -> str:
    """Tabulate both FIFO configurations and assert that the TEG sizing costs no more.

    Both ``fifo_sizing.json`` reports carry the primitive cost of every FIFO under the weights
    of the same device (``fifo_costs``, ``total_fifo_cost``). The comparison is on the total,
    not per FIFO: a configuration may hold a burst in a different place, e.g. in front of a
    sliding window generator instead of behind it, where the same backlog takes fewer tokens.
    Per-FIFO differences are printed; whether the configuration reaches the bottleneck interval
    on the board is measured by the regression benchmark.
    """
    depths = {k: int(v) for k, v in sizing["fifo_depths"].items()}
    base = {k: int(v) for k, v in baseline["fifo_depths"].items()}
    assert set(depths) == set(base), (
        f"{name}: FIFO set differs from baseline: only in result {set(depths) - set(base)}, "
        f"only in baseline {set(base) - set(depths)}"
    )
    assert sizing["fifo_cost_weights"] == baseline["fifo_cost_weights"], (
        f"{name}: cost weights differ from the baseline's: {sizing['fifo_cost_weights']} vs "
        f"{baseline['fifo_cost_weights']}"
    )
    cost, base_cost = sizing["fifo_costs"], baseline["fifo_costs"]
    lines = [f"{'FIFO':28s} {'baseline':>9s} {'teg':>7s} {'cost_b':>9s} {'cost_t':>9s}"]
    for k in base:
        mark = "" if depths[k] == base[k] else "  *"
        lines.append(
            f"{k:28s} {base[k]:9d} {depths[k]:7d} {base_cost[k]:9.1f} {cost[k]:9.1f}{mark}"
        )
    total, base_total = float(sizing["total_fifo_cost"]), float(baseline["total_fifo_cost"])
    lines.append(f"{'total cost':28s} {'':9s} {'':7s} {base_total:9.1f} {total:9.1f}")
    table = "\n".join(lines)
    print(f"\n{name}:\n{table}")
    assert total <= base_total * (1 + COST_TOLERANCE), (
        f"{name}: TEG sizing costs {total:.1f}, more than {COST_TOLERANCE:.0%} above the "
        f"distributed_sim baseline ({base_total:.1f}):\n{table}"
    )
    return table


# The HLS synthesis of the larger models (the templates read the Vitis reports) takes about
# an hour each, so they are excluded from the CI test variants and run on request only
E2E_MODELS = [
    "tfc-w1a1",
    "cnv-w1a1",
    pytest.param("mobilenetv1", marks=pytest.mark.xslow),
    pytest.param("resnet18", marks=pytest.mark.xslow),
]


@pytest.mark.parametrize("name", E2E_MODELS)
def test_teg_abstract_sim_end_to_end(name: str) -> None:
    """``abstract_sim`` costs no more than the ``distributed_sim`` sizing."""
    baseline = load_baseline(name)
    sizing, report, dt = build_with_strategy(name, "abstract_sim")
    print(
        f"\n{name} abstract_sim: {report['simulations']} simulations, search "
        f"{report['search_time_s']:.1f} s, build {dt:.0f} s, "
        f"interval {report['final_interval_cycles']} cycles"
    )
    compare_to_baseline(name, sizing, baseline)


@pytest.mark.parametrize("name", E2E_MODELS)
def test_teg_milp_report_end_to_end(name: str) -> None:
    """``milp`` produces the instance-size report; it solves only when the instance is small."""
    cfg_strategy = "milp"
    try:
        sizing, report, _dt = build_with_strategy(name, cfg_strategy)
    except Exception as exc:  # the size report is the deliverable even on abort
        msg = str(exc)
        assert "MILP instance too large" in msg, msg
        pytest.skip(f"{name}: MILP too large, size report only: {msg[:200]}")
        return
    print(f"\n{name} milp: {json.dumps(report['instance'])}, solve {report.get('solve_time_s')} s")
    assert report["solved"] and report["verified"]
    compare_to_baseline(name, sizing, load_baseline(name))
