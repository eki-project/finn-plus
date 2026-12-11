"""Joining synthesized bench results with exported candidates (``finn nas fidelity``)."""

import pytest

import csv
import json
from click.testing import CliRunner
from pathlib import Path

from finn.interface.run_finn import nas_fidelity
from finn.nas import OracleConfig
from finn.nas.cost import ANALYTICAL
from finn.nas.evaluate import CandidateEvaluation
from finn.nas.experiments.fidelity import (
    BUILD_ESTIMATE,
    CANDIDATES_FILE,
    EXPORT_SUMMARY_FILE,
    by_category,
    category_of,
    error_metrics,
    join,
    normalize,
    read_builds,
    run_fidelity,
)
from finn.nas.experiments.sampling import RECORDS_FILE, append_records
from finn.nas.result import EvalResult

pytest.importorskip("brevitas")
qor_sets = pytest.importorskip("tests.nas.qor_sets")

FPGA_PART = "xczu28dr-ffvg1517-2-e"


def _candidate(index: int, lut: float, cycles: int = 1000) -> CandidateEvaluation:
    """A candidate of one MVAU (``lut``), one SWG (half of it) and a thresholding layer."""
    entry = {"op_type": "x", "backend": "hls", "operator": None}
    record = qor_sets.make_record(
        f"cand{index}",
        {
            "MVAU_hls_0": (entry, qor_sets.analytical_row(lut, bram=2.0)),
            "ConvolutionInputGenerator_rtl_0": (entry, qor_sets.analytical_row(lut / 2)),
            "Thresholding_rtl_0": (entry, qor_sets.analytical_row(10.0)),
        },
        max_cycles=cycles,
    )
    analytical = record.result.estimates[ANALYTICAL]
    # a recorded empirical set that estimates every MVAU 20 % higher
    per_node = {n: dict(r) for n, r in analytical["per_node"].items()}
    per_node["MVAU_hls_0"]["LUT"] = 1.2 * lut
    total = dict(analytical["total"], LUT=analytical["total"]["LUT"] + 0.2 * lut)
    record.result.estimates["trees"] = {"total": total, "per_node": per_node}
    return record


def _write_export(directory: Path, records: list[CandidateEvaluation], budget: dict) -> Path:
    directory.mkdir(parents=True)
    append_records(directory / RECORDS_FILE, records)
    oracle = OracleConfig(fpga_part=FPGA_PART, resource_budget=budget)
    summary = {"count": len(records), "oracle": oracle.to_dict()}
    (directory / EXPORT_SUMMARY_FILE).write_text(json.dumps(summary))
    return directory


def _write_build(
    results: Path,
    run_id: int,
    record: CandidateEvaluation,
    lut_factor: float | None = 1.0,
    status: str = "ok",
    interval: int | None = None,
    wns: float = 0.3,
    device_level: bool = True,
) -> None:
    """Write the reports ``finn bench`` leaves for one run (``lut_factor`` None: no synthesis).

    The synthesized MVAU has ``lut_factor`` times the analytical LUTs; the stitched IP also
    holds a FIFO (40 LUT), a width converter (10 LUT) and the TLastMarker of the bench flow
    (4 LUT), none of which the oracle knows.
    """
    reports = results / "build_artifacts" / "runs_output" / f"run_{run_id}" / "reports"
    reports.mkdir(parents=True)
    params = {"dut": "nas_candidate", "model_path": f"/share/export/{record.hash[:16]}.onnx"}
    metadata = {"run_id": run_id, "task_id": 0, "params": params, "status": status}
    (reports / "metadata_bench.json").write_text(json.dumps(metadata))
    builder = "failed" if status == "failed" else "ok"
    (reports / "metadata_builder.json").write_text(json.dumps({"status": builder}))
    analytical = record.result.estimates[ANALYTICAL]["per_node"]
    estimate = {n: dict(r) for n, r in analytical.items()}
    estimate["total"] = record.result.estimates[ANALYTICAL]["total"]
    (reports / "estimate_layer_resources.json").write_text(json.dumps(estimate))
    if lut_factor is None:
        return
    mvau = lut_factor * analytical["MVAU_hls_0"]["LUT"]
    swg = analytical["ConvolutionInputGenerator_rtl_0"]["LUT"]
    instances = {
        "(top)": {"LUT": mvau + swg + 10 + 40 + 10 + 4, "BRAM_36K": 1, "BRAM_18K": 0, "DSP": 0},
        "MVAU_hls_0": {"LUT": mvau, "FF": 5, "BRAM_36K": 1, "BRAM_18K": 0, "DSP": 0},
        "ConvolutionInputGenerator_rtl_0": {"LUT": swg, "BRAM_36K": 0, "BRAM_18K": 0, "DSP": 0},
        "Thresholding_rtl_0": {"LUT": 10, "BRAM_36K": 0, "BRAM_18K": 0, "DSP": 0},
        "StreamingFIFO_rtl_0": {"LUT": 40, "BRAM_36K": 0, "BRAM_18K": 0, "DSP": 0},
        "StreamingDataWidthConverter_rtl_0": {"LUT": 10, "BRAM_36K": 0, "BRAM_18K": 0, "DSP": 0},
        "TLastMarker_0": {"LUT": 4, "BRAM_36K": 0, "BRAM_18K": 0, "DSP": 0},
    }
    report = {"0": instances} if device_level else instances
    (reports / "post_synth_resources_dcp.json").write_text(json.dumps(report))
    ooc = {
        "LUT": instances["(top)"]["LUT"],
        "LUTRAM": 3,
        "FF": 100,
        "DSP": 0,
        "BRAM": 1,
        "BRAM_18K": 0,
        "BRAM_36K": 1,
        "URAM": 0,
        "WNS": wns,
        "fmax_mhz": 250.0,
    }
    (reports / "ooc_synth_and_timing.json").write_text(json.dumps(ooc))
    if interval is not None:
        streams = [
            {
                "name": "out0",
                "samples": 4,
                "intervals": [interval],
                "throughput_fps": 2e8 / interval,
            }
        ]
        (reports / "rtlsim_performance.json").write_text(json.dumps(streams))


@pytest.mark.util
class TestReports:
    """Reading and normalizing the reports of a build."""

    def test_normalize_and_categories(self) -> None:
        row = {"LUT": 10, "BRAM_18K": 1, "BRAM_36K": 2, "DSP48E": 3, "FF": 9, "WNS": 0.1, "x": "y"}
        assert normalize(row) == {"LUT": 10.0, "BRAM_18K": 5.0, "DSP": 3.0}
        assert category_of("StreamingDataflowPartition_1_MVAU_rtl_3") == "MVAU"
        assert category_of("StreamingDataWidthConverter_hls_0") == "DWC"
        assert category_of("TLastMarker_0") == "TLastMarker"
        assert category_of("StreamingConcat_hls_0") == "Other"
        table = by_category(
            {
                "(top)": {"LUT": 99},
                "total": {"LUT": 99},
                "MVAU_hls_0": {"LUT": 1},
                "MVAU_rtl_1": {"LUT": 2, "BRAM_36K": 1},
                "Pool_hls_0": {"LUT": 4},
            }
        )
        assert table == {"MVAU": {"LUT": 3.0, "BRAM_18K": 2.0}, "Pool": {"LUT": 4.0}}

    def test_error_metrics(self) -> None:
        metrics = error_metrics([(110.0, 100.0), (180.0, 200.0), (300.0, 300.0), (5.0, 0.0)])
        assert metrics["n"] == 4 and metrics["n_nonzero"] == 3
        assert metrics["mape"] == pytest.approx(100 * (0.1 + 0.1 + 0.0) / 3)
        assert metrics["bias_median"] == pytest.approx(0.0)
        assert metrics["mae"] == pytest.approx((10 + 20 + 0 + 5) / 4)
        assert metrics["spearman"] == pytest.approx(1.0)
        empty = error_metrics([])
        assert empty["n"] == 0 and empty["mape"] is None and empty["spearman"] is None
        assert error_metrics([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])["spearman"] is None

    def test_builds_are_matched_by_model_name(self, tmp_path: Path) -> None:
        records = [_candidate(i, 100.0 * (i + 1)) for i in range(3)]
        results = tmp_path / "results"
        _write_build(results, 0, records[0], interval=1100)
        _write_build(results, 1, records[1], lut_factor=None, status="failed")
        _write_build(results, 5, records[1], device_level=False)  # the retried run
        builds = read_builds(results)
        assert set(builds) == {f"{r.hash[:16]}.onnx" for r in records[:2]}
        first = builds[f"{records[0].hash[:16]}.onnx"]
        assert first.total() == {"LUT": 214.0, "BRAM_18K": 2.0, "DSP": 0.0, "URAM": 0.0}
        assert first.layers() == {"LUT": 160.0, "BRAM_18K": 2.0, "DSP": 0.0, "URAM": 0.0}
        assert first.simulated() == {"interval_cycles": 1100.0, "throughput_fps": 2e8 / 1100}
        retried = builds[f"{records[1].hash[:16]}.onnx"]
        assert retried.run_id == 5 and retried.synthesized and retried.simulated() is None
        assert retried.layers()["LUT"] == 200 + 100 + 10
        # the runs_output tree itself (an artifact download) is accepted as well
        assert set(read_builds(results / "build_artifacts")) == set(builds)
        with pytest.raises(ValueError, match="no bench runs"):
            read_builds(tmp_path)

        joined = join(records, builds)
        assert [j.build is not None for j in joined] == [True, True, False]
        assert set(joined[0].estimates) == {ANALYTICAL, "trees", BUILD_ESTIMATE}
        assert joined[0].estimates[BUILD_ESTIMATE]["total"]["LUT"] == 160.0
        assert set(joined[2].estimates) == {ANALYTICAL, "trees"}


@pytest.mark.util
class TestFidelity:
    """The report over a synthetic export and its bench results."""

    def _setup(self, tmp_path: Path) -> tuple[Path, Path, list[CandidateEvaluation]]:
        records = [_candidate(i, 100.0 * 2**i, cycles=1000 * (i + 1)) for i in range(6)]
        export = _write_export(tmp_path / "export", records, {"LUT": 2000.0})
        results = tmp_path / "results"
        # synthesized MVAUs are 20 % larger than the analytical estimate; candidate 3 misses
        # the simulated interval and timing, 4 fails to build, 5 was never run
        _write_build(results, 0, records[0], 1.2, interval=1000)
        _write_build(results, 1, records[1], 1.2, interval=2000)
        _write_build(results, 2, records[2], 1.2, interval=3000)
        _write_build(results, 3, records[3], 1.2, interval=6000, wns=-0.4)
        _write_build(results, 4, records[4], None, status="failed")
        return export, results, records

    def test_report(self, tmp_path: Path) -> None:
        export, results, records = self._setup(tmp_path)
        rescored = tmp_path / "rescored_tabpfn.jsonl"
        with rescored.open("w") as f:
            for record in records:
                analytical = record.result.estimates[ANALYTICAL]
                row = {"cost_model": "tabpfn", "hash": record.hash, **analytical}
                f.write(json.dumps(row) + "\n")
        out = tmp_path / "fidelity"
        report = run_fidelity(export, results, out, rescored=[rescored])
        assert report["cost_models"] == [ANALYTICAL, "trees", "tabpfn", BUILD_ESTIMATE]

        builds = report["builds"]
        assert (builds["exported"], builds["finished"], builds["built"]) == (6, 5, 4)
        assert builds["without_run"] == [f"{records[5].hash[:16]}.onnx"]
        assert builds["build_failed"] == [f"{records[4].hash[:16]}.onnx"]
        assert builds["build_failed_rate"] == pytest.approx(0.2)
        assert builds["timing"] == {"n": 4, "met": 3, "met_rate": 0.75}
        # budget 2000 LUT on the layers: candidate 3 has 1.2*800 + 400 + 10 = 1370 (within),
        # nothing built is over; the failed build is the only false-feasible candidate
        assert builds["budget"] == {"LUT": 2000.0}
        assert builds["over_budget_after_synthesis"] == []
        assert builds["false_feasible"] == 1 and builds["false_feasible_rate"] == pytest.approx(0.2)

        analytical = report["resources"][ANALYTICAL]
        trees = report["resources"]["trees"]
        # the empirical set is exact on the MVAU, the analytical model 1/1.2 - 1 = -16.7 % off
        assert trees["categories"]["MVAU"]["LUT"]["mape"] == pytest.approx(0.0, abs=1e-9)
        assert analytical["categories"]["MVAU"]["LUT"]["mape"] == pytest.approx(100 / 6)
        assert analytical["categories"]["MVAU"]["LUT"]["bias_median"] == pytest.approx(-1 / 6)
        assert analytical["categories"]["SWG"]["LUT"]["mape"] == pytest.approx(0.0)
        assert analytical["categories"]["MVAU"]["BRAM_18K"]["mae"] == pytest.approx(0.0)
        assert trees["layers"]["LUT"]["mape"] == pytest.approx(0.0, abs=1e-9)
        assert trees["layers"]["LUT"]["n"] == 4
        assert trees["layers"]["LUT"]["spearman"] == pytest.approx(1.0)
        # against the whole stitched IP every cost model misses the FIFO and the DWC
        assert trees["total"]["LUT"]["bias_median"] < 0
        assert analytical["total"]["LUT"]["mape"] > trees["total"]["LUT"]["mape"] > 0
        assert not {"FIFO", "DWC", "TLastMarker"} & set(analytical["categories"])
        assert report["resources"]["tabpfn"]["layers"] == analytical["layers"]
        assert report["resources"][BUILD_ESTIMATE]["layers"] == analytical["layers"]

        throughput = report["throughput"]
        assert throughput["n"] == 4
        assert throughput["interval_ratio_median"] == pytest.approx(1.0)
        assert throughput["interval_ratio_max"] == pytest.approx(1.5)
        assert throughput["slower_than_estimated"] == pytest.approx(0.25)
        assert throughput["target_missed"] == pytest.approx(0.5)  # target_cycles is 2000

        assert json.loads((out / "fidelity.json").read_text())["cost_models"] == (
            report["cost_models"]
        )
        text = (out / "fidelity.md").read_text()
        assert "| trees | MVAU | LUT |" in text and "false feasible" in text
        with (out / CANDIDATES_FILE).open() as f:
            table = list(csv.DictReader(f))
        assert [row["status"] for row in table] == ["ok", "ok", "ok", "ok", "failed", "no run"]
        assert float(table[0]["synth_layers.LUT"]) == pytest.approx(180.0)
        assert float(table[0]["trees.LUT"]) == pytest.approx(180.0)
        assert table[5]["synth_total.LUT"] == "" and float(table[5]["analytical.LUT"]) == 4810.0
        for name in (
            "fidelity_lut_total",
            "fidelity_lut_layers",
            "fidelity_bram_18k_total",
            "fidelity_throughput",
        ):
            assert (out / f"{name}.png").stat().st_size > 1000
            assert (out / f"{name}.pdf").exists()
            assert f"{name}.png" in report["figures"]

    def test_budget_violations_per_cost_model(self, tmp_path: Path) -> None:
        export, results, _ = self._setup(tmp_path)
        # layers of the built candidates: 180, 350, 690, 1370; estimates: analytical 160, 310,
        # 610, 1210 and trees = the synthesized values
        report = run_fidelity(export, results, tmp_path / "out", budget={"LUT": 650.0})
        builds = report["builds"]
        assert len(builds["over_budget_after_synthesis"]) == 2
        assert builds["false_feasible"] == 3 and builds["false_feasible_rate"] == pytest.approx(0.6)
        violations = builds["budget_violations"]
        assert violations[ANALYTICAL] == {
            "estimated_within_budget": 3,
            "synthesized_over_budget": 1,
            "rate": pytest.approx(1 / 3),
        }
        assert violations["trees"] == {
            "estimated_within_budget": 2,
            "synthesized_over_budget": 0,
            "rate": 0.0,
        }

    def test_records_without_the_estimates_table(self, tmp_path: Path) -> None:
        # records written before every cost model was recorded only have resources_total
        records = [_candidate(i, 100.0 * (i + 1)) for i in range(3)]
        for record in records:
            record.result.estimates = {}
            record.result.node_features = {}
        export = _write_export(tmp_path / "export", records, {})
        results = tmp_path / "results"
        for index, record in enumerate(records):
            analytical = record.result.resources_per_node
            record.result.estimates = {ANALYTICAL: {"per_node": analytical, "total": {}}}
            record.result.estimates[ANALYTICAL]["total"] = record.result.resources_total
            _write_build(results, index, record)
        report = run_fidelity(export, results, tmp_path / "out")
        assert report["cost_models"] == [ANALYTICAL, BUILD_ESTIMATE]
        assert report["resources"][ANALYTICAL]["layers"]["LUT"]["mape"] == pytest.approx(0.0)
        assert report["builds"]["budget"] is None and report["builds"]["false_feasible"] == 0
        assert report["throughput"]["n"] == 0
        assert (tmp_path / "out" / "fidelity_throughput.png").exists()

    def test_cli(self, tmp_path: Path) -> None:
        export, results, _ = self._setup(tmp_path)
        out = tmp_path / "out"
        args = [str(export), str(results), str(out), "--budget", "LUT=650,BRAM_18K=10"]
        result = CliRunner().invoke(nas_fidelity, args)
        assert result.exit_code == 0, result.output
        report = json.loads((out / "fidelity.json").read_text())
        assert report["builds"]["budget"] == {"LUT": 650.0, "BRAM_18K": 10.0}
        empty = tmp_path / "empty"
        empty.mkdir()
        assert CliRunner().invoke(nas_fidelity, [str(export), str(empty), str(out)]).exit_code == 2
        assert CliRunner().invoke(nas_fidelity, [str(empty), str(results), str(out)]).exit_code == 2


def test_result_defaults_keep_old_records_loadable() -> None:
    """A record written before the estimates of every cost model existed still loads."""
    old = {"genotype": {}, "hash": "0" * 64, "result": {"feasible": True, "resources_total": {}}}
    record = CandidateEvaluation.from_dict(old)
    assert record.result.estimates == {} and isinstance(record.result, EvalResult)
