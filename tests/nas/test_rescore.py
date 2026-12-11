"""Offline re-scoring of recorded candidates, the cost model comparison and the coverage."""

import pytest

import csv
import json
import pandas as pd
from click.testing import CliRunner
from pathlib import Path

from finn.interface.run_finn import nas_rescore
from finn.nas import FinnOracle, FoldingSpec, OracleConfig
from finn.nas.config import CompositeCost
from finn.nas.cost import ANALYTICAL, RESOURCE_TYPES, load_model_set_strict
from finn.nas.evaluate import CandidateEvaluation, EvaluatorConfig
from finn.nas.experiments.rescore import (
    SUMMARY_FILE,
    TARGET_DISTRIBUTION_DIR,
    Candidate,
    compare_cost_models,
    coverage_report,
    covers_mask,
    load_run,
    model_coverage,
    pair_statistics,
    predict_rows,
    read_rescored,
    rescore,
    rescored_file,
    run_rescore,
    totals,
)
from finn.nas.experiments.sampling import CONFIG_FILE, RECORDS_FILE, append_records
from finn.nas.result import EvalResult
from finn.nas.space import SpaceConfig

pytest.importorskip("brevitas")
models = pytest.importorskip("tests.nas.models")
qor_sets = pytest.importorskip("tests.nas.qor_sets")
BRAM, DSP, LUT = qor_sets.BRAM, qor_sets.DSP, qor_sets.LUT

FPGA_PART = "xczu28dr-ffvg1517-2-e"


def _write_run(
    directory: Path,
    records: list[CandidateEvaluation],
    search: dict | None = None,
    budget: dict | None = None,
    file_name: str = RECORDS_FILE,
) -> Path:
    directory.mkdir(parents=True)
    oracle = OracleConfig(fpga_part=FPGA_PART, resource_budget=budget)
    config = {
        "space": SpaceConfig().to_dict(),
        "evaluator": EvaluatorConfig(oracle=oracle).to_dict(),
    }
    if search is not None:
        config["search"] = search
    (directory / CONFIG_FILE).write_text(json.dumps(config))
    append_records(directory / file_name, records)
    return directory


def _candidates(records: list[CandidateEvaluation], run: str = "run") -> list[Candidate]:
    return [
        Candidate(run, r.hash, r.result.feasible, r.result.node_features, r.result.estimates, r)
        for r in records
    ]


@pytest.mark.util
class TestBatchedPrediction:
    """Batched prediction agrees with what a build computes node by node."""

    def test_batch_equals_single_predictions(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        rows = qor_sets.mvau_rows(40)
        rows.append(dict(rows[0], **{"params.mem_mode": "external"}))
        rows.append(dict(rows[1], **{"params.act": "UINT7"}))
        for name in ("trees", "knn"):
            model_set = load_model_set_strict(sets[name])
            for resource in RESOURCE_TYPES:
                estimator = model_set.get("MVAU_hls", qor_sets.RESOURCE_TARGETS[resource])
                if estimator is None:
                    continue
                frames = [pd.DataFrame([row]) for row in rows]
                assert list(covers_mask(estimator, rows)) == [estimator.covers(f) for f in frames]
                assert list(covers_mask(estimator, rows))[-2:] == [False, False]
                batch = predict_rows(estimator, rows[:40], batch_size=7)
                assert list(batch) == [estimator.predict(f) for f in frames[:40]]
        lut = load_model_set_strict(sets["knn"]).get("MVAU_rtl", LUT)
        with pytest.raises(ValueError, match="missing"):
            predict_rows(lut, [{"params.mw": 4}])

    def test_rescore_applies_the_fallback_rules(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records()
        model_set = load_model_set_strict(sets["trees"])
        rows, account = rescore(model_set, _candidates(records), batch_size=5)
        assert [row["hash"] for row in rows] == [r.hash for r in records]
        assert set(account) <= {"MVAU_hls/LUT", "MVAU_hls/DSP", "MVAU_rtl/LUT", "MVAU_rtl/DSP"}
        assert sum(a["uncovered"] for a in account.values()) == 2  # the unseen row, per resource
        assert all("error" not in a and a["predicted"] > 0 for a in account.values())

        first, record = rows[0], records[0]
        analytical = record.result.estimates[ANALYTICAL]["per_node"]
        lut = model_set.get("MVAU_hls", LUT)
        for node, entry in record.result.node_features.items():
            values = first["per_node"][node]
            if node in ("MVAU_unseen", "MVAU_da", "StreamingConcat_hls_0"):
                assert first["fallback"][node] == list(RESOURCE_TYPES)
                assert values == analytical[node]
                continue
            assert first["fallback"][node] == ["BRAM_18K", "URAM"]
            assert values["LUT"] == lut.predict(pd.DataFrame([entry["features"]]))
            assert values["BRAM_18K"] == analytical[node]["BRAM_18K"]
            assert values["BRAM_efficiency"] == 1.0
        assert first["total"] == totals(first["per_node"])
        assert "BRAM_efficiency" not in first["total"]
        assert 0.0 < first["fallback_share"]["LUT"] < 1.0
        assert rows[-1]["feasible"] is False

    def test_prediction_errors_fall_back(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records(3)
        for record in records:
            for entry in record.result.node_features.values():
                if "features" in entry:
                    del entry["features"]["params.mw"]  # the feature spec changed since the fit
        rows, account = rescore(load_model_set_strict(sets["trees"]), _candidates(records))
        assert all("missing" in a["error"] and a["predicted"] == 0 for a in account.values())
        for row, record in zip(rows, records, strict=True):
            assert row["total"] == record.result.estimates[ANALYTICAL]["total"]


@pytest.mark.util
class TestComparison:
    """Rank agreement of cost models and the fronts they imply."""

    def test_pair_statistics(self) -> None:
        stats = pair_statistics([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
        assert stats["spearman"] == pytest.approx(1.0) and stats["kendall"] == pytest.approx(1.0)
        assert stats["ratio_median"] == stats["ratio_p05"] == stats["ratio_p95"] == 2.0
        reverse = pair_statistics([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
        assert reverse["spearman"] == pytest.approx(-1.0)
        constant = pair_statistics([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
        assert constant["spearman"] is None and constant["ratio_n"] == 0
        assert constant["ratio_median"] is None
        assert pair_statistics([], [])["n"] == 0

    def test_fronts_recomputed_per_cost_model(self, tmp_path: Path) -> None:
        # three candidates, objectives (quality up, LUT down): analytically c dominates b, the
        # re-scored model swaps their LUTs and puts a over the budget
        luts = {"a": 100.0, "b": 300.0, "c": 200.0}
        quality = {"a": 1.0, "b": 2.0, "c": 3.0}
        records = []
        for index, name in enumerate(luts):
            entry = {"op_type": "StreamingConcat_hls", "backend": "hls", "operator": None}
            records.append(
                qor_sets.make_record(
                    name,
                    {"n0": (entry, qor_sets.analytical_row(luts[name]))},
                    meta={"trial": index, "generation": 0, "values": [quality[name], luts[name]]},
                )
            )
        run = load_run(
            _write_run(
                tmp_path / "search",
                records,
                search={"objectives": ["quality", "LUT"]},
                budget={"LUT": 250.0},
                file_name="records.jsonl",
            )
        )
        swapped = {"a": 260.0, "b": 150.0, "c": 220.0}
        rescored = {
            "other": [
                {"run": run.name, "hash": r.hash, "total": {"LUT": swapped[r.genotype["name"]]}}
                for r in records
            ]
        }
        comparison = compare_cost_models([run], rescored)
        assert comparison["cost_models"] == [ANALYTICAL, "other"]
        fronts = comparison["scopes"]["search"]["fronts"]
        by_name = {r.genotype["name"]: r.hash for r in records}
        # b exceeds the budget analytically, a under the other model
        assert fronts["over_budget"] == {ANALYTICAL: 1, "other": 1}
        assert fronts["fronts"][ANALYTICAL] == sorted([by_name["a"], by_name["c"]])
        assert fronts["fronts"]["other"] == sorted([by_name["b"], by_name["c"]])
        (overlap,) = fronts["overlap"]
        assert overlap["common"] == 1 and overlap["jaccard"] == pytest.approx(1 / 3)
        assert overlap["a_in_b"] == 0.5
        (pair,) = comparison["scopes"]["all"]["resources"]["LUT"]
        assert (pair["a"], pair["b"], pair["n"]) == (ANALYTICAL, "other", 3)
        assert pair["spearman"] == pytest.approx(-1.0)
        assert "fronts" not in comparison["scopes"]["all"]


@pytest.mark.util
class TestCoverage:
    """How far the candidates are from the training data of a model set."""

    def test_unseen_categories_and_numeric_ranges(self, tmp_path: Path) -> None:
        ranged = qor_sets.fit_set(
            tmp_path / "ranged",
            None,
            {LUT: -0.1},
            extra={"numeric_ranges": {"params.mw": [16.0, 64.0], "params.mh": [0.0, 1e6]}},
        )
        estimator = load_model_set_strict(ranged).get("MVAU_hls", LUT)
        base = qor_sets.mvau_rows(1)[0]
        rows = [
            {"features": dict(base, **{"params.mw": 32}), "count": 5},
            {"features": dict(base, **{"params.mw": 128}), "count": 3},
            {"features": dict(base, **{"params.mw": 8, "params.mem_mode": "external"}), "count": 2},
        ]
        report = model_coverage(estimator, rows)
        assert report["unseen_category"] == pytest.approx(0.2)
        assert report["categories"] == {
            "params.mem_mode": {"share": pytest.approx(0.2), "unseen": {"external": 2}}
        }
        assert report["out_of_range"] == pytest.approx(0.5)
        assert set(report["numeric"]) == {"params.mw"}
        mw = report["numeric"]["params.mw"]
        assert (mw["below"], mw["above"]) == (pytest.approx(0.2), pytest.approx(0.3))
        assert mw["training_range"] == [16.0, 64.0] and mw["observed_range"] == [8.0, 128.0]

        # a model generation without recorded ranges: reported as unknown, not as covered
        plain = load_model_set_strict(qor_sets.fit_set(tmp_path / "plain")).get("MVAU_hls", LUT)
        report = model_coverage(plain, rows)
        assert report["numeric"] is None and report["out_of_range"] is None
        assert report["unseen_category"] == pytest.approx(0.2)

    def test_report_and_target_distribution(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records()
        run_dir = _write_run(tmp_path / "sampling", records)
        coverage = coverage_report(
            load_run(run_dir).candidates, {"trees": load_model_set_strict(sets["trees"])}
        )
        mvau = coverage["operators"]["mvau"]
        assert mvau["supported"] and mvau["uncovered_variant"] == 1
        assert mvau["nodes"] == sum(
            1 for r in records for e in r.result.node_features.values() if e["operator"] == "mvau"
        )
        concat = coverage["operators"]["(StreamingConcat_hls)"]
        assert not concat["supported"] and concat["nodes"] == len(records)
        assert sum(o["analytical_lut_share"] for o in coverage["operators"].values()) == (
            pytest.approx(1.0)
        )
        per_resource = coverage["sets"]["trees"]["mvau"]
        assert per_resource["BRAM_18K"] == {"model": False}
        assert per_resource["LUT"]["model"] and per_resource["LUT"]["unseen_category"] > 0


@pytest.mark.util
class TestRunRescore:
    """The command: files, skipped sets, composites."""

    def test_outputs(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records()
        early = CandidateEvaluation(genotype={}, hash="f" * 64, result=EvalResult())
        run_dir = _write_run(tmp_path / "sampling", [*records, early, records[0]])
        out = tmp_path / "rescore"
        messages: list[str] = []
        summary = run_rescore(
            out,
            [run_dir],
            sets,
            {"mix": CompositeCost(policy="best_fast", sets=sets)},
            progress=messages.append,
        )
        assert summary == json.loads((out / SUMMARY_FILE).read_text())
        assert summary["runs"]["sampling"] == {
            "directory": str(run_dir),
            "candidates": len(records),
            "feasible": len(records) - 1,
            "records_without_features": 1,
        }
        # the unusable set is skipped with the reason, the others are written
        assert summary["sets"]["tabpfn"]["status"] == "skipped"
        assert "nowhere" in summary["sets"]["tabpfn"]["reason"]
        assert any("skipping model set 'tabpfn'" in m for m in messages)
        assert not (out / rescored_file("tabpfn")).exists()
        assert summary["cost_models"] == [ANALYTICAL, "trees", "knn", "mix"]
        for name in ("trees", "knn", "mix"):
            entry = summary["sets"][name]
            assert entry["status"] == "ok" and entry["candidates"] == len(records)
            rows = read_rescored(out / rescored_file(name))
            assert set(rows) == {r.hash for r in records}
            assert all(row["cost_model"] == name for row in rows.values())
        assert summary["sets"]["trees"]["models"][f"mvau/{LUT}"]["regressor"] == (
            "DecisionTreeRegressor"
        )
        assert len(summary["sets"]["trees"]["content_hash"]) == 64
        assert summary["sets"]["mix"]["models"][f"mvau/{LUT}"]["set"] == "knn"
        # the composite takes LUT and BRAM from knn and DSP from trees
        mix = read_rescored(out / rescored_file("mix"))[records[1].hash]
        knn = read_rescored(out / rescored_file("knn"))[records[1].hash]
        trees = read_rescored(out / rescored_file("trees"))[records[1].hash]
        assert mix["total"]["LUT"] == knn["total"]["LUT"]
        assert mix["total"]["DSP"] == trees["total"]["DSP"]
        assert mix["fallback"]["MVAU_0"] == ["URAM"]

        comparison = json.loads((out / "comparison.json").read_text())
        pairs = comparison["scopes"]["sampling"]["resources"]["LUT"]
        assert len(pairs) == 6 and all(p["n"] == len(records) - 1 for p in pairs)
        text = (out / "comparison.md").read_text()
        assert "| analytical | trees |" in text and "## sampling" in text
        coverage = json.loads((out / "coverage.json").read_text())
        assert set(coverage["sets"]) == {"trees", "knn", "mix"}
        assert "Model set `trees`" in (out / "coverage.md").read_text()

        with (out / TARGET_DISTRIBUTION_DIR / "mvau.csv").open() as f:
            table = list(csv.DictReader(f))
        assert summary["target_distribution"] == ["mvau.csv"]
        assert {"op_type", "params.mw", "dut_info.simd", "count", "candidates"} <= set(table[0])
        nodes = sum("features" in e for r in records for e in r.result.node_features.values())
        assert sum(int(row["count"]) for row in table) == nodes
        counts = [int(row["count"]) for row in table]
        assert counts == sorted(counts, reverse=True)

    def test_recorded_sets_are_compared_and_name_clashes_are_marked(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records(6)
        for record in records:
            analytical = record.result.estimates[ANALYTICAL]
            record.result.estimates["trees"] = {
                "total": {k: 2 * v for k, v in analytical["total"].items()},
                "per_node": analytical["per_node"],
            }
            record.result.estimates["broken"] = {"error": "no models"}
        run_dir = _write_run(tmp_path / "run", records)
        summary = run_rescore(tmp_path / "out", [run_dir], {"trees": sets["trees"]})
        assert summary["cost_models"] == [ANALYTICAL, "trees", "trees@rescore"]
        comparison = json.loads((tmp_path / "out" / "comparison.json").read_text())
        first = comparison["scopes"]["all"]["resources"]["LUT"][0]
        assert (first["a"], first["b"]) == (ANALYTICAL, "trees")
        assert first["ratio_median"] == 2.0 and first["spearman"] == pytest.approx(1.0)

    def test_cli(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        run_dir = _write_run(tmp_path / "sampling", qor_sets.hand_made_records(4))
        out = tmp_path / "out"
        args = [str(out), "--run", str(run_dir), "--device", "cpu"]
        args += ["--set", f"trees={sets['trees']}", "--set", f"tabpfn={sets['tabpfn']}"]
        args += ["--set", f"mix=best:trees,knn={sets['knn']}"]
        result = CliRunner().invoke(nas_rescore, args)
        assert result.exit_code == 0, result.output
        summary = json.loads((out / SUMMARY_FILE).read_text())
        assert summary["device"] == "cpu"
        assert [n for n, e in summary["sets"].items() if e["status"] == "ok"] == ["trees", "mix"]
        bad = CliRunner().invoke(nas_rescore, [str(out), "--run", str(run_dir), "--set", "x"])
        assert bad.exit_code == 2


@pytest.mark.fpgadataflow
class TestRescoreAgainstTheOracle:
    """Re-scoring recorded candidates reproduces what the oracle computed in the loop."""

    @pytest.mark.parametrize("any_category", [True, False])
    def test_same_estimates_as_in_the_loop(self, tmp_path: Path, any_category: bool) -> None:
        sets = qor_sets.three_sets(tmp_path, any_category=any_category)
        config = OracleConfig(
            fpga_part=FPGA_PART,
            synth_clk_period_ns=5.0,
            folding=FoldingSpec(target_fps=1000),
            isolation="inprocess",
            work_dir=str(tmp_path / "oracle"),
            qor_model_dirs={"trees": sets["trees"], "knn": sets["knn"]},
        )
        oracle = FinnOracle(config)
        records = []
        for index, network in enumerate((models.TinyMLP, models.TinyCNN)):
            result = oracle.evaluate(network(), network.input_shape)
            assert result.feasible, (result.failure_category, result.failure_message)
            records.append(CandidateEvaluation(genotype={}, hash=f"{index:064x}", result=result))
        run_dir = _write_run(tmp_path / "run", records)
        candidates = load_run(run_dir).candidates
        assert len(candidates) == 2
        served = 0
        for name in ("trees", "knn"):
            rows, _ = rescore(load_model_set_strict(sets[name]), candidates)
            for row, record in zip(rows, records, strict=True):
                recorded = record.result.estimates[name]
                assert row["per_node"] == recorded["per_node"]
                assert row["total"] == recorded["total"]
                assert row["fallback"] == recorded["fallback"]
                served += sum(len(f) < len(RESOURCE_TYPES) for f in row["fallback"].values())
        # without recorded categories every MVAU is served by a model
        assert (served > 0) or not any_category
