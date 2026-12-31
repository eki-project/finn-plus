"""Composite cost models, their provenance and model snapshots."""

import pytest

import json
from click.testing import CliRunner
from pathlib import Path
from sklearn.neighbors import KNeighborsRegressor

from finn.interface.run_finn import make_oracle_config, nas_snapshot_models
from finn.nas import FinnOracle, FoldingSpec, OracleConfig
from finn.nas.config import CompositeCost, parse_model_set_options
from finn.nas.cost import (
    ANALYTICAL,
    RESOURCE_TYPES,
    ModelSetUnavailableError,
    content_hash,
    cost_model_provenance,
    fallback_report,
    load_model_set,
    load_model_set_strict,
    make_cost_models,
    model_files,
    rank_models,
    select_models,
)
from finn.nas.snapshot import SNAPSHOT_FILE, snapshot_models, verify_snapshot
from finn.util.exception import FINNConfigurationError

pytest.importorskip("brevitas")
models = pytest.importorskip("tests.nas.models")
qor_sets = pytest.importorskip("tests.nas.qor_sets")
BRAM, DSP, LUT = qor_sets.BRAM, qor_sets.DSP, qor_sets.LUT

FPGA_PART = "xczu28dr-ffvg1517-2-e"


def _chosen(table: dict) -> dict[str, str | None]:
    return {pair.split("/")[1].rsplit(".", 1)[1]: row["set"] for pair, row in table.items()}


@pytest.mark.util
class TestCompositeConfig:
    """Representation of composites in the oracle configuration and on the command line."""

    def test_parse_plain_and_composite(self, tmp_path: Path) -> None:
        plain, composites = parse_model_set_options(
            [
                f"trees={tmp_path}/a",
                f"knn={tmp_path}/b",
                f"fast=best_fast:trees,knn,slow={tmp_path}/c",
                "all=best:trees,knn:",
                "strict=best_fast:trees,knn:knn",
            ]
        )
        assert plain == {"trees": f"{tmp_path}/a", "knn": f"{tmp_path}/b"}
        assert composites["fast"] == CompositeCost(
            policy="best_fast",
            sets={"trees": f"{tmp_path}/a", "knn": f"{tmp_path}/b", "slow": f"{tmp_path}/c"},
        )
        assert composites["fast"].exclude == ["tabpfn"]
        assert composites["all"].policy == "best" and composites["all"].exclude == []
        assert composites["strict"].exclude == ["knn"]

    @pytest.mark.parametrize(
        "item", ["nodir", "=x", "c=best:unknown", "c=best:", "c=best:a=/x:b:c", "c=best_fast:"]
    )
    def test_parse_rejects(self, item: str) -> None:
        with pytest.raises(ValueError):
            parse_model_set_options([item])

    def test_a_directory_named_like_a_policy_is_a_directory(self, tmp_path: Path) -> None:
        plain, composites = parse_model_set_options(["x=best"])
        assert list(plain) == ["x"] and not composites

    def test_round_trip_and_hash(self) -> None:
        composite = CompositeCost(policy="best", sets={"a": "/a", "b": "/b"}, max_predict_ms=5.0)
        config = OracleConfig(
            fpga_part=FPGA_PART,
            qor_model_dirs={"a": "/a"},
            cost_composites={"mix": composite},
            cost_model="mix",
        )
        again = OracleConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        assert again == config and isinstance(again.cost_composites["mix"], CompositeCost)
        assert config.hash_relevant()["cost_composites"]["mix"]["policy"] == "best"
        other = OracleConfig.from_dict(config.to_dict())
        other.cost_composites["mix"].policy = "best_fast"
        assert other.hash_relevant() != config.hash_relevant()
        # configurations without composites keep the cache keys they had
        assert "cost_composites" not in OracleConfig(fpga_part=FPGA_PART).hash_relevant()
        # configurations written before the field existed still load
        old = {k: v for k, v in config.to_dict().items() if k != "cost_composites"}
        assert OracleConfig.from_dict(old).cost_composites == {}
        with pytest.raises(ValueError, match="policy"):
            CompositeCost(policy="fastest")  # type: ignore[arg-type]

    def test_cli_options_build_the_config(self, tmp_path: Path) -> None:
        config = make_oracle_config(
            FPGA_PART,
            None,
            5.0,
            1000,
            None,
            False,
            False,
            None,
            None,
            "never",
            "plus",
            None,
            (f"trees={tmp_path}/a", f"knn={tmp_path}/b", "mix=best_fast:trees,knn"),
            "mix",
            None,
            tmp_path,
        )
        assert config.qor_model_dirs == {"trees": f"{tmp_path}/a", "knn": f"{tmp_path}/b"}
        assert config.cost_composites["mix"].sets == config.qor_model_dirs
        assert config.cost_model == "mix"

    def test_names_must_be_unique(self) -> None:
        composite = CompositeCost(sets={"a": "/a"})
        for name in (ANALYTICAL, "a"):
            with pytest.raises(FINNConfigurationError):
                make_cost_models(
                    OracleConfig(
                        fpga_part=FPGA_PART,
                        qor_model_dirs={"a": "/a"},
                        cost_composites={name: composite},
                    )
                )
        names = [
            m.name
            for m in make_cost_models(
                OracleConfig(
                    fpga_part=FPGA_PART,
                    qor_model_dirs={"a": "/a"},
                    cost_composites={"mix": composite},
                    cost_model="mix",
                )
            )
        ]
        assert names == [ANALYTICAL, "a", "mix"]


@pytest.mark.util
class TestSelection:
    """Which model serves an (operator, target) pair under each policy."""

    def test_rank_by_comparable_score(self) -> None:
        mape = "neg_mean_absolute_percentage_error"
        candidates = [
            ("a", {"cv_scoring": mape, "cv_score": -0.3}),
            ("b", {"cv_scoring": "r2", "cv_score": 0.99}),
            ("c", {"cv_scoring": mape, "cv_score": -0.1}),
            ("d", {}),
        ]
        assert [name for name, _ in rank_models(candidates)] == ["c", "a", "b", "d"]
        assert [name for name, _ in rank_models(candidates[1:2] + candidates[3:])] == ["b", "d"]
        assert [name for name, _ in rank_models([("d", {}), ("e", {})])] == ["d", "e"]

    def test_best_fast_skips_excluded_and_unusable_sets(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        estimators, table = select_models(CompositeCost(policy="best_fast", sets=sets))
        assert _chosen(table) == {"LUT": "knn", "DSP": "trees", "BRAM_18K_equiv": "knn"}
        row = table[f"mvau/{LUT}"]
        assert row["regressor"] == "KNeighborsRegressor" and row["cv_score"] == -0.10
        assert row["n_samples"] == 240 and row["fitted_at"]
        assert [s["set"] for s in row["skipped"]] == ["tabpfn"]
        assert row["skipped"][0]["reason"] == "excluded set"
        assert sorted(e.target for e in estimators) == sorted([LUT, DSP, BRAM])

        # not excluded by name: the missing dependency still rules the set out
        spec = CompositeCost(policy="best_fast", sets=sets, exclude=[])
        _, table = select_models(spec)
        assert table[f"mvau/{LUT}"]["set"] == "knn"
        assert "nowhere" in table[f"mvau/{LUT}"]["skipped"][0]["reason"]
        # without loading the table shows the choice by score alone
        _, table = select_models(spec, load=False)
        assert table[f"mvau/{LUT}"]["set"] == "tabpfn"

    def test_best_needs_every_chosen_model(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        with pytest.raises(ModelSetUnavailableError, match="nowhere"):
            select_models(CompositeCost(policy="best", sets=sets))
        usable = {k: v for k, v in sets.items() if k != "tabpfn"}
        _, table = select_models(CompositeCost(policy="best", sets=usable))
        assert _chosen(table) == {"LUT": "knn", "DSP": "trees", "BRAM_18K_equiv": "knn"}

    def test_latency_limit_and_listing_order(self, tmp_path: Path) -> None:
        slow = qor_sets.fit_set(
            tmp_path / "slow", None, {LUT: -0.01}, extra={"single_predict_ms": 80}
        )
        fast = qor_sets.fit_set(
            tmp_path / "fast", None, {LUT: -0.5}, extra={"single_predict_ms": 2}
        )
        unscored = qor_sets.fit_set(tmp_path / "unscored", None, {LUT: float("nan")})
        sets = {"slow": slow, "fast": fast, "unscored": unscored}
        _, table = select_models(CompositeCost(policy="best_fast", sets=sets))
        assert table[f"mvau/{LUT}"]["set"] == "slow"
        assert table[f"mvau/{LUT}"]["single_predict_ms"] == 80
        _, table = select_models(CompositeCost(policy="best_fast", sets=sets, max_predict_ms=10))
        assert table[f"mvau/{LUT}"]["set"] == "fast"
        assert "80 ms" in table[f"mvau/{LUT}"]["skipped"][0]["reason"]
        # every set ruled out: the pair keeps the analytical estimate
        spec = CompositeCost(policy="best_fast", sets={"slow": slow}, exclude=["slow"])
        estimators, table = select_models(spec)
        assert estimators == [] and table[f"mvau/{LUT}"]["set"] is None

    def test_sources_assign_resources_to_sets(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        spec = CompositeCost(
            policy="best_fast", sets=sets, sources={"LUT": ["trees"], "BRAM_18K": ["analytical"]}
        )
        estimators, table = select_models(spec)
        # LUT: knn scores better but is not allowed; BRAM: analytical; DSP: by the policy
        assert _chosen(table) == {"LUT": "trees", "DSP": "trees", "BRAM_18K_equiv": None}
        assert table[f"mvau/{LUT}"]["sources"] == ["trees"]
        assert table[f"mvau/{BRAM}"]["sources"] == ["analytical"]
        assert "sources" not in table[f"mvau/{DSP}"]
        assert sorted(e.target for e in estimators) == sorted([LUT, DSP])
        # a set named for a resource is used there although the exclusion list has it
        spec = CompositeCost(policy="best_fast", sets=sets, sources={"LUT": ["tabpfn", "knn"]})
        _, table = select_models(spec, load=False)
        assert _chosen(table) == {"LUT": "tabpfn", "DSP": "trees", "BRAM_18K_equiv": "knn"}
        _, table = select_models(spec)  # tabpfn does not load here: the next allowed set
        assert table[f"mvau/{LUT}"]["set"] == "knn"
        with pytest.raises(ModelSetUnavailableError, match="nowhere"):
            select_models(CompositeCost(policy="best", sets=sets, sources={"LUT": ["tabpfn"]}))

    def test_sources_are_validated_and_parsed(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="FF"):
            CompositeCost(sets={"a": "/a"}, sources={"FF": ["a"]})
        with pytest.raises(ValueError, match="not a member set"):
            CompositeCost(sets={"a": "/a"}, sources={"LUT": ["b"]})
        _, composites = parse_model_set_options(
            [
                f"trees={tmp_path}/a",
                f"mix=best:trees,slow={tmp_path}/c::LUT=slow+trees,BRAM_18K=analytical",
                "plain=best_fast:trees:trees",
            ]
        )
        mix = composites["mix"]
        assert mix.sources == {"LUT": ["slow", "trees"], "BRAM_18K": ["analytical"]}
        assert mix.exclude == [] and list(mix.sets) == ["trees", "slow"]
        assert CompositeCost.from_dict(mix.to_dict()) == mix
        assert "sources" not in composites["plain"].to_dict()
        for bad in ("mix=best:trees::LUT", "mix=best:trees::LUT=knn", "mix=best:trees:::"):
            with pytest.raises(ValueError):
                parse_model_set_options([f"trees={tmp_path}/a", bad])

    def test_empty_directory_is_an_error(self, tmp_path: Path) -> None:
        (tmp_path / "empty").mkdir()
        sets = {"knn": qor_sets.fit_set(tmp_path / "knn"), "empty": str(tmp_path / "empty")}
        with pytest.raises(ModelSetUnavailableError, match="empty"):
            select_models(CompositeCost(sets=sets))
        with pytest.raises(ModelSetUnavailableError):
            load_model_set_strict(str(tmp_path / "empty"))

    def test_strict_loading(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        assert len(load_model_set_strict(sets["trees"])) == 2
        with pytest.raises(ModelSetUnavailableError, match="nowhere"):
            load_model_set_strict(sets["tabpfn"])

    def test_fallback_report(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        records = qor_sets.hand_made_records(2)
        report = fallback_report(records[0].result.node_features, load_model_set(sets["trees"]))
        assert report["MVAU_0"] == ["BRAM_18K", "URAM"]
        assert report["MVAU_unseen"] == list(RESOURCE_TYPES)
        assert report["MVAU_da"] == list(RESOURCE_TYPES)
        assert report["StreamingConcat_hls_0"] == list(RESOURCE_TYPES)

    def test_resource_types_match_the_analysis(self) -> None:
        from finn.analysis.fpgadataflow import empirical_qor_estimation

        assert empirical_qor_estimation.RESOURCE_TYPES == RESOURCE_TYPES


@pytest.mark.util
class TestProvenance:
    """What a run records about its cost models."""

    def test_table_of_all_cost_models(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        config = OracleConfig(
            fpga_part=FPGA_PART,
            qor_model_dirs={"trees": sets["trees"], "tabpfn": sets["tabpfn"]},
            cost_composites={"mix": CompositeCost(sets=sets)},
        )
        table = cost_model_provenance(config)
        assert list(table) == [ANALYTICAL, "trees", "tabpfn", "mix"]
        assert table[ANALYTICAL] == {"kind": "analytical"}
        trees = table["trees"]
        assert trees["kind"] == "empirical" and trees["model_dir"] == sets["trees"]
        assert trees["content_hash"] == {"trees": content_hash(sets["trees"])}
        assert set(trees["models"]) == {f"mvau/{LUT}", f"mvau/{DSP}"}
        assert trees["models"][f"mvau/{LUT}"]["regressor"] == "DecisionTreeRegressor"
        assert trees["models"][f"mvau/{LUT}"]["loadable"] is True
        assert table["tabpfn"]["models"][f"mvau/{LUT}"]["loadable"] is False
        assert "nowhere" in table["tabpfn"]["models"][f"mvau/{LUT}"]["load_error"]
        mix = table["mix"]
        assert mix["kind"] == "composite" and mix["policy"] == "best_fast"
        assert set(mix["content_hash"]) == set(sets)
        assert mix["models"][f"mvau/{BRAM}"]["set"] == "knn"
        json.dumps(table)  # goes into config.json

    def test_problems_are_recorded_not_raised(self, tmp_path: Path) -> None:
        config = OracleConfig(
            fpga_part=FPGA_PART,
            qor_model_dirs={"none": str(tmp_path / "missing")},
            cost_composites={"mix": CompositeCost(sets={"none": str(tmp_path / "missing")})},
        )
        table = cost_model_provenance(config)
        assert table["none"]["models"] == {}
        assert "error" in table["mix"]
        broken = OracleConfig(fpga_part=FPGA_PART, cost_model="unknown")
        assert "error" in cost_model_provenance(broken)[""]


@pytest.mark.util
class TestSnapshot:
    """Frozen copies of model sets."""

    def test_copies_model_files_only_and_hashes_content(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        store = Path(sets["trees"])
        (store / "mvau__selection.csv").write_text("regressor,score\n")
        (store / "summary.json").write_text(json.dumps({"mvau/x": {"status": "ok"}}))
        (store / "plot.png").write_bytes(b"png")
        out = tmp_path / "snapshot"
        snapshot = snapshot_models(out, sets)

        assert snapshot["verified"] is False and snapshot["source_changed"] == []
        assert sorted(p.name for p in out.iterdir()) == ["knn", SNAPSHOT_FILE, "tabpfn", "trees"]
        copied = sorted(p.name for p in (out / "trees").iterdir())
        assert copied == sorted(p.name for p in model_files(store)) and len(copied) == 4
        stored = json.loads((out / SNAPSHOT_FILE).read_text())
        assert stored["hash"] == snapshot["hash"] and len(stored["hash"]) == 64
        trees = stored["sets"]["trees"]
        assert trees["hash"] == content_hash(store) == content_hash(out / "trees")
        assert trees["models"] == 2 and set(trees["files"]) == set(copied)
        assert trees["source"] == str(store)
        row = trees["provenance"][f"mvau/{LUT}"]
        assert row["regressor"] == "DecisionTreeRegressor" and row["cv_score"] == -0.30
        # the unusable set is copied as well: nothing is unpickled
        assert stored["sets"]["tabpfn"]["models"] == 1
        assert len({entry["hash"] for entry in stored["sets"].values()}) == 3

        # a run that loads the snapshot records which one it used
        config = OracleConfig(fpga_part=FPGA_PART, qor_model_dirs={"trees": str(out / "trees")})
        reference = cost_model_provenance(config)["trees"]["snapshot"]["trees"]
        assert reference["snapshot_hash"] == snapshot["hash"]
        assert reference["set_hash"] == trees["hash"]

    def test_rerun_verifies_instead_of_overwriting(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        out = tmp_path / "snapshot"
        first = snapshot_models(out, sets)
        before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
        # the store is refitted in the meantime
        qor_sets.fit_set(Path(sets["knn"]), KNeighborsRegressor(5), {LUT: -0.01})
        again = snapshot_models(out, sets)
        assert again["verified"] is True and again["hash"] == first["hash"]
        assert again["source_changed"] == ["knn"]
        assert {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == before
        assert verify_snapshot(out)["hash"] == first["hash"]

        with pytest.raises(ValueError, match="other model sets"):
            snapshot_models(out, {"trees": sets["trees"]})
        sidecar = next((out / "knn").glob("*.json"))
        sidecar.write_text(sidecar.read_text() + " ")
        with pytest.raises(ValueError, match="does not match"):
            snapshot_models(out, sets)

    def test_rejects_unusable_input(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        (tmp_path / "empty").mkdir()
        for bad in ({}, {"a/b": sets["knn"]}, {"x": str(tmp_path / "empty")}):
            with pytest.raises(ValueError):
                snapshot_models(tmp_path / "snapshot", bad)
        assert not (tmp_path / "snapshot" / SNAPSHOT_FILE).exists()
        with pytest.raises(ValueError, match="no model snapshot"):
            verify_snapshot(tmp_path)

    def test_cli(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path)
        out = tmp_path / "snapshot"
        args = [str(out), "--set", f"trees={sets['trees']}", "--set", f"knn={sets['knn']}"]
        result = CliRunner().invoke(nas_snapshot_models, args)
        assert result.exit_code == 0, result.output
        first = json.loads((out / SNAPSHOT_FILE).read_text())
        assert set(first["sets"]) == {"trees", "knn"}
        result = CliRunner().invoke(nas_snapshot_models, args)
        assert result.exit_code == 0, result.output
        assert json.loads((out / SNAPSHOT_FILE).read_text()) == first
        assert CliRunner().invoke(nas_snapshot_models, [str(out), "--set", "x"]).exit_code == 2


@pytest.mark.fpgadataflow
class TestCompositeInTheOracle:
    """A composite as recorded and as selected cost model of an evaluation."""

    def test_composite_estimates_and_fallbacks(self, tmp_path: Path) -> None:
        sets = qor_sets.three_sets(tmp_path, any_category=True)
        config = OracleConfig(
            fpga_part=FPGA_PART,
            synth_clk_period_ns=5.0,
            folding=FoldingSpec(target_fps=1000),
            isolation="inprocess",
            work_dir=str(tmp_path / "oracle"),
            qor_model_dirs={"trees": sets["trees"], "knn": sets["knn"]},
            cost_composites={"mix": CompositeCost(policy="best_fast", sets=sets)},
            cost_model="mix",
        )
        res = FinnOracle(config).evaluate(models.TinyMLP(), models.TinyMLP.input_shape)
        assert res.feasible, (res.failure_category, res.failure_message)
        assert set(res.estimates) == {ANALYTICAL, "trees", "knn", "mix"}
        assert res.cost_model == "mix" and res.resources_total == res.estimates["mix"]["total"]
        assert "fallback" not in res.estimates[ANALYTICAL]
        mvaus = [n for n in res.resources_per_node if n.startswith("MVAU")]
        assert mvaus
        for node in mvaus:
            mix = res.estimates["mix"]["per_node"][node]
            # LUT and BRAM come from knn, DSP from trees, URAM from the analytical model
            assert mix["LUT"] == res.estimates["knn"]["per_node"][node]["LUT"]
            assert mix["BRAM_18K"] == res.estimates["knn"]["per_node"][node]["BRAM_18K"]
            assert mix["DSP"] == res.estimates["trees"]["per_node"][node]["DSP"]
            assert mix["URAM"] == res.estimates[ANALYTICAL]["per_node"][node]["URAM"]
            assert res.estimates["mix"]["fallback"][node] == ["URAM"]
            assert res.estimates["trees"]["fallback"][node] == ["BRAM_18K", "URAM"]
        others = [n for n in res.resources_per_node if n not in mvaus]
        assert others
        for node in others:
            assert res.estimates["mix"]["fallback"][node] == list(RESOURCE_TYPES)
            assert (
                res.estimates["mix"]["per_node"][node]
                == res.estimates[ANALYTICAL]["per_node"][node]
            )

    def test_sampling_run_records_the_models_it_used(self, tmp_path: Path) -> None:
        from finn.nas.evaluate import EvaluatorConfig
        from finn.nas.experiments.rescore import load_run, read_rescored, rescored_file, run_rescore
        from finn.nas.experiments.sampling import CONFIG_FILE, run_sampling
        from finn.nas.space import SpaceConfig

        sets = qor_sets.three_sets(tmp_path, any_category=True)
        snapshot = snapshot_models(
            tmp_path / "models", {"trees": sets["trees"], "knn": sets["knn"]}
        )
        frozen = {name: str(tmp_path / "models" / name) for name in ("trees", "knn")}
        oracle = OracleConfig(
            fpga_part=FPGA_PART,
            synth_clk_period_ns=5.0,
            folding=FoldingSpec(target_fps=1000),
            isolation="inprocess",
            work_dir=str(tmp_path / "oracle"),
            qor_model_dirs={"trees": frozen["trees"]},
            cost_composites={"mix": CompositeCost(policy="best", sets=frozen)},
        )
        config = EvaluatorConfig(oracle=oracle, compute_proxies=False)
        out = tmp_path / "run"
        run_sampling(SpaceConfig(max_nodes=8, max_params=100_000), config, 3, 1, out, n_workers=0)

        recorded = json.loads((out / CONFIG_FILE).read_text())["cost_models"]
        assert list(recorded) == [ANALYTICAL, "trees", "mix"]
        assert recorded["trees"]["snapshot"]["trees"]["snapshot_hash"] == snapshot["hash"]
        assert recorded["trees"]["content_hash"]["trees"] == snapshot["sets"]["trees"]["hash"]
        assert recorded["mix"]["models"][f"mvau/{LUT}"]["set"] == "knn"
        assert recorded["mix"]["models"][f"mvau/{DSP}"]["regressor"] == "DecisionTreeRegressor"

        # re-scoring the run with the same models reproduces what was recorded in the loop
        run = load_run(out)
        assert run.candidates, "no sampled candidate reached the estimates"
        run_rescore(
            tmp_path / "rescore",
            [out],
            {"trees": frozen["trees"]},
            {"mix": oracle.cost_composites["mix"]},
        )
        for name in ("trees", "mix"):
            rows = read_rescored(tmp_path / "rescore" / rescored_file(name))
            for candidate in run.candidates:
                assert rows[candidate.hash]["total"] == candidate.estimates[name]["total"]
                assert rows[candidate.hash]["fallback"] == candidate.estimates[name]["fallback"]
