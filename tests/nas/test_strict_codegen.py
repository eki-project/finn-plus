"""Strict mode of the oracle: ``step_hw_codegen`` on top of the estimate flow.

Code generation only writes HLS/RTL source files: it starts no Vivado/Vitis HLS process and
does not read finn-hlslib (its path is merely written into the generated Tcl script), so
these tests need neither a tool licence nor the external dependencies.
"""

import pytest

import json
import subprocess
from pathlib import Path
from typing import Any

from finn.nas import FailureCategory, FinnOracle, FoldingSpec, OracleConfig

pytest.importorskip("brevitas")
torch = pytest.importorskip("torch")
models = pytest.importorskip("tests.nas.models")


def _evaluate(tmp_path: Path, model: str, **kwargs: Any):
    base = {
        "fpga_part": "xc7z020clg400-1",
        "synth_clk_period_ns": 10.0,
        "folding": FoldingSpec(target_fps=1000),
        "isolation": "inprocess",
        "work_dir": str(tmp_path / "oracle"),
    }
    base.update(kwargs)
    torch.manual_seed(0)
    cls = getattr(models, model)
    return FinnOracle(OracleConfig(**base)).evaluate(cls(), cls.input_shape)


def _fixed_folding(tmp_path: Path, config: dict[str, dict[str, int]]) -> FoldingSpec:
    path = tmp_path / "folding.json"
    path.write_text(json.dumps(config))
    return FoldingSpec(kind="fixed", target_fps=None, folding_config_file=str(path))


def _first_mvau(tmp_path: Path, model: str) -> str:
    """Name of the first matrix-vector unit, as a folding config has to address it."""
    plain = _evaluate(tmp_path, model)
    assert plain.feasible, (plain.failure_category, plain.failure_message)
    return next(name for name in plain.folding if name.startswith("MVAU"))


@pytest.mark.fpgadataflow
class TestStrictCodegen:
    """Feasible candidates and failures that only code generation reveals."""

    @pytest.mark.parametrize("model", ["TinyMLP", "TinyCNN"])
    def test_feasible(self, tmp_path: Path, model: str, monkeypatch: pytest.MonkeyPatch) -> None:
        plain = _evaluate(tmp_path, model)

        def forbidden(self: subprocess.Popen, *args: Any, **kwargs: Any) -> None:  # noqa: ARG001
            raise AssertionError(f"strict mode started a subprocess: {args}")

        # No external tool may be started: strict mode has to stay usable in a search loop.
        monkeypatch.setattr(subprocess.Popen, "__init__", forbidden)
        strict = _evaluate(tmp_path, model, strict_codegen=True, keep_artifacts="always")
        assert strict.feasible, (strict.failure_category, strict.failure_message)
        assert "step_hw_codegen" in strict.timings_s
        assert "step_hw_codegen" not in plain.timings_s
        assert strict.resources_total == plain.resources_total
        assert strict.cycles_per_node == plain.cycles_per_node
        # HLS and RTL sources were written for the generated layers.
        generated = {p.name for p in (tmp_path / "oracle").rglob("code_gen_ipgen_*/*")}
        assert any(name.startswith("top_MVAU_hls") and name.endswith(".cpp") for name in generated)
        assert any(
            name.startswith("Thresholding_rtl") and name.endswith(".v") for name in generated
        )

    @pytest.mark.parametrize(("attr", "value"), [("SIMD", 5), ("PE", 3)])
    def test_illegal_folding_is_found_without_codegen(
        self, tmp_path: Path, attr: str, value: int
    ) -> None:
        # 5 does not divide the 16 inputs, 3 not the 8 outputs of the first layer. The folding
        # legality check (check_folding of every HW layer) runs right after folding, so no
        # code generation is needed to reject either.
        mvau = _first_mvau(tmp_path, "TinyMLP")
        res = _evaluate(
            tmp_path, "TinyMLP", folding=_fixed_folding(tmp_path, {mvau: {attr: value}})
        )
        assert not res.feasible
        assert res.failure_category == FailureCategory.FOLDING_INFEASIBLE
        assert res.failure_stage == "folding"
        assert res.failure_node == mvau
        assert res.failure_op_type == "MVAU_hls"
        assert attr in res.failure_message
        assert "step_hw_codegen" not in res.timings_s

    def test_setfolding_respects_the_hls_simd_minimum(self, tmp_path: Path) -> None:
        # MVAU_hls needs SIMD >= MW / 1024. SetFolding used to leave the 2048-input layer at
        # SIMD=1 at a low throughput target: feasible for the oracle, rejected when the code
        # was generated. It now picks the smallest legal SIMD, so both agree.
        plain = _evaluate(tmp_path, "WideInputMLP")
        assert plain.feasible, (plain.failure_category, plain.failure_message)
        mvau = next(name for name in plain.folding if name.startswith("MVAU"))
        assert plain.folding[mvau]["SIMD"] == 2
        strict = _evaluate(tmp_path, "WideInputMLP", strict_codegen=True)
        assert strict.feasible, (strict.failure_category, strict.failure_message)
        assert strict.resources_total == plain.resources_total

    def test_simd_below_the_hls_minimum_is_a_folding_violation(self, tmp_path: Path) -> None:
        # A hand-written folding below the minimum is caught by the legality check right
        # after folding, without generating code.
        mvau = _first_mvau(tmp_path, "WideInputMLP")
        res = _evaluate(
            tmp_path, "WideInputMLP", folding=_fixed_folding(tmp_path, {mvau: {"SIMD": 1}})
        )
        assert res.failure_category == FailureCategory.FOLDING_INFEASIBLE
        assert res.failure_stage == "folding"
        assert res.failure_node == mvau and res.failure_op_type == "MVAU_hls"
        assert "MW / 1024" in res.failure_message
