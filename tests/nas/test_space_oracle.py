"""Seed architectures and random samples of the search space through the FINN+ oracle."""

from __future__ import annotations

import pytest

import random
from pathlib import Path

from finn.nas import EvalResult, FailureCategory, FinnOracle, FoldingSpec, OracleConfig
from finn.nas.space import SearchSpace, SpaceConfig, describe
from finn.nas.space import genotype as G
from finn.nas.space import seed_genotypes

torch = pytest.importorskip("torch")
pytest.importorskip("brevitas")
to_module = pytest.importorskip("finn.nas.space.build").to_module

FPGA_PART = "xc7z020clg400-1"


def make_oracle(tmp_path: Path) -> FinnOracle:
    """The oracle configuration used for all search-space evaluations."""
    return FinnOracle(
        OracleConfig(
            fpga_part=FPGA_PART,
            synth_clk_period_ns=10.0,
            folding=FoldingSpec(target_fps=100),
            isolation="inprocess",
            work_dir=str(tmp_path / "oracle"),
        )
    )


def evaluate(oracle: FinnOracle, genotype: dict) -> EvalResult:
    """Build the network of ``genotype``, calibrate its activation scales and evaluate it."""
    from finn.nas.calibrate import calibrate, synthetic_inputs

    torch.manual_seed(0)
    net = to_module(genotype)
    calibrate(net, synthetic_inputs(tuple(genotype["input_shape"]), 64, seed=0), steps=5)
    return oracle.evaluate(net, (1, *genotype["input_shape"]))


def _block(layer: dict, act_bits: int = 4) -> dict:
    """Return ``layer`` followed by batch normalization and a quantized activation."""
    return G.sequential(layer, G.batchnorm(), G.quant_act(act_bits))


@pytest.mark.fpgadataflow
class TestSeeds:
    """All four seeds are FINN-compatible as written.

    cnv_like and mlp_like map like their BNN-PYNQ originals. residual and depthwise_separable
    needed no sampler rules, but two construction choices in ``build.py`` that were found by
    varying the genotypes: a shared join quantizer in every branching node (so that the add
    of the residual block sees two operands on one integer grid; with Brevitas' learned
    per-tensor scales the operands would otherwise differ and FINN cannot reconcile them in
    hardware) and average pooling as Brevitas' truncating ``TruncAvgPool2d`` whenever the
    input is on a known integer grid (the global average pooling of the depthwise seed;
    ``AdaptiveAvgPool2d`` exports as ``ReduceMean``, for which FINN has no conversion). The
    learned scales at forks and joins also need the oracle's default ``StreamlinePlus``
    streamlining; the builder's default streamlining rejects the residual seed.
    """

    @pytest.mark.parametrize("name", sorted(seed_genotypes()))
    def test_seed_is_feasible(self, name: str, tmp_path: Path) -> None:
        genotype = seed_genotypes()[name]
        result = evaluate(make_oracle(tmp_path), genotype)
        assert result.feasible, (
            result.failure_category,
            result.failure_stage,
            result.failure_message,
            describe(genotype),
        )
        assert result.failure_category == FailureCategory.NONE
        assert result.est_fps is not None and result.est_fps > 0
        assert result.resources_total["LUT"] > 0

    @pytest.mark.parametrize(
        ("name", "genotype"),
        [
            # The identity skip forks the input quantizer's output; the join re-quantizes it.
            (
                "skip_from_input",
                G.make_genotype(
                    G.sequential(
                        G.branching(G.identity(), _block(G.conv(3, 3)), agg="add", join_bits=5),
                        G.maxpool(),
                    ),
                    head_kind="flatten",
                ),
            ),
            # Two conv branches merged by concat (StreamingConcat).
            (
                "concat",
                G.make_genotype(
                    G.sequential(
                        _block(G.conv(16, 3)),
                        G.branching(
                            _block(G.conv(8, 3)), _block(G.conv(8, 1)), agg="concat", join_bits=5
                        ),
                        _block(G.conv(16, 3)),
                    ),
                    head_kind="flatten",
                ),
            ),
        ],
    )
    def test_feasible_join_variants(self, name: str, genotype: dict, tmp_path: Path) -> None:
        """Joins the shared join quantizer makes mappable (both failed with constant scales
        and the default streamlining)."""
        result = evaluate(make_oracle(tmp_path), genotype)
        assert result.feasible, (name, result.failure_category, result.failure_message)

    def test_known_infeasible_variant(self, tmp_path: Path) -> None:
        """Global average pooling of a float tensor (batch norm output) is a ReduceMean; this
        is the kind of rule the search has to learn."""
        genotype = G.make_genotype(G.sequential(_block(G.conv(8, 3)), G.conv(8, 3), G.batchnorm()))
        result = evaluate(make_oracle(tmp_path), genotype)
        assert not result.feasible
        assert result.failure_category in {
            FailureCategory.STREAMLINE_INCOMPLETE,
            FailureCategory.UNSUPPORTED_OP,
            FailureCategory.UNMAPPED_LAYER,
        }

    def test_default_streamlining_rejects_learned_scales_at_joins(self, tmp_path: Path) -> None:
        """Documents why the oracle streamlines with StreamlinePlus by default."""
        oracle = make_oracle(tmp_path)
        oracle.config.streamline = "default"
        result = evaluate(oracle, seed_genotypes()["residual"])
        assert not result.feasible

    def test_verdict_is_independent_of_the_weights(self, tmp_path: Path) -> None:
        """Different weight seeds give the same verdict, hash and LUT estimate."""
        from finn.nas.calibrate import calibrate, synthetic_inputs
        from finn.nas.evaluate import randomize_batchnorm

        oracle = make_oracle(tmp_path)
        genotype = seed_genotypes()["residual"]
        results = []
        for seed in (0, 1):
            torch.manual_seed(seed)
            net = randomize_batchnorm(to_module(genotype), seed)
            calibrate(net, synthetic_inputs((3, 32, 32), 64, seed), steps=5)
            results.append(oracle.evaluate(net, (1, 3, 32, 32)))
        a, b = results
        assert a.feasible and b.feasible
        assert a.candidate_hash == b.candidate_hash
        assert abs(a.resources_total["LUT"] - b.resources_total["LUT"]) <= 8


@pytest.mark.fpgadataflow
@pytest.mark.slow
class TestRandomSamples:
    """The oracle answers every random sample with a consistent result."""

    def test_smoke(self, tmp_path: Path) -> None:
        space = SearchSpace(SpaceConfig(max_params=200_000, max_nodes=20))
        oracle = make_oracle(tmp_path)
        outcomes = []
        for seed in range(20):
            genotype = space.sample(random.Random(seed))
            result = evaluate(oracle, genotype)
            assert isinstance(result, EvalResult)
            assert result.feasible == (result.failure_category == FailureCategory.NONE)
            if result.feasible:
                assert result.failure_stage is None and result.est_fps > 0
            else:
                assert result.failure_stage is not None and result.failure_message
            assert result.timings_s["total"] > 0
            outcomes.append(result.failure_category)
        # No assertion on the feasibility rate: that is what the search is supposed to learn.
        assert len(outcomes) == 20


#: Target of the one-dimensional (RadioML) experiments: the RFSoC part at 5 ns.
RFSOC_PART = "xczu28dr-ffvg1517-2-e"


def evaluate_sequence(tmp_path: Path, genotype: dict) -> EvalResult:
    """Evaluate a one-dimensional genotype as the evaluator does: trained-looking batch norms,
    calibrated activation scales, the oracle's default (StreamlinePlus) flow."""
    from finn.nas.calibrate import calibrate, synthetic_inputs
    from finn.nas.evaluate import randomize_batchnorm

    oracle = FinnOracle(
        OracleConfig(
            fpga_part=RFSOC_PART,
            synth_clk_period_ns=5.0,
            folding=FoldingSpec(target_fps=1000),
            isolation="inprocess",
            work_dir=str(tmp_path / "oracle"),
        )
    )
    torch.manual_seed(0)
    net = randomize_batchnorm(to_module(genotype), 0)
    calibrate(net, synthetic_inputs(tuple(genotype["input_shape"]), 64, seed=0), steps=5)
    return oracle.evaluate(net, (1, *genotype["input_shape"]))


def sequence(*children: dict, head_kind: str = "flatten") -> dict:
    """Wrap ``children`` into a w4 genotype for 2x1x256 sequences with 24 classes."""
    return G.make_genotype(
        G.sequential(*children),
        head_kind=head_kind,
        head_weight_bits=4,
        input_shape=(2, 1, 256),
        num_classes=24,
    )


def hw_ops(result: EvalResult) -> dict[str, int]:
    """Count the hardware nodes of a result by op type (node names are ``<op type>_<index>``)."""
    counts: dict[str, int] = {}
    for name in result.resources_per_node:
        op_type = name.rsplit("_", 1)[0]
        counts[op_type] = counts.get(op_type, 0) + 1
    return counts


@pytest.mark.fpgadataflow
class TestOneDimensional:
    """Networks on ``(C, 1, L)`` inputs through the unchanged oracle flow.

    FINN maps ``(1, k)`` convolutions and max poolings natively: a 1-D sliding-window
    generator (plus padding) in front of a matrix-vector unit resp. a pooling unit. The
    orientation with the length along the height (``(C, L, 1)``, ``(k, 1)`` kernels) gives the
    same hardware and estimates. What FINN does not map on a sequence is average pooling: its
    truncating average pooling needs a square kernel.
    """

    def test_vgg10_like_seed_is_feasible(self, tmp_path: Path) -> None:
        genotype = seed_genotypes("radioml")["vgg10_like"]
        result = evaluate_sequence(tmp_path, genotype)
        assert result.feasible, (
            result.failure_category,
            result.failure_stage,
            result.failure_message,
        )
        ops = hw_ops(result)
        # 7 convolutions and 7 max poolings: a sliding window each, padding for the convs
        assert ops["ConvolutionInputGenerator_rtl"] == 14
        assert ops["FMPadding_rtl"] == 7 and ops["Pool_hls"] == 7
        # 7 conv layers, 2 hidden FC layers and the classifier
        assert ops.get("MVAU_hls", 0) + ops.get("MVAU_rtl", 0) == 10
        assert all(op_type == "Transpose" for _, op_type in result.unmapped_boundary_nodes)
        assert result.est_fps is not None and result.est_fps >= 1000
        assert not result.throughput_target_missed
        assert 5_000 < result.resources_total["LUT"] < 30_000

    @pytest.mark.parametrize(
        ("name", "genotype", "expected_op"),
        [
            # unpadded long kernel, strides, a depthwise layer (vector-vector unit)
            (
                "strided_depthwise",
                sequence(
                    _block(G.conv(16, 9, stride=2, padding="valid", weight_bits=4)),
                    _block(G.depthwise_conv(5, stride=2, weight_bits=4)),
                    _block(G.conv(32, 1, weight_bits=4)),
                    G.maxpool(4, 4),
                ),
                "VVAU_hls",
            ),
            # identity skip around two conv blocks, overlapping max pooling
            (
                "residual",
                sequence(
                    _block(G.conv(16, 3, stride=2, weight_bits=4)),
                    G.branching(
                        G.identity(),
                        G.sequential(
                            _block(G.conv(16, 3, weight_bits=4)),
                            _block(G.conv(16, 5, weight_bits=4)),
                        ),
                        agg="add",
                        join_bits=5,
                    ),
                    G.maxpool(4, 2),
                ),
                "ElementwiseAdd_hls",
            ),
        ],
    )
    def test_feasible_variants(
        self, name: str, genotype: dict, expected_op: str, tmp_path: Path
    ) -> None:
        result = evaluate_sequence(tmp_path, genotype)
        assert result.feasible, (name, result.failure_category, result.failure_message)
        assert expected_op in hw_ops(result)

    @pytest.mark.parametrize(
        ("name", "genotype", "category", "stage"),
        [
            # FINN's truncating average pooling only exists for square kernels, so neither the
            # global pooling head nor an avgpool terminal maps on a sequence.
            (
                "gap_head",
                sequence(
                    _block(G.conv(16, 3, stride=2, weight_bits=4)),
                    G.maxpool(4, 4),
                    head_kind="gap",
                ),
                FailureCategory.FRONTEND_FAILED,
                "step_qonnx_to_finn",
            ),
            (
                "avgpool",
                sequence(
                    _block(G.conv(16, 3, stride=2, weight_bits=4)), G.avgpool(4), G.maxpool(4, 4)
                ),
                FailureCategory.FRONTEND_FAILED,
                "step_qonnx_to_finn",
            ),
            # a max pooling that skips samples (stride above the kernel) stays unconverted
            (
                "pool_stride_above_kernel",
                sequence(_block(G.conv(16, 3, stride=2, weight_bits=4)), G.maxpool(2, 4)),
                FailureCategory.UNMAPPED_LAYER,
                "step_create_dataflow_partition",
            ),
            # float data into the pooling, as in 2-D
            (
                "float_relu",
                sequence(
                    _block(G.conv(16, 3, stride=2, weight_bits=4)),
                    G.conv(16, 3, weight_bits=4),
                    G.relu_float(),
                    G.maxpool(4, 4),
                ),
                FailureCategory.DATATYPE_UNSUPPORTED,
                "step_create_dataflow_partition",
            ),
        ],
    )
    def test_infeasible_variants(
        self, name: str, genotype: dict, category: FailureCategory, stage: str, tmp_path: Path
    ) -> None:
        result = evaluate_sequence(tmp_path, genotype)
        assert not result.feasible, name
        assert (result.failure_category, result.failure_stage) == (category, stage), (
            name,
            result.failure_message,
        )
