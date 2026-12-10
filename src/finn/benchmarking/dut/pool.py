"""Pool (HLS) microbenchmark DUT: MaxPool, QuantAvgPool and the global AccPool/AvgPool."""

import random
from dataclasses import dataclass
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model
from typing import ClassVar

from finn.benchmarking.dut.microbench_base import (
    MicrobenchDUT,
    check_foreign,
    frame_cycles_ok,
    output_words_ok,
    stream_width_ok,
)
from finn.benchmarking.param_space import (
    Choice,
    Conditional,
    Divisor,
    Fixed,
    IntRange,
    ParamSpace,
    Pow2Range,
)
from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth


def _is_int_type(name: str) -> bool:
    """Whether the datatype name is an INT/UINT type."""
    return name.startswith(("INT", "UINT"))


def quant_avg_pool_accum_bits(ibits: int, k: int) -> int:
    """Accumulator width of QuantAvgPool2d (as ``qonnx.custom_op.general.QuantAvgPool2d``)."""
    return int((2**ibits - 1) * k * k).bit_length()


#: Functions with a sliding window (from MaxPool/AveragePool layers)
WINDOW_FUNCTIONS = ("MaxPool", "QuantAvgPool")
#: Functions FINN infers from ReduceSum/ReduceMean (pool_from_reduce): global pooling
GLOBAL_FUNCTIONS = ("AccPool", "AvgPool")
FUNCTIONS = WINDOW_FUNCTIONS + GLOBAL_FUNCTIONS


def accumulator_datatype(idt: DataType, window: int) -> DataType:
    """Accumulator datatype of a window sum (as ``Pool._get_accumulator_datatype``)."""
    minimum, maximum = window * idt.min(), window * idt.max()
    if abs(minimum) > abs(maximum):
        return DataType.get_smallest_possible(minimum)
    return DataType.get_smallest_possible(maximum)


def output_datatype(function: str, idt: DataType, odt_name: str | None, window: int) -> DataType:
    """Output datatype the built node gets: the window sum for AccPool, the input datatype for
    MaxPool and AvgPool, the configured ``odt`` for QuantAvgPool."""
    if function == "AccPool":
        return accumulator_datatype(idt, window)
    if function == "QuantAvgPool":
        return DataType[odt_name]
    return idt


@dataclass(frozen=True)
class GlobalWindow:
    """Pooling window of a global AccPool/AvgPool: log-uniform over 2..1024 elements, half as
    1D ``[1, L]`` (e.g. 1x64 over a sequence), half square ``[n, n]`` (e.g. 7x7 over an image).
    The circuit only depends on the number of elements (``K`` of the HLS code), the shapes
    keep the recorded parameters realistic."""

    def sample(self, rng: random.Random, partial: dict) -> list[int]:
        """Draw a ``[kh, kw]`` window."""
        if rng.random() < 0.5:
            return [1, IntRange(2, 1024, log=True).sample(rng, partial)]
        n = IntRange(2, 32, log=True).sample(rng, partial)
        return [n, n]


class bench_pool(MicrobenchDUT):
    """Microbenchmark DUT of the pooling (Pool HLS)
    operator; parameters in ``PARAMS``.
    """

    NAME = "pool"
    OP_TYPES = ("Pool_hls",)
    PARAMS: ClassVar[dict[str, str]] = {
        "function": "MaxPool, QuantAvgPool, AccPool or AvgPool",
        "idt": "input datatype (integer)",
        "odt": "QuantAvgPool only: output datatype (None otherwise: MaxPool and AvgPool keep "
        "idt, AccPool outputs the window sum)",
        "ch": "channels",
        "pe": "channel parallelism (must divide ch)",
        "k": "kernel size [kh, kw] (square for QuantAvgPool)",
        "odim": "output image size [H, W] (loop bound only)",
    }

    @staticmethod
    def validate(params: dict) -> str | None:
        """Reason why ``params`` cannot be built, or None if the configuration is valid."""
        function = params.get("function")
        if function not in FUNCTIONS:
            return f"function must be one of {', '.join(FUNCTIONS)}"
        if not _is_int_type(params["idt"]):
            return "idt must be an INT/UINT datatype"
        idt = DataType[params["idt"]]
        ch, pe = int(params["ch"]), int(params["pe"])
        k_h, k_w = (int(x) for x in params["k"])
        if pe < 1 or ch % pe != 0:
            return "pe must divide ch"
        if min(k_h, k_w) < 1:
            return "kernel must be >= 1"
        if function != "QuantAvgPool":
            reason = check_foreign(params, ["odt"], f"{function} derives its output datatype")
            if reason:
                return reason
            odt = output_datatype(function, idt, None, k_h * k_w)
        else:
            odt_name = params.get("odt")
            if odt_name is None or not _is_int_type(odt_name):
                return "QuantAvgPool needs an INT/UINT odt"
            odt = DataType[odt_name]
            if odt.signed() != idt.signed():
                return "QuantAvgPool: odt and idt must have the same signedness"
            if odt.bitwidth() > idt.bitwidth():
                return "QuantAvgPool: odt must not be wider than idt"
            if k_h != k_w:
                return "QuantAvgPool requires a square kernel"
        if not stream_width_ok(pe * idt.bitwidth()) or not stream_width_ok(pe * odt.bitwidth()):
            return "stream width exceeds the instrumentation limit"
        if not output_words_ok(pe, odt.bitwidth()):
            return "output word not sliceable by the instrumentation shell"
        odim_h, odim_w = (int(x) for x in params["odim"])
        if not frame_cycles_ok(odim_h * odim_w * (ch // pe) * k_h * k_w):
            return "too many cycles per frame"
        return None

    @classmethod
    def param_space(cls) -> ParamSpace:
        """Return the sampling dimensions of this DUT (see ``finn.benchmarking.param_space``)."""
        return {
            "function": Choice(list(FUNCTIONS)),
            "idt": Choice(["UINT2", "INT2", "UINT4", "INT4", "UINT8", "INT8"]),
            "odt": Conditional(
                "function",
                {"QuantAvgPool": Choice(["UINT2", "INT2", "UINT4", "INT4"])},
                Fixed(None),
            ),
            "ch": Pow2Range(16, 1024),
            "pe": Divisor("ch", pow2=True, hi=64),
            "k": Conditional(
                "function",
                {f: GlobalWindow() for f in GLOBAL_FUNCTIONS},
                Choice([[2, 2], [2, 2], [3, 3], [7, 7]]),
            ),
            # global pooling reduces the whole input to one output pixel
            "odim": Conditional(
                "function", {f: Fixed([1, 1]) for f in GLOBAL_FUNCTIONS}, Fixed([8, 8])
            ),
        }

    @classmethod
    def make_model(cls, params: dict, fpga_part: str) -> tuple[ModelWrapper, dict]:  # noqa: ARG003
        """Build the single-node model for ``params`` and return it with its dut_info."""
        function = params["function"]
        idt = DataType[params["idt"]]
        ch, pe = int(params["ch"]), int(params["pe"])
        k_h, k_w = (int(x) for x in params["k"])
        odim_h, odim_w = (int(x) for x in params["odim"])
        odt = output_datatype(function, idt, params.get("odt"), k_h * k_w)
        if function == "QuantAvgPool":
            accum_bits = quant_avg_pool_accum_bits(idt.bitwidth(), k_h)
            size = max(accum_bits - odt.bitwidth(), 0)
        elif function in GLOBAL_FUNCTIONS:
            # as pool_from_reduce sets it (MinimizeAccumulatorWidth below recomputes it)
            accum_bits, size = accumulator_datatype(idt, k_h * k_w).bitwidth(), 0
        else:
            accum_bits, size = 0, 0

        inp = helper.make_tensor_value_info(
            "inp", TensorProto.FLOAT, [1, odim_h, odim_w, k_h * k_w * ch]
        )
        outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, odim_h, odim_w, ch])
        node = helper.make_node(
            "Pool_hls",
            ["inp"],
            ["outp"],
            domain="finn.custom_op.fpgadataflow.hls",
            backend="fpgadataflow",
            InputDataType=idt.name,
            OutputDataType=odt.name,
            Channels=ch,
            PE=pe,
            KernelSize=[k_h, k_w],
            Function=function,
            OutImgDims=[odim_h, odim_w],
            AccumBits=accum_bits,
            Size=size,
            BatchSize=1,
            cpp_interface="hls_vector",
        )
        graph = helper.make_graph([node], "pool_graph", [inp], [outp])
        model = ModelWrapper(qonnx_make_model(graph, producer_name="pool-model"))
        model.set_tensor_datatype("inp", idt)
        model.set_tensor_datatype("outp", odt)
        # the build's bit width minimization tightens AccumBits from the input datatype;
        # apply it here so dut_info describes the node that gets built
        model = model.transform(MinimizeAccumulatorWidth())
        inst = getCustomOp(model.graph.node[0])
        info = {
            "odt": inst.get_nodeattr("OutputDataType"),
            "in_width": int(inst.get_instream_width()),
            "accum_bits": int(inst.get_nodeattr("AccumBits")),
            "size": size,
        }
        return model, info
