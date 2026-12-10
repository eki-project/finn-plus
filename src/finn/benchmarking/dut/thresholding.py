"""Thresholding (standalone activation) microbenchmark DUT (HLS and RTL backends)."""

import math
import numpy as np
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
    resolve_part,
    specialize_single_node,
    stream_width_ok,
)
from finn.benchmarking.param_space import (
    Choice,
    Conditional,
    Divisor,
    Fixed,
    IntRange,
    Mixture,
    ParamSpace,
    Pow2Range,
)
from finn.transformation.fpgadataflow.minimize_weight_bit_width import MinimizeWeightBitWidth
from finn.util.basic import MAX_ALLOWED_AP_INT_W, is_versal


def _is_int_type(name: str) -> bool:
    """Whether the datatype name is an INT/UINT type."""
    return name.startswith(("INT", "UINT"))


#: Channel counts f * 2^e (f = 3, 5, 7) from 17 to 1024: the composite counts of real networks
#: (96, 192, 384, ...). Unlike arbitrary integers they keep power-of-two divisors, so the PE
#: choice is not forced to 1.
COMPOSITE_CHANNELS = sorted(
    f * 2**e for f in (3, 5, 7) for e in range(11) if 16 < f * 2**e <= 1024
)

#: Channel dimension: the established power-of-two range keeps most of the draws, the rest
#: covers composite counts and small (< 16) channel counts, which real models use (e.g. 3)
CHANNELS = Mixture(
    (
        (0.65, Pow2Range(16, 1024)),
        (0.20, Choice(COMPOSITE_CHANNELS)),
        (0.15, IntRange(1, 15)),
    )
)


@dataclass(frozen=True)
class StageDepthTrigger:
    """Depth trigger of the RTL backend, drawn relative to the stage memory depths.

    The RTL only compares the trigger against the stage depths ``CF * 2^s`` (``CF = ch/pe``,
    ``s < odt bits``), so absolute values mostly collapse onto the same outcome (every stage
    on one side). Drawing the stage the trigger applies from, uniformly over all distinct
    outcomes, covers every split point: BRAM: off, from stage 0..M-1, or above all stages
    (M; forces every stage to distributed RAM); URAM: off or from a stage at or above the
    BRAM one (a URAM trigger above all stages is the same as off). URAM stays off in half of
    the draws: uniform over its outcomes, a single "off" among up to nine start stages would
    put URAM into ~57 % of the RTL samples (absolute triggers: ~10 %). HLS: 0 (no triggers).
    """

    kind: str  # "bram" or "uram"
    #: Probability that the URAM trigger is off
    uram_off: float = 0.5

    def sample(self, rng: random.Random, partial: dict) -> int:
        """Draw the trigger; ``partial`` holds ch, pe, odt, backend (and the BRAM trigger)."""
        if partial.get("backend") != "rtl":
            return 0
        cf = int(partial["ch"]) // int(partial["pe"])
        stages = DataType[partial["odt"]].bitwidth()
        if self.kind == "bram":
            return rng.choice([0] + [cf * 2**s for s in range(stages + 1)])
        bram = int(partial.get("depth_trigger_bram") or 0)
        first = (bram // cf).bit_length() - 1 if bram else 0
        starts = [cf * 2**s for s in range(first, stages)]
        if not starts or rng.random() < self.uram_off:
            return 0
        return rng.choice(starts)


class bench_thresholding(MicrobenchDUT):
    """Microbenchmark DUT of the multi-threshold activation (Thresholding HLS/RTL)
    operator; parameters in ``PARAMS``.
    """

    NAME = "thresholding"
    OP_TYPES = ("Thresholding_hls", "Thresholding_rtl")
    PARAMS: ClassVar[dict[str, str]] = {
        "backend": "hls or rtl",
        "idt": "input datatype (integer)",
        "odt": "output (activation) datatype, INT/UINT 1..8 bit; numSteps = 2^bits - 1",
        "ch": "number of channels",
        "pe": "channel parallelism (must divide ch)",
        "nhw": "number of input vectors, e.g. [1, 32, 32] (loop bound only)",
        "mem_mode": "hls only: internal_embedded or internal_decoupled (None for rtl)",
        "ram_style": "hls only: distributed, block or ultra (None for rtl)",
        "depth_trigger_bram": "rtl only: memory depth from which BRAM is used (0 = off)",
        "depth_trigger_uram": "rtl only: memory depth from which URAM is used (0 = off)",
    }

    @staticmethod
    def validate(params: dict) -> str | None:
        """Reason why ``params`` cannot be built, or None if the configuration is valid."""
        backend = params.get("backend")
        if backend not in ("hls", "rtl"):
            return "backend must be hls or rtl"
        idt_name, odt_name = params["idt"], params["odt"]
        if not _is_int_type(idt_name):
            return "idt must be an INT/UINT datatype"
        if not _is_int_type(odt_name):
            return "odt must be an INT/UINT datatype"
        idt, odt = DataType[idt_name], DataType[odt_name]
        if not 1 <= odt.bitwidth() <= 8:
            return "odt must be 1..8 bit"
        ch, pe = int(params["ch"]), int(params["pe"])
        if pe < 1 or ch % pe != 0:
            return "pe must divide ch"
        if not stream_width_ok(pe * idt.bitwidth()) or not stream_width_ok(pe * odt.bitwidth()):
            return "stream width exceeds the instrumentation limit"
        if not output_words_ok(pe, odt.bitwidth()):
            return "output word not sliceable by the instrumentation shell"
        n_vectors = math.prod(int(x) for x in params["nhw"])
        if not frame_cycles_ok(n_vectors * (ch // pe)):
            return "too many cycles per frame"
        if backend == "hls":
            if params.get("mem_mode") not in ("internal_embedded", "internal_decoupled"):
                return "hls mem_mode must be internal_embedded or internal_decoupled"
            if params.get("ram_style") not in ("distributed", "block", "ultra"):
                return "hls ram_style must be distributed, block or ultra"
            if params["ram_style"] == "ultra" and not is_versal(resolve_part(params)):
                # Thresholding_hls: URAM cannot be initialized from the bitfile (embedded)
                # and needs runtime-writeable thresholds (decoupled) outside Versal
                return "URAM thresholds need a Versal part or runtime-writeable thresholds"
            if params["mem_mode"] == "internal_decoupled":
                # all thresholds of a PE's steps form one word of the threshold stream
                steps = 2 ** odt.bitwidth() - 1
                if pe * steps * idt.bitwidth() > MAX_ALLOWED_AP_INT_W:
                    return f"HLS threshold stream too wide (> {MAX_ALLOWED_AP_INT_W} bits)"
            return check_foreign(
                params, ["depth_trigger_bram", "depth_trigger_uram"], "hls has no depth triggers"
            )
        reason = check_foreign(params, ["mem_mode", "ram_style"], "rtl has no mem_mode/ram_style")
        if reason:
            return reason
        bram, uram = int(params.get("depth_trigger_bram") or 0), int(
            params.get("depth_trigger_uram") or 0
        )
        if bram < 0 or uram < 0:
            return "depth triggers must be >= 0"
        if bram and uram and uram < bram:
            return "depth_trigger_uram must be >= depth_trigger_bram"
        return None

    @classmethod
    def param_space(cls) -> ParamSpace:
        """Return the sampling dimensions of this DUT (see ``finn.benchmarking.param_space``)."""
        return {
            "backend": Choice(["hls", "rtl"]),
            "idt": Choice(
                ["INT4", "UINT4", "INT8", "UINT8", "INT12", "INT16", "INT20", "INT24", "INT32"]
            ),
            "odt": Choice(
                ["UINT1", "UINT2", "INT2", "UINT3", "UINT4", "INT4", "UINT6", "UINT8", "INT8"]
            ),
            "ch": CHANNELS,
            "pe": Divisor("ch", pow2=True, hi=64),
            "nhw": Fixed([1, 8, 8]),
            "mem_mode": Conditional(
                "backend", {"rtl": Fixed(None)}, Choice(["internal_embedded", "internal_decoupled"])
            ),
            # no "ultra": URAM thresholds need Versal or runtime-writeable thresholds
            "ram_style": Conditional(
                "backend", {"rtl": Fixed(None)}, Choice(["distributed", "block"])
            ),
            # relative to the stage depths; the QoR features encode the selected RAM styles
            # (finn.qor.features.thresholding_memory_bits), not the raw values
            "depth_trigger_bram": StageDepthTrigger("bram"),
            "depth_trigger_uram": StageDepthTrigger("uram"),
        }

    @classmethod
    def make_model(cls, params: dict, fpga_part: str) -> tuple[ModelWrapper, dict]:
        """Build the single-node model for ``params`` and return it with its dut_info."""
        idt, odt = DataType[params["idt"]], DataType[params["odt"]]
        ch, pe = int(params["ch"]), int(params["pe"])
        nhw = [int(x) for x in params["nhw"]]
        n_steps = odt.get_num_possible_values() - 1
        actval = int(odt.min())

        # random thresholds within the input range, non-decreasing per channel
        # (legacy global RNG: recorded configurations are reproduced from the base class seed)
        t_mat = np.random.randint(idt.min(), idt.max(), (ch, n_steps)).astype(  # noqa: NPY002
            np.float32
        )
        t_mat = np.sort(t_mat, axis=1)
        tdt = DataType["INT32"]

        inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [*nhw, ch])
        outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [*nhw, ch])
        node = helper.make_node(
            "Thresholding",
            ["inp", "thresh"],
            ["outp"],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            PE=pe,
            NumChannels=ch,
            numSteps=n_steps,
            inputDataType=idt.name,
            weightDataType=tdt.name,
            outputDataType=odt.name,
            numInputVectors=nhw,
            ActVal=actval,
        )
        graph = helper.make_graph([node], "thresholding_graph", [inp], [outp])
        model = ModelWrapper(qonnx_make_model(graph, producer_name="thresholding-model"))
        model.set_tensor_datatype("inp", idt)
        model.set_tensor_datatype("outp", odt)
        model.set_tensor_datatype("thresh", tdt)
        model.set_initializer("thresh", t_mat)

        model = specialize_single_node(model, params["backend"], fpga_part)
        inst = getCustomOp(model.graph.node[0])
        if params["backend"] == "hls":
            inst.set_nodeattr("mem_mode", params["mem_mode"])
            inst.set_nodeattr("ram_style", params["ram_style"])
        else:
            inst.set_nodeattr("depth_trigger_bram", int(params.get("depth_trigger_bram") or 0))
            inst.set_nodeattr("depth_trigger_uram", int(params.get("depth_trigger_uram") or 0))
        # realistic threshold datatype (the build repeats this step, which is idempotent)
        model = model.transform(MinimizeWeightBitWidth())
        inst = getCustomOp(model.graph.node[0])
        info = {
            "pe": pe,
            "num_steps": n_steps,
            "tdt": inst.get_nodeattr("weightDataType"),
            "tmem": ch // pe,
        }
        return model, info
