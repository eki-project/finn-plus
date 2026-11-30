"""MVAU (Matrix Vector Activation Unit) benchmarking module for FINN.

This module provides micro-benchmarking capabilities for FINN's MVAU operator.
The module supports both HLS and RTL backend implementations with configurable
sparsity patterns, data types, and folding parameters.

Key Features:
    - Synthetic MVAU model generation with configurable dimensions and data types
    - Support for various sparsity patterns (unstructured, structured row/column)
    - HLS and RTL backend compatibility with appropriate constraints
    - Automatic SIMD/PE folding parameter calculation and validation
    - Weight and threshold generation with realistic accumulator ranges
    - Integration with FINN's dataflow build pipeline for complete benchmarking

Classes:
    bench_mvau: Specialized benchmark implementation for MVAU operations
"""

import math
import numpy as np
from onnx import TensorProto, helper
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.util.basic import (
    calculate_matvec_accumulator_range,
    gen_finn_dt_tensor,
    qonnx_make_model,
)
from typing import ClassVar

from finn.benchmarking.dut.microbench_base import (
    MicrobenchDUT,
    frame_cycles_ok,
    output_words_ok,
    resolve_part,
    stream_width_ok,
    uses_instrumentation,
)
from finn.benchmarking.param_space import Choice, Conditional, Divisor, Fixed, ParamSpace, Pow2Range
from finn.custom_op.fpgadataflow.rtl.da_codegen import da_cost_estimate
from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth
from finn.transformation.fpgadataflow.minimize_weight_bit_width import MinimizeWeightBitWidth
from finn.util.basic import MAX_ALLOWED_AP_INT_W, get_dsp_block, get_dsp_datapath_limits, is_versal
from finn.util.exception import FINNInternalError, FINNUserError

SPARSITY_TYPES = (
    "none",
    "unstructured",
    "rows_random",
    "cols_random",
    "rows_regular",
    "cols_regular",
)


def resolve_folding(params: dict) -> tuple[int, int] | None:
    """(simd, pe) from the sf/nf folding factors (-1 = maximum folding) or, if ``sf`` is not
    given, directly from ``simd``/``pe``; None if the folding is invalid."""
    mw, mh = int(params["mw"]), int(params["mh"])
    if params.get("sf") is not None:
        sf, nf = int(params["sf"]), int(params["nf"])
        if sf > mw or nf > mh or sf == 0 or nf == 0:
            return None
        sf = mw if sf == -1 else sf
        nf = mh if nf == -1 else nf
        simd, pe = mw // sf, mh // nf
    else:
        simd, pe = int(params["simd"]), int(params["pe"])
    if simd < 1 or pe < 1 or mw % simd != 0 or mh % pe != 0:
        return None
    return simd, pe


class bench_mvau(MicrobenchDUT):
    """Specialized benchmark class for FINN Matrix Vector Activation Unit (MVAU) operations.

    This class extends the microbenchmark base class to provide MVAU-specific model
    generation. It supports synthetic model creation with configurable matrix dimensions,
    data types, sparsity patterns, and folding parameters for both the HLS and the RTL
    backend.

    Supported Features:
        - Matrix dimensions: configurable input/output widths (mw, mh)
        - Data types: BINARY, BIPOLAR, INT4, INT8, etc. for weights, inputs, and outputs
        - Sparsity: unstructured, structured (row/column), regular patterns
        - Folding: SIMD/PE parameters via the folding factors sf/nf (-1 = maximum)
        - Backends: HLS (LUT-based) and RTL (DSP-based, or the LUT-only distributed-arithmetic
          core for embedded weights) implementations
        - Memory modes: const, internal_embedded, internal_decoupled
        - Activation functions: configurable threshold-based quantization
    """

    NAME = "mvau"
    OP_TYPES = ("MVAU_hls", "MVAU_rtl")
    PARAMS: ClassVar[dict[str, str]] = {
        "backend": "hls or rtl",
        "idt": "input datatype",
        "wdt": "weight datatype",
        "act": "activation (output) datatype or None for accumulator output",
        "nhw": "number of input vectors, e.g. [1, 32, 32] (loop bound only)",
        "mw": "matrix width (input channels)",
        "mh": "matrix height (output channels)",
        "sf": "synapse folding factor: simd = mw // sf (-1 = mw, i.e. simd = 1)",
        "nf": "neuron folding factor: pe = mh // nf (-1 = mh, i.e. pe = 1)",
        "simd": "alternatively to sf/nf: input channel parallelism directly",
        "pe": "alternatively to sf/nf: output channel parallelism directly",
        "m": "sample-level parallelism (only 1 supported unless fully unrolled)",
        "sparsity_type": "none, unstructured, rows_random, cols_random, rows_regular, cols_regular",
        "sparsity_amount": "fraction of weights forced to zero (0 for none)",
        "mem_mode": "const, internal_embedded or internal_decoupled",
        "ram_style": "weight memory: auto, block, distributed or ultra",
        "ram_style_thr": "threshold memory: auto, distributed or block",
        "da_hard_dc": "rtl + internal_embedded only: alkaid adder-depth constraint (default 2)",
        "da_latency_cutoff": "rtl + internal_embedded only: alkaid pipelining cutoff (optional)",
    }

    @staticmethod
    def validate(params: dict) -> str | None:
        """Reason why ``params`` cannot be built, or None if the configuration is valid."""
        backend = params.get("backend")
        if backend not in ("hls", "rtl"):
            return "backend must be hls or rtl"
        idt, wdt = DataType[params["idt"]], DataType[params["wdt"]]
        act = params.get("act")
        folding = resolve_folding(params)
        if folding is None:
            return "invalid sf/nf folding configuration"
        simd, pe = folding
        mw, mh, m = int(params["mw"]), int(params["mh"]), int(params.get("m", 1))
        if m > 1 and (simd != mw or pe != mh):
            return "m > 1 not possible for non-max simd/pe"
        if backend == "rtl":
            if act is not None:
                return "MVAU_rtl only supports standalone thresholds"
            if params["mem_mode"] == "internal_embedded":
                # distributed-arithmetic core: constant weights compiled into an adder
                # graph, which only exists fully unrolled
                if simd != mw or pe != mh:
                    return "MVAU_rtl with embedded weights requires SIMD=MW, PE=MH"
                if wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"]:
                    return "MVAU_rtl with embedded weights does not support XNOR mode"
            else:
                # DSP-based core
                if params["mem_mode"] != "internal_decoupled":
                    return "MVAU_rtl supports internal_decoupled or internal_embedded mem_mode"
                if not wdt.signed():
                    return "MVAU_rtl only supports signed weights"
                dsp_block = get_dsp_block(resolve_part(params))
                if dsp_block == "DSP48E1":
                    # DSP48E1 needs narrow-range weights, which random weights are not
                    return "MVAU_rtl on DSP48E1 requires narrow-range weights"
                max_act, max_weight, _ = get_dsp_datapath_limits(dsp_block)
                if not 2 <= idt.bitwidth() <= max_act:
                    return f"MVAU_rtl supports 2..{max_act} bit inputs on {dsp_block}"
                if not 2 <= wdt.bitwidth() <= max_weight:
                    return f"MVAU_rtl supports 2..{max_weight} bit weights on {dsp_block}"
        if backend == "hls" and (idt == DataType["BINARY"] or wdt == DataType["BINARY"]):
            # MVAU_hls raises "True binary (non-bipolar) inputs not yet supported"
            return "MVAU_hls does not support BINARY inputs or weights (use BIPOLAR)"
        if backend == "hls" and simd < mw / 1024:
            # asserted by MVAU_hls.defines() for ipgen: SIMD >= MW / 1024 (pipeline 158943 run 7)
            return "HLS MVAU requires SIMD >= MW / 1024"
        # Outside XNOR mode, MVAU.minimize_weight_bit_width turns BIPOLAR (+-1) weights
        # into INT2, so they occupy 2 bits in the HLS weight entries and stream
        # (pipeline 165233 run 39: 64x64 decoupled needed AP_INT_MAX_W = 8192)
        xnor_mode = wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"]
        w_bits = 2 if wdt == DataType["BIPOLAR"] and not xnor_mode else wdt.bitwidth()
        if backend == "hls" and simd * w_bits > MAX_ALLOWED_AP_INT_W:
            # the HLS MVAU packs the SIMD weights of one PE into one ap_uint in every
            # mem_mode (MVAU_hls.get_ap_int_max_w), limited by AP_INT_MAX_W
            return f"HLS MVAU weight entry too wide (> {MAX_ALLOWED_AP_INT_W} bits)"
        if (
            backend == "hls"
            and params["mem_mode"] == "internal_decoupled"
            and simd * pe * w_bits > MAX_ALLOWED_AP_INT_W
        ):
            # streamed weights: the whole SIMD x PE tile travels in one ap_uint
            return f"HLS MVAU weight stream too wide (> {MAX_ALLOWED_AP_INT_W} bits)"
        if params["ram_style"] == "ultra" and not is_versal(resolve_part(params)):
            # URAM weight memories need runtime-writeable weights outside Versal (asserted in
            # MVAU.generate_hdl_memstream), which the microbenchmarks do not exercise
            return "URAM weights need runtime_writeable_weights on non-Versal parts"
        if (
            backend == "hls"
            and params["mem_mode"] == "internal_embedded"
            and params["ram_style"] != "distributed"
        ):
            # ram_style has no effect for embedded weights (always LUTs), so only the
            # explicit value is benchmarked to avoid confusing microbenchmark results
            return "ram_style has no effect for internal_embedded (use distributed)"
        sparsity_type = params.get("sparsity_type", "none")
        amount = params.get("sparsity_amount", 0) or 0
        if sparsity_type not in SPARSITY_TYPES:
            return f"unknown sparsity type {sparsity_type}"
        if sparsity_type == "none" and amount > 0:
            return "sparsity amount > 0 not applicable for none sparsity"
        # amount 0 with a sparsity type is the dense reference point of a sparsity sweep
        if sparsity_type.endswith("_regular") and amount not in (0, 0.25, 0.5, 0.75):
            return "regular sparsity only applicable for amount 0.25/0.5/0.75"
        odt_bits = DataType[act].bitwidth() if act is not None else 32
        if uses_instrumentation(params):
            if not stream_width_ok(idt.bitwidth() * simd) or not stream_width_ok(odt_bits * pe):
                return "stream width exceeds the instrumentation limit"
            if act is not None and not output_words_ok(pe, odt_bits):
                return "output word not sliceable by the instrumentation shell"
        n_vectors = math.prod(int(x) for x in params["nhw"])
        if not frame_cycles_ok(n_vectors * (mw // simd) * (mh // pe)):
            return "too many cycles per frame"
        return None

    @staticmethod
    def sampling_constraint(params: dict) -> str | None:
        """Keep the weight tile of sampled HLS MVAUs within ``MAX_ALLOWED_AP_INT_W`` bits.

        Streamed weights need this to build (see ``validate``). Embedded weights do not, but
        the database was sampled under the same bound for every mem_mode and tiles beyond it
        are mostly too large for the one-hour tool limit; grid configurations (e.g. the
        fully unrolled distributed-arithmetic baselines) may exceed it."""
        folding = resolve_folding(params)
        if folding is None or params.get("backend") != "hls":
            return None
        simd, pe = folding
        if simd * pe * DataType[params["wdt"]].bitwidth() > MAX_ALLOWED_AP_INT_W:
            return f"HLS MVAU weight tile outside the sampled space (> {MAX_ALLOWED_AP_INT_W} bits)"
        return None

    @classmethod
    def param_space(cls) -> ParamSpace:
        """Return the sampling dimensions of this DUT (see ``finn.benchmarking.param_space``)."""
        return {
            "backend": Choice(["hls", "hls", "rtl"]),
            "idt": Conditional(
                "backend",
                {"rtl": Choice(["INT4", "UINT4", "INT5", "INT6", "INT8", "UINT8"])},
                Choice(
                    [
                        "BIPOLAR",
                        "INT2",
                        "UINT2",
                        "INT3",
                        "INT4",
                        "UINT4",
                        "INT6",
                        "INT8",
                        "UINT8",
                    ]
                ),
            ),
            "wdt": Conditional(
                "backend",
                {"rtl": Choice(["INT4", "INT5", "INT6", "INT8"])},
                Choice(["BIPOLAR", "INT2", "INT3", "INT4", "INT6", "INT8"]),
            ),
            "act": Conditional(
                "backend",
                {"rtl": Fixed(None)},
                Choice([None, "BIPOLAR", "UINT2", "INT2", "UINT4", "INT4", "UINT8", "INT8"]),
            ),
            "nhw": Fixed([1, 8, 8]),
            "mw": Pow2Range(16, 2048),
            "mh": Pow2Range(16, 1024),
            "sf": Divisor("mw", pow2=True),
            "nf": Divisor("mh", pow2=True),
            "m": Fixed(1),
            # Weight sparsity is not sampled for now (it should only matter near full
            # parallelism and would multiply the space by 13); grid configs can still set
            # it, and the sampled dimensions were:
            #   "sparsity_type": Choice(
            #       ["none", "none", "none", "unstructured", "rows_random", "cols_random"]
            #   ),
            #   "sparsity_amount": Conditional(
            #       "sparsity_type", {"none": Fixed(0)}, Choice([0.25, 0.5, 0.75, 0.9])
            #   ),
            "sparsity_type": Fixed("none"),
            "sparsity_amount": Fixed(0),
            "mem_mode": Conditional(
                "backend",
                {"rtl": Fixed("internal_decoupled")},
                Choice(["internal_embedded", "internal_decoupled"]),
            ),
            # no "ultra": URAM weights need runtime-writeable weights on the CI boards
            "ram_style": Conditional(
                "mem_mode",
                {"internal_embedded": Fixed("distributed")},
                Choice(["auto", "block", "distributed"]),
            ),
            "ram_style_thr": Conditional(
                "act", {None: Fixed("auto")}, Choice(["auto", "distributed", "block"])
            ),
        }

    @staticmethod
    def _make_single_mvau_model(
        w: np.ndarray,
        num_input_vectors: list[int],
        pe: int,
        simd: int,
        m: int,
        wdt: BaseDataType,
        idt: BaseDataType,
        odt: BaseDataType,
        t: np.ndarray | None = None,
        tdt: BaseDataType | None = None,
        mem_mode: str = "const",
        ram_style: str = "auto",
        ram_style_thresholds: str = "auto",
        backend: str = "hls",
    ) -> ModelWrapper:
        """Create a single MVAU ONNX model with specified parameters.

        This method constructs a complete ONNX model containing a single MVAU node
        with the given weight matrix, data types, and configuration parameters.
        It handles both HLS and RTL backend variants with appropriate optimizations.

        Args:
            w (np.ndarray): Weight matrix of shape (mw, mh) containing the weights
            num_input_vectors (list): Input tensor shape prefix ([N] for dense, [N,H,W] for conv)
            pe (int): Number of output channels computed in parallel
            simd (int): Number of input channels processed in parallel
            m (int): Sample-level parallelism factor (currently unused)
            wdt (DataType): Weight data type (e.g., BINARY, INT8)
            idt (DataType): Input data type (e.g., BINARY, INT8)
            odt (DataType): Output data type (e.g., INT32, BIPOLAR)
            t (np.ndarray, optional): Threshold matrix for activation quantization.
                                    Defaults to None (no activation).
            tdt (DataType, optional): Threshold data type. Defaults to None.
            mem_mode (str, optional): Memory mode for weights storage. Options:
                                    "const", "internal_embedded", "internal_decoupled".
                                    Defaults to "const".
            ram_style (str, optional): RAM style for weight storage. Defaults to "auto".
            ram_style_thresholds (str, optional): RAM style for thresholds. Defaults to "auto".
            backend (str, optional): Implementation backend. "hls" or "rtl". Defaults to "hls".

        Returns:
            ModelWrapper: Complete ONNX model with optimized MVAU implementation

        Note:
            For BIPOLAR weights and inputs, the method automatically converts to BINARY
            representation and sets binaryXnorMode=1 for efficient XNOR-based computation.
            The model undergoes bit-width minimization optimizations to reduce resource usage.
        """
        mw = w.shape[0]
        mh = w.shape[1]

        # there are two ways to implement bipolar weights and inputs for
        # MatrixVectorActivation:
        # - specify their datatypes as such
        # - specify their datatypes as BINARY as use binaryXnorMode
        if wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"]:
            # we'll internally convert weights/inputs to binary and specify the
            # datatypes as such, and also set the binaryXnorMode attribute to 1
            export_wdt = DataType["BINARY"]
            export_idt = DataType["BINARY"]
            binary_xnor_mode = 1
        else:
            export_wdt = wdt
            export_idt = idt
            binary_xnor_mode = 0

        # num_input_vectors for dense = [N]
        # num_input_vectors for conv  = [N, H, W]
        inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [*num_input_vectors, mw])
        outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [*num_input_vectors, mh])
        if t is not None:
            no_act = 0
            node_inp_list = ["inp", "weights", "thresh"]
            actval = 0 if odt == DataType["BIPOLAR"] else odt.min()
        else:
            # no thresholds
            node_inp_list = ["inp", "weights"]
            actval = 0
            no_act = 1

        if backend == "hls":
            customop_name = "MVAU_hls"
            domain = "finn.custom_op.fpgadataflow.hls"
            res_type = "lut"
        elif backend == "rtl":
            customop_name = "MVAU_rtl"
            domain = "finn.custom_op.fpgadataflow.rtl"
            # embedded weights select the LUT-only distributed-arithmetic core
            res_type = "lut" if mem_mode == "internal_embedded" else "dsp"
        else:
            raise FINNUserError(f"Unknown backend {backend!r}, expected 'hls' or 'rtl'")

        mvau_node = helper.make_node(
            customop_name,
            node_inp_list,
            ["outp"],
            domain=domain,
            backend="fpgadataflow",
            MW=mw,
            MH=mh,
            SIMD=simd,
            PE=pe,
            M=m,
            numInputVectors=num_input_vectors,
            inputDataType=export_idt.name,
            weightDataType=export_wdt.name,
            outputDataType=odt.name,
            ActVal=actval,
            binaryXnorMode=binary_xnor_mode,
            noActivation=no_act,
            resType=res_type,
            mem_mode=mem_mode,
            ram_style=ram_style,
            ram_style_thresholds=ram_style_thresholds,
            runtime_writeable_weights=0,
        )

        graph = helper.make_graph(
            nodes=[mvau_node], name="mvau_graph", inputs=[inp], outputs=[outp]
        )
        model = qonnx_make_model(graph, producer_name="mvau-model")
        model = ModelWrapper(model)

        model.set_tensor_datatype("inp", idt)
        model.set_tensor_datatype("outp", odt)
        model.set_tensor_datatype("weights", wdt)
        if binary_xnor_mode:
            # convert bipolar to binary
            model.set_initializer("weights", (w + 1) / 2)
        else:
            model.set_initializer("weights", w)
        if t is not None:
            model.set_tensor_datatype("thresh", tdt)
            model.set_initializer("thresh", t)

        # Minimize weight & accumulator width to obtain realistic resource consumption
        model = model.transform(MinimizeWeightBitWidth())
        model = model.transform(MinimizeAccumulatorWidth())
        model = model.transform(InferDataTypes())

        return model

    @staticmethod
    def _apply_sparsity(w: np.ndarray, sparsity_type: str, amount: float) -> np.ndarray:
        """Zero out weights according to the sparsity type and amount of ``params``."""
        mw, mh = w.shape
        if sparsity_type == "none" or amount == 0:
            # keep the dense reference point of a sparsity sweep instead of skipping it
            return w
        # the legacy global RNG is intentional: recorded benchmark configurations are
        # reproduced from the seed the base class sets on it
        if sparsity_type == "unstructured":
            idx = np.random.choice(  # noqa: NPY002
                mw * mh, size=int(amount * mw * mh), replace=False
            )
            w = np.reshape(w, -1)
            w[idx] = 0.0
            return np.reshape(w, (mw, mh))
        if sparsity_type == "rows_random":
            w[np.random.choice(mw, size=int(amount * mw), replace=False), :] = 0.0  # noqa: NPY002
            return w
        if sparsity_type == "cols_random":
            w[:, np.random.choice(mh, size=int(amount * mh), replace=False)] = 0.0  # noqa: NPY002
            return w
        n = mw if sparsity_type == "rows_regular" else mh
        if amount == 0.25:
            idx = np.arange(0, n, step=4)
        elif amount == 0.5:
            idx = np.arange(0, n, step=2)
        else:
            idx = np.concatenate(
                (np.arange(0, n, step=4), np.arange(1, n, step=4), np.arange(2, n, step=4))
            )
        if sparsity_type == "rows_regular":
            w[idx, :] = 0.0
        else:
            w[:, idx] = 0.0
        return w

    @classmethod
    def make_model(cls, params: dict, fpga_part: str) -> tuple[ModelWrapper, dict]:  # noqa: ARG003
        """Build the single-node model for ``params`` and return it with its dut_info."""
        idt, wdt = DataType[params["idt"]], DataType[params["wdt"]]
        act = params.get("act")
        act = DataType[act] if act is not None else None
        num_input_vectors = [int(x) for x in params["nhw"]]
        mw, mh, m = int(params["mw"]), int(params["mh"]), int(params.get("m", 1))
        simd, pe = resolve_folding(params)
        backend = params["backend"]

        # Generate weights
        w = gen_finn_dt_tensor(wdt, (mw, mh))
        w = cls._apply_sparsity(
            w, params.get("sparsity_type", "none"), params.get("sparsity_amount", 0) or 0
        )
        # TODO: implement enforce option which prevents naturally occurring sparsity
        # TODO: implement distribution option which selects between uniform/normal/??

        # log resulting sparsity statistics
        # could be higher than selected due to naturally occurring sparsity
        num_zeros = (w == 0).sum()
        num_ones = (w == 1).sum() + (w == -1).sum()
        num_p2 = 0
        for elem in np.nditer(w):
            if elem != 0 and elem != 1 and elem != -1 and math.log2(abs(elem)).is_integer():
                num_p2 = num_p2 + 1
        info = {
            "simd": simd,
            "pe": pe,
            "zero_weights": round(num_zeros / w.size, 2),
            "easy_weights": round((num_zeros + num_ones + num_p2) / w.size, 2),
        }

        # Distributed-arithmetic cost of the same weights (alkaid solver only, no HDL),
        # logged for every fully unrolled layer so that HLS and DA builds of identical
        # matrices can be compared and the DA LUT estimate calibrated
        if (
            simd == mw
            and pe == mh
            and not (wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"])
        ):
            da_hard_dc = int(params.get("da_hard_dc", 2))
            try:
                info.update(da_cost_estimate(w, idt, hard_dc=da_hard_dc))
                info["da_hard_dc"] = da_hard_dc
            except Exception as e:  # informational only, must not fail the build
                print(f"DA cost estimate failed: {e}")

        # Generate thresholds
        if act is None:
            # no activation, produce accumulators
            t_mat = None
            tdt = None
            if wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"]:
                odt = DataType["UINT32"]
            else:
                odt = DataType["INT32"]
        else:
            odt = act
            # set range for threshold values according to actual accumulator range
            # for the generated weights (this could result in some thresholds being
            # clipped by MinimizeAccumulatorWidth)
            (acc_min, acc_max) = calculate_matvec_accumulator_range(w, idt)
            n_steps = act.get_num_possible_values() - 1
            t_mat = np.random.randint(  # noqa: NPY002
                int(acc_min), int(acc_max) - 1, (mh, n_steps)
            ).astype(np.float32)
            # provide non-decreasing thresholds
            t_mat = np.sort(t_mat, axis=1)
            # generate thresholds for activation
            if wdt == DataType["BIPOLAR"] and idt == DataType["BIPOLAR"]:
                tdt = DataType["UINT32"]
                # bias thresholds to be positive
                t_mat = np.ceil((t_mat + mw) / 2)
                if not (t_mat >= 0).all():
                    raise FINNInternalError("Biased thresholds must be non-negative")
            else:
                tdt = DataType["INT32"]

        model = cls._make_single_mvau_model(
            w,
            num_input_vectors,
            pe,
            simd,
            m,
            wdt,
            idt,
            odt,
            t_mat,
            tdt,
            params["mem_mode"],
            params["ram_style"],
            params["ram_style_thr"],
            backend,
        )
        if backend == "rtl" and params["mem_mode"] == "internal_embedded":
            # solver settings of the distributed-arithmetic core
            for node in model.get_nodes_by_op_type("MVAU_rtl"):
                inst = getCustomOp(node)
                inst.set_nodeattr("da_hard_dc", int(params.get("da_hard_dc", 2)))
                if "da_latency_cutoff" in params:
                    inst.set_nodeattr("da_latency_cutoff", params["da_latency_cutoff"])
        return model, info
