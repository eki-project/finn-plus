"""Common base class for single-operator microbenchmark DUTs.

A :class:`MicrobenchDUT` generates a one-node FINN dataflow graph from a parameter set,
builds it with the full flow (up to bitfile and deployment package) and records auxiliary
facts about the generated node in ``report/dut_info.json``. Subclasses provide:

* :attr:`NAME` (== ``params["dut"]`` == database subfolder == ``OperatorFeatureSpec.name``),
* :attr:`OP_TYPES` (specialized op types the DUT may produce),
* :meth:`validate` - a pure function rejecting invalid parameter sets *without* building
  anything (also used by the random sampler),
* :meth:`param_space` - the declarative parameter space for random sampling,
* :meth:`make_model` - model construction, returning the model and the dut_info dict.

Parameters that do not apply to the selected backend/variant must be ``None`` (strings) or
``0`` (numbers), which :meth:`validate` enforces; otherwise the parameter-set based
deduplication of the result database would keep spurious duplicates.
"""

import json
import numpy as np
import os
from onnx import NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from typing import Any, ClassVar, Literal

import finn.builder.build_dataflow_config as build_cfg
from finn.benchmarking.bench_base import bench
from finn.benchmarking.param_space import ParamSpace
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.basic import MAX_ALLOWED_AP_INT_W, TOOL_TIMEOUT_ENV_VAR, getHWCustomOp, part_map
from finn.util.exception import FINNInternalError
from finn.util.fpgadataflow import is_hls_node, is_rtl_node

#: Widest stream the instrumentation shell (and HLS ap_uint) can handle
MAX_STREAM_WIDTH = min(1024, MAX_ALLOWED_AP_INT_W)

#: Build steps of a microbenchmark: everything up to bitfile + deployment package. No RTL
#: simulation (neither verification nor rtlsim performance) and no Vivado power estimation:
#: both simulate whole frames and cost hours per build, while the QoR targets come from the
#: synthesis reports and the on-board measurement.
# Time limit for every external tool call (Vitis HLS, Vivado) of a microbenchmark build, in
# seconds. A legal but pathological sample (e.g. an MVAU_hls with 128 PEs and 255 thresholds
# each, 16+ h in HLS) otherwise blocks its whole Slurm array task until the task's wall-clock
# limit, taking the task's remaining runs with it. Overridable per run via the config
# parameter ``tool_timeout_s`` (0 disables). The usual builds take minutes per tool call;
# successful runs finish within 45 min at the 99th percentile, so the hour only ever pays for
# runs that fail anyway.
TOOL_TIMEOUT_S = 3600

MICROBENCH_BUILD_STEPS = [
    "step_create_dataflow_partition",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_hw_codegen",
    "step_hw_ipgen",
    "step_create_stitched_ip",
    "step_out_of_context_synthesis",
    "step_synthesize_bitfile",
    "step_make_driver",
    "step_deployment_package",
]


def resolve_part(params: dict) -> str:
    """FPGA part for a parameter set (``part`` or ``board`` key, default RFSoC2x2 like
    :class:`bench`)."""
    if params.get("part"):
        return str(params["part"])
    board = params.get("board", "RFSoC2x2")
    if board not in part_map:
        raise ValueError(f"No part known for board {board}")
    return part_map[board]


def backend_of(node: NodeProto) -> str:
    """``"hls"`` or ``"rtl"`` from a specialized node's op_type."""
    return "hls" if node.op_type.endswith("_hls") else "rtl"


def uses_instrumentation(params: dict) -> bool:
    """Whether the run is built into a bitfile, i.e. wrapped in the instrumentation shell.

    Grid configurations that stop after out-of-context synthesis (``generate_outputs``
    without ``bitfile``, e.g. the distributed-arithmetic sweeps) are not bound by the shell's
    stream limits. Runs without the parameter get the full flow (sampled runs set it)."""
    outputs = params.get("generate_outputs")
    return outputs is None or "bitfile" in outputs


def stream_width_ok(bits: int) -> bool:
    """Whether a stream of ``bits`` fits the instrumentation shell."""
    return 0 < bits <= MAX_STREAM_WIDTH


#: Upper bound on the expected cycles per frame of a DUT. Resources and power do not depend
#: on the loop bound, so there is no reason for huge frames: a 224x224x512 input (12.8 M
#: cycles) once kept a build busy for 18 hours in the (since removed) frame-long rtlsim and
#: power simulation, and the instrumentation measures complete frames only.
#: 2^22 still admits the fully folded 64x64 MVAU of the smoke config (1024 vectors).
MAX_FRAME_CYCLES = 1 << 22


def frame_cycles_ok(cycles: int) -> bool:
    """Whether a frame of ``cycles`` (expected cycles per frame) is short enough to build."""
    return 0 < cycles <= MAX_FRAME_CYCLES


def output_words_ok(elems: int, bits: int) -> bool:
    """Return whether the instrumentation shell can slice the output words into ``elems`` parts.

    The shell's checksum slices every output word, padded to a byte multiple as on the AXI
    stream, into ``elems`` equal subwords (``static_assert(T::width % K == 0)`` in
    instrumentation.template.cpp). So the padded width of the output stream must be a
    multiple of the number of elements it carries."""
    width = elems * bits
    if elems < 1 or width < 1:
        return False
    padded = -(-width // 8) * 8
    return padded % elems == 0


def check_foreign(params: dict, keys: list[str], reason: str) -> str | None:
    """Reject parameter sets where inapplicable keys are set (not None/0)."""
    for key in keys:
        value = params.get(key)
        if value is not None and value != 0:
            return f"{key} must be unset ({reason})"
    return None


def specialize_single_node(model: ModelWrapper, backend: str, fpga_part: str) -> ModelWrapper:
    """Set ``preferred_impl_style`` on all HW nodes and run SpecializeLayers."""
    for node in model.graph.node:
        if node.domain == "finn.custom_op.fpgadataflow":
            getCustomOp(node).set_nodeattr("preferred_impl_style", backend)
    return model.transform(SpecializeLayers(fpga_part))


class MicrobenchDUT(bench):
    """Base class for single-operator microbenchmarks (see module docstring)."""

    NAME: str = ""
    OP_TYPES: tuple[str, ...] = ()
    #: parameter name -> short description (documentation for configs and the sampler)
    PARAMS: ClassVar[dict[str, str]] = {}
    SEED: int = 123456

    @staticmethod
    def validate(params: dict) -> str | None:  # noqa: ARG004 (overridden per DUT)
        """Return a rejection reason for invalid parameter sets, None if valid."""
        return None

    @classmethod
    def param_space(cls) -> ParamSpace:
        """Return the declarative parameter space for random sampling (see param_space.py)."""
        raise NotImplementedError

    @classmethod
    def make_model(cls, params: dict, fpga_part: str) -> tuple[ModelWrapper, dict[str, Any]]:
        """Build the single-node model and return it with the dut_info dict."""
        raise NotImplementedError

    @staticmethod
    def sampling_constraint(params: dict) -> str | None:  # noqa: ARG004 (overridden per DUT)
        """Reason why a valid parameter set is left out of the random sampling, or None.

        ``validate()`` says what can be built; this bounds the region the sampler draws
        from (e.g. to keep builds tractable). Grid configurations are not affected."""
        return None

    @classmethod
    def sample_validate(cls, params: dict) -> str | None:
        """``validate()`` plus ``sampling_constraint()``: what the random sampler accepts."""
        return cls.validate(params) or cls.sampling_constraint(params)

    @classmethod
    def build_steps(cls, params: dict) -> list[str]:
        """Build steps for this parameter set (default: the full microbenchmark flow).

        A run that requests ``rtlsim_performance`` in ``generate_outputs`` additionally gets
        the RTL performance simulation, which the default flow leaves out for its run time."""
        steps = list(MICROBENCH_BUILD_STEPS)
        if "rtlsim_performance" in (params.get("generate_outputs") or []):
            steps.insert(
                steps.index("step_create_stitched_ip") + 1, "step_measure_rtlsim_performance"
            )
        return steps

    @classmethod
    def sample_defaults(cls) -> dict[str, Any]:
        """Return the fixed parameters every sampled run of this DUT needs (configs override)."""
        return {
            "dut": cls.NAME,
            "instrumentation_no_dma": True,
            # results go to the microbenchmark database on the share (the only input of
            # the QoR model fitting); the per-run DVC experiments of the regression flow
            # are not needed and dominated the collection time (one git commit per run)
            "store_results_in_dvc_data": True,
            "store_results_in_dvc_experiment": False,
            # the uncompressed build output and the zipped FINN tmp dir (~180 files and
            # ~100 MB per run) are only useful for debugging failed runs; everything the
            # collection needs is on the exchange and samples can be rebuilt from the seed
            "save_local_artifacts": "on_failure",
            # 200 MHz: HLS target, out-of-context synthesis, shell clocking wizard and the
            # frequency the design runs at on the board all follow this value
            "synth_clk_period_ns": 5,
            "generate_outputs": [
                "estimate_reports",
                "stitched_ip",
                "out_of_context_synth",
                "bitfile",
                "pynq_driver",
                "deployment_package",
            ],
        }

    def _step_export_onnx(self, onnx_export_path: str) -> Literal["skipped"] | None:
        """Validate the parameters, build the single-node model and write dut_info.json."""
        reason = self.validate(self._params)
        if reason is not None:
            print(f"Invalid configuration, skipping: {reason}")
            return "skipped"

        np.random.seed(self.SEED)  # noqa: NPY002 (legacy RNG keeps recorded configs reproducible)
        model, info = self.make_model(self._params, self._part)
        model = model.transform(GiveUniqueNodeNames())

        hw_nodes = [n for n in model.graph.node if is_hls_node(n) or is_rtl_node(n)]
        if len(hw_nodes) != 1:
            print(f"Expected exactly one hardware node, got {len(hw_nodes)}, skipping")
            return "skipped"
        node = hw_nodes[0]
        if node.op_type not in self.OP_TYPES:
            # SpecializeLayers falls back silently (e.g. RTL -> HLS) if the requested
            # backend is not possible for this configuration
            print(f"Node specialized to {node.op_type} instead of {self.OP_TYPES}, skipping")
            return "skipped"

        inst = getHWCustomOp(node)
        if "ram_cascade_height" in inst.get_nodeattr_types():
            # The memstream cascade-height rule (default -1, derived from part and memory
            # shape) changes the BRAM/URAM mapping of weight memories. The database was
            # collected before the rule existed, i.e. with the mapping of 0 (left to
            # synthesis), so every sample keeps that setting to stay comparable.
            inst.set_nodeattr("ram_cascade_height", 0)
        if is_hls_node(node):
            # HLS modules are limited by AP_INT_MAX_W; the backends raise if a stream or
            # weight tile exceeds it, which validate() should have caught (safety net)
            try:
                inst.get_ap_int_max_w()
            except FINNInternalError as e:
                print(f"Configuration exceeds the HLS integer width limit, skipping: {e}")
                return "skipped"
        # Safety nets for what validate() approximates from the parameters: the exact
        # output word layout the instrumentation shell will see and the frame length.
        out_elems = int(inst.get_folded_output_shape()[-1])
        if (
            uses_instrumentation(self._params)
            and inst.get_outstream_width_padded() % out_elems != 0
        ):
            print(
                f"Padded output width {inst.get_outstream_width_padded()} is no multiple of "
                f"the {out_elems} output elements per word (instrumentation shell), skipping"
            )
            return "skipped"
        cycles = int(inst.get_exp_cycles())
        if cycles > MAX_FRAME_CYCLES:
            print(f"Expected {cycles} cycles per frame (> {MAX_FRAME_CYCLES}), skipping")
            return "skipped"

        info["dut_node_name"] = node.name
        info["dut_op_type"] = node.op_type
        info["dut_backend"] = backend_of(node)
        with (self._build_inputs["build_dir"] / "report/dut_info.json").open("w") as f:
            json.dump(info, f, indent=2, default=_jsonable)

        model.save(onnx_export_path)
        return None

    def _step_build_setup(self) -> build_cfg.DataflowBuildConfig:
        """Build configuration of a microbenchmark: fixed step list, no target fps.

        Also arms the per-tool-call time limit (TOOL_TIMEOUT_S, ``tool_timeout_s`` param)
        for this process and its tool subprocesses: a call that exceeds it fails the run
        and the benchmark proceeds with the next one."""
        timeout = self._params.get("tool_timeout_s", TOOL_TIMEOUT_S)
        if timeout:
            os.environ[TOOL_TIMEOUT_ENV_VAR] = str(timeout)
        else:
            os.environ.pop(TOOL_TIMEOUT_ENV_VAR, None)
        return build_cfg.DataflowBuildConfig(target_fps=None, steps=self.build_steps(self._params))


def _jsonable(obj: object) -> object:
    """JSON default: numpy scalars/arrays as python values, anything else as str."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
