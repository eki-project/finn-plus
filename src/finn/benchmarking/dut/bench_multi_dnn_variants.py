"""Benchmark DUT for multi-DNN builds of N variants of a real network.

At build time the DUT runs the front end (streamlining, conversion to HW layers,
specialization) of a network, derives the further variants from it, applies the
folding to all of them and writes the variants and their multi-DNN config into the
build directory. The multi-DNN flow then starts at ``step_apply_multi_dnn``.

``num_variants`` (default 2) sets the number of variants N. Variant A (variant 0) is
the network's model; variant B (variant 1) is derived in one of three ways:

* ``vgg10``: a hybrid of the two trained VGG-10 models, A's parameters everywhere
  except in ``k`` MVAU stages (MVAU with its thresholds or bias), which get those of
  the second model. ``direction`` selects the first (``front``) or the last (``back``)
  ``k`` stages.
* ``network_b`` set: another network (may differ in structure, e.g. TFC-w1a1 vs.
  TFC-w2a2); only for N = 2.
* otherwise: A with re-drawn weights in the ``k`` stages; every output column of a
  weight matrix is permuted at random (seed ``seed_b``), so datatypes, sparsity and
  accumulator bounds stay those of A.

Variants 2 .. N-1 are A with re-drawn weights in the same ``k`` stages, with the seeds
``seed_b + 1``, ``seed_b + 2``, ... Instead, ``variant_models`` gives one ONNX model per
variant (e.g. trained specialists with the same graph); they all run the network's front
end, and the stages in which they differ are found from their parameters.

The instrumentation feeds every frame with the same LFSR data and checks each frame
against a per-variant checksum, which for a classifier is the checksum of a single
label. The DUT therefore executes every variant on that frame (Python execution of the
HW model) and skips re-draw seeds whose output equals that of an earlier variant
(``distinct_outputs``, default True); ``dut_info.json`` records the outputs and the
checksums the instrumentation should report.

Modes (parameter ``mode``):

* ``colocation``: the N variants side by side (Parallel); with ``shared_input`` all are
  fed from one input and their outputs are joined.
* ``weight_switching``: one compute array, all N parameter sets stored, selected per
  frame (SelectableWeights); stages with the same parameters keep a single set.
* ``pr``: partial reconfiguration with N bodies per region; ``pr_layout``
  ``contiguous`` (default) makes one region spanning every node from the first to the
  last differing node, so a switch loads one partial bitstream; ``per_stage`` makes one
  region per differing stage group (VGG-10: the seven convolutions and the classifier).
* ``multi_task``: a single model that runs the shared nodes in front of the first
  differing node once and the N remaining parts ("heads") in parallel, with their
  outputs concatenated.
"""

import json
import numpy as np
import os
from copy import deepcopy
from onnx import NodeProto, helper
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from typing import Any, cast

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import finn.core.onnx_exec as oxe
from finn.benchmarking.bench_base import bench
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.transformation.fpgadataflow.convert_to_hw.concat import InferConcatLayer
from finn.transformation.fpgadataflow.convert_to_hw.duplicate_streams import (
    InferDuplicateStreamsLayer,
)
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.general import ApplyConfig
from finn.util.basic import MAX_ALLOWED_AP_INT_W
from finn.util.exception import FINNUserError
from finn.util.logging import log

_VGG10_FRONTEND = [
    "step_tidy_up",
    "finn.builder.custom_step_library.conv1d.step_pre_streamline",
    "step_streamline",
    "step_convert_to_hw",
    "finn.builder.custom_step_library.conv1d.step_convert_final_layers",
    "step_create_dataflow_partition",
    "step_specialize_layers",
]
_MLP_FRONTEND = [
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "step_convert_to_hw",
    "step_minimize_bit_width_initial",
    "step_create_dataflow_partition",
    "step_specialize_layers",
]
# the bnn-pynq steps plus flatten_global_input, as for the unrolled TFC of regression_da
_TFC_FRONTEND = [
    "finn.builder.custom_step_library.general.add_preproc_divide_by_255",
    "finn.builder.custom_step_library.general.add_postproc_top1",
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "finn.builder.custom_step_library.general.flatten_global_input",
    "step_convert_to_hw",
    "step_minimize_bit_width_initial",
    "step_create_dataflow_partition",
    "step_specialize_layers",
]

NETWORKS: dict[str, dict[str, Any]] = {
    "vgg10": {
        "model_path": "models/multi_dnn/vgg10/models/radioml_own_trained.onnx",
        # second trained model: source of the parameters of the differing stages
        "twin_path": "models/multi_dnn/vgg10/models/radioml_finn_trained.onnx",
        "frontend_steps": _VGG10_FRONTEND,
        "specialize_layers_config_file": "models/multi_dnn/vgg10/vgg10_specialize_layers.json",
        # stage groups of the per_stage PR layout (as in vgg10_multidnn_config_type4.json):
        # one region per convolution, one for the three fully connected layers
        "pr_stage_groups": [[0], [1], [2], [3], [4], [5], [6], [7, 8, 9]],
    },
    "cybsec": {
        "model_path": "models/cybsec/unsw_nb15-mlp-w2a2.onnx",
        "frontend_steps": _MLP_FRONTEND,
    },
    **{
        f"tfc-{prec}": {
            "model_path": f"models/bnn-pynq/tfc-{prec}_qonnx.onnx",
            "frontend_steps": _TFC_FRONTEND,
            "specialize_layers_config_file": f"models/bnn-pynq/tfc-{prec}_specialize_layers.json",
        }
        for prec in ("w1a1", "w1a2", "w2a2")
    },
}

_WEIGHT_OPS = ("MVAU", "VVAU")
_MODES = ("colocation", "weight_switching", "pr", "multi_task")
#: LFSR seed of the instrumentation's input frames: the default ``seed`` of the driver
#: (FINNInstrumentationOverlay), which programs it into the upper half of the seed register
INSTRUMENTATION_SEED = 1
#: Re-draw seeds tried per variant for an output that differs from the earlier variants
_MAX_SEED_TRIES = 200


def variant_name(index: int) -> str:
    """Return the submodel name of a variant in the multi-DNN config: variant_A, variant_B, ..."""
    if not 0 <= index < 26:
        raise FINNUserError(f"At most 26 variants are supported, got variant index {index}")
    return f"variant_{chr(ord('A') + index)}"


# submodel names of the first two variants in the multi-DNN config
_NAME_A = variant_name(0)
_NAME_B = variant_name(1)


def _has_parameters(model: ModelWrapper, node: NodeProto) -> bool:
    """Return True if any input of the node is an initializer."""
    return any(inp and model.get_initializer(inp) is not None for inp in node.input)


def find_stages(model: ModelWrapper) -> list[list[str]]:
    """Return the MVAU/VVAU stages of a model, in graph order, as lists of node names.

    A stage is a weight layer followed by the chain of parameterized single-consumer
    nodes behind it (thresholds, bias), up to the first node without parameters.
    """
    stages = []
    for node in model.graph.node:
        if not node.op_type.startswith(_WEIGHT_OPS):
            continue
        stage = [node.name]
        cur = node
        while True:
            consumers = model.find_consumers(cur.output[0])
            if consumers is None or len(consumers) != 1:
                break
            nxt = consumers[0]
            if nxt.op_type.startswith(_WEIGHT_OPS) or not _has_parameters(model, nxt):
                break
            stage.append(nxt.name)
            cur = nxt
        stages.append(stage)
    return stages


def _same_node(a: ModelWrapper, node_a: NodeProto, b: ModelWrapper, node_b: NodeProto) -> bool:
    """Return True if two nodes have the same op type, attributes and parameters."""
    if node_a.op_type != node_b.op_type or len(node_a.input) != len(node_b.input):
        return False
    attrs_a = sorted((x.name, x.SerializeToString()) for x in node_a.attribute)
    attrs_b = sorted((x.name, x.SerializeToString()) for x in node_b.attribute)
    if attrs_a != attrs_b:
        return False
    for inp_a, inp_b in zip(node_a.input, node_b.input, strict=True):
        init_a = a.get_initializer(inp_a) if inp_a else None
        init_b = b.get_initializer(inp_b) if inp_b else None
        if (init_a is None) != (init_b is None):
            return False
        if init_a is not None and (
            not np.array_equal(init_a, init_b)
            or a.get_tensor_datatype(inp_a) != b.get_tensor_datatype(inp_b)
        ):
            return False
    return True


def common_prefix_suffix(a: ModelWrapper, b: ModelWrapper) -> tuple[int, int]:
    """Return the number of leading and trailing nodes that are the same in both models."""
    nodes_a, nodes_b = list(a.graph.node), list(b.graph.node)
    n = min(len(nodes_a), len(nodes_b))
    prefix = 0
    while prefix < n and _same_node(a, nodes_a[prefix], b, nodes_b[prefix]):
        prefix += 1
    suffix = 0
    while suffix < n - prefix and _same_node(a, nodes_a[-1 - suffix], b, nodes_b[-1 - suffix]):
        suffix += 1
    return prefix, suffix


def differing_stages(models: list[ModelWrapper], stages: list[list[str]]) -> list[int]:
    """Return the indices of the stages (of the first model) in which any model differs."""
    differing = []
    for index, stage in enumerate(stages):
        for name in stage:
            node = models[0].get_node_from_name(name)
            others = [(m, m.get_node_from_name(name)) for m in models[1:]]
            if any(o is None or not _same_node(models[0], node, m, o) for m, o in others):
                differing.append(index)
                break
    return differing


def common_prefix_suffix_all(models: list[ModelWrapper]) -> tuple[int, int]:
    """Return the number of leading and trailing nodes that are the same in all models.

    A node that every model has like the first one is the same in all of them, so the
    prefix (suffix) is the shortest one of the first model with any other.
    """
    pairs = [common_prefix_suffix(models[0], other) for other in models[1:]]
    return min(p for p, _ in pairs), min(s for _, s in pairs)


def _generic_hw_model(model: ModelWrapper) -> ModelWrapper:
    """Return a copy of the model with every specialized HW layer replaced by its generic op.

    The generic HW layers (MVAU, Thresholding, ...) execute in Python, their _hls/_rtl
    specializations only in cppsim or rtlsim.
    """
    generic = deepcopy(model)
    for node in generic.graph.node:
        for suffix in ("_hls", "_rtl"):
            if node.op_type.endswith(suffix):
                node.op_type = node.op_type[: -len(suffix)]
                node.domain = "finn.custom_op.fpgadataflow"
    return generic


def instrumentation_frame(model: ModelWrapper, seed: int = INSTRUMENTATION_SEED) -> np.ndarray:
    """Return the input frame the instrumentation feeds into the model.

    Mirrors the LFSR of custom_hls/instrumentation.template.cpp: every 16-bit word i of the
    LFSR starts each frame at ``seed ^ (i * 33331)`` and advances once per further beat;
    each beat carries the LFSR's lowest input-stream-width bits, element j of the beat in
    bits [(j+1)*w-1 : j*w].

    Args:
        model: The HW model (dataflow partition) the instrumentation feeds.
        seed: The LFSR seed, as the driver programs it.

    Returns:
        The frame in the model's (unfolded) input shape.

    Raises:
        FINNUserError: If the input datatype is not an integer type.
    """
    first = getCustomOp(model.find_consumer(model.graph.input[0].name))
    dtype = model.get_tensor_datatype(model.graph.input[0].name)
    if not dtype.is_integer():
        raise FINNUserError(f"Cannot emulate the instrumentation input of datatype {dtype}")
    folded = list(first.get_folded_input_shape())
    beats = int(np.prod(folded[:-1]))
    elems = int(folded[-1])
    bits = dtype.bitwidth()
    width = int(first.get_instream_width_padded())
    words = (width + 15) // 16
    lfsr = [(seed ^ (i * 33331)) & 0xFFFF for i in range(words)]
    values = np.zeros((beats, elems), dtype=np.float32)
    for t in range(beats):
        if t > 0:
            lfsr = [(w >> 1) ^ (0 if w & 1 else 0x8805) for w in lfsr]
        beat = sum(w << (16 * i) for i, w in enumerate(lfsr))
        for j in range(elems):
            raw = (beat >> (j * bits)) & ((1 << bits) - 1)
            if dtype.bitwidth() == 1 and dtype.min() == -1:  # bipolar: 0 -> -1, 1 -> +1
                values[t, j] = 2 * raw - 1
            elif dtype.signed() and raw >= 1 << (bits - 1):
                values[t, j] = raw - (1 << bits)
            else:
                values[t, j] = raw
    return values.reshape(model.get_tensor_shape(model.graph.input[0].name))


def instrumentation_checksum(model: ModelWrapper, output: np.ndarray) -> int:
    """Return the 24-bit frame checksum the instrumentation computes for an output frame.

    Mirrors the checksum of custom_hls/instrumentation.template.cpp: every output beat (the
    elements packed at their bit width, -1/+1 of a bipolar output as 0/1) is sliced into
    as many equal subwords as it has elements; each subword is folded to 23 bits by XOR,
    weighted 1, 2, 3, 1, 2, ... by its position in the frame and summed modulo 2^24.

    Args:
        model: The HW model whose output the checksum covers.
        output: One output frame, in the model's output shape.

    Returns:
        The checksum, without the frame counter in the upper 8 bits of the register.
    """
    out_name = model.graph.output[0].name
    last = getCustomOp(model.find_producer(out_name))
    dtype = model.get_tensor_datatype(out_name)
    folded = list(last.get_folded_output_shape())
    elems = int(folded[-1])
    bits = dtype.bitwidth()
    sub_width = int(last.get_outstream_width_padded()) // elems
    values = np.asarray(output).reshape(-1, elems).astype(np.int64)
    if bits == 1 and dtype.min() == -1:  # bipolar
        values = (values + 1) // 2
    total = 0
    for beat_index, beat_values in enumerate(values):
        beat = 0
        for j, value in enumerate(beat_values):
            beat |= (int(value) & ((1 << bits) - 1)) << (j * bits)
        for j in range(elems):
            raw = (beat >> (j * sub_width)) & ((1 << sub_width) - 1)
            folded_value = 0
            while raw:
                folded_value ^= raw & ((1 << 23) - 1)
                raw >>= 23
            total += ((beat_index * elems + j) % 3 + 1) * folded_value
    return total % (1 << 24)


def instrumentation_output(model: ModelWrapper) -> np.ndarray:
    """Return the output of the model for the instrumentation's input frame (Python execution).

    Args:
        model: The HW model (dataflow partition) of a variant, before or after folding.

    Returns:
        The output frame in the model's output shape.
    """
    generic = _generic_hw_model(model)
    inp = generic.graph.input[0].name
    out = generic.graph.output[0].name
    result = oxe.execute_onnx(generic, {inp: instrumentation_frame(model)})
    return np.asarray(result[out])


def make_hybrid(base: ModelWrapper, source: ModelWrapper, node_names: list[str]) -> ModelWrapper:
    """Return a copy of base with the parameters of the named nodes taken from source.

    Both models must have the same structure: nodes of the same name and op type with
    parameters of the same shape and datatype.
    """
    hybrid = deepcopy(base)
    for name in node_names:
        node = hybrid.get_node_from_name(name)
        src_node = source.get_node_from_name(name)
        if node is None or src_node is None or node.op_type != src_node.op_type:
            raise FINNUserError(f"Cannot take the parameters of {name}: the models differ there")
        for inp, src_inp in zip(node.input, src_node.input, strict=True):
            init = hybrid.get_initializer(inp)
            if init is None:
                continue
            src_init = source.get_initializer(src_inp)
            if (
                src_init is None
                or src_init.shape != init.shape
                or source.get_tensor_datatype(src_inp) != hybrid.get_tensor_datatype(inp)
            ):
                raise FINNUserError(
                    f"Cannot take the parameters of {name}: {inp} differs in shape or datatype"
                )
            hybrid.set_initializer(inp, src_init)
    return hybrid


def permute_weights(model: ModelWrapper, node_names: list[str], seed: int) -> ModelWrapper:
    """Return a copy of the model with re-drawn weights in the named MVAU nodes.

    Every output column of a weight matrix is permuted at random. The multiset of the
    weights of each output channel stays the same, and with it the weight datatype,
    the sparsity and the accumulator bounds, so the thresholds still fit.
    """
    rng = np.random.default_rng(seed)
    permuted = deepcopy(model)
    for name in node_names:
        node = permuted.get_node_from_name(name)
        if node is None or not node.op_type.startswith("MVAU"):
            continue
        weights = permuted.get_initializer(node.input[1]).copy()
        for col in range(weights.shape[1]):
            weights[:, col] = rng.permutation(weights[:, col])
        permuted.set_initializer(node.input[1], weights)
    return permuted


def make_multi_task(
    models: list[ModelWrapper], prefix: int, fpgapart: str
) -> tuple[ModelWrapper, dict[str, Any]]:
    """Return a single model running the common prefix once and every head in parallel.

    The first ``prefix`` nodes of all models are the same (the shared backbone). The
    remaining nodes of each model (its head) consume the backbone output, which a
    DuplicateStreams node forks; a MergeMultiHeads node (a StreamingConcat if the head
    outputs differ in shape) joins the head outputs along the last axis, in the order of
    the models. With ``prefix`` 0 the fork is at the graph input: all whole models side
    by side, fed with the same input (co-location with a shared input).
    """
    first = models[0]
    if prefix >= min(len(m.graph.node) for m in models):
        raise FINNUserError("A multi-task model needs a head per model behind the shared nodes")
    fork_a = first.graph.node[prefix].input[0]
    outs = [m.graph.output[0].name for m in models]
    if any(
        m.get_tensor_datatype(out) != first.get_tensor_datatype(outs[0])
        for m, out in zip(models, outs, strict=True)
    ):
        raise FINNUserError("The heads of a multi-task model must give the same datatype")
    mt = deepcopy(first)
    head_outs = [outs[0]]
    for index, other in enumerate(models[1:], start=1):
        # the head of model i keeps its names with the suffix _task_b, _task_c, ...
        tag = f"_task_{chr(ord('a') + index)}"
        nodes = list(other.graph.node)
        rename = {nodes[prefix].input[0]: fork_a}
        for node in nodes[prefix:]:
            new_node = deepcopy(node)
            new_node.name = node.name + tag
            for i, inp in enumerate(node.input):
                if not inp:
                    continue
                if inp not in rename:
                    init = other.get_initializer(inp)
                    if init is None:
                        raise FINNUserError(
                            f"Head node {node.name} reads {inp}, which is neither the backbone "
                            "output nor produced inside the head"
                        )
                    rename[inp] = inp + tag
                    mt.set_initializer(rename[inp], init)
                    mt.set_tensor_datatype(rename[inp], other.get_tensor_datatype(inp))
                new_node.input[i] = rename[inp]
            for i, outp in enumerate(node.output):
                rename[outp] = outp + tag
                new_node.output[i] = rename[outp]
                mt.set_tensor_shape(rename[outp], other.get_tensor_shape(outp))
                mt.set_tensor_datatype(rename[outp], other.get_tensor_datatype(outp))
            mt.graph.node.append(new_node)
        head_outs.append(rename[outs[index]])
    # join the outputs of all heads along the channel axis
    shapes = [m.get_tensor_shape(out) for m, out in zip(models, outs, strict=True)]
    out_shape = [*shapes[0][:-1], sum(shape[-1] for shape in shapes)]
    mt_out = "global_out_multi_task"
    # joined with a Concat here; step_merge_colocated_outputs (after the accumulators are
    # minimized) turns it into a MergeMultiHeads, which reads one beat of every input per
    # cycle, where the heads' shapes match. The StreamingConcat reads its inputs one after
    # the other and would divide the rate of a design that takes one beat per frame by N.
    join = helper.make_node("Concat", head_outs, [mt_out], axis=-1, name="Concat_tasks")
    mt.graph.node.append(join)
    out_vi = helper.make_tensor_value_info(
        mt_out, mt.graph.output[0].type.tensor_type.elem_type, out_shape
    )
    mt.graph.value_info.append(deepcopy(mt.graph.output[0]))
    del mt.graph.output[:]
    mt.graph.output.append(out_vi)
    mt.set_tensor_datatype(mt_out, first.get_tensor_datatype(outs[0]))
    # fork (fanout of the backbone output) and join as HW layers
    mt = mt.transform(InferDuplicateStreamsLayer())
    mt = mt.transform(InferConcatLayer())
    mt = mt.transform(SpecializeLayers(fpgapart))
    mt = mt.transform(GiveUniqueNodeNames())
    mt = mt.transform(InferShapes())
    mt = mt.transform(InferDataTypes())
    # the fork forwards the stream at the width its consumers read it
    info: dict[str, Any] = {}
    for node in mt.graph.node:
        if node.op_type.startswith("DuplicateStreams"):
            inst = getCustomOp(node)
            consumer = mt.find_consumer(node.output[0])
            cons_inst = getCustomOp(consumer)
            channels = cast("int", inst.get_nodeattr("NumChannels"))
            pe = cons_inst.get_folded_input_shape(0)[-1]
            if channels % pe != 0:
                pe = 1
            inst.set_nodeattr("PE", int(pe))
            info["fork_pe"] = int(pe)
            info["fork_channels"] = channels
        elif node.op_type.startswith("StreamingConcat"):
            getCustomOp(node).set_nodeattr("SIMD", 1)
    return mt, info


def weight_bits(model: ModelWrapper, node_names: list[str]) -> int:
    """Return the bits of the weight matrices of the named MVAU/VVAU nodes."""
    bits = 0
    for name in node_names:
        node = model.get_node_from_name(name)
        if node is None or not node.op_type.startswith(_WEIGHT_OPS):
            continue
        weights = model.get_initializer(node.input[1])
        bits += int(weights.size) * model.get_tensor_datatype(node.input[1]).bitwidth()
    return bits


def max_weight_stream_bits(model: ModelWrapper) -> int:
    """Return the widest weight stream (SIMD * PE * weight bits) the MVAUs would need."""
    widest = 0
    for node in model.graph.node:
        if node.op_type.startswith("MVAU"):
            inst = getCustomOp(node)
            wbits = model.get_tensor_datatype(node.input[1]).bitwidth()
            width = inst.get_nodeattr("SIMD") * inst.get_nodeattr("PE") * wbits
            widest = max(widest, width)
    return widest


class bench_multi_dnn_variants(bench):
    """Multi-DNN builds of N variants of a network that share part of their layers."""

    def __init__(
        self,
        params: dict,
        task_id: int,
        run_id: int,
        work_dir: str,
        artifacts_dir: str,
        save_dir: str,
        debug: bool = False,
    ) -> None:
        """Initialize benchmark with parameters and output directories."""
        super().__init__(params, task_id, run_id, work_dir, artifacts_dir, save_dir, debug=debug)

    def _step_build_setup(self) -> DataflowBuildConfig:
        """Return the build config: defaults of the benchmarks plus the run parameters."""
        cfg = build_cfg.DataflowBuildConfig(target_fps=None, steps=None)
        cfg.output_dir = str(self._build_dir)
        cfg.vitis_opt_strategy = build_cfg.VitisOptStrategy.PERFORMANCE_BEST
        cfg.verbose = True
        cfg.console_log_level = build_cfg.LogLevel.ERROR
        cfg.enable_build_pdb_debug = False
        cfg.enable_exception_snapshots = True
        cfg.save_intermediate_models = True
        cfg.verify_save_full_context = True
        cfg.enable_instrumentation = True
        cfg.experiments_config_path = str(self.experiments_config)
        valid_params = {
            k: v
            for k, v in self._params.items()
            if hasattr(cfg, k) and k not in ("multi_dnn_config_path", "folding_config_file")
        }
        params_for_from_dict = {k: v for k, v in valid_params.items() if v not in ("None", None)}
        if params_for_from_dict:
            updated_cfg = DataflowBuildConfig.from_dict(params_for_from_dict)
            for pk in params_for_from_dict:
                setattr(cfg, pk, getattr(updated_cfg, pk))
        for pk, pv in valid_params.items():
            if pv in ("None", None):
                setattr(cfg, pk, None)
        return cfg

    def _frontend(
        self, cfg: DataflowBuildConfig, network: str, model_path: str, tag: str | None = None
    ) -> ModelWrapper:
        """Run the front-end steps of the network on the model, return the HW model.

        The intermediate models go to ``frontend/<tag>`` of the build directory, by default
        ``frontend/<model file stem>``.
        """
        net = NETWORKS[network]
        fe_cfg = deepcopy(cfg)
        fe_cfg.output_dir = str(Path(self._build_dir) / "frontend" / (tag or Path(model_path).stem))
        Path(fe_cfg.output_dir).mkdir(parents=True, exist_ok=True)
        fe_cfg.steps = net["frontend_steps"]
        fe_cfg.specialize_layers_config_file = net.get("specialize_layers_config_file")
        fe_cfg.multi_dnn_config_path = None
        fe_cfg.verify_steps = []
        model = ModelWrapper(model_path)
        for step in build.resolve_build_steps(fe_cfg, partial=False):
            model = step(model, fe_cfg)
        return model

    def _differing_stages(self, num_stages: int) -> list[int]:
        """Return the indices of the stages in which the variants differ."""
        k = self._params.get("k", "all")
        k = num_stages if k == "all" else int(k)
        if not 1 <= k <= num_stages:
            raise FINNUserError(f"k must be in 1..{num_stages} or 'all', got {k}")
        direction = self._params.get("direction", "front")
        if direction == "front":
            return list(range(k))
        if direction == "back":
            return list(range(num_stages - k, num_stages))
        raise FINNUserError(f"direction must be 'front' or 'back', got {direction!r}")

    def _num_variants(self) -> int:
        """Return the number of variants: len(variant_models) if given, else num_variants."""
        variant_models = self._params.get("variant_models")
        num = self._params.get("num_variants")
        if variant_models:
            if num is not None and int(num) != len(variant_models):
                raise FINNUserError(
                    f"num_variants={num} contradicts the {len(variant_models)} variant_models"
                )
            num = len(variant_models)
        num = int(num if num is not None else 2)
        if not 2 <= num <= 26:
            raise FINNUserError(f"num_variants must be in 2..26, got {num}")
        return num

    def _redrawn_variant(
        self,
        model_a: ModelWrapper,
        node_names: list[str],
        seed: int,
        outputs: list[np.ndarray] | None,
    ) -> tuple[ModelWrapper, int, np.ndarray | None]:
        """Return A with re-drawn weights whose instrumentation output is a new one.

        Tries the seeds ``seed``, ``seed + 1``, ... until the output for the
        instrumentation's input frame differs from all ``outputs`` of the earlier variants
        (``distinct_outputs``, default True), at most ``_MAX_SEED_TRIES`` seeds; if none
        does, or the outputs are unknown (``None``), it takes ``seed``.

        Returns:
            The variant, its seed and its output (``None`` if not new or unknown).
        """
        if outputs is None or not self._params.get("distinct_outputs", True):
            return permute_weights(model_a, node_names, seed), seed, None
        known = {o.tobytes() for o in outputs}
        for trial in range(seed, seed + _MAX_SEED_TRIES):
            candidate = permute_weights(model_a, node_names, trial)
            output = instrumentation_output(candidate)
            if output.tobytes() not in known:
                return candidate, trial, output
        log.warning(
            f"No re-draw seed in {seed}..{seed + _MAX_SEED_TRIES - 1} gives a new output for "
            "the instrumentation frame: the checksum calibration cannot tell the variants apart"
        )
        return permute_weights(model_a, node_names, seed), seed, None

    def _instrumentation_info(self, models: list[ModelWrapper]) -> dict[str, Any]:
        """Return each variant's output and checksum for the instrumentation's input frame."""
        try:
            outputs = [instrumentation_output(m) for m in models]
            checksums = [
                instrumentation_checksum(m, o) for m, o in zip(models, outputs, strict=True)
            ]
        except Exception as e:  # informational only, must not fail the build
            log.warning(f"Could not execute the variants on the instrumentation frame: {e}")
            return {"instrumentation_outputs": None}
        return {
            "instrumentation_seed": INSTRUMENTATION_SEED,
            "instrumentation_outputs": [o.reshape(-1).astype(int).tolist() for o in outputs],
            # what the checksum calibration of the driver should report per variant
            "expected_variant_checksums": checksums,
            "expected_variant_checksums_hex": [f"0x{c:06x}" for c in checksums],
            "instrumentation_outputs_distinct": len({o.tobytes() for o in outputs}) == len(outputs),
        }

    def _make_variants(self, cfg: DataflowBuildConfig) -> tuple[list[ModelWrapper], dict[str, Any]]:
        """Return the variants (folded) and information on how they were made."""
        network = self._params["network"]
        if network not in NETWORKS:
            raise FINNUserError(f"Unknown network {network!r}, supported: {list(NETWORKS)}")
        net = NETWORKS[network]
        num_variants = self._num_variants()
        variant_models = self._params.get("variant_models")
        network_b = self._params.get("network_b")
        if network_b and (variant_models or num_variants != 2):
            raise FINNUserError("network_b makes exactly two variants, without variant_models")
        if variant_models:
            # one model per variant, e.g. trained specialists with the same graph
            models = [
                self._frontend(cfg, network, path, tag=f"{variant_name(i)}_{Path(path).stem}")
                for i, path in enumerate(variant_models)
            ]
            stages = find_stages(models[0])
            info: dict[str, Any] = {"network": network, "num_stages": len(stages)}
            differing = differing_stages(models, stages)
            info.update(
                variant_b="model",
                variant_models=list(variant_models),
                variant_sources=["model"] * num_variants,
                k=len(differing),
                differing_stages=differing,
                stages=stages,
                stage_weight_bits=[weight_bits(models[0], s) for s in stages],
            )
        else:
            model_a = self._frontend(cfg, network, net["model_path"])
            stages = find_stages(model_a)
            info = {"network": network, "num_stages": len(stages)}
            if network_b:
                # a different network: B as a whole, no stage correspondence
                model_b = self._frontend(cfg, network_b, NETWORKS[network_b]["model_path"])
                info.update(network_b=network_b, variant_b="network")
                models = [model_a, model_b]
            else:
                differing = self._differing_stages(len(stages))
                node_names = [name for i in differing for name in stages[i]]
                seed = int(self._params.get("seed_b", 1))
                sources = ["A"]
                model_b = None
                if "twin_path" in net:
                    twin = self._frontend(cfg, network, net["twin_path"])
                    try:
                        model_b = make_hybrid(model_a, twin, node_names)
                        info["variant_b"] = "hybrid"
                        sources.append("hybrid")
                    except FINNUserError as e:
                        if num_variants == 2:
                            raise
                        # more variants: re-draw B as well if the twin does not fit
                        log.warning(f"Variant B re-drawn instead of the hybrid: {e}")
                if model_b is None:
                    model_b = permute_weights(model_a, node_names, seed)
                    info.update(variant_b="permuted", seed_b=seed)
                    sources.append(f"permuted (seed {seed})")
                models = [model_a, model_b]
                if num_variants > 2:
                    # variants >= 2: A re-drawn with further seeds, each with an output for
                    # the instrumentation frame that no earlier variant gives, so that the
                    # per-variant checksums of the driver tell all of them apart
                    outputs: list[np.ndarray] | None
                    try:
                        outputs = [instrumentation_output(m) for m in models]
                    except Exception as e:  # emulation unavailable: plain seeds
                        log.warning(f"Could not execute the variants on the input frame: {e}")
                        outputs = None
                    next_seed = seed + 1
                    seeds = []
                    for _ in range(2, num_variants):
                        variant, used, output = self._redrawn_variant(
                            model_a, node_names, next_seed, outputs
                        )
                        models.append(variant)
                        seeds.append(used)
                        sources.append(f"permuted (seed {used})")
                        # no new output found (or not checked): plain seeds from here on
                        outputs = None if output is None or outputs is None else [*outputs, output]
                        next_seed = used + 1
                    info["variant_seeds"] = seeds
                info["variant_sources"] = sources
                info.update(
                    direction=self._params.get("direction", "front"),
                    k=len(differing),
                    differing_stages=differing,
                    stages=stages,
                    stage_weight_bits=[weight_bits(model_a, s) for s in stages],
                )
        info["num_variants"] = num_variants
        info["variant_names"] = [variant_name(i) for i in range(num_variants)]
        info.update(self._instrumentation_info(models))

        folding = self._params.get("submodel_folding_config")
        if folding:
            models = [m.transform(ApplyConfig(folding)) for m in models]
        info["submodel_folding_config"] = folding
        return models, info

    def _pr_regions(
        self,
        models: list[ModelWrapper],
        prefix: int,
        suffix: int,
        info: dict[str, Any],
    ) -> dict[str, dict[str, list[str] | str]]:
        """Return the PR regions (region name -> variant name -> node names)."""
        node_names = [[n.name for n in m.graph.node] for m in models]
        layout = self._params.get("pr_layout", "contiguous")
        # per region: the node names of every variant
        spans: list[list[list[str]]] = []
        if layout == "contiguous":
            spans.append([names[prefix : len(names) - suffix] for names in node_names])
        elif layout == "per_stage":
            groups = NETWORKS[self._params["network"]].get("pr_stage_groups")
            if groups is None or "differing_stages" not in info:
                raise FINNUserError("pr_layout per_stage needs a network with stage groups")
            stages = info["stages"]
            for group in groups:
                if not set(group) & set(info["differing_stages"]):
                    continue
                first = node_names[0].index(stages[group[0]][0])
                last = node_names[0].index(stages[group[-1]][-1])
                span = node_names[0][first : last + 1]
                spans.append([span] * len(models))
        else:
            raise FINNUserError(f"pr_layout must be 'contiguous' or 'per_stage', got {layout!r}")
        if self._params.get("pblock") and len(spans) > 1:
            raise FINNUserError("A manual pblock can only place a single PR region")
        regions: dict[str, dict[str, list[str] | str]] = {}
        for i, variant_spans in enumerate(spans):
            # body i of a region is variant i, which tUSER value i selects
            region: dict[str, list[str] | str] = {
                variant_name(v): span for v, span in enumerate(variant_spans)
            }
            if self._params.get("pblock"):
                region["pblock"] = self._params["pblock"]
            regions[f"pr_region_{i}"] = region
        # every RM of a region must have the same interface
        for name, region in regions.items():
            ends = []
            for v, model in enumerate(models):
                span = region[variant_name(v)]
                first = getCustomOp(model.get_node_from_name(span[0]))
                last = getCustomOp(model.get_node_from_name(span[-1]))
                ends.append(
                    (
                        first.get_instream_width(),
                        list(first.get_folded_input_shape()),
                        last.get_outstream_width(),
                        list(last.get_folded_output_shape()),
                    )
                )
            for v, end in enumerate(ends[1:], start=1):
                if end != ends[0]:
                    raise FINNUserError(
                        f"{name}: the variants differ in the region interface (in width, in "
                        f"shape, out width, out shape): {ends[0]} ({_NAME_A}) vs. {end} "
                        f"({variant_name(v)})"
                    )
        info["pr_layout"] = layout
        info["pr_regions"] = {
            k: {m: v for m, v in r.items() if m != "pblock"} for k, r in regions.items()
        }
        return regions

    def _on_chip_weight_bits(
        self, models: list[ModelWrapper], prefix: int, suffix: int, mode: str
    ) -> int:
        """Return the weight bits the design keeps on chip in the given mode."""
        nodes = [list(m.graph.node) for m in models]
        totals = [weight_bits(m, [n.name for n in ns]) for m, ns in zip(models, nodes, strict=True)]
        first = nodes[0]
        shared = weight_bits(
            models[0], [n.name for n in first[:prefix] + first[len(first) - suffix :]]
        )
        if mode == "colocation":
            return sum(totals)
        if mode == "multi_task":
            # the backbone once, everything behind it once per variant
            backbone = weight_bits(models[0], [n.name for n in first[:prefix]])
            return sum(totals) - (len(models) - 1) * backbone
        if mode == "pr":
            # the static part plus the largest of the reconfigurable modules
            return shared + max(total - shared for total in totals)
        # weight switching: a node with the same weights in all models keeps one set
        same = [
            node.name
            for i, node in enumerate(first)
            if all(
                _same_node(models[0], node, other, other_nodes[i])
                for other, other_nodes in zip(models[1:], nodes[1:], strict=True)
            )
        ]
        return sum(totals) - (len(models) - 1) * weight_bits(models[0], same)

    def _multi_dnn_steps(self, mode: str, submodels: list[str]) -> list[dict[str, Any]]:
        """Return the steps of the multi-DNN flow, starting from the folded HW models."""
        collapsed = "Collapsed_Model"
        steps: list[dict[str, Any]] = [
            # the folding is applied already: this only switches unrolled MVAUs to DA
            # cores (enable_da_mvau) and checks the folding
            {"step_apply_folding_config": submodels},
            {"step_apply_multi_dnn": "Multi_DNN_Wrapper"},
            {"step_collapse_multi_dnn": "Multi_DNN_Wrapper"},
        ]
        if mode in ("colocation", "multi_task"):
            steps.append(
                {
                    "finn.transformation.multi_dnn.multi_dnn_steps."
                    "step_maximize_concat_split_simd": collapsed
                }
            )
        steps.append({"step_minimize_bit_width": collapsed})
        if mode in ("colocation", "multi_task"):
            # join equal outputs with one cycle per vector instead of one per model
            steps.append(
                {
                    "finn.transformation.multi_dnn.multi_dnn_steps."
                    "step_merge_colocated_outputs": collapsed
                }
            )
        steps.append({"step_generate_estimate_reports": collapsed})
        if mode in ("weight_switching", "pr"):
            steps.append({"step_prepare_nodecontainer": collapsed})
        steps += [
            {step: collapsed}
            for step in (
                "step_set_fifo_depths",
                "step_hw_codegen",
                "step_hw_ipgen",
                "step_create_stitched_ip",
                "step_out_of_context_synthesis",
                "step_synthesize_bitfile",
                "step_make_driver",
                "step_deployment_package",
            )
        ]
        # local checks: stop after a given step (e.g. step_generate_estimate_reports)
        stop_step = self._params.get("multi_dnn_stop_step")
        if stop_step:
            names = [next(iter(s)).split(".")[-1] for s in steps]
            if stop_step not in names:
                raise FINNUserError(f"multi_dnn_stop_step {stop_step!r} is not one of {names}")
            steps = steps[: names.index(stop_step) + 1]
        return steps

    def _generation(
        self, mode: str, regions: dict[str, dict[str, list[str] | str]] | None, names: list[str]
    ) -> dict[str, Any]:
        """Return the Generation entry of the multi-DNN config for the mode."""
        if mode in ("colocation", "multi_task"):
            # a multi-task model is a single submodel, the combine steps do nothing
            return {
                "mode": "Parallel",
                "kwargs": {"combine_inputs_channelwise": True, "combine_outputs_channelwise": True},
            }
        if mode == "weight_switching":
            return {
                "mode": "SelectableWeights",
                "kwargs": {
                    "models": names,
                    "share_identical_weights": bool(
                        self._params.get("share_identical_weights", True)
                    ),
                },
            }
        return {
            "mode": "PartialReconfiguration",
            "kwargs": {"reference_model_name": names[0], "pr_regions": regions},
        }

    def _check_weight_switching(self, models: list[ModelWrapper]) -> None:
        """Raise if the variants cannot share one compute array with streamed weights."""
        nodes_a = list(models[0].graph.node)
        for other in models[1:]:
            nodes = list(other.graph.node)
            if len(nodes_a) != len(nodes) or any(
                na.op_type != nb.op_type for na, nb in zip(nodes_a, nodes, strict=True)
            ):
                raise FINNUserError(
                    "Weight switching needs graphs of the same structure, the variants differ"
                )
        for node in nodes_a:
            if node.op_type != "MVAU_hls":
                continue
            inst = getCustomOp(node)
            if inst.get_nodeattr("mem_mode") != "internal_decoupled":
                raise FINNUserError(
                    f"Weight switching needs streamed weights (internal_decoupled), "
                    f"{node.name} has {inst.get_nodeattr('mem_mode')}"
                )
            width = inst.get_nodeattr("SIMD") * inst.get_nodeattr("PE")
            width *= models[0].get_tensor_datatype(node.input[1]).bitwidth()
            if width > MAX_ALLOWED_AP_INT_W:
                raise FINNUserError(
                    f"Weight switching is impossible at this folding: the weight stream of "
                    f"{node.name} is {width} bits wide, HLS allows {MAX_ALLOWED_AP_INT_W}"
                )

    def run(self) -> None:
        """Generate the variants and their multi-DNN config, then run the build."""
        mode = self._params.get("mode")
        if mode not in _MODES:
            raise FINNUserError(f"mode must be one of {_MODES}, got {mode!r}")
        cfg = self._step_build_setup()
        models, info = self._make_variants(cfg)
        names = [variant_name(i) for i in range(len(models))]
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                prefix, _ = common_prefix_suffix(models[i], models[j])
                if prefix == len(models[i].graph.node) == len(models[j].graph.node):
                    if len(models) == 2:
                        raise FINNUserError("The two variants are identical")
                    raise FINNUserError(f"The variants {names[i]} and {names[j]} are identical")
        prefix, suffix = common_prefix_suffix_all(models)
        if mode == "weight_switching":
            self._check_weight_switching(models)
        info.update(
            mode=mode,
            common_prefix_nodes=prefix,
            common_suffix_nodes=suffix,
            nodes_A=len(models[0].graph.node),
            nodes_B=len(models[1].graph.node),
            weight_bits_A=weight_bits(models[0], [n.name for n in models[0].graph.node]),
            weight_bits_B=weight_bits(models[1], [n.name for n in models[1].graph.node]),
            weight_bits_per_variant=[
                weight_bits(m, [n.name for n in m.graph.node]) for m in models
            ],
            on_chip_weight_bits=self._on_chip_weight_bits(models, prefix, suffix, mode),
            max_weight_stream_bits=max(max_weight_stream_bits(m) for m in models),
        )

        regions = None
        shared_input = mode == "colocation" and bool(self._params.get("shared_input", False))
        if mode == "multi_task" or shared_input:
            # co-location with a shared input forks at the graph input instead of
            # splitting a channel-wise concatenation of the inputs, e.g. for fully
            # unrolled MLPs whose combined input would be too wide for one stream
            fpgapart = cfg._resolve_fpga_part()  # noqa: SLF001
            fork_at = 0 if shared_input else prefix
            model_mt, mt_info = make_multi_task(models, fork_at, fpgapart)
            info.update(mt_info, shared_input=shared_input, fork_after_nodes=fork_at)
            submodel_models = {mode: model_mt}
        else:
            submodel_models = dict(zip(names, models, strict=True))
            if mode == "pr":
                regions = self._pr_regions(models, prefix, suffix, info)
                info["num_pr_regions"] = len(regions)
        if self._params.get("pblock"):
            info["pblock"] = self._params["pblock"]

        model_dir = Path(self._build_dir) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        submodels = {}
        for name, model in submodel_models.items():
            path = str(model_dir / f"{name}.onnx")
            model.save(path)
            submodels[name] = {"model_path": path}
        mdnn_cfg = {
            "Submodels": submodels,
            "Steps": self._multi_dnn_steps(mode, list(submodel_models)),
            "Generation": self._generation(mode, regions, names),
        }
        cfg_path = Path(self._build_dir) / "multi_dnn_config.json"
        with cfg_path.open("w") as f:
            json.dump(mdnn_cfg, f, indent=2)
        with (Path(self.report_dir) / "dut_info.json").open("w") as f:
            json.dump(info, f, indent=2)

        cfg.multi_dnn_config_path = str(cfg_path)
        os.environ["LIVENESS_THRESHOLD"] = "10000000"
        build.build_dataflow_cfg(None, cfg)
        self._step_parse_builder_output(str(self._build_dir))
