"""Benchmark DUT for multi-DNN builds of two variants of a real network.

At build time the DUT runs the front end (streamlining, conversion to HW layers,
specialization) of a network, derives a second variant B from it, applies the
folding to both and writes the variants and their multi-DNN config into the build
directory. The multi-DNN flow then starts at ``step_apply_multi_dnn``.

Variant B is derived in one of three ways:

* ``vgg10``: a hybrid of the two trained VGG-10 models, A's parameters everywhere
  except in ``k`` MVAU stages (MVAU with its thresholds or bias), which get those of
  the second model. ``direction`` selects the first (``front``) or the last (``back``)
  ``k`` stages.
* ``network_b`` set: another network (may differ in structure, e.g. TFC-w1a1 vs.
  TFC-w2a2).
* otherwise: A with re-drawn weights in the ``k`` stages; every output column of a
  weight matrix is permuted at random, so datatypes, sparsity and accumulator bounds
  stay those of A.

Modes (parameter ``mode``):

* ``colocation``: A and B side by side (Parallel).
* ``weight_switching``: one compute array, both parameter sets stored, selected per
  frame (SelectableWeights); stages with the same parameters keep a single set.
* ``pr``: partial reconfiguration; ``pr_layout`` ``contiguous`` (default) makes one
  region spanning every node from the first to the last differing node, so a switch
  loads one partial bitstream; ``per_stage`` makes one region per differing stage
  group (VGG-10: the seven convolutions and the classifier).
* ``multi_task``: a single model that runs the shared nodes in front of the first
  differing node once and both remaining parts ("heads") in parallel, with their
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
# submodel names in the multi-DNN config
_NAME_A = "variant_A"
_NAME_B = "variant_B"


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
    a: ModelWrapper, b: ModelWrapper, prefix: int, fpgapart: str
) -> tuple[ModelWrapper, dict[str, Any]]:
    """Return a single model running the common prefix once and both heads in parallel.

    The first ``prefix`` nodes of a and b are the same (the shared backbone). The
    remaining nodes of each model (its head) consume the backbone output, which a
    DuplicateStreams node forks; a MergeMultiHeads node (a StreamingConcat if the head
    outputs differ in shape) joins the two head outputs along the last axis. With
    ``prefix`` 0 the fork is at the graph input: both whole models side by side, fed
    with the same input (co-location with a shared input).
    """
    nodes_b = list(b.graph.node)
    if prefix >= min(len(a.graph.node), len(nodes_b)):
        raise FINNUserError("A multi-task model needs two heads behind the shared nodes")
    fork_a = a.graph.node[prefix].input[0]
    fork_b = nodes_b[prefix].input[0]
    out_a = a.graph.output[0].name
    out_b = b.graph.output[0].name
    if a.get_tensor_datatype(out_a) != b.get_tensor_datatype(out_b):
        raise FINNUserError("The two heads of a multi-task model must give the same datatype")
    mt = deepcopy(a)
    rename = {fork_b: fork_a}
    for node in nodes_b[prefix:]:
        new_node = deepcopy(node)
        new_node.name = node.name + "_task_b"
        for i, inp in enumerate(node.input):
            if not inp:
                continue
            if inp not in rename:
                init = b.get_initializer(inp)
                if init is None:
                    raise FINNUserError(
                        f"Head node {node.name} reads {inp}, which is neither the backbone "
                        "output nor produced inside the head"
                    )
                rename[inp] = inp + "_task_b"
                mt.set_initializer(rename[inp], init)
                mt.set_tensor_datatype(rename[inp], b.get_tensor_datatype(inp))
            new_node.input[i] = rename[inp]
        for i, outp in enumerate(node.output):
            rename[outp] = outp + "_task_b"
            new_node.output[i] = rename[outp]
            mt.set_tensor_shape(rename[outp], b.get_tensor_shape(outp))
            mt.set_tensor_datatype(rename[outp], b.get_tensor_datatype(outp))
        mt.graph.node.append(new_node)
    # join the outputs of both heads along the channel axis
    shape_a = a.get_tensor_shape(out_a)
    shape_b = b.get_tensor_shape(out_b)
    out_shape = [*shape_a[:-1], shape_a[-1] + shape_b[-1]]
    mt_out = "global_out_multi_task"
    if list(shape_a) == list(shape_b):
        # MergeMultiHeads reads one beat of every input per cycle; a StreamingConcat
        # reads its inputs one after the other and would halve the rate of a design
        # that takes one beat per frame (e.g. a fully unrolled MLP)
        join = helper.make_node(
            "MergeMultiHeads",
            [out_a, rename[out_b]],
            [mt_out],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            name="MergeMultiHeads_tasks",
            heads=2,
            packed=0,
            squeezed=1,
            dtype=a.get_tensor_datatype(out_a).name,
            num_elems=int(shape_a[-1]),
            num_inputs=[int(x) for x in shape_a[:-1]],
        )
    else:
        join = helper.make_node(
            "Concat", [out_a, rename[out_b]], [mt_out], axis=-1, name="Concat_tasks"
        )
    mt.graph.node.append(join)
    out_vi = helper.make_tensor_value_info(
        mt_out, mt.graph.output[0].type.tensor_type.elem_type, out_shape
    )
    mt.graph.value_info.append(deepcopy(mt.graph.output[0]))
    del mt.graph.output[:]
    mt.graph.output.append(out_vi)
    mt.set_tensor_datatype(mt_out, a.get_tensor_datatype(out_a))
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
    """Multi-DNN builds of two variants of a network that share part of their layers."""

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

    def _frontend(self, cfg: DataflowBuildConfig, network: str, model_path: str) -> ModelWrapper:
        """Run the front-end steps of the network on the model, return the HW model."""
        net = NETWORKS[network]
        fe_cfg = deepcopy(cfg)
        fe_cfg.output_dir = str(Path(self._build_dir) / "frontend" / Path(model_path).stem)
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

    def _make_variants(
        self, cfg: DataflowBuildConfig
    ) -> tuple[ModelWrapper, ModelWrapper, dict[str, Any]]:
        """Return variants A and B (folded) and information on how B was made."""
        network = self._params["network"]
        if network not in NETWORKS:
            raise FINNUserError(f"Unknown network {network!r}, supported: {list(NETWORKS)}")
        net = NETWORKS[network]
        model_a = self._frontend(cfg, network, net["model_path"])
        stages = find_stages(model_a)
        info: dict[str, Any] = {"network": network, "num_stages": len(stages)}
        network_b = self._params.get("network_b")
        if network_b:
            # a different network: B as a whole, no stage correspondence
            model_b = self._frontend(cfg, network_b, NETWORKS[network_b]["model_path"])
            info.update(network_b=network_b, variant_b="network")
        else:
            differing = self._differing_stages(len(stages))
            node_names = [name for i in differing for name in stages[i]]
            if "twin_path" in net:
                twin = self._frontend(cfg, network, net["twin_path"])
                model_b = make_hybrid(model_a, twin, node_names)
                info["variant_b"] = "hybrid"
            else:
                seed = int(self._params.get("seed_b", 1))
                model_b = permute_weights(model_a, node_names, seed)
                info.update(variant_b="permuted", seed_b=seed)
            info.update(
                direction=self._params.get("direction", "front"),
                k=len(differing),
                differing_stages=differing,
                stages=stages,
                stage_weight_bits=[weight_bits(model_a, s) for s in stages],
            )

        folding = self._params.get("submodel_folding_config")
        if folding:
            model_a = model_a.transform(ApplyConfig(folding))
            model_b = model_b.transform(ApplyConfig(folding))
        info["submodel_folding_config"] = folding
        return model_a, model_b, info

    def _pr_regions(
        self,
        model_a: ModelWrapper,
        model_b: ModelWrapper,
        prefix: int,
        suffix: int,
        info: dict[str, Any],
    ) -> dict[str, dict[str, list[str] | str]]:
        """Return the PR regions (region name -> model name -> node names)."""
        nodes_a = [n.name for n in model_a.graph.node]
        nodes_b = [n.name for n in model_b.graph.node]
        layout = self._params.get("pr_layout", "contiguous")
        spans: list[tuple[list[str], list[str]]] = []
        if layout == "contiguous":
            spans.append(
                (nodes_a[prefix : len(nodes_a) - suffix], nodes_b[prefix : len(nodes_b) - suffix])
            )
        elif layout == "per_stage":
            groups = NETWORKS[self._params["network"]].get("pr_stage_groups")
            if groups is None or "differing_stages" not in info:
                raise FINNUserError("pr_layout per_stage needs a network with stage groups")
            stages = info["stages"]
            for group in groups:
                if not set(group) & set(info["differing_stages"]):
                    continue
                first = nodes_a.index(stages[group[0]][0])
                last = nodes_a.index(stages[group[-1]][-1])
                span = nodes_a[first : last + 1]
                spans.append((span, span))
        else:
            raise FINNUserError(f"pr_layout must be 'contiguous' or 'per_stage', got {layout!r}")
        if self._params.get("pblock") and len(spans) > 1:
            raise FINNUserError("A manual pblock can only place a single PR region")
        regions: dict[str, dict[str, list[str] | str]] = {}
        for i, (span_a, span_b) in enumerate(spans):
            region: dict[str, list[str] | str] = {_NAME_A: span_a, _NAME_B: span_b}
            if self._params.get("pblock"):
                region["pblock"] = self._params["pblock"]
            regions[f"pr_region_{i}"] = region
        # every RM of a region must have the same interface
        for name, region in regions.items():
            ends = []
            for model, span in ((model_a, region[_NAME_A]), (model_b, region[_NAME_B])):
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
            if ends[0] != ends[1]:
                raise FINNUserError(
                    f"{name}: the variants differ in the region interface (in width, in shape, "
                    f"out width, out shape): {ends[0]} vs. {ends[1]}"
                )
        info["pr_layout"] = layout
        info["pr_regions"] = {
            k: {m: v for m, v in r.items() if m != "pblock"} for k, r in regions.items()
        }
        return regions

    def _on_chip_weight_bits(
        self, model_a: ModelWrapper, model_b: ModelWrapper, prefix: int, suffix: int, mode: str
    ) -> int:
        """Return the weight bits the design keeps on chip in the given mode."""
        nodes_a, nodes_b = list(model_a.graph.node), list(model_b.graph.node)
        total_a = weight_bits(model_a, [n.name for n in nodes_a])
        total_b = weight_bits(model_b, [n.name for n in nodes_b])
        shared = weight_bits(
            model_a, [n.name for n in nodes_a[:prefix] + nodes_a[len(nodes_a) - suffix :]]
        )
        if mode == "colocation":
            return total_a + total_b
        if mode == "multi_task":
            # the backbone once, everything behind it twice
            backbone = weight_bits(model_a, [n.name for n in nodes_a[:prefix]])
            return total_a + total_b - backbone
        if mode == "pr":
            # the static part plus the larger of the reconfigurable modules
            return shared + max(total_a - shared, total_b - shared)
        # weight switching: a node with the same weights in both models keeps one set
        same = [
            na.name
            for na, nb in zip(nodes_a, nodes_b, strict=True)
            if _same_node(model_a, na, model_b, nb)
        ]
        return total_a + total_b - weight_bits(model_a, same)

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
        steps += [
            {"step_minimize_bit_width": collapsed},
            {"step_generate_estimate_reports": collapsed},
        ]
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
        self, mode: str, regions: dict[str, dict[str, list[str] | str]] | None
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
                    "models": [_NAME_A, _NAME_B],
                    "share_identical_weights": bool(
                        self._params.get("share_identical_weights", True)
                    ),
                },
            }
        return {
            "mode": "PartialReconfiguration",
            "kwargs": {"reference_model_name": _NAME_A, "pr_regions": regions},
        }

    def _check_weight_switching(self, model_a: ModelWrapper, model_b: ModelWrapper) -> None:
        """Raise if the variants cannot share one compute array with streamed weights."""
        nodes_a, nodes_b = list(model_a.graph.node), list(model_b.graph.node)
        if len(nodes_a) != len(nodes_b) or any(
            na.op_type != nb.op_type for na, nb in zip(nodes_a, nodes_b, strict=True)
        ):
            raise FINNUserError(
                "Weight switching needs two graphs of the same structure, the variants differ"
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
            width *= model_a.get_tensor_datatype(node.input[1]).bitwidth()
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
        model_a, model_b, info = self._make_variants(cfg)
        prefix, suffix = common_prefix_suffix(model_a, model_b)
        if prefix == len(model_a.graph.node) == len(model_b.graph.node):
            raise FINNUserError("The two variants are identical")
        info.update(
            mode=mode,
            common_prefix_nodes=prefix,
            common_suffix_nodes=suffix,
            nodes_A=len(model_a.graph.node),
            nodes_B=len(model_b.graph.node),
            weight_bits_A=weight_bits(model_a, [n.name for n in model_a.graph.node]),
            weight_bits_B=weight_bits(model_b, [n.name for n in model_b.graph.node]),
            on_chip_weight_bits=self._on_chip_weight_bits(model_a, model_b, prefix, suffix, mode),
            max_weight_stream_bits=max(
                max_weight_stream_bits(model_a), max_weight_stream_bits(model_b)
            ),
        )

        regions = None
        shared_input = mode == "colocation" and bool(self._params.get("shared_input", False))
        if mode == "multi_task" or shared_input:
            # co-location with a shared input forks at the graph input instead of
            # splitting a channel-wise concatenation of two inputs, e.g. for fully
            # unrolled MLPs whose combined input would be too wide for one stream
            fpgapart = cfg._resolve_fpga_part()  # noqa: SLF001
            fork_at = 0 if shared_input else prefix
            model_mt, mt_info = make_multi_task(model_a, model_b, fork_at, fpgapart)
            info.update(mt_info, shared_input=shared_input, fork_after_nodes=fork_at)
            models = {mode: model_mt}
        else:
            models = {_NAME_A: model_a, _NAME_B: model_b}
            if mode == "weight_switching":
                self._check_weight_switching(model_a, model_b)
            elif mode == "pr":
                regions = self._pr_regions(model_a, model_b, prefix, suffix, info)
                info["num_pr_regions"] = len(regions)
        if self._params.get("pblock"):
            info["pblock"] = self._params["pblock"]

        model_dir = Path(self._build_dir) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        submodels = {}
        for name, model in models.items():
            path = str(model_dir / f"{name}.onnx")
            model.save(path)
            submodels[name] = {"model_path": path}
        mdnn_cfg = {
            "Submodels": submodels,
            "Steps": self._multi_dnn_steps(mode, list(models)),
            "Generation": self._generation(mode, regions),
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
