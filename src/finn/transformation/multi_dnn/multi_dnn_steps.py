"""Build-flow steps for multi-DNN model construction and collapsing."""

import json
from onnx import helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from typing import cast

from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.transformation.fpgadataflow.attention_heads import InferSplitIntoSplitMultiHeads
from finn.transformation.fpgadataflow.convert_to_hw.concat import InferConcatLayer
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.multi_dnn.multi_dnn_pr import ApplyPartialReconfiguration
from finn.transformation.multi_dnn.multi_dnn_selectable import ExtractSelectableWeights
from finn.transformation.multi_dnn.multi_dnn_wrapper_transformations import (
    CollapseModels,
    CombineInputsChannelwise,
    CombineOutputsChannelwise,
    MultiDNNWrapperExposeIO,
)
from finn.transformation.multi_dnn.nodecontainer_transformations import NameNodeContainerNodes
from finn.util.exception import FINNUserError
from finn.util.logging import log


def _resolve_multi_dnn_mode(cfg: DataflowBuildConfig) -> tuple[str, dict | None]:
    """Read the generation mode and kwargs from the multi-DNN config JSON."""
    if cfg.multi_dnn_config_path is None:
        raise FINNUserError("cfg.multi_dnn_config_path must be set to use multi-DNN steps")
    with Path(cfg.multi_dnn_config_path).open() as fp_json:
        multi_dnn_config = json.load(fp_json)
    gen = multi_dnn_config.get("Generation")
    return gen["mode"], gen.get("kwargs", None)


def step_apply_multi_dnn(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Apply the appropriate multi-DNN transformation (Parallel, SelectableWeights, or PR)."""
    mode, kwargs = _resolve_multi_dnn_mode(cfg)
    if mode == "Parallel":
        combine_inputs_channelwise = None
        combine_outputs_channelwise = None
        if kwargs is not None:
            combine_inputs_channelwise = kwargs.get("combine_inputs_channelwise", None)
            combine_outputs_channelwise = kwargs.get("combine_outputs_channelwise", None)
        model = model.transform(MultiDNNWrapperExposeIO())
        model = model.transform(CombineInputsChannelwise()) if combine_inputs_channelwise else model
        model = (
            model.transform(CombineOutputsChannelwise()) if combine_outputs_channelwise else model
        )
    elif mode == "SelectableWeights":
        if kwargs is None:
            raise FINNUserError("SelectableWeights mode requires 'kwargs' in the config")
        model = model.transform(ExtractSelectableWeights(**kwargs))
        model = model.transform(MultiDNNWrapperExposeIO())
    elif mode == "PartialReconfiguration":
        if kwargs is None:
            raise FINNUserError("PartialReconfiguration mode requires 'kwargs' in the config")
        model = model.transform(ApplyPartialReconfiguration(**kwargs))
        model = model.transform(MultiDNNWrapperExposeIO())
    else:
        raise FINNUserError(f"Unknown multi-DNN generation mode {mode!r}")

    return model


def step_collapse_multi_dnn(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Collapse all DNNContainer subgraphs and specialize the resulting concat/split nodes."""
    model = model.transform(CollapseModels())
    model = model.transform(InferSplitIntoSplitMultiHeads())
    model = model.transform(InferConcatLayer())
    # For Concat and Split
    model = model.transform(SpecializeLayers(cfg._resolve_fpga_part()))  # noqa: SLF001
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(NameNodeContainerNodes())
    return model


#: Producers of co-located outputs whose datatype can be widened: matrix-vector units
#: without activation, whose output is the accumulator.
_WIDENABLE_PRODUCERS = ("MVAU_hls", "MVAU_rtl", "VVAU_hls", "VVAU_rtl")


def _covering_datatype(dtypes: list) -> DataType:
    """Return the smallest integer datatype that holds every value of `dtypes`."""
    lo = min(dt.min() for dt in dtypes)
    hi = max(dt.max() for dt in dtypes)
    prefix = "INT" if lo < 0 else "UINT"
    for bits in range(2 if prefix == "INT" else 1, 65):
        candidate = DataType[f"{prefix}{bits}"]
        if candidate.min() <= lo and candidate.max() >= hi:
            return candidate
    return DataType[f"{prefix}64"]


def step_merge_colocated_outputs(
    model: ModelWrapper, cfg: DataflowBuildConfig  # noqa: ARG001  (build step signature)
) -> ModelWrapper:
    """Join co-located outputs with a MergeMultiHeads instead of a StreamingConcat.

    The Parallel multi-DNN flow concatenates the outputs of the co-located models with a
    StreamingConcat, which reads its inputs one after the other: N cycles per output
    vector, so N co-located models that each produce one vector per cycle run at 1/N of
    their rate. MergeMultiHeads reads one beat of every input per cycle.

    Run after step_minimize_bit_width: MergeMultiHeads needs one input datatype, while the
    variants' accumulators are minimized separately (their weights differ). Every
    StreamingConcat_hls whose inputs have the same shape and datatype is replaced by a
    MergeMultiHeads_hls; if the datatypes differ and the inputs come directly from MVAU/VVAU
    layers without activation, these are widened to a common datatype first. Other
    concatenations are left unchanged.
    """
    replaced = False
    for node in list(model.graph.node):
        if node.op_type != "StreamingConcat_hls":
            continue
        shapes = [list(model.get_tensor_shape(i)) for i in node.input]
        producers = [model.find_producer(i) for i in node.input]
        if any(sh != shapes[0] for sh in shapes):
            continue
        dtypes = [model.get_tensor_datatype(i) for i in node.input]
        if all(dt == dtypes[0] for dt in dtypes):
            common = dtypes[0]
        else:
            # differing accumulators: widen them, if the producers are MVAU/VVAU without
            # activation (their output is the accumulator); otherwise keep the Concat
            if any(p is None or p.op_type not in _WIDENABLE_PRODUCERS for p in producers):
                continue
            insts = [getCustomOp(p) for p in producers]
            if any(inst.get_nodeattr("noActivation") != 1 for inst in insts):
                continue
            common = _covering_datatype([inst.get_output_datatype() for inst in insts])
            for inst, prod in zip(insts, producers, strict=True):
                inst.set_nodeattr("accDataType", common.name)
                inst.set_nodeattr("outputDataType", common.name)
                model.set_tensor_datatype(prod.output[0], common)
        merge = helper.make_node(
            "MergeMultiHeads_hls",
            list(node.input),
            list(node.output),
            domain="finn.custom_op.fpgadataflow.hls",
            backend="fpgadataflow",
            name=node.name.replace("StreamingConcat_hls", "MergeMultiHeads_hls"),
            heads=len(node.input),
            packed=0,
            squeezed=1,
            dtype=common.name,
            num_elems=int(shapes[0][-1]),
            num_inputs=[int(x) for x in shapes[0][:-1]],
        )
        idx = list(model.graph.node).index(node)
        model.graph.node.remove(node)
        model.graph.node.insert(idx, merge)
        model.set_tensor_datatype(node.output[0], common)
        log.info(
            f"{node.name}: joining {len(node.input)} co-located outputs with "
            f"{merge.name} ({common.name})"
        )
        replaced = True
    if replaced:
        model = model.transform(InferDataTypes())
    return model


def step_maximize_concat_split_simd(
    model: ModelWrapper,
    cfg: DataflowBuildConfig,  # noqa: ARG001
) -> ModelWrapper:
    """Set SIMD on StreamingConcat_hls nodes to match surrounding MVAU parallelism.

    The Parallel multi-DNN flow inserts SplitMultiHeads_hls (already fully
    parallel, no SIMD attribute) and StreamingConcat_hls (initialized with
    SIMD=1). This step sets SIMD on StreamingConcat_hls nodes to PE*2 of the
    upstream MVAU (x2 because the concat handles two input streams), using the
    largest valid common divisor of ChannelsPerStream that does not exceed that
    target. Falls back to the maximum common divisor if no upstream MVAU is found.
    """
    from qonnx.custom_op.registry import getCustomOp

    from finn.transformation.fpgadataflow.set_folding import common_divisors

    for node in model.graph.node:
        if node.op_type == "StreamingConcat_hls":
            node_inst = getCustomOp(node)
            channels_per_stream = cast("list[int]", node_inst.get_nodeattr("ChannelsPerStream"))
            valid_divisors = sorted(common_divisors(channels_per_stream))

            # Find PE of the first upstream MVAU node
            upstream_pe = None
            for inp_tensor in node.input:
                producer = model.find_producer(inp_tensor)
                if producer is not None and "MVAU" in producer.op_type:
                    upstream_pe = getCustomOp(producer).get_nodeattr("PE")
                    break

            if upstream_pe is not None:
                # x2: the concat must handle two input streams simultaneously
                target_simd = upstream_pe * 2
                valid = [d for d in valid_divisors if d <= target_simd]
                simd = int(max(valid)) if valid else int(min(valid_divisors))
            else:
                # Fallback: use the maximum common divisor
                simd = int(max(valid_divisors))

            node_inst.set_nodeattr("SIMD", simd)
    return model
