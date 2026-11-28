"""Transformation to extract selectable weights from multi-DNN models."""

import numpy as np
from onnx import GraphProto, NodeProto, TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from typing import TYPE_CHECKING, cast

from finn.util.exception import FINNUserError
from finn.util.logging import log

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.dnncontainer import DNNContainer


def _same_parameters(nodes: list[NodeProto], bodies: list[ModelWrapper]) -> bool:
    """Return True if the parameter initializers of the nodes are equal in all bodies.

    The nodes are the same node (by graph position) of each body; their attributes
    have already been checked to be equal.
    """
    ref_node, ref_body = nodes[0], bodies[0]
    for node, body in zip(nodes[1:], bodies[1:], strict=True):
        for ref_inp, inp in zip(ref_node.input, node.input, strict=True):
            ref_init = ref_body.get_initializer(ref_inp) if ref_inp else None
            init = body.get_initializer(inp) if inp else None
            if ref_init is None and init is None:
                continue
            if ref_init is None or init is None or not np.array_equal(ref_init, init):
                return False
    return True


class ExtractSelectableWeights(Transformation):
    """Merge identical DNN bodies into a single NodeContainer with selectable weights.

    Every parameterized node (MVAU, VVAU, Thresholding, Elementwise) becomes a
    NodeContainer that stores the parameters of all bodies and selects them per frame.
    A node whose parameters are the same in all bodies (e.g. a shared backbone layer)
    stays a plain node with one parameter set, unless ``share_identical_weights`` is
    set to False.
    """

    def __init__(self, **kwargs: list[str] | bool) -> None:
        """Initialize with a 'models' list of submodel names to merge.

        Optional kwarg ``share_identical_weights`` (default True): keep nodes whose
        parameters are equal in all models as plain nodes instead of wrapping them.
        """
        super().__init__()
        models = kwargs.get("models")  # First model is always the "master model"
        if models is None or isinstance(models, bool):
            raise FINNUserError("ExtractSelectableWeights requires a 'models' kwarg")
        self.models = models
        self.share_identical_weights = bool(kwargs.get("share_identical_weights", True))

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Extract selectable weights and restructure model into a NodeContainer."""
        if len(self.models) < 2:
            return model, False

        dnn_nodes = [
            cast("DNNContainer", getCustomOp(node))
            for node in model.get_nodes_by_op_type("DNNContainer")
        ]
        dnn_nodes_and_bodies = [(op, op.body) for op in dnn_nodes]
        dnn_nodes_and_bodies = [
            (op, body) for op, body in dnn_nodes_and_bodies if body.graph.name in self.models
        ]
        dnn_node_bodies = [body for _, body in dnn_nodes_and_bodies]

        # We currently only support this when the graphs are identical in structure
        # and only differ in weights
        fm = dnn_node_bodies[0]
        for body in dnn_node_bodies[1:]:
            for node_idx, fm_node in enumerate(fm.graph.node):
                body_node = body.graph.node[node_idx]
                if fm_node.op_type != body_node.op_type:
                    raise FINNUserError(
                        f"The graphs differ in op_type for at least one node pair, "
                        f"cannot extract selectable weights: {fm_node.name} ({fm_node.op_type})"
                        f" vs {body_node.name} ({body_node.op_type})"
                    )
                body_op = getCustomOp(body_node)
                fm_op = getCustomOp(fm_node)
                for attr in fm_op.get_nodeattr_types().keys():
                    fm_attr = fm_op.get_nodeattr(attr)
                    body_attr = body_op.get_nodeattr(attr)
                    if fm_attr != body_attr:
                        raise FINNUserError(
                            f"The graphs differ in attribute {attr} for at least one node pair, "
                            f"cannot extract selectable weights: {fm_node.name} ({fm_attr})"
                            f" vs {body_node.name} ({body_attr})"
                        )

        # If we are here, the graphs are identical in structure and only differ in weights,
        # we can extract selectable weights
        ops = [
            "MVAU_hls",
            "MVAU_rtl",
            "Thresholding_rtl",
            "Thresholding_hls",
            "VVAU_hls",
            "VVAU_rtl",
        ]
        for node_idx, fm_node in enumerate(fm.graph.node):
            if fm_node.op_type in ops or fm_node.op_type.startswith("Elementwise"):
                num_bodies = len(dnn_node_bodies)
                if self.share_identical_weights and _same_parameters(
                    [body.graph.node[node_idx] for body in dnn_node_bodies], dnn_node_bodies
                ):
                    # all models use the same parameters here: one set suffices
                    log.info(f"{fm_node.name}: same parameters in all models, kept as a plain node")
                    continue

                # Build a minimal single-node GraphProto for each body's node at this index
                def _make_single_node_graph(
                    node: NodeProto, parent_model: ModelWrapper
                ) -> GraphProto:
                    """Build a GraphProto containing only this node, with its initializers."""
                    parent_initializer_map = {
                        init.name: init for init in parent_model.graph.initializer
                    }
                    node_initializers = [
                        parent_initializer_map[inp]
                        for inp in node.input
                        if inp != "" and inp in parent_initializer_map
                    ]
                    initializer_names = {init.name for init in node_initializers}
                    inputs = [
                        helper.make_tensor_value_info(
                            inp, TensorProto.FLOAT, parent_model.get_tensor_shape(inp) or [1]
                        )
                        for inp in node.input
                        if inp != "" and inp not in initializer_names
                    ]
                    outputs = [
                        helper.make_tensor_value_info(
                            out, TensorProto.FLOAT, parent_model.get_tensor_shape(out) or [1]
                        )
                        for out in node.output
                        if out != ""
                    ]
                    graph = helper.make_graph(
                        nodes=[node],
                        name=node.name,
                        inputs=inputs,
                        outputs=outputs,
                        initializer=node_initializers,
                    )
                    # Copy quantization annotations for all tensors (edges) of this node
                    relevant_tensors = {inp for inp in node.input if inp != ""} | {
                        out for out in node.output if out != ""
                    }
                    for annotation in parent_model.graph.quantization_annotation:
                        if annotation.tensor_name in relevant_tensors:
                            graph.quantization_annotation.append(annotation)
                    return graph

                body_graphs = [
                    _make_single_node_graph(
                        dnn_node_bodies[b_idx].graph.node[node_idx],
                        dnn_node_bodies[b_idx],
                    )
                    for b_idx in range(num_bodies)
                ]

                # Build the body_i keyword arguments for make_node
                body_kwargs = {f"body_{i}": body_graphs[i] for i in range(num_bodies)}

                initializer_names = {init.name for init in fm.model.graph.initializer}
                nc_inputs = [inp for inp in fm_node.input if inp not in initializer_names]

                node_container = helper.make_node(
                    "NodeContainer",
                    inputs=nc_inputs,
                    outputs=list(fm_node.output),
                    domain="finn.custom_op.fpgadataflow.rtl",
                    backend="fpgadataflow",
                    name="node_container_" + fm_node.name,
                    multi_dnn_type="selectable_weights",
                    bodies=num_bodies,
                    **body_kwargs,  # type: ignore[arg-type]
                )

                # Replace fm_node in the fm graph with the NodeContainer
                fm_node_index = list(fm.graph.node).index(fm_node)
                fm.graph.node.remove(fm_node)
                fm.graph.node.insert(fm_node_index, node_container)

        # Write the modified fm back into its DNNContainer's body attribute
        fm_dnn_op = dnn_nodes_and_bodies[0][0]
        fm_dnn_op.set_nodeattr("body", fm)

        # Remove all DNNContainer nodes that contributed bodies (all except the first/fm one)
        for op, _ in dnn_nodes_and_bodies[1:]:
            model.graph.node.remove(op.onnx_node)

        return model, False
