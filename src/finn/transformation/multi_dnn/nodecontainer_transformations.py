# ruff: noqa: SLF001  (DataflowBuildConfig._resolve_* are private by name only)

"""Transformations for generating and naming NodeContainer stitched IP blocks."""

from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.util.basic import qonnx_make_model
from typing import TYPE_CHECKING, cast

from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.qonnx.give_unique_node_names_recursive import GiveUniqueNodeNamesRecursive
from finn.util.exception import FINNInternalError

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.rtl.nodecontainer import NodeContainer


def _require_metadata_prop(model: ModelWrapper, key: str) -> str:
    """Return a required metadata prop, raising if it was not set."""
    value = model.get_metadata_prop(key)
    if value is None:
        raise FINNInternalError(f"Model is missing required metadata prop {key!r}")
    return value


class GenerateNodeContainerStitched(Transformation):
    """Generate stitched HLS/RTL IP for each NodeContainer in the model."""

    def __init__(self, cfg: DataflowBuildConfig) -> None:
        """Initialize with the DataflowBuildConfig used for IP generation."""
        self.cfg = cfg
        super().__init__()

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Generate stitched IP for selectable-weights and PR NodeContainer nodes."""
        for node in model.graph.node:
            if node.op_type == "NodeContainer":
                node_inst = cast("NodeContainer", getCustomOp(node))
                if node_inst.get_nodeattr("multi_dnn_type") == "selectable_weights":
                    inshape = list(node_inst.get_folded_input_shape())
                    oshape = list(node_inst.get_folded_output_shape())
                    inp = helper.make_tensor_value_info(node.input[0], TensorProto.FLOAT, inshape)
                    out = helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT, oshape)
                    graph = helper.make_graph([node], node.name, [inp], [out])
                    node_model = ModelWrapper(qonnx_make_model(graph))
                    node_model = node_model.transform(
                        PrepareIP(self.cfg._resolve_fpga_part(), self.cfg._resolve_hls_clk_period())
                    )
                    node_model = node_model.transform(HLSSynthIP(self.cfg._resolve_fpga_part()))
                    node_model = node_model.transform(
                        CreateStitchedIP(
                            self.cfg._resolve_fpga_part(),
                            self.cfg.synth_clk_period_ns,
                            ip_name=node.name,
                            run_synth=False,
                            nodecontainer=True,
                        )
                    )
                    inner_node_inst = getCustomOp(node_model.graph.node[0])
                    vivado_stitch_proj_dir = _require_metadata_prop(
                        node_model, "vivado_stitch_proj"
                    )
                    wrapper_filename = _require_metadata_prop(node_model, "wrapper_filename")
                    block_vlnv = _require_metadata_prop(node_model, "vivado_stitch_vlnv")
                    node_inst.set_nodeattr("ipgen_path", wrapper_filename)
                    node_inst.set_nodeattr("ip_path", vivado_stitch_proj_dir + "/ip")
                    node_inst.set_nodeattr("gen_top_module", f"{node.name}_wrapper")
                    node_inst.set_nodeattr("ip_vlnv", block_vlnv)
                    node_inst.set_nodeattr(
                        "code_gen_dir_ipgen", inner_node_inst.get_nodeattr("code_gen_dir_ipgen")
                    )
                elif node_inst.get_nodeattr("multi_dnn_type") == "partial_reconfiguration":
                    # Local import to avoid a circular import: build_dataflow_steps
                    # imports GenerateNodeContainerStitched from this module.
                    from finn.builder.build_dataflow_steps import step_set_fifo_depths

                    bodies = cast("int", node_inst.get_nodeattr("bodies"))
                    for body_idx in range(bodies):
                        body_attr = f"body_{body_idx}"
                        node_model = cast("ModelWrapper", node_inst.get_nodeattr(body_attr))
                        # Prefix the body's node names before any IP is generated (the FIFO
                        # sizing below already generates the IPs of the body's nodes, under
                        # the same prefix, see BuildSimulation's node_name_prefix). The IPs of
                        # all bodies end up in one Vivado project, where IPs named alike
                        # (e.g. MVAU_hls_0 in every body) collide: Vivado keeps one of them,
                        # so every RM got the same HLS IP and with it the same weights.
                        # step_set_fifo_depths renames with the same prefix after inserting
                        # FIFOs, which leaves these names unchanged.
                        node_model = node_model.transform(
                            GiveUniqueNodeNamesRecursive(prefix=f"{node.name}_{body_attr}")
                        )
                        # Give each PR body the same FIFO treatment as the top-level flow.
                        # GiveUniqueNodeNamesRecursive (used inside step_set_fifo_depths)
                        # already inserts a "_" between prefix and node name, so the prefix
                        # must not end with one: a trailing "_" yields names containing "__",
                        # which Vivado rejects as illegal BD cell names.
                        node_model = step_set_fifo_depths(
                            node_model,
                            self.cfg,
                            parent_node=f"{node.name}_{body_attr}",
                        )
                        node_model = node_model.transform(
                            PrepareIP(
                                self.cfg._resolve_fpga_part(),
                                self.cfg._resolve_hls_clk_period(),
                            )
                        )
                        node_model = node_model.transform(HLSSynthIP(self.cfg._resolve_fpga_part()))
                        node_model = node_model.transform(
                            CreateStitchedIP(
                                self.cfg._resolve_fpga_part(),
                                self.cfg.synth_clk_period_ns,
                                ip_name=f"{node.name}_{body_idx}",
                                run_synth=False,
                                nodecontainer=True,
                            )
                        )
                        node_inst.set_nodeattr(body_attr, node_model)
                        # Set Nodecontainer attributes for stitiched IP generation
                        if body_idx == 0:
                            vivado_stitch_proj_dir = _require_metadata_prop(
                                node_model, "vivado_stitch_proj"
                            )
                            wrapper_filename = _require_metadata_prop(
                                node_model, "wrapper_filename"
                            )
                            block_vlnv = _require_metadata_prop(node_model, "vivado_stitch_vlnv")
                            node_inst.set_nodeattr("ipgen_path", wrapper_filename)
                            node_inst.set_nodeattr("ip_path", vivado_stitch_proj_dir + "/ip")
                            node_inst.set_nodeattr("gen_top_module", f"{node.name}_wrapper")
                            node_inst.set_nodeattr("ip_vlnv", block_vlnv)
                            node_inst.set_nodeattr("code_gen_dir_ipgen", vivado_stitch_proj_dir)
        return (model, False)


class NameNodeContainerNodes(Transformation):
    """Assign unique names to nodes inside partial-reconfiguration NodeContainer bodies."""

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Rename all nodes inside PR NodeContainer bodies with unique prefixed names."""
        for node in model.graph.node:
            if node.op_type != "NodeContainer":
                continue
            node_inst = cast("NodeContainer", getCustomOp(node))
            if node_inst.get_nodeattr("multi_dnn_type") == "partial_reconfiguration":
                bodies = cast("int", node_inst.get_nodeattr("bodies"))
                for body_idx in range(bodies):
                    body_attr = f"body_{body_idx}"
                    body_model = cast("ModelWrapper", node_inst.get_nodeattr(body_attr))
                    prefix = f"{node.name}_body_{body_idx}_"

                    optype_count = {}
                    for n in body_model.graph.node:
                        if n.op_type not in optype_count:
                            optype_count[n.op_type] = 0
                        if not n.name.startswith(prefix):
                            n.name = f"{prefix}{n.op_type}_{optype_count[n.op_type]}"
                        optype_count[n.op_type] += 1

                    node_inst.set_nodeattr(body_attr, body_model)
        return (model, False)
