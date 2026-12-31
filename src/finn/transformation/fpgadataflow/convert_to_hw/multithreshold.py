import numpy as np

from qonnx.core.datatype import BaseDataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp


class InferMultiThreshold(Transformation):
    """Converts MultiThreshold operator to the corresponding HWCustomOp."""

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Apply the transform to convert MultiThreshold operation hardware."""

        # Get the model graph out of the model wrapper object
        graph = model.graph
        # Keep track of whether the graph has been modified
        graph_modified = False

        # Transplant each MultiThreshold operator into the custom domain
        for index, node in enumerate(graph.node):
            if node.op_type == "MultiThreshold":
                # Skip already converted nodes
                if node.domain == "finn.custom_op.fpgadataflow":
                    continue

                # There must be a constant thresholds tensor as the second input
                if (thresholds := model.get_initializer(node.input[1])) is None:
                    continue

                # Transplant this operator into our FINN domain
                node.domain = "finn.custom_op.fpgadataflow"  # noqa: Duplicate
                # Now we can get the CustomOp wrapper instance providing easier
                # attribute access
                inst: HWCustomOp = getCustomOp(node)
                # Set the backend attribute to mark this an operation supported
                # to be implemented on an FPGA by FINN
                inst.set_nodeattr("backend", "fpgadataflow")

                # There can be optional steps weights as the second input
                if len(node.input) < 3:
                    # Explicitly generate monotonic unit step weights
                    weights = np.ones_like(thresholds)
                    # Insert a new parameter tensor with the monotonic unit step
                    # weights as initializer
                    node.input[:] = [*node.input, f"{node.name}_weights"]
                    # Set the initializer value
                    model.set_initializer(f"{node.name}_weights", weights)

                # There must be a constant weights tensor as the third input
                if (weights := model.get_initializer(node.input[2])) is None:
                    continue

                # Ensure we have a non-empty shape to work with...
                if thresholds.shape is None or len(thresholds.shape) < 1:
                    # Turn into numpy array and unsqueeze a single axis
                    thresholds = np.reshape(np.asarray(thresholds), (-1,))
                    # Update the ONNX initializer
                    model.set_initializer(node.input[1], thresholds)

                if weights.shape is None or len(weights.shape) < 1:
                    # Turn into numpy array and unsqueeze a single axis
                    weights = np.reshape(np.asarray(weights), (-1,))
                    # Update the ONNX initializer
                    model.set_initializer(node.input[2], weights)

                # Number of thresholds
                N = thresholds.shape[-1]

                # Broadcasting of weights along the threshold axis must be made
                # explicit
                if len(weights.shape) < 1 or weights.shape[-1] != N:
                    # Broadcast the numpy array
                    weights = np.broadcast_to(weights, (*weights.shape[:-1], N))
                    # Update the ONNX initializer
                    model.set_initializer(node.input[2], weights)

                if len(thresholds.shape) < 2:
                    # Unsqueeze leading channel dimension
                    thresholds = thresholds.reshape((1, -1))
                    # Update the ONNX initializer
                    model.set_initializer(node.input[1], thresholds)

                if len(weights.shape) < 2:
                    # Unsqueeze leading channel dimension
                    weights = weights.reshape((1, -1))
                    # Update the ONNX initializer
                    model.set_initializer(node.input[2], weights)

                # Collect node attributes required by the FINN HWCustomOp
                attrs = {
                    # Shape, type and number of the thresholds parameters
                    "threshold_shape": list(thresholds.shape[:-1]),
                    "threshold_type": model.get_tensor_datatype(node.input[1]),
                    "N": thresholds.shape[-1],

                    # Shape and type of the weights parameters
                    "weights_shape": list(weights.shape[:-1]),
                    "weights_type": model.get_tensor_datatype(node.input[2]),

                    # Shape and type of the input and output tensor
                    "input_shape": model.get_tensor_shape(node.input[0]),
                    "input_type": model.get_tensor_datatype(node.input[0]),
                    "output_type": model.get_tensor_datatype(node.output[0]),
                }

                # Convert all QONNX DataType instances to the string
                # representation of the datatype name
                for key, value in attrs.items():
                    if isinstance(value, BaseDataType):
                        attrs[key] = value.name

                # Annotate the HWCustomOp instance with the collected attributes
                for key, value in attrs.items():
                    inst.set_nodeattr(key, value)

                # Consider the graph to be modified after transplanting the node
                graph_modified = True

        # Re-do shape and data type annotations after potential changes to the
        # model graph
        model = model.transform(InferShapes())
        model = model.transform(InferDataTypes())

        # Return the transformed model and indicate whether the graph actually
        # has been transformed
        return model, graph_modified
