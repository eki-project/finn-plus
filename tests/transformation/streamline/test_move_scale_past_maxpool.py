# Copyright (c) 2026, Paderborn University
# SPDX-License-Identifier: BSD-3-Clause

"""Moving a channelwise scale/bias past a max pool, in both NCHW and NHWC layouts.

Background
----------
A max pool commutes with a per-channel affine transform::

    max(a*x + b) == a*max(x) + b        for a >= 0, b constant within the channel

FINN relies on that to push quantiser scales downstream until a MultiThreshold can
absorb them, which is what leaves the pool input as an *integer* tensor. ``InferPool``
skips any pool whose input is not integer, so if the scale/bias get stuck the pools are
never mapped to hardware and the build fails late with
"Unsupported/unmapped layer(s) ... MaxPool_0".

This was previously only exercised for scalar scales (an untrained export has effectively
per-tensor quantiser scales). A *trained* network has genuinely per-channel scales, and
in NHWC layout, which neither mover handled.
"""

import pytest

import numpy as np
import onnx.helper as oh
from onnx import TensorProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import qonnx_make_model

import finn.core.onnx_exec as oxe
from finn.transformation.streamline.reorder import MoveAddPastMaxPool, MoveMulPastMaxPool


def make_model(
    layout: str,
    op_type: str,
    param: np.ndarray,
    kernel: int = 2,
    stride: int = 2,
) -> ModelWrapper:
    """One Mul-or-Add followed by a max pool, in the requested layout."""
    n, c, h, w = 1, 4, 8, 8
    if layout == "NCHW":
        ishape = [n, c, h, w]
        oshape = [n, c, h // stride, w // stride]
        pool_op = "MaxPool"
        domain = ""
    else:
        ishape = [n, h, w, c]
        oshape = [n, h // stride, w // stride, c]
        pool_op = "MaxPoolNHWC"
        domain = "qonnx.custom_op.general"

    inp = oh.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    mid = oh.make_tensor_value_info("mid", TensorProto.FLOAT, ishape)
    outp = oh.make_tensor_value_info("outp", TensorProto.FLOAT, oshape)

    lin = oh.make_node(op_type, ["inp", "param"], ["mid"])
    pool = oh.make_node(
        pool_op,
        ["mid"],
        ["outp"],
        domain=domain,
        kernel_shape=[kernel, kernel],
        strides=[stride, stride],
        pads=[0, 0, 0, 0],
    )
    graph = oh.make_graph([lin, pool], "g", [inp], [outp], value_info=[mid])
    model = ModelWrapper(qonnx_make_model(graph))
    model.set_initializer("param", param)
    return model.transform(InferShapes())


def pool_index(model: ModelWrapper) -> int:
    """Position of the (only) pooling node in the graph's node list."""
    return next(
        i for i, n in enumerate(model.graph.node) if n.op_type in ("MaxPool", "MaxPoolNHWC")
    )


def lin_index(model: ModelWrapper) -> int:
    """Position of the (only) Mul/Add node in the graph's node list."""
    return next(i for i, n in enumerate(model.graph.node) if n.op_type in ("Mul", "Add"))


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("op_type", ["Mul", "Add"])
@pytest.mark.parametrize("channelwise", [False, True])
@pytest.mark.streamline
def test_move_scale_past_maxpool(layout: str, op_type: str, channelwise: bool) -> None:
    """The op moves after the pool, and the numerical result is unchanged."""
    c = 4
    if channelwise:
        vals = np.arange(1, c + 1).astype(np.float32)
        shape = (1, c, 1, 1) if layout == "NCHW" else (1, 1, 1, c)
        param = vals.reshape(shape)
    else:
        param = np.asarray([2.0], dtype=np.float32)

    model = make_model(layout, op_type, param)
    assert lin_index(model) < pool_index(model), "precondition: op is before the pool"

    rng = np.random.default_rng(0)
    x = rng.standard_normal(model.get_tensor_shape("inp")).astype(np.float32)
    before = oxe.execute_onnx(model, {"inp": x})["outp"]

    transform = MoveMulPastMaxPool() if op_type == "Mul" else MoveAddPastMaxPool()
    model = model.transform(transform)

    msg = f"{op_type} was not moved past the {layout} max pool (channelwise={channelwise})"
    assert pool_index(model) < lin_index(model), msg
    after = oxe.execute_onnx(model, {"inp": x})["outp"]
    assert np.allclose(before, after, atol=1e-5), "moving the op changed the result"


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.streamline
def test_negative_mul_is_not_moved(layout: str) -> None:
    """A negative scale must NOT move: it turns the max into a min.

    Add has no such restriction, which is why only the Mul mover checks the sign.
    """
    c = 4
    shape = (1, c, 1, 1) if layout == "NCHW" else (1, 1, 1, c)
    param = np.asarray([1.0, -1.0, 2.0, 3.0], dtype=np.float32).reshape(shape)

    model = make_model(layout, "Mul", param)
    before_order = [n.op_type for n in model.graph.node]
    model = model.transform(MoveMulPastMaxPool())
    assert [
        n.op_type for n in model.graph.node
    ] == before_order, "a Mul with a negative factor must not be moved past a max pool"


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.streamline
def test_negative_add_is_moved(layout: str) -> None:
    """A negative bias MUST still move: max(x + b) == max(x) + b for any sign of b.

    This is the asymmetry with MoveMulPastMaxPool, which has to reject negative scales
    because they turn a max into a min. Mirroring that check in MoveAddPastMaxPool would
    be wrong, and would silently stop the bias moving for any network whose BatchNorm
    leaves a negative offset in front of a pool - which is the common case.
    """
    c = 4
    shape = (1, c, 1, 1) if layout == "NCHW" else (1, 1, 1, c)
    param = np.asarray([-1.0, -2.5, 0.5, -0.25], dtype=np.float32).reshape(shape)

    model = make_model(layout, "Add", param)
    assert lin_index(model) < pool_index(model), "precondition: op is before the pool"

    rng = np.random.default_rng(0)
    x = rng.standard_normal(model.get_tensor_shape("inp")).astype(np.float32)
    before = oxe.execute_onnx(model, {"inp": x})["outp"]

    model = model.transform(MoveAddPastMaxPool())

    assert pool_index(model) < lin_index(
        model
    ), f"a negative Add must still be moved past the {layout} max pool"
    after = oxe.execute_onnx(model, {"inp": x})["outp"]
    assert np.allclose(before, after, atol=1e-5), "moving the op changed the result"
