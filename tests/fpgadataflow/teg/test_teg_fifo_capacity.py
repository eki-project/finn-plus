# Copyright (C) 2026, Paderborn University
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""The capacity of ``fifo.sv`` in XSI against the model every FIFO sizing oracle uses.

A FIFO of each storage tier (and of both sides of the tier thresholds and of a lo/hi address
space split) is filled against a stalled output, once from reset and once in mid-flow. The
number of items it takes must be ``finn.util.fifo_cost.geometry().capacity``, which is what
every FIFO sizing strategy evaluates for a depth (the simulations and the MILP directly, the
live sizing through the driver's mirror of the same rules). For block RAM and URAM this is
below ``DEPTH_ACTUAL`` (``geometry().depth_actual``), the bound the RTL sizes its occupancy
counter for.
"""

import pytest

from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import qonnx_make_model

from finn.analysis.fpgadataflow.teg.patterns import StallPattern
from finn.util.basic import getHWCustomOp
from finn.util.fifo_cost import geometry
from tests.fpgadataflow.teg.stall_injection import prepare_node_rtlsim, run_xsi

TEST_FPGA_PART = "xczu28dr-ffvg1517-2-e"
TARGET_CLK_NS = 10.0

pytestmark = [
    pytest.mark.fpgadataflow,
    pytest.mark.fifo_model,
    pytest.mark.vivado,
    pytest.mark.slow,
]


def make_fifo_model(depth: int, elems: int, n_tokens: int) -> ModelWrapper:
    """Single ``StreamingFIFO`` (RTL, ``ram_style = auto``) of ``elems`` UINT4 elements."""
    shape = [1, n_tokens, elems]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, shape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, shape)
    node = helper.make_node(
        "StreamingFIFO",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        depth=depth,
        folded_shape=shape,
        normal_shape=shape,
        dataType="UINT4",
        ram_style="auto",
        preferred_impl_style="rtl",
    )
    graph = helper.make_graph(nodes=[node], name="fifo_graph", inputs=[inp], outputs=[outp])
    model = ModelWrapper(qonnx_make_model(graph, producer_name="teg-fifo"))
    model.set_tensor_datatype("inp", DataType["UINT4"])
    model.set_tensor_datatype("outp", DataType["UINT4"])
    return model


CONFIGS = [
    # (depth, UINT4 elements per word)
    (2, 1),  # shift-register floor: five items
    (40, 2),  # shift register
    (200, 2),  # LUTRAM
    (258, 6),  # first block RAM depth
    (513, 6),  # top of the 512-row plateau
    (600, 6),  # lo/hi address space split (512 + 128 rows)
    (2028, 4),  # last block RAM depth
    (2029, 4),  # first URAM depth
    (4096, 16),  # URAM
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"depth{c[0]}_w{c[1] * 4}")
def test_fifo_holding_capacity(cfg: tuple[int, int]) -> None:
    """``fifo.sv`` holds exactly ``geometry().capacity`` items while its output is stalled."""
    depth, elems = cfg
    n_tokens = 2 * depth + 4200
    model = prepare_node_rtlsim(
        make_fifo_model(depth, elems, n_tokens), TEST_FPGA_PART, TARGET_CLK_NS
    )
    inst = getHWCustomOp(model.graph.node[0])
    geom = geometry(depth, inst.get_instream_width_padded(), "auto")
    assert geom.style == inst.resolve_ram_style()
    held = {}
    for name, start in (("from_reset", 0), ("mid_flow", 30)):
        stall = geom.depth_actual + 80
        trace = run_xsi(
            model,
            1,
            StallPattern.none(),
            StallPattern.single_stall(start, stall),
            cycle_limit=start + stall + 4 * n_tokens + 1000,
        )
        t_in, t_out = trace.relative()
        end = start + stall
        held[name] = sum(t < end for t in t_in["in0"]) - sum(t < end for t in t_out["out0"])
    print(f"\ndepth {depth} {geom.style}: DEPTH_ACTUAL {geom.depth_actual}, held {held}")
    assert held == {"from_reset": geom.capacity, "mid_flow": geom.capacity}
    slack = {"block": 1, "ultra": geom.pipe_depth}.get(geom.style, 0)
    assert geom.depth_actual - geom.capacity == slack
