"""Genotype -> Brevitas network. The only module of this package that imports torch.

All layers are 2-D. A one-dimensional network (input ``(C, 1, L)``, see
:func:`finn.nas.space.shapes.is_one_d`) is built from the same layers with windows of height 1
(``QuantConv2d`` with a ``(1, k)`` kernel, ``(1, k)`` pooling), which is the form FINN's 1-D
sliding-window, padding and pooling operators consume without any additional build step.

Multi-bit weights and activations use Brevitas' default quantizers (per-tensor floating-point
scales from weight statistics resp. from runtime activation statistics that training learns),
so a candidate is quantized the way a hand-written Brevitas model is. One bit stays bipolar with
a constant scale, as in the BNN-PYNQ reference models, and the input quantizer is a fixed-point
format of the normalized input.

Two consequences of learned scales are handled here:

- The activation scales only exist after forward passes in train mode (Brevitas collects
  statistics then); see :func:`finn.nas.calibrate.calibrate`, which the evaluator runs before
  export. Without it every activation exports the degenerate initial scale ``1 / int_max``.
- The operands of a join (add, concat) have different scales, which FINN cannot reconcile in
  hardware. Every :class:`Branching` node therefore owns one quantizer (``join_bits`` of the
  genotype) that re-quantizes all its operands to a common grid before merging them, the
  pattern Brevitas' ``QuantEltwiseAdd`` traces to. That keeps FINN's verdict independent of
  the weights: all operands of a join share one scale initializer in the exported graph.
"""

from __future__ import annotations

import torch
from brevitas.core.bit_width import BitWidthImplType
from brevitas.core.quant import QuantType
from brevitas.core.restrict_val import FloatToIntImplType, RestrictValueType
from brevitas.core.scaling import ScalingImplType
from brevitas.core.zero_point import ZeroZeroPoint
from brevitas.inject import ExtendedInjector
from brevitas.nn import QuantConv2d, QuantIdentity, QuantLinear, QuantReLU, TruncAvgPool2d
from brevitas.quant import Int8WeightPerTensorFloat, Uint8ActPerTensorFloat
from brevitas.quant.solver import ActQuantSolver, WeightQuantSolver
from brevitas.quant_tensor import IntQuantTensor
from dataclasses import dataclass
from functools import reduce
from math import ceil, log2
from torch import nn
from typing import TYPE_CHECKING

from finn.nas.space.shapes import (
    Shape,
    aggregate,
    apply_terminal,
    infer_shapes,
    is_image,
    same_padding,
    window_2d,
)

if TYPE_CHECKING:
    from finn.nas.space.genotype import Genotype, Node


class _ConstQuant(ExtendedInjector):
    """Settings of the constant-scale quantizers (same as BNN-PYNQ's ``CommonQuant``)."""

    bit_width_impl_type = BitWidthImplType.CONST
    scaling_impl_type = ScalingImplType.CONST
    restrict_scaling_type = RestrictValueType.FP
    zero_point_impl = ZeroZeroPoint
    float_to_int_impl_type = FloatToIntImplType.ROUND
    scaling_per_output_channel = False
    narrow_range = True
    signed = True


class BinaryWeightQuant(_ConstQuant, WeightQuantSolver):
    """Bipolar (+-1) weight quantizer with constant scale 1, for 1-bit weights."""

    scaling_const = 1.0


class ConstActQuant(_ConstQuant, ActQuantSolver):
    """Constant-range activation quantizer, for the bipolar sign and the input quantizer."""

    min_val = -1.0
    max_val = 1.0


@dataclass(frozen=True, eq=False)
class IntFormat:
    """Integer format of a tensor that comes out of a multi-bit quantizer.

    The builder tracks it through the operations that keep a tensor on an integer grid
    (identity, max pooling, truncating average pooling, the joins) because a truncating average
    pooling needs it, see :class:`TruncAvgPool`. ``None`` stands for "not known to be integer".
    The scale is read from the quantizer that produced the grid (``source``), because it is a
    learned value that calibration and training change; ``factor`` accounts for the exact
    rescaling of a truncating pooling.
    """

    bits: int
    signed: bool
    #: Brevitas activation layer whose ``act_quant`` proxy holds the scale of the grid.
    source: nn.Module
    factor: float = 1.0

    def scale(self) -> torch.Tensor:
        """Return the current scale of the grid as a tensor."""
        return self.source.act_quant.scale() * self.factor


def input_quantizer(bits: int) -> tuple[nn.Module, IntFormat | None]:
    """Return the quantizer in front of the body and the format of its output.

    More than one bit: signed fixed point in [-1, 1) with a power-of-two scale (the Q1.7
    input format of BNN-PYNQ's CNV for 8 bits), so inputs are expected to be normalized to
    that range. One bit: the sign of the input.
    """
    if bits == 1:
        return _bipolar(), None
    scale = 2.0 ** (1 - bits)
    quantizer = QuantIdentity(
        act_quant=ConstActQuant,
        bit_width=bits,
        quant_type=QuantType.INT,
        min_val=-1.0,
        max_val=1.0 - scale,
        narrow_range=False,
        restrict_scaling_type=RestrictValueType.POWER_OF_TWO,
    )
    return quantizer, IntFormat(bits, True, quantizer)


def _bipolar() -> nn.Module:
    """Return a bipolar sign quantizer (values +-1)."""
    return QuantIdentity(act_quant=ConstActQuant, bit_width=1, quant_type=QuantType.BINARY)


def quant_activation(bits: int) -> tuple[nn.Module, IntFormat | None]:
    """Return a quantized activation and the format of its output.

    One bit is a bipolar sign activation. More bits are Brevitas' default unsigned quantized
    ReLU: a per-tensor scale initialized from the activation statistics of the first forward
    passes in train mode (see :mod:`finn.nas.calibrate`) and learned afterwards.
    """
    if bits == 1:
        return _bipolar(), None
    activation = QuantReLU(bit_width=bits)
    return activation, IntFormat(bits, False, activation)


def join_quantizer(bits: int, nonneg: bool = False) -> tuple[nn.Module, IntFormat | None]:
    """Return the quantizer a branching node applies to each of its operands.

    Brevitas' default activation quantizer (statistics-initialized, learned scale): unsigned
    when every operand is known to be non-negative (which also keeps a ``Quant`` behind a
    ``Relu`` exportable: the QONNX frontend rejects a signed one there), signed otherwise;
    the bipolar sign for 1 bit.
    """
    if bits == 1:
        return _bipolar(), None
    if nonneg:
        quantizer = QuantIdentity(act_quant=Uint8ActPerTensorFloat, bit_width=bits)
    else:
        quantizer = QuantIdentity(bit_width=bits)
    return quantizer, IntFormat(bits, not nonneg, quantizer)


def _terminal_nonneg(kind: str, bits: int | None, incoming: bool) -> bool:
    """Return whether the output of a terminal is known to be non-negative."""
    if kind in ("quant_act",):
        return bits is not None and bits > 1  # unsigned ReLU; 1 bit is bipolar
    if kind == "relu_float":
        return True
    if kind in ("identity", "maxpool", "avgpool", "flatten"):
        return incoming
    return False


class TruncAvgPool(nn.Module):
    """Average pooling of an integer tensor with an integer result of the same bit width.

    Hardware cannot divide by the window size, so FINN only maps Brevitas'
    ``TruncAvgPool2d``: sum the window, then drop the low-order bits. That layer needs the
    integer format of its input as a ``QuantTensor``; the format is known statically here, so
    it is attached locally instead of passing ``QuantTensor`` objects through the whole
    network (plain tensors keep add/concat and the non-Brevitas layers simple).
    """

    def __init__(self, kernel: int | tuple[int, int], fmt: IntFormat) -> None:
        """Create a pooling with stride = ``kernel`` for inputs of format ``fmt``."""
        super().__init__()
        self.fmt = fmt
        self.pool = TruncAvgPool2d(
            kernel_size=kernel,
            stride=kernel,
            bit_width=fmt.bits,
            float_to_int_impl_type="FLOOR",
            return_quant_tensor=False,
        )

    @property
    def out_format(self) -> IntFormat:
        """Format of the result: same bits, scale grown by 2**dropped_bits / window size.

        Mirrors Brevitas: the window sum of ``bits``-bit values needs
        ``ceil(log2((2**bits - 1) * window))`` bits, of which the top ``bits`` are kept.
        """
        kernel = self.pool.kernel_size
        window = kernel * kernel if isinstance(kernel, int) else kernel[0] * kernel[1]
        dropped = ceil(log2((2**self.fmt.bits - 1) * window)) - self.fmt.bits
        fmt = self.fmt
        return IntFormat(fmt.bits, fmt.signed, fmt.source, fmt.factor * 2.0**dropped / window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool ``x``, which must hold values of the format given at construction."""
        fmt = self.fmt
        quant_x = IntQuantTensor(x, fmt.scale(), 0.0, float(fmt.bits), fmt.signed, self.training)
        return self.pool(quant_x)


def _weight_quant(bits: int) -> dict[str, object]:
    """Return the weight quantizer keyword arguments for ``bits``-bit weights."""
    if bits == 1:
        return {
            "weight_quant": BinaryWeightQuant,
            "weight_bit_width": 1,
            "weight_quant_type": QuantType.BINARY,
        }
    return {"weight_quant": Int8WeightPerTensorFloat, "weight_bit_width": bits}


def _window(value: int, one_d: bool, neutral: int = 1) -> int | tuple[int, int]:
    """Return the window argument of a 2-D layer for the scalar gene ``value``.

    One-dimensional networks get the anisotropic pair ``(neutral, value)``, i.e. a window along
    the width only; 2-D networks keep the scalar (a square window).
    """
    return window_2d(value, one_d, neutral) if one_d else value


def _conv(node: Node, shape: Shape, one_d: bool = False) -> nn.Module:
    """Build a quantized convolution; input channels follow from the current shape.

    A one-dimensional network gets a ``(1, k)`` kernel on its ``(C, 1, L)`` feature map, which
    FINN maps with its 1-D sliding-window generator.
    """
    channels = shape[0]
    pad = same_padding(node["kernel"]) if node["padding"] == "same" else 0
    return QuantConv2d(
        in_channels=channels,
        out_channels=channels if node["depthwise"] else node["out_channels"],
        kernel_size=_window(node["kernel"], one_d),
        stride=_window(node["stride"], one_d),
        padding=_window(pad, one_d, 0),
        groups=channels if node["depthwise"] else 1,
        bias=False,
        **_weight_quant(node["weight_bits"]),
    )


def _linear(in_features: int, out_features: int, bits: int) -> nn.Module:
    """Build a quantized fully connected layer without bias."""
    return QuantLinear(in_features, out_features, bias=False, **_weight_quant(bits))


def _terminal(
    node: Node, shape: Shape, fmt: IntFormat | None, one_d: bool
) -> tuple[nn.Module, IntFormat | None]:
    """Build the module of a terminal applied to ``shape``; also return its output format.

    ``one_d``: the network is one-dimensional, windows only extend along the width.
    """
    kind = node["kind"]
    if kind == "quant_act":
        return quant_activation(node["bits"])
    if kind == "identity":
        return nn.Identity(), fmt
    if kind == "maxpool":
        return nn.MaxPool2d(_window(node["kernel"], one_d), _window(node["stride"], one_d)), fmt
    if kind == "avgpool":
        if fmt is None:
            return nn.AvgPool2d(_window(node["kernel"], one_d)), None
        pool = TruncAvgPool(_window(node["kernel"], one_d), fmt)
        return pool, pool.out_format
    if kind == "conv":
        return _conv(node, shape, one_d), None
    if kind == "linear":
        return _linear(shape[0], node["out_features"], node["weight_bits"]), None
    if kind == "relu_float":
        return nn.ReLU(), None
    if kind == "batchnorm":
        return (nn.BatchNorm2d(shape[0]) if is_image(shape) else nn.BatchNorm1d(shape[0])), None
    return nn.Flatten(1), None


class Branching(nn.Module):
    """Feed the input to all branches, re-quantize their outputs to one grid, merge them.

    The merged tensor is on the join grid, but its format is not tracked further: FINN's
    datatype inference for a truncating pooling cannot look through an ``Add`` or ``Concat``.
    """

    def __init__(
        self, branches: list[nn.Module], agg: str, join_bits: int, nonneg: bool = False
    ) -> None:
        """Store the branches, the aggregation (``"add"`` or ``"concat"``) and the join grid.

        ``nonneg``: every operand is known to be non-negative (unsigned join quantizer).
        """
        super().__init__()
        self.branches = nn.ModuleList(branches)
        self.agg = agg
        self.join_quant, self.join_format = join_quantizer(join_bits, nonneg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run all branches on ``x`` and aggregate along the channel/feature dimension."""
        outputs = [self.join_quant(branch(x)) for branch in self.branches]
        if self.agg == "concat":
            return torch.cat(outputs, dim=1)
        return reduce(torch.add, outputs)


def _module(
    node: Node, shape: Shape, fmt: IntFormat | None, nonneg: bool, one_d: bool
) -> tuple[nn.Module, Shape, IntFormat | None, bool]:
    """Build the module of a body node; return it with its output shape, integer format and
    whether its output is known to be non-negative."""
    kind = node["kind"]
    if kind == "sequential":
        layers = []
        for child in node["children"]:
            layer, shape, fmt, nonneg = _module(child, shape, fmt, nonneg, one_d)
            layers.append(layer)
        return nn.Sequential(*layers), shape, fmt, nonneg
    if kind == "branching":
        built = [_module(child, shape, fmt, nonneg, one_d) for child in node["children"]]
        out_shape = aggregate(node["agg"], [branch_out for _, branch_out, _, _ in built])
        all_nonneg = all(branch_nonneg for _, _, _, branch_nonneg in built)
        module = Branching([m for m, _, _, _ in built], node["agg"], node["join_bits"], all_nonneg)
        return module, out_shape, None, all_nonneg
    module, out_fmt = _terminal(node, shape, fmt, one_d)
    out_nonneg = _terminal_nonneg(kind, node.get("bits"), nonneg)
    return module, apply_terminal(node, shape, one_d)[0], out_fmt, out_nonneg


class GenotypeNet(nn.Module):
    """Input quantizer -> sampled body -> classification head, returning float logits."""

    def __init__(self, genotype: Genotype) -> None:
        """Build all layers; raises ``InvalidGenotypeError`` for an ill-formed genotype."""
        super().__init__()
        info = infer_shapes(genotype)
        head = genotype["head"]
        self.input_quant, fmt = input_quantizer(genotype["input_bits"])
        self.body, body_out, fmt, _ = _module(
            genotype["body"], info.input_shape, fmt, False, info.one_d
        )
        if not is_image(body_out) or head["kind"] == "flatten" or body_out[1:] == (1, 1):
            # Vectors need no reduction, and pooling a 1x1 map is the same as flattening it.
            self.reduce: nn.Module = nn.Flatten(1)
        elif fmt is None:
            self.reduce = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        else:
            self.reduce = nn.Sequential(TruncAvgPool(body_out[1:], fmt), nn.Flatten(1))
        self.classifier = _linear(info.head_features, genotype["num_classes"], head["weight_bits"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a ``(N, C, H, W)`` float batch to ``(N, num_classes)`` logits."""
        return self.classifier(self.reduce(self.body(self.input_quant(x))))


def to_module(genotype: Genotype) -> GenotypeNet:
    """Build the Brevitas network described by ``genotype`` (randomly initialized).

    The activation scales are not initialized yet: run :func:`finn.nas.calibrate.calibrate`
    (or train) before exporting or evaluating the network.
    """
    return GenotypeNet(genotype)


def is_scale_parameter(name: str) -> bool:
    """Return whether the parameter called ``name`` is a learned quantizer scale."""
    return "scaling_impl" in name


def weight_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return the parameters of ``model`` that are not quantizer scales."""
    return [p for name, p in model.named_parameters() if not is_scale_parameter(name)]
