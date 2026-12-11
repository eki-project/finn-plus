"""Hand-written seed architectures that lie inside the search space.

As in einspace, seeds give a search known-good starting points next to random samples. They
are ordinary genotypes built with the constructors of :mod:`finn.nas.space.genotype`. Seeds
belong to a task: :data:`SEEDS` are the CIFAR-10 ones, :data:`TASK_SEEDS` lists all of them.
"""

from __future__ import annotations

from finn.nas.space.genotype import (
    Genotype,
    Node,
    batchnorm,
    branching,
    conv,
    depthwise_conv,
    flatten,
    identity,
    linear,
    make_genotype,
    maxpool,
    quant_act,
    sequential,
)


def _block(layer: Node, act_bits: int) -> Node:
    """Return ``layer`` followed by batch normalization and a quantized activation."""
    return sequential(layer, batchnorm(), quant_act(act_bits))


def cnv_like(weight_bits: int = 2, act_bits: int = 2) -> Genotype:
    """Scaled-down BNN-PYNQ CNV: unpadded 3x3 conv blocks, max pooling, one hidden FC layer."""

    def conv_block(channels: int) -> Node:
        """Return a conv-batchnorm-activation block."""
        return _block(conv(channels, 3, padding="valid", weight_bits=weight_bits), act_bits)

    body = sequential(
        conv_block(16),
        conv_block(16),
        maxpool(2, 2),
        conv_block(32),
        conv_block(32),
        maxpool(2, 2),
        conv_block(64),
        conv_block(64),
        flatten(),
        _block(linear(64, weight_bits), act_bits),
    )
    return make_genotype(body, head_kind="flatten", head_weight_bits=weight_bits)


def mlp_like(weight_bits: int = 2, act_bits: int = 2) -> Genotype:
    """Fully connected network (TFC/SFC style): flatten, then three hidden layers."""
    body = sequential(
        flatten(),
        _block(linear(64, weight_bits), act_bits),
        _block(linear(64, weight_bits), act_bits),
        _block(linear(64, weight_bits), act_bits),
    )
    return make_genotype(body, head_kind="flatten", head_weight_bits=weight_bits)


def residual(weight_bits: int = 4, act_bits: int = 4) -> Genotype:
    """Stem, one residual block (identity skip + two conv blocks, add), pooling, flatten head.

    The fork sits directly behind a quantized activation and the residual branch ends in one;
    the join re-quantizes both operands with one bit more than the activations, so that the
    skip operand is not clipped.
    """
    body = sequential(
        _block(conv(16, 3, weight_bits=weight_bits), act_bits),
        branching(
            identity(),
            sequential(
                _block(conv(16, 3, weight_bits=weight_bits), act_bits),
                _block(conv(16, 3, weight_bits=weight_bits), act_bits),
            ),
            agg="add",
            join_bits=act_bits + 1,
        ),
        maxpool(2, 2),
    )
    return make_genotype(body, head_kind="flatten", head_weight_bits=weight_bits)


def depthwise_separable(weight_bits: int = 4, act_bits: int = 4) -> Genotype:
    """MobileNet-style: stem, strided depthwise + pointwise conv blocks, global pooling head."""

    def separable(channels: int) -> Node:
        """Return a strided depthwise block followed by a pointwise block."""
        return sequential(
            _block(depthwise_conv(3, stride=2, weight_bits=weight_bits), act_bits),
            _block(conv(channels, 1, weight_bits=weight_bits), act_bits),
        )

    body = sequential(
        _block(conv(16, 3, weight_bits=weight_bits), act_bits),
        separable(32),
        separable(64),
    )
    return make_genotype(body, head_kind="gap", head_weight_bits=weight_bits)


#: ``(C, 1, L)`` input and number of classes of RadioML 2018.01A (I/Q frames of 1024 samples).
RADIOML_INPUT_SHAPE = (2, 1, 1024)
RADIOML_NUM_CLASSES = 24


def vgg10_like(weight_bits: int = 4, act_bits: int = 4) -> Genotype:
    """FINN's RadioML VGG-10 as a one-dimensional network: 7 conv stages and 2 hidden FC layers.

    Every stage is a padded convolution of 64 filters with kernel 3, batch normalization, a
    quantized activation and a max pooling by 2, which takes the 1024 samples down to 8; then
    two fully connected blocks of 128 and the classifier (about 160k parameters at the default
    4-bit weights and activations). The body is one flat chain: 36 tree nodes, which fits the
    40-node budget of the RadioML space.
    """
    stages: list[Node] = []
    for _ in range(7):
        stages += [
            conv(64, 3, weight_bits=weight_bits),
            batchnorm(),
            quant_act(act_bits),
            maxpool(2, 2),
        ]
    dense: list[Node] = []
    for _ in range(2):
        dense += [linear(128, weight_bits), batchnorm(), quant_act(act_bits)]
    return make_genotype(
        sequential(*stages, flatten(), *dense),
        head_kind="flatten",
        head_weight_bits=weight_bits,
        input_shape=RADIOML_INPUT_SHAPE,
        num_classes=RADIOML_NUM_CLASSES,
    )


#: Seed constructors of the default (CIFAR-10) space by name; call without arguments for the
#: default variant.
SEEDS = {
    "cnv_like": cnv_like,
    "mlp_like": mlp_like,
    "residual": residual,
    "depthwise_separable": depthwise_separable,
}

#: Seed constructors of every task (``SpaceConfig.task``) by name.
TASK_SEEDS = {
    "cifar10": SEEDS,
    "radioml": {"vgg10_like": vgg10_like},
}


def seed_genotypes(task: str = "cifar10") -> dict[str, Genotype]:
    """Return the default variant of every seed architecture of ``task``."""
    if task not in TASK_SEEDS:
        raise ValueError(f"no seeds for task {task!r}, available: {sorted(TASK_SEEDS)}")
    return {name: make() for name, make in TASK_SEEDS[task].items()}
