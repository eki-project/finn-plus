# Grammar-based search space for FINN-aware NAS

`finn.nas.space` is an einspace-style search space ("Searching for Neural Architectures from
Fundamental Operations", Ericsson et al., NeurIPS 2024): architectures are sampled from a
recursive probabilistic context-free grammar whose terminals are the layers FINN can in
principle map. The space is deliberately *not* restricted to what FINN accepts; learning
FINN's constraints from the oracle's feedback is the job of the search algorithm. Sampling,
validation and variation are pure Python (no torch); only `build.py` imports torch/Brevitas.

```python
import random
from finn.nas.space import SearchSpace, SpaceConfig, describe, genotype_hash
from finn.nas.space.build import to_module          # torch + brevitas
from finn.nas import FinnOracle, OracleConfig

space = SearchSpace(SpaceConfig())                  # CIFAR-10, <= 2 M parameters
rng = random.Random(0)
parent = space.sample(rng)
child = space.mutate(parent, rng)
sibling_a, sibling_b = space.crossover(parent, child, rng)
print(describe(child))
result = FinnOracle(OracleConfig(fpga_part="xc7z020clg400-1")).evaluate(
    to_module(child), input_shape=(1, 3, 32, 32)
)
```

## Grammar

```
body       -> sequential                                  (the root is always a chain)
module     -> sequential | branching | terminal           module_weights
sequential -> module module [module [module]]             sequential_lengths
branching  -> (module, module [, module]; add | concat)   branch_counts, agg_weights
terminal   -> conv | linear | quant_act | relu_float | batchnorm
            | maxpool | avgpool | flatten | identity      terminal_weights
```

Hyperparameters of the terminals are drawn uniformly from the choice lists of the config
(`SpaceConfig.choices(kind)`). Defaults:

| terminal | hyperparameters | applicable |
|---|---|---|
| `conv` | kernel {1,3,5}, stride {1,2}, padding {same, valid}, out_channels {8..128} or depthwise (p = 0.25), weight_bits {1,2,3,4,8}; no bias; in_channels follow from the input | image mode, kernel fits |
| `linear` | out_features {16..512}, weight_bits | vector mode |
| `quant_act` | bits {1,2,3,4,8}: 1 = bipolar sign, else unsigned quantized ReLU | always |
| `relu_float` | - (plain `nn.ReLU`; FINN maps it almost nowhere, the search should learn that) | always |
| `batchnorm` | - (2d / 1d by mode) | always |
| `maxpool` | kernel {2,3}, stride {1,2} | image mode, kernel fits |
| `avgpool` | kernel {2,3}, stride = kernel | image mode, kernel fits |
| `flatten` | - | image mode |
| `identity` | - (as a branch: skip connection) | always |

The same grammar describes one-dimensional networks, see
[One-dimensional tasks](#one-dimensional-tasks-sequences).

Aggregations: `add` needs equal branch shapes, `concat` needs equal mode and equal H, W
(channels resp. features are concatenated). Around the body sit a fixed input quantizer
(`input_bits`) and a classification head (`head.kind` in {gap, flatten}, `head.weight_bits`):
global average pooling if the body ends in image mode and the kind is `gap`, otherwise a
flatten, then a quantized linear layer to `num_classes` returning float logits. Both head
genes and `input_bits` are part of the genotype.

The only rules in the sampler and the variation operators are the ones that make a network
well-formed in PyTorch (kernel/pool fits the current spatial size, equal shapes for `add`,
linear only in vector mode, flatten only in image mode, spatial size >= 1) and the budgets of
the config (`max_depth`, `max_nodes`, `max_params`). Nothing filters by divisibility,
bit-width combinations, layer order or anything else FINN cares about.

## One-dimensional tasks (sequences)

A sequence of length `L` with `C` channels is an image of one row: `input_shape = (C, 1, L)`
(RadioML: `(2, 1, 1024)`, I and Q as channels). A network whose input has height 1 and a
width above 1 is one-dimensional (`shapes.is_one_d`); nothing else marks the mode, and the
genotype format is the same: `kernel`, `stride` and the pooling genes stay scalars. In a
one-dimensional network

- a convolution has the kernel `(1, k)`, the stride `(1, s)` and pads along the width only
  (`same` = `(k - 1) // 2` per side), with `k * C_in * C_out` weights (`k * C` if depthwise);
- max and average pooling use the window `(1, k)` (stride `(1, s)` resp. `(1, k)`);
- "fits" refers to the length only: an unpadded kernel of 9 needs nine samples;
- everything else (linear, activations, batch norm, flatten, identity, joins, the head) is
  unchanged; shapes stay `(C, 1, L)` until a flatten.

The mode is a property of the network's input, not of the current feature map: a 2-D network
that has shrunk to a single row or pixel keeps its square windows, so the default space is
unaffected. `build.py` keeps using the 2-D layers (`QuantConv2d` with a `(1, k)` kernel,
`MaxPool2d((1, k))`, `TruncAvgPool2d((1, k))`), not `QuantConv1d`: that is the form FINN's
1-D sliding-window generator, padding and pooling operators consume directly, so the oracle's
step list is the same as for images (a `QuantConv1d` export would need the custom `conv1d`
build steps of FINN's VGG-10 flow).

What the oracle says about sequences (part `xczu28dr-ffvg1517-2-e`, 5 ns, `StreamlinePlus`):

- Orientation: `(C, 1, L)` with `(1, k)` windows and `(C, L, 1)` with `(k, 1)` windows map to
  the same hardware with identical estimates; the space uses the former.
- Mapped: convolutions of every kernel, stride and padding of the RadioML lists
  (`FMPadding_rtl` + `ConvolutionInputGenerator_rtl` + `MVAU`), depthwise convolutions
  (`VVAU`), max pooling with stride <= kernel including overlapping windows
  (`ConvolutionInputGenerator_rtl` + `Pool_hls`), add and concat joins.
- Not mapped: **average pooling of a sequence**. FINN's conversion of the truncating average
  pooling (`AvgPoolAndTruncToQuantAvgPool`) only accepts square kernels, so an `avgpool`
  terminal and the `gap` head (one `(1, L)` window) fail in `step_qonnx_to_finn`
  (`FRONTEND_FAILED`). Also a max pooling whose stride exceeds its kernel stays an unconverted
  `MaxPoolNHWC` (`UNMAPPED_LAYER`).

The RadioML space (`ci/nas/radioml.json`) therefore removes what cannot map on a sequence at
all (`terminal_weights.avgpool = 0`, `head_kinds = ["flatten"]`; in the unrestricted grammar
37 % of the samples have a global pooling head and 42 % an `avgpool` terminal) and otherwise
only changes choice lists: conv kernels {1,3,5,7,9}, conv strides {1,2}, out channels
{16,32,64,128}, max pooling kernels {2,4} with strides {1,2,4}, linear features {32..256},
`max_params = 1e6`, `max_nodes = 40`, 24 classes. Builder and shape inference support average
pooling and the `gap` head on sequences all the same (they train); the choice is the config's.

## Genotype

Plain JSON data; no derived information (shapes, input channels, parameter counts) is stored.

```json
{"version": 1, "input_shape": [3, 32, 32], "num_classes": 10, "input_bits": 8,
 "body": {"kind": "sequential", "children": [
     {"kind": "conv", "kernel": 3, "stride": 1, "padding": "same", "depthwise": false,
      "out_channels": 16, "weight_bits": 4},
     {"kind": "batchnorm"}, {"kind": "quant_act", "bits": 4},
     {"kind": "branching", "agg": "add", "children": [{"kind": "identity"}, {"...": "..."}]}]},
 "head": {"kind": "flatten", "weight_bits": 4}}
```

- Node kinds: `sequential` (`children`), `branching` (`agg`, `children`) and the terminals
  with exactly their hyperparameters as fields (a depthwise conv has no `out_channels`).
  Exact field sets keep the canonical form of a network unique.
- `canonical_json(g)` (sorted keys, no whitespace) and `genotype_hash(g)` (sha256 hex) are
  stable across processes; `json.loads(json.dumps(g)) == g`.
- Nodes are addressed by *paths*, tuples of child indices from the body root `()`.
- `infer_shapes(g)` / `validate(g)` compute in/out shape, parameter count and subtree size of
  every node analytically and raise `InvalidGenotypeError` (with the node path and reason)
  for ill-formed genotypes. `validate(g, config)` additionally checks membership in the space
  (task, budgets, every value in its choice list). Shapes are `(C, H, W)` in image mode
  (`(C, 1, L)` for sequences) and `(F,)` in vector mode.
- `count_params(g)` counts conv/linear weights (no biases), the scale and shift of batch
  normalization and the head's weights, not the learned quantizer scales (one scalar each).
  It equals `sum(p.numel() for p in build.weight_parameters(to_module(g)))`.
- `describe(g)` renders one indented line per node with its output shape, for logs (a
  one-dimensional network is marked on the input line).
- Head kind after a body that ends in vector mode is a neutral gene (two genotypes that only
  differ in it build the same network but have different hashes).

## Sampling and variation (`SearchSpace`)

`sample(rng)` recurses through the grammar like einspace: the current shape and the remaining
node/parameter budget are carried down, only applicable productions are offered (a terminal is
offered when at least one hyperparameter setting is applicable; dense/depthwise conv variants
are enumerated and weighted so that each choice list stays uniform), a production that dead-ends
is removed and another one is drawn (backtracking), and the whole body is restarted if the
network with its head exceeds a budget. Later branches of a `branching` node are rejection-
sampled (`branch_match_attempts`) until they can be aggregated with the first branch; an
identity branch is a legal result. `SamplingError` is raised only after `max_sample_attempts`
restarts. All randomness comes from the `random.Random` argument.

`mutate(g, rng)` either resamples a random subtree for the same input shape (einspace's
mutation; the replacement may use the budget the old subtree had) or changes one
hyperparameter of a random terminal or of the wrapper (`input_bits`, head genes), with
probability `subtree_mutation_prob`. `crossover(a, b, rng)` swaps a random subtree of `a` with
a random subtree of `b` and returns both children. Both re-validate the whole genotype against
the config and retry up to `max_variation_attempts` times; mutation returns a copy of the
parent if nothing else validates, crossover falls back to mutating both parents. Inputs are
never modified.

## Module construction (`build.py`)

`to_module(g)` returns a `GenotypeNet` mapping an `(N, C, H, W)` float batch to
`(N, num_classes)` logits. Multi-bit layers use Brevitas' default quantizers, so a candidate
is quantized like a hand-written Brevitas model; one bit is bipolar as in BNN-PYNQ:

- Weights: `Int8WeightPerTensorFloat` at the genotype's bit width (narrow-range integers, a
  per-tensor scale from the weight statistics, recomputed in every forward pass); binary
  (bipolar, constant scale 1) at 1 bit. PyTorch's default initialization.
- Input quantizer: signed fixed point in [-1, 1) with scale `2**-(bits-1)` (Q1.7 for 8 bits);
  inputs are expected normalized to that range. 1 bit: sign.
- Activations: 1 bit is a bipolar sign; otherwise Brevitas' default unsigned quantized ReLU
  (`Uint8ActPerTensorFloat` at the genotype's bit width): a per-tensor scale that is
  initialized from the activation statistics of the first forward passes in train mode and
  learned afterwards. **A freshly built network has no activation scales yet**: every
  activation exports the degenerate initial scale `1 / int_max` until the network has run in
  train mode. `finn.nas.calibrate.calibrate` does that with a few forward passes under
  `no_grad` (the evaluator runs it before export; one real batch is already within a few
  percent of the converged statistics).
- Joins: the operands of an add or concat have different learned scales, which FINN cannot
  reconcile in hardware. A `branching` node therefore owns one quantizer of `join_bits` (a
  gene of the node) that it applies to every operand before the merge, so all operands share
  one scale (unsigned when every operand is known to be non-negative, i.e. comes from a ReLU
  or an unsigned activation through pooling/identity, which the QONNX frontend requires for
  a `Quant` behind a `Relu`; signed otherwise); this is the pattern Brevitas' `QuantEltwiseAdd` traces to (the
  builder does not use that layer: `QuantCat`, its concat counterpart, is broken in Brevitas
  0.13, and one implementation covers both aggregations). Re-quantizing is lossless only when
  the join grid is at least one bit wider than the widest operand; whether a narrower join is
  worth its cost is for the search to find out. In hardware a join costs one per-tensor
  thresholding layer per operand.
- With the shared join quantizer the exported graph structure, and thus FINN's verdict and
  its LUT estimate, does not depend on the weights or on the learned scale values (verified
  across weight seeds and before/after training); the structural hash ignores the scale
  values. Without it the verdict at a join would flip with the weights.
- Average pooling: hardware cannot divide by the window size, so FINN maps only Brevitas'
  truncating `TruncAvgPool2d` (sum, drop low-order bits). The builder tracks statically which
  tensors are on an integer grid (output of the input quantizer or a multi-bit activation,
  through identity, max pooling and truncating average pooling; not through a join, whose
  output FINN's datatype inference for the pooling cannot see through) and builds `avgpool`
  terminals and the `gap` head as `TruncAvgPool` for those (`IntFormat` names the quantizer
  that owns the grid's scale, so no `QuantTensor` objects flow through the network).
  Elsewhere they are plain `nn.AvgPool2d` / `nn.AdaptiveAvgPool2d`, which FINN rejects.
  Pooling a 1x1 map is built as a flatten.
- `branching` is an `nn.Module` quantizing and then summing or concatenating its branches;
  `sequential` is `nn.Sequential`; the module tree mirrors the genotype tree (useful for
  hooks).
- `count_params(g)` does not count the learned quantizer scales (one scalar per multi-bit
  activation and join); `build.weight_parameters(net)` returns the parameters it does count.

## Seeds (`seeds.py`)

Hand-written genotypes inside the default space, all four FINN-compatible with the oracle
(with its default `StreamlinePlus` streamlining): `cnv_like` (scaled-down BNN-PYNQ CNV,
w2a2), `mlp_like` (flatten + three FC blocks, w2a2), `residual` (stem, identity skip + two
conv blocks, 5-bit join, add, max pool, flatten head, w4a4) and `depthwise_separable` (stem,
two strided depthwise + pointwise blocks, gap head, w4a4). `tests/nas/test_space_oracle.py`
also checks a concat join and a skip from the input quantizer, and documents a neighbour
that FINN rejects (global average pooling of a float tensor).

Seeds belong to a task: `seed_genotypes()` / `SEEDS` are the CIFAR-10 seeds above,
`seed_genotypes("radioml")` (all tasks: `TASK_SEEDS`) returns `vgg10_like`, FINN's RadioML
VGG-10 as a genotype of the RadioML space: seven stages of conv (64 filters, kernel 3, padded),
batch norm, 4-bit activation and max pooling by 2 (1024 -> 8 samples), two FC blocks of 128
and the classifier, w4a4, 160,512 parameters. Its body is one flat chain (36 tree nodes, so
it fits `max_nodes = 40`). It is feasible with the oracle on the RFSoC part and trains with
the default recipe.

## Defaults and budgets

`SpaceConfig()` describes CIFAR-10 classifiers: input `(3, 32, 32)`, 10 classes,
`max_params = 2e6` (CNV has 1.5 M), `max_nodes = 40` tree nodes (CNV has 28 operations),
`max_depth = 6`. The module weights (sequential 0.3, branching 0.15, terminal 0.55) give a
little more than one child per node on average, so the recursion is bounded by the budgets
rather than dying out early; the terminal weights (conv 3, linear 3, quant_act 3, batchnorm 2,
relu_float 1, maxpool 1, avgpool 1, flatten 0.5, identity 1) roughly follow how often the
operations occur in hand-designed quantized networks and encode no FINN knowledge. With these
defaults the median sample has ~15 nodes, about 60 % of samples contain a branching node and
about a quarter end in vector mode. Sampling costs a few milliseconds per genotype.

## Files

- `config.py` – `SpaceConfig` (task, budgets, weights, choice lists, retry limits).
- `genotype.py` – constructors, canonical JSON, hashing, path utilities, `InvalidGenotypeError`.
- `shapes.py` – `apply_terminal`, `infer_shapes`, `validate`, `count_params`.
- `sampler.py` – `Sampler` (recursive sampling), `SamplingError`.
- `variation.py` – `mutate`, `crossover`.
- `search_space.py` – `SearchSpace` facade.
- `describe.py` – `describe`.
- `seeds.py` – seed genotypes.
- `build.py` – `to_module`, quantizers, `TruncAvgPool` (the only module importing torch).

Tests: `tests/nas/test_space.py` (torch-free), `tests/nas/test_space_build.py` (torch),
`tests/nas/test_space_oracle.py` (oracle; the random-sample smoke test is marked `slow`); each
has a `TestOneDimensional` class, and `tests/nas/test_ci_config.py` checks the shipped configs.
