"""Per-operator feature specifications for empirical QoR estimation.

An :class:`OperatorFeatureSpec` is the single source of truth for which columns of the
microbenchmark database are used as regression features for a given operator. The same
column names must be produced when mapping a node of a FINN dataflow graph to features
(see ``finn.analysis.fpgadataflow.empirical_qor_estimation.node_features``), so that a
model fitted on the database can be applied to a model under construction.

Derived columns (datatype bitwidths, split [H, W] lists, ...) are computed by the pure
helper functions of this module on both sides, which keeps training and inference in sync.

This module must stay importable without FINN/QONNX (only pandas), because the CI job
that fits the models runs outside of the FINN environment.
"""

import pandas as pd
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import NamedTuple, cast

_INT_RE = re.compile(r"^(U?)INT(\d+)$")
_FLOAT_RE = re.compile(r"^FLOAT(\d+)$")
_FIXED_RE = re.compile(r"^FIXED<(\d+),(-?\d+)>$")
_SCALEDINT_RE = re.compile(r"^SCALEDINT<(\d+)>$")


class DataTypeInfo(NamedTuple):
    """Numeric summary of a QONNX datatype name (indexable for backwards compatibility)."""

    bitwidth: int
    signed: bool
    #: One of ``"int"``, ``"float"``, ``"fixed"``, ``"scaledint"``.
    kind: str


def parse_datatype(name: str) -> DataTypeInfo:
    """Return ``(bitwidth, signed, kind)`` for a QONNX datatype name such as ``"INT4"``.

    Handles the datatypes that occur in microbenchmarks without importing QONNX; falls
    back to ``qonnx.core.datatype.DataType`` for anything else if available.
    """
    match = _INT_RE.match(name)
    if match:
        return DataTypeInfo(int(match.group(2)), match.group(1) == "", "int")
    if name == "BINARY":
        return DataTypeInfo(1, False, "int")
    if name == "BIPOLAR":
        return DataTypeInfo(1, True, "int")
    if name == "TERNARY":
        return DataTypeInfo(2, True, "int")
    match = _FLOAT_RE.match(name)
    if match:
        return DataTypeInfo(int(match.group(1)), True, "float")
    match = _FIXED_RE.match(name)
    if match:
        return DataTypeInfo(int(match.group(1)), True, "fixed")
    match = _SCALEDINT_RE.match(name)
    if match:
        return DataTypeInfo(int(match.group(1)), True, "scaledint")
    try:
        from qonnx.core.datatype import DataType
    except ImportError as e:
        raise ValueError(f"Cannot parse datatype '{name}' without QONNX") from e
    dt = DataType[name]
    kind = "int" if dt.is_integer() else "fixed" if dt.is_fixed_point() else "float"
    return DataTypeInfo(dt.bitwidth(), dt.signed(), kind)


def datatype_features(prefix: str, name: str | None, with_kind: bool = False) -> dict:
    """Feature columns ``<prefix>_bitwidth``/``<prefix>_sign`` (and ``<prefix>_kind``) for a
    datatype name. ``None`` (e.g. no activation) yields ``None`` values."""
    if name is None:
        bitwidth, signed, kind = None, None, None
    else:
        bitwidth, signed, kind = parse_datatype(name)
    features: dict = {f"{prefix}_bitwidth": bitwidth, f"{prefix}_sign": signed}
    if with_kind:
        features[f"{prefix}_kind"] = kind
    return features


def add_datatype_columns(
    df: pd.DataFrame, col: str, prefix: str, with_kind: bool = False
) -> pd.DataFrame:
    """Add the :func:`datatype_features` columns derived from the datatype strings in ``col``."""
    rows = df[col].map(lambda name: datatype_features(prefix, name, with_kind))
    for key in datatype_features(prefix, "INT8", with_kind):
        df[key] = rows.map(lambda r, k=key: r[k])
    return df


def split_ints(df: pd.DataFrame, col: str, names: list[str]) -> pd.DataFrame:
    """Split a column holding lists (e.g. ``[H, W]``) into one integer column per entry."""
    for i, name in enumerate(names):
        df[name] = df[col].map(lambda v, i=i: v[i] if v is not None else None)
    return df


def broadcast_kind(rhs_shape: list, out_shape: list) -> str:
    """Classify how a constant operand is broadcast against the output of an elementwise op:
    ``"scalar"`` (one element), ``"channel"`` (one value per last-axis element),
    ``"full"`` (one value per output element) or ``"other"``."""
    n_rhs = 1
    for d in rhs_shape:
        n_rhs *= int(d)
    n_out = 1
    for d in out_shape:
        n_out *= int(d)
    if n_rhs == 1:
        return "scalar"
    if n_rhs == int(out_shape[-1]):
        return "channel"
    if n_rhs == n_out:
        return "full"
    return "other"


#: Memory styles of the RTL thresholding stages (see :func:`thresholding_memory_bits`)
THRESHOLD_MEM_STYLES = ("distributed", "block", "ultra", "auto")
THRESHOLD_MEM_COLS = [f"mem_bits_{style}" for style in THRESHOLD_MEM_STYLES]


def thresholding_stage_style(depth: int, depth_trigger_bram: int, depth_trigger_uram: int) -> str:
    """RAM style of one threshold stage memory of ``depth`` entries, as the RTL picks it
    (``RAM_STYLE`` in finn-rtllib/thresholding/hdl/thresholding.sv): URAM from the URAM
    trigger on, BRAM from the BRAM trigger on, forced distributed below a set BRAM trigger
    and left to Vivado ("auto") if neither trigger applies. A trigger of 0 is off."""
    if depth_trigger_uram and depth >= depth_trigger_uram:
        return "ultra"
    if depth_trigger_bram and depth >= depth_trigger_bram:
        return "block"
    return "distributed" if depth_trigger_bram else "auto"


def thresholding_memory_bits(
    backend: str | None,
    ch: int,
    pe: int,
    odt_bits: int,
    tdt_bits: int,
    depth_trigger_bram: int | None,
    depth_trigger_uram: int | None,
    sets: int = 1,
) -> dict[str, int]:
    """Threshold memory bits per RAM style of a Thresholding node (``mem_bits_<style>``).

    The depth triggers of the RTL backend only matter through the style they select for each
    of the ``odt_bits`` stage memories (depth ``CF * 2^stage``, ``CF = ch / pe``, times the
    number of threshold sets for multi-set nodes; width ``tdt_bits``; one memory per PE).
    Encoding this outcome instead of the raw trigger values maps triggers far outside the
    sampled range (e.g. 2^31 as "never URAM") onto the equivalent sampled hardware. HLS
    nodes have no triggers (ram_style/mem_mode describe their memories): all zero.
    """
    bits = dict.fromkeys(THRESHOLD_MEM_COLS, 0)
    if backend != "rtl":
        return bits
    bram, uram = int(depth_trigger_bram or 0), int(depth_trigger_uram or 0)
    cf = int(ch) // int(pe)
    base = sets * 2 ** max(cf - 1, 0).bit_length() if sets > 1 else cf
    for stage in range(int(odt_bits)):
        depth = base * 2**stage
        style = thresholding_stage_style(depth, bram, uram)
        bits[f"mem_bits_{style}"] += int(pe) * depth * int(tdt_bits)
    return bits


def _thresholding_memory_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add :data:`THRESHOLD_MEM_COLS` to the thresholding database (see THRESHOLDING_SPEC)."""
    rows = [
        thresholding_memory_bits(
            r["params.backend"],
            r["params.ch"],
            r["params.pe"],
            r["odt_bitwidth"],
            r["tdt_bitwidth"],
            None if pd.isna(r.get("params.depth_trigger_bram")) else r["params.depth_trigger_bram"],
            None if pd.isna(r.get("params.depth_trigger_uram")) else r["params.depth_trigger_uram"],
        )
        for _, r in df.iterrows()
    ]
    for col in THRESHOLD_MEM_COLS:
        df[col] = [row[col] for row in rows]
    return df


def pool_window(k_h: int, k_w: int) -> int:
    """Return the number of pooling window elements.

    Pool_hls only sees ``K = k_h * k_w``, so a 1x49 and a 7x7 window are the same circuit."""
    return int(k_h) * int(k_w)


def _pool_window_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add the ``window`` column to the pool database (see POOL_SPEC)."""
    df["window"] = [pool_window(h, w) for h, w in zip(df["k_h"], df["k_w"], strict=True)]
    return df


def _deriver(
    datatype_cols: dict[str, str] | None = None,
    split_cols: dict[str, list[str]] | None = None,
    with_kind: tuple[str, ...] = (),
    extra: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Build a ``derive_db_columns`` function from declarative column mappings."""

    def derive(df: pd.DataFrame) -> pd.DataFrame:
        """Derive the database columns of this operator (see the spec's feature list)."""
        df = df.copy()
        for prefix, col in (datatype_cols or {}).items():
            df = add_datatype_columns(df, col, prefix, with_kind=prefix in with_kind)
        for col, names in (split_cols or {}).items():
            df = split_ints(df, col, names)
        if extra is not None:
            df = extra(df)
        return df

    return derive


@dataclass(frozen=True)
class OperatorFeatureSpec:
    """Feature definition for one operator type.

    Attributes:
        name: Operator name, equal to the DUT name and the database subfolder (e.g. ``"mvau"``).
        op_types: FINN node op_types this spec applies to (e.g. ``("MVAU_hls", "MVAU_rtl")``).
        feature_cols: Columns used as regression features, must exist after
            :meth:`derive_db_columns` has been applied.
        derive_db_columns: Adds derived feature columns to a flattened database DataFrame.
        drop_broken_runs: Removes database rows known to contain invalid measurements.
        irrelevant_param_cols: ``params.*`` columns that do not influence the implementation
            (loop bounds such as the number of input vectors); dropped before deduplication.
        dut_info_keys: Keys the microbenchmark DUT writes to ``dut_info.json`` (documentation
            and test assertion; they appear as ``dut_info.<key>`` columns).
    """

    name: str
    op_types: tuple[str, ...]
    feature_cols: list[str]
    derive_db_columns: Callable[[pd.DataFrame], pd.DataFrame] = field(default=lambda df: df)
    drop_broken_runs: Callable[[pd.DataFrame], pd.DataFrame] = field(default=lambda df: df)
    irrelevant_param_cols: list[str] = field(default_factory=list)
    dut_info_keys: list[str] = field(default_factory=list)


#: dut_info keys every microbenchmark DUT writes (see finn.benchmarking.dut.microbench_base)
COMMON_DUT_INFO_KEYS = ["dut_node_name", "dut_op_type", "dut_backend"]

#: Clock period (ns) the design was synthesized for. HLS scheduling, retiming and placement
#: depend on it, so it is a feature of every operator, derived from the run parameter
#: ``params.synth_clk_period_ns`` (recorded since the beginning: 10 ns until 2026-10, 5 ns
#: since); builds pass their configured period at inference time.
CLOCK_PERIOD_COL = "clk_period_ns"
CLOCK_PERIOD_PARAM_COL = "params.synth_clk_period_ns"
DEFAULT_CLOCK_PERIOD_NS = 10.0


def add_clock_period_column(df: pd.DataFrame) -> pd.DataFrame:
    """Derive :data:`CLOCK_PERIOD_COL` (float) from the run parameter, historical default."""
    if CLOCK_PERIOD_PARAM_COL in df.columns:
        values = pd.to_numeric(df[CLOCK_PERIOD_PARAM_COL], errors="coerce").fillna(
            DEFAULT_CLOCK_PERIOD_NS
        )
    else:
        values = DEFAULT_CLOCK_PERIOD_NS
    return df.assign(**{CLOCK_PERIOD_COL: values})


def with_clock_period(spec: "OperatorFeatureSpec") -> "OperatorFeatureSpec":
    """Return the spec with the clock period appended to its features (derived if missing)."""
    derive = spec.derive_db_columns

    def derive_with_clock(
        df: pd.DataFrame, _derive: Callable[[pd.DataFrame], pd.DataFrame] = derive
    ) -> pd.DataFrame:
        """Derive the operator's columns plus the clock period feature."""
        return add_clock_period_column(_derive(df))

    return replace(
        spec,
        feature_cols=[*spec.feature_cols, CLOCK_PERIOD_COL],
        derive_db_columns=derive_with_clock,
    )


# Date of the instrumentation checksum fix (eki-project/finn-plus PR #124): before it, RTL
# MVAUs with PE=1 (one output subword wider than 23 bits) produced a degenerated
# instrumentation wrapper with an unconnected output stream, so their measurements and
# resources are invalid. Runs collected from this date on are fine.
MVAU_PE1_FIX_DATE = pd.Timestamp("2025-10-17")


def _mvau_drop_broken_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Drop RTL MVAUs with PE=1 that were collected before :data:`MVAU_PE1_FIX_DATE`.

    Rows without a (parseable) collection date are kept.
    """
    if "params.backend" in df.columns and "dut_info.pe" in df.columns and "date" in df.columns:
        collected = pd.to_datetime(df["date"], errors="coerce")
        broken = (
            (df["params.backend"] == "rtl")
            & (df["dut_info.pe"] == 1)
            & (collected < MVAU_PE1_FIX_DATE)
        )
        return cast("pd.DataFrame", df[~broken])
    return df


MVAU_SPEC = OperatorFeatureSpec(
    name="mvau",
    op_types=("MVAU_hls", "MVAU_rtl"),
    feature_cols=[
        "params.backend",
        "params.mem_mode",
        "params.ram_style",
        "params.ram_style_thr",
        # input/weight datatypes as bitwidth + sign instead of the raw string
        "idt_bitwidth",
        "idt_sign",
        "wdt_bitwidth",
        "wdt_sign",
        # activation datatype as string (None if the MVAU has no activation)
        "params.act",
        "params.mw",
        "params.mh",
        # folding as SIMD/PE (the database also holds SF/NF, but these are derived)
        "dut_info.simd",
        "dut_info.pe",
        # fraction of zero weights
        "dut_info.zero_weights",
    ],
    derive_db_columns=_deriver(datatype_cols={"idt": "params.idt", "wdt": "params.wdt"}),
    drop_broken_runs=_mvau_drop_broken_runs,
    # nhw (number of input vectors) is only the outer loop bound of the operator
    irrelevant_param_cols=["params.nhw"],
    dut_info_keys=["simd", "pe", "zero_weights", "easy_weights"],
)

THRESHOLDING_SPEC = OperatorFeatureSpec(
    name="thresholding",
    op_types=("Thresholding_hls", "Thresholding_rtl"),
    feature_cols=[
        "params.backend",
        "idt_bitwidth",
        "idt_sign",
        "odt_bitwidth",
        "odt_sign",
        "params.ch",
        "params.pe",
        # threshold datatype after bit width minimization
        "tdt_bitwidth",
        # HLS only (None for RTL)
        "params.mem_mode",
        "params.ram_style",
        # RTL only (0 for HLS): threshold memory bits per RAM style the depth triggers select
        *THRESHOLD_MEM_COLS,
    ],
    derive_db_columns=_deriver(
        datatype_cols={"idt": "params.idt", "odt": "params.odt", "tdt": "dut_info.tdt"},
        extra=_thresholding_memory_columns,
    ),
    irrelevant_param_cols=["params.nhw"],
    dut_info_keys=["pe", "num_steps", "tdt", "tmem"],
)

SWG_SPEC = OperatorFeatureSpec(
    name="swg",
    op_types=("ConvolutionInputGenerator_rtl",),
    feature_cols=[
        "idt_bitwidth",
        "params.ifm_ch",
        "ifm_h",
        "ifm_w",
        "k_h",
        "k_w",
        "stride_h",
        "stride_w",
        "dilation_h",
        "dilation_w",
        "params.simd",
        "params.depthwise",
        "params.parallel_window",
        "params.m",
        "params.ram_style",
        "dut_info.impl_style",
        "dut_info.buffer_depth",
        "dut_info.is1D",
    ],
    derive_db_columns=_deriver(
        datatype_cols={"idt": "params.idt"},
        split_cols={
            "params.ifm_dim": ["ifm_h", "ifm_w"],
            "params.k": ["k_h", "k_w"],
            "params.stride": ["stride_h", "stride_w"],
            "params.dilation": ["dilation_h", "dilation_w"],
        },
    ),
    dut_info_keys=["impl_style", "buffer_depth", "ofm_dim", "out_width", "is1D"],
)

VVAU_SPEC = OperatorFeatureSpec(
    name="vvau",
    op_types=("VVAU_hls", "VVAU_rtl"),
    feature_cols=[
        "params.backend",
        "params.mem_mode",
        "params.ram_style",
        "params.resType",
        "idt_bitwidth",
        "idt_sign",
        "wdt_bitwidth",
        "wdt_sign",
        "params.act",
        "params.ch",
        "k_h",
        "k_w",
        "params.pe",
        "params.simd",
        "dut_info.zero_weights",
    ],
    derive_db_columns=_deriver(
        datatype_cols={"idt": "params.idt", "wdt": "params.wdt"},
        split_cols={"params.k": ["k_h", "k_w"]},
    ),
    # the spatial dimension is only the outer loop bound
    irrelevant_param_cols=["params.dim"],
    dut_info_keys=["pe", "simd", "zero_weights", "wmem", "tmem"],
)

FIFO_SPEC = OperatorFeatureSpec(
    name="fifo",
    op_types=("StreamingFIFO_rtl",),
    feature_cols=[
        # requested storage and what fifo.sv actually elaborates for depth/width
        "params.ram_style",
        "dut_info.ram_style_eff",
        "dut_info.width_bits",
        "params.depth",
        "dut_info.capacity_bits",
    ],
    derive_db_columns=_deriver(datatype_cols={"dtype": "params.dtype"}),
    # n (number of beats) is only the loop bound
    irrelevant_param_cols=["params.n"],
    dut_info_keys=["width_bits", "ram_style_eff", "capacity_bits"],
)

# First bench pipeline (child 164353, commit 7b7d5e0eb, 2026-11-23) that built the RTL DWC with
# the refined vpc.sv problem normalization (3a30ab68c): padding-free vectors are reduced to the
# LCM of the normalized parallelisms, which FINN's DWC (N = in_bits * out_bits) always is for
# integer width ratios. Those converters need about half the LUTs of the ones built before, so
# the older RTL rows describe hardware FINN no longer generates (out-of-fold MAPE of the new
# rows 84 % when mixed, 8 % without the old ones). The building pipeline id is used, not the
# collection date, because a re-collection writes the date of the day it runs.
DWC_RTL_RENORMALIZED_PIPELINE_ID = 164353


def _dwc_drop_obsolete_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Drop RTL DWCs built before :data:`DWC_RTL_RENORMALIZED_PIPELINE_ID`.

    Rows without a (parseable) pipeline id are kept.
    """
    if "params.backend" in df.columns and "pipeline_id" in df.columns:
        built_by = pd.to_numeric(df["pipeline_id"], errors="coerce")
        obsolete = (df["params.backend"] == "rtl") & (built_by < DWC_RTL_RENORMALIZED_PIPELINE_ID)
        return cast("pd.DataFrame", df[~obsolete])
    return df


DWC_SPEC = OperatorFeatureSpec(
    name="dwc",
    op_types=("StreamingDataWidthConverter_hls", "StreamingDataWidthConverter_rtl"),
    feature_cols=[
        "params.backend",
        "dtype_bitwidth",
        "params.ch",
        "dut_info.in_width",
        "dut_info.out_width",
        "dut_info.ratio",
        "dut_info.integer_ratio",
    ],
    derive_db_columns=_deriver(datatype_cols={"dtype": "params.dtype"}),
    drop_broken_runs=_dwc_drop_obsolete_runs,
    irrelevant_param_cols=["params.n"],
    dut_info_keys=["in_width", "out_width", "ratio", "integer_ratio"],
)

POOL_SPEC = OperatorFeatureSpec(
    name="pool",
    op_types=("Pool_hls",),
    feature_cols=[
        "params.function",
        "idt_bitwidth",
        "idt_sign",
        "odt_bitwidth",
        "params.ch",
        "params.pe",
        # window elements k_h * k_w (the HLS code only sees their product)
        "window",
        "dut_info.accum_bits",
    ],
    derive_db_columns=_deriver(
        datatype_cols={"idt": "params.idt", "odt": "dut_info.odt"},
        split_cols={"params.k": ["k_h", "k_w"]},
        extra=_pool_window_column,
    ),
    # output image size is only the loop bound
    irrelevant_param_cols=["params.odim"],
    dut_info_keys=["odt", "in_width", "accum_bits", "size"],
)

FMPADDING_SPEC = OperatorFeatureSpec(
    name="fmpadding",
    op_types=("FMPadding_rtl",),
    feature_cols=[
        "idt_bitwidth",
        "params.ch",
        "params.simd",
        "idim_h",
        "idim_w",
        "pad_t",
        "pad_l",
        "pad_b",
        "pad_r",
    ],
    derive_db_columns=_deriver(
        datatype_cols={"idt": "params.idt"},
        split_cols={
            "params.idim": ["idim_h", "idim_w"],
            "params.padding": ["pad_t", "pad_l", "pad_b", "pad_r"],
        },
    ),
    dut_info_keys=["odim", "stream_width"],
)


def _eltwise_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the columns of the elementwise operators (datatypes, output width)."""
    df["c"] = df["params.shape"].map(lambda s: s[-1] if s is not None else None)
    return df


ELTWISE_SPEC = OperatorFeatureSpec(
    name="eltwise",
    op_types=(
        "ElementwiseAdd_hls",
        "ElementwiseAdd_rtl",
        "ElementwiseMul_hls",
        "ElementwiseMul_rtl",
    ),
    feature_cols=[
        "params.backend",
        "params.op",
        "lhs_bitwidth",
        "lhs_sign",
        "lhs_kind",
        # constant operand datatype after bit width minimization
        "rhs_bitwidth",
        "rhs_sign",
        "rhs_kind",
        "out_bitwidth",
        "params.pe",
        # how the constant operand is broadcast: scalar, channel or full
        "params.rhs_bcast",
        "dut_info.rhs_num_elems",
        "c",
        "params.mem_mode",
        "params.ram_style",
    ],
    derive_db_columns=_deriver(
        datatype_cols={
            "lhs": "params.lhs_dtype",
            "rhs": "dut_info.rhs_dtype",
            "out": "dut_info.out_dtype",
        },
        with_kind=("lhs", "rhs"),
        extra=_eltwise_extra,
    ),
    dut_info_keys=["rhs_dtype", "out_dtype", "rhs_num_elems", "wmem"],
)

# every operator gets the clock period as its last feature
MVAU_SPEC = with_clock_period(MVAU_SPEC)
THRESHOLDING_SPEC = with_clock_period(THRESHOLDING_SPEC)
SWG_SPEC = with_clock_period(SWG_SPEC)
VVAU_SPEC = with_clock_period(VVAU_SPEC)
FIFO_SPEC = with_clock_period(FIFO_SPEC)
DWC_SPEC = with_clock_period(DWC_SPEC)
POOL_SPEC = with_clock_period(POOL_SPEC)
FMPADDING_SPEC = with_clock_period(FMPADDING_SPEC)
ELTWISE_SPEC = with_clock_period(ELTWISE_SPEC)

#: All known operator feature specs, keyed by operator name.
SPECS: dict[str, OperatorFeatureSpec] = {
    spec.name: spec
    for spec in (
        MVAU_SPEC,
        THRESHOLDING_SPEC,
        SWG_SPEC,
        VVAU_SPEC,
        FIFO_SPEC,
        DWC_SPEC,
        POOL_SPEC,
        FMPADDING_SPEC,
        ELTWISE_SPEC,
    )
}


def spec_for_op_type(op_type: str) -> OperatorFeatureSpec | None:
    """Return the spec covering a FINN node op_type, or None if the operator is unsupported."""
    for spec in SPECS.values():
        if op_type in spec.op_types:
            return spec
    return None
