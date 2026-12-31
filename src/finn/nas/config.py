"""Configuration of the FINN+ NAS oracle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass
class FoldingSpec:
    """How the oracle chooses the parallelization (folding) of a candidate.

    ``kind="target_fps"`` runs FINN's ``SetFolding`` towards ``target_fps`` (as the regular
    build flow does). ``kind="fixed"`` applies a folding JSON (``folding_config_file``), which
    is useful to reproduce an oracle folding in a real synthesis run.
    """

    kind: Literal["target_fps", "fixed"] = "target_fps"
    target_fps: int | None = 1000
    folding_config_file: str | None = None
    #: Treat a missed throughput target as infeasible instead of only flagging it.
    require_target_met: bool = False
    #: Treat "SetFolding doesn't know how to handle op_type X" as infeasible. If False the node
    #: silently keeps PE=SIMD=1, which makes the estimates for it unreliable.
    fail_on_unhandled_op: bool = True


#: Selection policies of a composite cost model (see :class:`CompositeCost`).
COMPOSITE_POLICIES = ("best", "best_fast")
#: Resource types a composite can assign to single sets (``finn.nas.cost.RESOURCE_TYPES``).
COMPOSITE_RESOURCES = ("LUT", "DSP", "BRAM_18K", "URAM")
#: Name that stands for the analytical model in ``CompositeCost.sources``.
ANALYTICAL_SOURCE = "analytical"


@dataclass
class CompositeCost:
    """A cost model composed from several QoR model sets, one choice per (operator, target).

    ``policy="best"`` serves every (operator, target) pair with the model that has the best
    recorded cross-validation score among ``sets``; ``"best_fast"`` does the same among the
    models that can run inside an oracle worker: sets named in ``exclude`` are left out, as
    are models whose runtime dependencies are missing in the worker's environment and (with
    ``max_predict_ms``) models whose sidecar records a slower single prediction. The
    selection rules are those of ``finn.nas.cost.select_models``.

    ``sources`` restricts single resource types to some of the sets, e.g. the LUTs to a set
    that ranks them well and the BRAMs to the analytical model where the empirical sets
    are unreliable.
    """

    policy: Literal["best", "best_fast"] = "best_fast"
    #: Member sets: name -> directory with fitted ``finn.qor`` estimators. The order breaks
    #: ties and ranks models without a comparable score.
    sets: dict[str, str] = field(default_factory=dict)
    #: Set names ``best_fast`` never selects (too slow per prediction for the search loop).
    exclude: list[str] = field(default_factory=lambda: ["tabpfn"])
    #: ``best_fast`` only: upper bound on the single-prediction latency recorded in a model's
    #: sidecar (``single_predict_ms``); models without that record are not filtered.
    max_predict_ms: float | None = None
    #: Resource type (``LUT``, ``DSP``, ``BRAM_18K``, ``URAM``) -> the only sets that may
    #: serve it; the policy chooses among them and ``exclude`` does not apply to a set named
    #: here. ``["analytical"]`` (or an empty list) keeps the analytical estimate of that
    #: resource. Resource types that are not listed are served by any set.
    sources: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an unknown policy and malformed ``sources``."""
        if self.policy not in COMPOSITE_POLICIES:
            raise ValueError(
                f"unknown composite policy {self.policy!r} (one of {', '.join(COMPOSITE_POLICIES)})"
            )
        for resource, names in self.sources.items():
            if resource not in COMPOSITE_RESOURCES:
                raise ValueError(
                    f"unknown resource type {resource!r} in the sources of a composite (one of "
                    f"{', '.join(COMPOSITE_RESOURCES)})"
                )
            unknown = [n for n in names if n != ANALYTICAL_SOURCE and n not in self.sets]
            if unknown:
                raise ValueError(
                    f"sources of {resource}: {', '.join(unknown)} is not a member set "
                    f"({', '.join(self.sets) or 'none'}) or '{ANALYTICAL_SOURCE}'"
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary (``sources`` only when it is set)."""
        data = asdict(self)
        if not self.sources:
            del data["sources"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompositeCost:
        """Reconstruct from :meth:`to_dict` output, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def parse_model_set_options(
    items: Iterable[str],
) -> tuple[dict[str, str], dict[str, CompositeCost]]:
    """Parse ``NAME=DIRECTORY`` and ``NAME=POLICY:SET[,SET...][:EXCLUDED[,...][:SOURCES]]`` items.

    The first form names one model set directory, the second a composite of sets with a
    selection policy (``best`` or ``best_fast``). A member ``SET`` is either the name of a
    directory item of the same call or ``MEMBER=DIRECTORY`` for a set that is only used
    inside the composite (e.g. a slow set that must not be evaluated on its own for every
    candidate). The optional third part replaces the default exclusion list of ``best_fast``
    (empty: nothing excluded). The optional fourth part assigns resource types to sets,
    ``RESOURCE=SET[+SET...][,RESOURCE=...]`` with ``analytical`` for the analytical model,
    e.g. ``mix=best:tabpfn=/models/tabpfn::LUT=tabpfn,BRAM_18K=analytical``
    (``CompositeCost.sources``). Raises ``ValueError`` on malformed items.
    """
    items = list(items)
    plain: dict[str, str] = {}
    composite_items: list[tuple[str, str]] = []
    for item in items:
        name, sep, value = item.partition("=")
        name = name.strip()
        if not sep or not name or not value:
            raise ValueError(f"expected NAME=DIRECTORY or NAME=POLICY:SET[,SET...], got {item!r}")
        if value.partition(":")[0] in COMPOSITE_POLICIES and ":" in value:
            composite_items.append((name, value))
        else:
            plain[name] = str(Path(value).expanduser().absolute())
    composites: dict[str, CompositeCost] = {}
    for name, value in composite_items:
        policy, members, *rest = value.split(":")
        if len(rest) > 2:
            raise ValueError(f"too many ':' in composite {name}={value!r}")
        sets: dict[str, str] = {}
        for member in filter(None, (m.strip() for m in members.split(","))):
            member_name, sep, directory = member.partition("=")
            if sep:
                sets[member_name] = str(Path(directory).expanduser().absolute())
            elif member_name in plain:
                sets[member_name] = plain[member_name]
            else:
                raise ValueError(
                    f"composite {name!r}: member {member_name!r} is neither NAME=DIRECTORY nor "
                    f"the name of a model set ({', '.join(plain) or 'none given'})"
                )
        if not sets:
            raise ValueError(f"composite {name!r} has no member sets")
        sources: dict[str, list[str]] = {}
        for assignment in filter(None, (a.strip() for a in rest[1].split(","))) if rest[1:] else ():
            resource, sep, names = assignment.partition("=")
            if not sep or not resource.strip():
                raise ValueError(
                    f"composite {name!r}: expected RESOURCE=SET[+SET...], got {assignment!r}"
                )
            sources[resource.strip()] = [n.strip() for n in names.split("+") if n.strip()]
        spec = CompositeCost(policy=policy, sets=sets, sources=sources)  # type: ignore[arg-type]
        if rest:
            spec.exclude = [e.strip() for e in rest[0].split(",") if e.strip()]
        composites[name] = spec
    return plain, composites


@dataclass
class OracleConfig:
    """Static configuration shared by all evaluations of one :class:`FinnOracle`.

    Everything is JSON-serializable so the config can be shipped to worker processes.
    """

    #: Either ``fpga_part`` or ``board`` must be given. ``board`` additionally enables the
    #: device-fit metric when the board is known to ``finn.util.platforms``.
    fpga_part: str | None = None
    board: str | None = None
    synth_clk_period_ns: float = 5.0
    folding: FoldingSpec = field(default_factory=FoldingSpec)
    #: Also run ``step_hw_codegen`` (writes HLS/RTL sources, no synthesis) to trigger the
    #: assertions that FINN only checks at code generation time. Considerably slower.
    strict_codegen: bool = False
    #: ``"process"`` evaluates every candidate in a fresh spawned interpreter with a timeout,
    #: ``"inprocess"`` runs in the calling process (real tracebacks, no timeout).
    isolation: Literal["process", "inprocess"] = "process"
    timeout_s: float = 300.0
    #: Directory for per-candidate build directories. Defaults to a temp directory.
    work_dir: str | None = None
    keep_artifacts: Literal["never", "on_failure", "always"] = "never"
    #: SQLite file (or directory, for a JSON-per-key cache) to memoize results in.
    cache_path: str | None = None
    #: Include weight values in the candidate hash. Off by default because NAS candidates
    #: are re-instantiated with random weights; note that bit-width minimization makes the
    #: estimates weakly weight-dependent.
    cache_include_weights: bool = False

    # Knobs forwarded to DataflowBuildConfig.
    mvau_wwidth_max: int = 36
    folding_two_pass_relaxation: bool = True
    minimize_bit_width: bool = True
    standalone_thresholds: bool = False
    max_multithreshold_bit_width: int = 8
    #: Any further ``DataflowBuildConfig`` attribute to override, by name.
    dataflow_cfg_overrides: dict[str, Any] = field(default_factory=dict)

    considered_resources: tuple[str, ...] = ("LUT", "BRAM_18K", "URAM", "DSP")
    max_utilization: float = 0.7
    #: Explicit resource budget, e.g. ``{"LUT": 20000, "BRAM_18K": 50}``. Replaces the
    #: board-derived budget (capacity times ``max_utilization``) for the budget check; only
    #: the listed resources are checked. Needed when the device is much larger than any
    #: candidate or has no entry in ``finn.util.platforms``.
    resource_budget: dict[str, float] | None = None
    #: Cost model behind ``resources_total`` and the budget check: ``"analytical"`` or a key
    #: of ``qor_model_dirs`` or ``cost_composites`` (see ``finn.nas.cost``).
    cost_model: str = "analytical"
    #: Empirical QoR model sets to evaluate for every candidate: name -> directory with fitted
    #: ``finn.qor`` estimators. All of them are recorded in ``EvalResult.estimates``.
    qor_model_dirs: dict[str, str] = field(default_factory=dict)
    #: Composite cost models: name -> sets and selection policy. Evaluated and recorded for
    #: every candidate like the sets of ``qor_model_dirs``.
    cost_composites: dict[str, CompositeCost] = field(default_factory=dict)
    #: Record the QoR feature row of every hardware node (``EvalResult.node_features``).
    record_node_features: bool = True
    #: Additional throughput targets (frames per second) every candidate that reaches the
    #: estimates is folded for as well (``EvalResult.throughput_sweep``). Folding and
    #: estimation are a small fraction of an evaluation, the frontend is not repeated.
    throughput_sweep: tuple[int, ...] = ()
    #: Unmapped nodes at the graph start/end (which FINN leaves to the host) count as
    #: infeasible, except pure layout ops such as the NCHW->NHWC input transpose. Off, a network
    #: without input quantizer passes with its entire first layer missing from the estimates.
    boundary_unmapped_is_failure: bool = True
    #: FLOAT32 datatypes on an interior HW node count as infeasible.
    float_interior_is_failure: bool = True
    #: Streamlining of the frontend: ``"plus"`` runs FINN+'s exhaustive ``StreamlinePlus`` in
    #: place of the builder's default streamlining (it also moves scales past forks and joins
    #: and makes concat joins mappable); ``"default"`` is the builder's ``step_streamline``.
    streamline: Literal["default", "plus"] = "plus"

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        d = asdict(self)
        d["considered_resources"] = list(self.considered_resources)
        d["throughput_sweep"] = list(self.throughput_sweep)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OracleConfig:
        """Reconstruct a config from :meth:`to_dict` output."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if isinstance(kwargs.get("folding"), dict):
            kwargs["folding"] = FoldingSpec(**kwargs["folding"])
        if "considered_resources" in kwargs:
            kwargs["considered_resources"] = tuple(kwargs["considered_resources"])
        if "throughput_sweep" in kwargs:
            kwargs["throughput_sweep"] = tuple(int(t) for t in kwargs["throughput_sweep"])
        if "cost_composites" in kwargs:
            kwargs["cost_composites"] = {
                name: spec if isinstance(spec, CompositeCost) else CompositeCost.from_dict(spec)
                for name, spec in (kwargs["cost_composites"] or {}).items()
            }
        return cls(**kwargs)

    def hash_relevant(self) -> dict[str, Any]:
        """Return the subset of settings that influences the result (used for cache keys)."""
        relevant = {
            "fpga_part": self.fpga_part,
            "board": self.board,
            "synth_clk_period_ns": self.synth_clk_period_ns,
            "folding": asdict(self.folding),
            "strict_codegen": self.strict_codegen,
            "streamline": self.streamline,
            "mvau_wwidth_max": self.mvau_wwidth_max,
            "folding_two_pass_relaxation": self.folding_two_pass_relaxation,
            "minimize_bit_width": self.minimize_bit_width,
            "standalone_thresholds": self.standalone_thresholds,
            "max_multithreshold_bit_width": self.max_multithreshold_bit_width,
            "dataflow_cfg_overrides": self.dataflow_cfg_overrides,
            "considered_resources": list(self.considered_resources),
            "max_utilization": self.max_utilization,
            "resource_budget": self.resource_budget,
            "cost_model": self.cost_model,
            "qor_model_dirs": self.qor_model_dirs,
            "throughput_sweep": list(self.throughput_sweep),
            "boundary_unmapped_is_failure": self.boundary_unmapped_is_failure,
            "float_interior_is_failure": self.float_interior_is_failure,
        }
        if self.cost_composites:
            # only when used, so the keys of configurations without composites stay as before
            relevant["cost_composites"] = {n: c.to_dict() for n, c in self.cost_composites.items()}
        return relevant
