"""Oracle-agnostic search strategies for FIFO depth configurations.

The live FIFO sizing driver (``live_fifo.py``) measures the performance of a dataflow
accelerator for a given vector of FIFO depths on the FPGA. This module contains everything
*around* such a measurement that does not depend on the hardware: the ``Oracle`` protocol a
measurement backend implements, the feasibility predicate, cost models, the depth lattice, an
evaluation cache that doubles as the search log, and the search strategies themselves:

- ``binary_<order>``: the per-FIFO binary search (coordinate descent) of the original driver,
  for every FIFO ordering it supports. Locally optimal only.
- ``bottom_up_exact``: best-first search from per-FIFO lower bounds upwards, expanding only
  FIFOs that blocked their producer (Stuijk, Geilen, Basten: "Throughput-buffering trade-off
  exploration for cyclo-static and synchronous dataflow graphs", IEEE TC 2008, Algorithm 1).
  The first feasible configuration found is cost-optimal.
- ``top_down_bnb``: branch-and-bound over boxes of depth vectors starting from a feasible
  upper corner. Anytime, exact when run to completion.

All strategies only rely on the monotonicity of feasibility in the FIFO depths and on the
information in ``EvalResult``; how an oracle obtains it (hardware, RTL simulation, abstract
simulation) is irrelevant here, so no PYNQ import must ever be added to this module.
"""

import bisect
import heapq
import math
import numpy as np
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

#: Capacity register value that makes a virtual FIFO effectively unbounded. Bit 31 is kept
#: clear because the gauge reserves it as a sticky overflow bit in its running-max logic.
UNBOUNDED_DEPTH = 0x7FFFFFFF

#: Largest register value the exact searches consider for one FIFO. The cost-derived box
#: corner (``cost_corner``) spends the whole cost slack of the seed on one FIFO, which for a
#: narrow FIFO can be hundreds of thousands of elements; the gauge holds 31 bits, so this cap
#: is practical, not physical. A corner at the cap is reported and voids the optimality claim.
MAX_SEARCH_DEPTH = 2**24

#: Bit layout of the ``READ_STALL`` status byte of the virtual FIFO gauge (``fifo_gauge_pkg``).
#: Bits [3:0] are latched per frame, bits [7:4] accumulate since the last ``RUN_*`` command.
STALL_IVLD = 1 << 0  #: irdy && !ivld: producer idle
STALL_IRDY = 1 << 1  #: ivld && !irdy: producer blocked by a full FIFO
STALL_OVLD = 1 << 2  #: ordy && !ovld: consumer starved by an empty FIFO
STALL_ORDY = 1 << 3  #: ovld && !ordy: consumer blocked
STALL_STICKY_SHIFT = 4


def producer_blocked_from_stall(flags: int) -> bool:
    """Return whether a ``READ_STALL`` byte reports a producer blocked by a full FIFO.

    Decided on the run-sticky nibble: the per-frame flags are stale in a deadlocked run.
    """
    return bool((flags >> STALL_STICKY_SHIFT) & STALL_IRDY)


@dataclass(frozen=True)
class EvalResult:
    """Outcome of evaluating one FIFO depth configuration.

    ``depths`` are capacity register values (the real depth adds the driver's offset).
    ``producer_blocked`` and ``peak`` are ``None`` when the oracle cannot provide them.
    ``decided_by`` names the rule that ended the observation (see ``live_fifo.LiveFIFOOracle``),
    ``frames`` is the number of completed frames it was based on and ``eval_time_s`` the
    wall-clock time of the observation; all three are optional bookkeeping of the oracle.
    ``undecided`` marks an observation that ended by its time cap before any rule could decide
    it; such a configuration is never feasible (conservative), whatever its measured values.
    ``configured`` are the register values the oracle really applied for ``depths`` (the
    capacities ``fifo.sv`` builds for them, see ``Oracle.configured_depths``); ``None`` when
    they are the depths themselves.
    """

    depths: Tuple[int, ...]
    interval: int
    latency: int
    min_latency: int
    deadlock: bool
    producer_blocked: Optional[Tuple[bool, ...]] = None
    stall_flags: Optional[Tuple[int, ...]] = None
    peak: Optional[Tuple[int, ...]] = None
    configured: Optional[Tuple[int, ...]] = None
    decided_by: Optional[str] = None
    frames: Optional[int] = None
    eval_time_s: Optional[float] = None
    undecided: bool = False


class Oracle(Protocol):
    """Measurement backend: evaluates a depth configuration and reports the outcome.

    An oracle that applies other register values than the depths it is given (the live driver
    configures the virtual FIFOs with the capacities ``fifo.sv`` builds, so several depths map
    onto one register value) may provide ``configured_depths``; see ``configured_depths``.
    """

    num_fifos: int

    def evaluate(
        self, depths: Sequence[int], need_flags: bool = False, need_peaks: bool = False
    ) -> EvalResult:
        """Evaluate a configuration; ``need_flags``/``need_peaks`` request the optional data."""
        ...


def configured_depths(oracle, depths: Sequence[int]) -> Tuple[int, ...]:
    """Register values an oracle applies for ``depths``: its ``configured_depths`` or the depths.

    Two configurations with the same configured registers are the same hardware configuration,
    and a FIFO's peak occupancy is bounded by its configured register plus one.
    """
    mapper = getattr(oracle, "configured_depths", None)
    if mapper is None:
        return tuple(int(d) for d in depths)
    return tuple(int(d) for d in mapper(depths))


class FeasibilityCheck:
    """Decides whether an evaluation meets the performance target within tolerances.

    Both the interval and the latency may degrade by ``relaxation`` relative to the targets
    measured at the start configuration; there is no hidden tolerance. Deadlocked and
    undecided evaluations are never feasible. ``stall_bound`` is the number of cycles without
    a completed frame after which a run is certainly stalled: longer than the whole relaxed
    latency plus one relaxed interval, which no feasible configuration needs even during its
    warm-up (used by the oracle's idle rule, independent of the stop condition).
    """

    def __init__(self, stop_condition, relaxation, target_interval, target_latency):
        """Set up the predicate for a stop condition, a relaxation and the measured targets."""
        if stop_condition not in ("interval", "latency", "both"):
            raise ValueError(f"Unknown stop_condition: {stop_condition}")
        self.stop_condition = stop_condition
        self.relaxation = relaxation
        self.target_interval = target_interval
        self.target_latency = target_latency
        self.relaxed_interval_threshold = target_interval * (1 + relaxation)
        self.relaxed_latency_threshold = target_latency * (1 + relaxation)

    @property
    def stall_bound(self) -> float:
        """Idle cycles (no completed frame) beyond which a run is certainly stalled."""
        return self.relaxed_latency_threshold + self.relaxed_interval_threshold

    @classmethod
    def from_result(cls, stop_condition, relaxation, target: EvalResult):
        """Derive the targets from the evaluation of the starting configuration."""
        return cls(stop_condition, relaxation, target.interval, target.latency)

    def degraded(self, result: EvalResult) -> bool:
        """Return whether the result violates the selected performance target(s)."""
        interval_degraded = result.interval > self.relaxed_interval_threshold
        latency_degraded = result.latency > self.relaxed_latency_threshold
        if self.stop_condition == "interval":
            return interval_degraded
        if self.stop_condition == "latency":
            return latency_degraded
        return interval_degraded or latency_degraded

    def feasible(self, result: EvalResult) -> bool:
        """Return whether the configuration is acceptable: decided, no deadlock, no degradation."""
        return not result.deadlock and not result.undecided and not self.degraded(result)


class CostModel(Protocol):
    """Cost of a depth configuration; ``cost_fifo`` must be non-decreasing in the depth.

    ``unit`` names the unit of the cost for logs and reports. ``realize`` maps a configuration
    the search found onto the one to build: the same for a cost that is monotone in the depth,
    deeper for a model whose cost envelope is taken (see ``PrimitiveCost``).
    """

    unit: str

    def cost(self, depths: Sequence[int]) -> float:
        """Total cost of a configuration (to be minimised)."""
        ...

    def cost_fifo(self, i: int, depth: int) -> float:
        """Cost contribution of FIFO ``i`` at the given depth."""
        ...

    def realize(self, depths: Sequence[int]) -> Tuple[int, ...]:
        """The configuration to build for a configuration found by the search."""
        ...


class TotalBitsCost:
    """Total FIFO storage in kB: ``sum(capacity(depth + offset) * width)``.

    With a ``CapacityModel`` (``fifo_capacity``) the capacity is the one ``fifo.sv`` builds for
    the requested depth ("realized bits"): constant over a plateau of depths, so ``realize``
    maps a found configuration onto the plateau tops (the depth that says what gets built,
    never shallower) and ``breakpoints`` lists the tops as the candidate set of the lattice.
    Without a capacity model the capacity is the depth itself (the storage requested).
    """

    unit = "kB"

    def __init__(self, widths: Sequence[int], offset: int = 1, capacities=None):
        """Widths in bits per FIFO (indexed by FIFO ID), the depth offset of the driver and
        the optional ``CapacityModel`` of the design."""
        self.widths = list(widths)
        self.offset = offset
        self.capacities = capacities
        if capacities is not None and capacities.num_fifos != len(self.widths):
            raise ValueError("the capacity model must cover every FIFO")

    def capacity(self, i: int, depth: int) -> int:
        """Items FIFO ``i`` holds at register value ``depth`` (its real depth without a model)."""
        if depth >= UNBOUNDED_DEPTH:
            return depth
        real = depth + self.offset
        return real if self.capacities is None else self.capacities.capacity(i, real)

    def cost_fifo(self, i: int, depth: int) -> float:
        """Storage of one FIFO in kB; unbounded FIFOs are infinitely expensive."""
        if depth >= UNBOUNDED_DEPTH:
            return math.inf
        return self.capacity(i, depth) * self.widths[i] / 8.0 / 1000.0

    def cost(self, depths: Sequence[int]) -> float:
        """Total storage of a configuration in kB."""
        return sum(self.cost_fifo(i, d) for i, d in enumerate(depths))

    def realize(self, depths: Sequence[int]) -> Tuple[int, ...]:
        """The plateau top of every depth (the depth itself without a capacity model)."""
        if self.capacities is None:
            return tuple(int(d) for d in depths)
        return tuple(
            int(d)
            if d >= UNBOUNDED_DEPTH
            else self.capacities.plateau_top(i, d + self.offset) - self.offset
            for i, d in enumerate(depths)
        )

    def breakpoints(self, i: int, max_depth: int) -> Optional[List[int]]:
        """Register values of the plateau tops of FIFO ``i`` up to register value ``max_depth``.

        ``None`` when every depth above the shift-register floor is its own plateau (an
        integer lattice above the floor is exact then) or without a capacity model.
        """
        if self.capacities is None or self.capacities.identity_above_shift(i):
            return None
        tops = self.capacities.plateau_tops(i, max(max_depth, 0) + self.offset)
        return [t - self.offset for t in tops]

    def min_depth(self, i: int) -> int:
        """Smallest register value worth requesting: the top of the shift-register floor."""
        if self.capacities is None:
            return 1
        return self.capacities.plateau_top(i, 1 + self.offset) - self.offset


class PrimitiveCost:
    """FPGA primitives (LUTs, FFs, RAMB18, URAM288) from the tables FINN exports at build time.

    ``tables`` is the ``fifo_cost_tables`` entry of the driver's ``settings.json``, written by
    ``MakePYNQDriver`` from ``finn.util.fifo_cost``: for every FIFO id the ladder
    ``steps = [[largest depth of the step, [lut, ff, bram18, uram]], ...]`` of the RTL FIFO
    (``finn-rtllib/fifo/hdl/fifo.sv``) at the FIFO's width and ``ram_style``, plus the
    ``weights`` that turn the vector into a scalar (LUT equivalents of the target device's
    capacity). Depths in the tables are real FIFO depths; this class takes the driver's
    capacity register values and adds ``offset`` before the lookup.

    The scalar cost of the RTL is not monotone in the depth (one URAM above depth 2028 can be
    cheaper than eight RAMB18 below it), but feasibility is: a FIFO may always be made deeper.
    ``cost_fifo`` therefore returns the *envelope* ``min(cost(d') for d' >= d)``, which is
    non-decreasing as the searches require, and ``realize`` maps a found configuration onto the
    depths that attain the envelope (the largest depth of the cheapest step at or above). The
    envelope is constant between the undominated steps, so ``breakpoints`` (their largest
    depths, in register units) is a lossless candidate set for the lattice. Beyond the last
    tabulated depth the vector is extrapolated with the slope of the last two steps.
    """

    unit = "LUTeq"

    def __init__(self, tables: Dict, offset: int = 1):
        """Build the lookup from the exported tables and the depth offset of the driver."""
        self.resources = list(tables["resources"])
        self.weights = [float(tables["weights"].get(r, 0.0)) for r in self.resources]
        self.weights_source = tables.get("weights_source")
        self.offset = offset
        fifos = tables["fifos"]
        self.num_fifos = len(fifos)
        self.ram_styles: List[str] = []
        self._max_depths: List[List[int]] = []
        self._vectors: List[List[List[float]]] = []
        self._scalars: List[List[float]] = []
        self._envelope: List[List[int]] = []  # per step: index of the cheapest step at/above
        self._breakpoints: List[List[int]] = []
        for i in range(self.num_fifos):
            entry = fifos[str(i)]
            steps = entry["steps"]
            if not steps:
                raise ValueError(f"empty cost table for FIFO {i}")
            max_depths = [int(s[0]) for s in steps]
            vectors = [[float(x) for x in s[1]] for s in steps]
            if any(len(v) != len(self.resources) for v in vectors):
                raise ValueError(f"cost table of FIFO {i} does not match the resource list")
            scalars = [self._scalar(v) for v in vectors]
            envelope = [0] * len(steps)
            best = len(steps) - 1
            for k in range(len(steps) - 1, -1, -1):
                if scalars[k] < scalars[best]:
                    best = k
                envelope[k] = best
            self.ram_styles.append(entry.get("ram_style", "auto"))
            self._max_depths.append(max_depths)
            self._vectors.append(vectors)
            self._scalars.append(scalars)
            self._envelope.append(envelope)
            self._breakpoints.append(
                [max_depths[k] - offset for k in range(len(steps)) if envelope[k] == k]
            )

    def _scalar(self, vector: Sequence[float]) -> float:
        """Weighted sum of a primitive vector."""
        return sum(w * v for w, v in zip(self.weights, vector))

    def _step(self, i: int, depth: int) -> Optional[int]:
        """Index of the step of FIFO ``i`` that contains register value ``depth`` (None beyond)."""
        k = bisect.bisect_left(self._max_depths[i], depth + self.offset)
        return k if k < len(self._max_depths[i]) else None

    def _extrapolate(self, i: int, depth: int) -> List[float]:
        """Vector beyond the table: the last step continued with the slope of the last two."""
        max_depths, vectors = self._max_depths[i], self._vectors[i]
        last = vectors[-1]
        if len(vectors) < 2:
            return list(last)
        span = max_depths[-1] - max_depths[-2]
        extra = depth + self.offset - max_depths[-1]
        return [v + (v - p) / span * extra for v, p in zip(last, vectors[-2])]

    def vector_fifo(self, i: int, depth: int) -> List[float]:
        """Primitive vector of FIFO ``i`` at the depth ``realize`` would build for ``depth``."""
        if depth >= UNBOUNDED_DEPTH:
            return [math.inf] * len(self.resources)
        k = self._step(i, depth)
        if k is None:
            return self._extrapolate(i, depth)
        return list(self._vectors[i][self._envelope[i][k]])

    def vector(self, depths: Sequence[int]) -> Dict[str, float]:
        """Summed primitive vector of a configuration, keyed by resource."""
        total = [0.0] * len(self.resources)
        for i, d in enumerate(depths):
            total = [t + v for t, v in zip(total, self.vector_fifo(i, d))]
        return dict(zip(self.resources, total))

    def cost_fifo(self, i: int, depth: int) -> float:
        """Envelope cost of FIFO ``i`` in LUT equivalents; unbounded FIFOs are infinite."""
        if depth >= UNBOUNDED_DEPTH:
            return math.inf
        k = self._step(i, depth)
        if k is None:
            return self._scalar(self._extrapolate(i, depth))
        return self._scalars[i][self._envelope[i][k]]

    def cost(self, depths: Sequence[int]) -> float:
        """Total envelope cost of a configuration in LUT equivalents."""
        return sum(self.cost_fifo(i, d) for i, d in enumerate(depths))

    def realize(self, depths: Sequence[int]) -> Tuple[int, ...]:
        """Per FIFO the largest depth of the cheapest step at or above the given depth.

        Never smaller than the input, so a feasible configuration stays feasible; beyond the
        tables and for unbounded FIFOs the depth is kept.
        """
        out = []
        for i, d in enumerate(depths):
            d = int(d)
            k = self._step(i, d) if d < UNBOUNDED_DEPTH else None
            out.append(d if k is None else self._max_depths[i][self._envelope[i][k]] - self.offset)
        return tuple(out)

    def breakpoints(self, i: int) -> List[int]:
        """Register values at which the envelope cost of FIFO ``i`` changes (ascending)."""
        return list(self._breakpoints[i])

    def exact_up_to(self, i: int) -> int:
        """Largest register value of FIFO ``i`` the tables cover; beyond it the cost is extrapolated."""
        return self._max_depths[i][-1] - self.offset

    def describe(self) -> Dict:
        """The weighting, for the report."""
        return {
            "unit": self.unit,
            "resources": list(self.resources),
            "weights": dict(zip(self.resources, self.weights)),
            "weights_source": self.weights_source,
        }


class Lattice:
    """Candidate depths per FIFO within ``[lower_i, upper_i]``.

    Without ``candidates`` the candidates of a FIFO are the integers of its range at a common
    ``step``. With ``candidates`` (one ascending list per FIFO, e.g. ``PrimitiveCost.
    breakpoints`` or ``TotalBitsCost.breakpoints``, ``None`` keeping the integer range for
    that FIFO) they are the listed depths inside the range plus the two bounds; beyond the
    last listed depth the spacing of the last two is continued, which is the right thing for
    a cost ladder whose top tier has a constant period. Every access of the search strategies
    to neighbouring or intermediate depths goes through this class.
    """

    def __init__(
        self,
        lower: Sequence[int],
        upper: Sequence[int],
        step: int = 1,
        candidates: Optional[Sequence[Optional[Sequence[int]]]] = None,
    ):
        """Per-FIFO bounds (inclusive), the integer step and/or the candidate lists.

        A ``None`` entry in ``candidates`` keeps the integer range for that FIFO.
        """
        if len(lower) != len(upper):
            raise ValueError("lower and upper bounds must have the same length")
        self.lower = tuple(int(x) for x in lower)
        self.upper = tuple(max(int(u), lo) for u, lo in zip(upper, self.lower))
        self.step = step
        self.candidates = None
        if candidates is not None:
            if len(candidates) != len(self.lower):
                raise ValueError("one candidate list per FIFO is required")
            self.candidates = [
                None if cs is None else sorted(set(int(c) for c in cs)) for cs in candidates
            ]
        self._cands: Dict[int, List[int]] = {}

    @property
    def num_fifos(self) -> int:
        """Number of FIFOs."""
        return len(self.lower)

    def restrict(self, lower: Sequence[int], upper: Sequence[int]) -> "Lattice":
        """The same lattice on other bounds."""
        return Lattice(lower, upper, self.step, self.candidates)

    def cands(self, i: int) -> Optional[List[int]]:
        """Ascending candidate depths of FIFO ``i`` (``None`` for an integer range)."""
        if self.candidates is None or self.candidates[i] is None:
            return None
        cached = self._cands.get(i)
        if cached is not None:
            return cached
        lo, up = self.lower[i], self.upper[i]
        listed = self.candidates[i]
        cs = [c for c in listed if lo < c < up]
        if len(listed) >= 2 and up > listed[-1]:
            period = listed[-1] - listed[-2]
            c = listed[-1] + period
            while c < up:
                cs.append(c)
                c += period
        cs = [lo] + cs + ([up] if up > lo else [])
        self._cands[i] = cs
        return cs

    def next_up(self, i: int, depth: int) -> Optional[int]:
        """Next larger candidate depth of FIFO ``i``, or ``None`` at the upper bound."""
        cs = self.cands(i)
        if cs is None:
            nxt = depth + self.step
            return nxt if nxt <= self.upper[i] else None
        k = bisect.bisect_right(cs, depth)
        return cs[k] if k < len(cs) else None

    def next_down(self, i: int, depth: int) -> Optional[int]:
        """Next smaller candidate depth of FIFO ``i``, or ``None`` at the lower bound."""
        cs = self.cands(i)
        if cs is None:
            nxt = depth - self.step
            return nxt if nxt >= self.lower[i] else None
        k = bisect.bisect_left(cs, depth) - 1
        return cs[k] if k >= 0 else None

    def mid(self, i: int, lo: int, hi: int) -> Optional[int]:
        """Candidate depth in the middle of ``[lo, hi]`` for FIFO ``i`` (``None`` without one)."""
        cs = self.cands(i)
        if cs is None:
            return (lo + hi) // 2 if lo <= hi else None
        left, right = bisect.bisect_left(cs, lo), bisect.bisect_right(cs, hi)
        return cs[(left + right - 1) // 2] if left < right else None

    def clamp_one(self, i: int, depth: int) -> int:
        """Clamp one FIFO's depth into its bounds and, with candidates, up to the next one."""
        d = min(max(int(depth), self.lower[i]), self.upper[i])
        cs = self.cands(i)
        return d if cs is None else cs[bisect.bisect_left(cs, d)]

    def clamp(self, depths: Sequence[int]) -> Tuple[int, ...]:
        """Clamp a configuration into the bounds and, with candidates, up to the next one."""
        return tuple(self.clamp_one(i, d) for i, d in enumerate(depths))

    def contains(self, depths: Sequence[int]) -> bool:
        """Return whether a configuration lies within the lattice bounds."""
        return all(lo <= d <= up for d, lo, up in zip(depths, self.lower, self.upper))


class SearchBudget:
    """Limits on the number of oracle evaluations and the wall-clock time of a search."""

    def __init__(
        self, max_evaluations: Optional[int] = None, max_runtime_s: Optional[float] = None
    ):
        """Either limit may be ``None`` for "unlimited"."""
        self.max_evaluations = max_evaluations
        self.max_runtime_s = max_runtime_s
        self.start_time = time.time()

    def start(self):
        """(Re)start the wall-clock budget."""
        self.start_time = time.time()

    def exhausted(self, num_evaluations: int) -> bool:
        """Return whether either limit has been reached."""
        if self.max_evaluations is not None and num_evaluations >= self.max_evaluations:
            return True
        if self.max_runtime_s is not None and time.time() - self.start_time >= self.max_runtime_s:
            return True
        return False


@dataclass
class LogEntry:
    """One oracle evaluation in the search log."""

    index: int
    depths: Tuple[int, ...]
    result: EvalResult
    cost: float
    info: Dict = field(default_factory=dict)


class EvaluationCache:
    """Memoises oracle evaluations and records every real evaluation in order.

    The cache only stores evaluations that actually ran; a cache hit does not add a log entry
    (``num_cache_hits`` counts them). ``evaluate`` returns the log entry of the evaluation so a
    strategy can annotate it with its own bookkeeping (``info``).
    """

    def __init__(self, oracle: Oracle, cost_model: CostModel):
        """Wrap an oracle and the cost model used for the logged cost of every evaluation."""
        self.oracle = oracle
        self.cost_model = cost_model
        self.results: Dict[Tuple[int, ...], LogEntry] = {}
        self.log: List[LogEntry] = []
        self.num_cache_hits = 0

    @property
    def num_evaluations(self) -> int:
        """Number of real oracle evaluations so far."""
        return len(self.log)

    def get(self, depths: Sequence[int]) -> Optional[LogEntry]:
        """Return the cached entry of a configuration, if any."""
        return self.results.get(tuple(depths))

    def evaluate(
        self,
        depths: Sequence[int],
        reuse: bool = True,
        need_flags: bool = False,
        need_peaks: bool = False,
        cost: Optional[float] = None,
        **info,
    ) -> LogEntry:
        """Evaluate a configuration (or reuse a cached result) and return its log entry.

        A cached result is only reused when it carries the requested optional data. ``cost``
        is the configuration's cost when the caller already knows it (saves one cost-model
        pass over all FIFOs per evaluation).
        """
        key = tuple(int(d) for d in depths)
        if reuse:
            hit = self.results.get(key)
            if hit is not None:
                if (not need_flags or hit.result.producer_blocked is not None) and (
                    not need_peaks or hit.result.peak is not None
                ):
                    self.num_cache_hits += 1
                    return hit
        result = self.oracle.evaluate(key, need_flags=need_flags, need_peaks=need_peaks)
        entry = LogEntry(
            index=len(self.log),
            depths=key,
            result=result,
            cost=self.cost_model.cost(key) if cost is None else float(cost),
            info=dict(info),
        )
        self.log.append(entry)
        self.results[key] = entry
        return entry


@dataclass
class SearchResult:
    """Outcome of a search strategy.

    ``depths`` is always a configuration believed feasible (at worst the seed), so that a
    report based on it is never empty or infeasible. ``optimal_proven`` is relative to the
    feasibility predicate and the lattice box the search was run on. ``lower_bound_cost`` is a
    proven lower bound on the cost of any feasible configuration in that box.
    """

    strategy: str
    depths: Tuple[int, ...]
    cost: float
    result: Optional[EvalResult]
    optimal_proven: bool = False
    lower_bound_cost: Optional[float] = None
    lower_bounds: Optional[Tuple[int, ...]] = None
    lower_bounds_cost: Optional[float] = None
    num_evaluations: int = 0
    duration_s: float = 0.0
    open_nodes: int = 0
    budget_exhausted: bool = False
    seed_strategy: Optional[str] = None
    seed_depths: Optional[Tuple[int, ...]] = None
    seed_cost: Optional[float] = None
    abort_reason: Optional[str] = None
    incumbent_trace: List[Tuple[int, float]] = field(default_factory=list)
    pareto: List[Dict] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)
    cost_unit: str = "kB"


class SearchContext:
    """Everything a search strategy needs, shared between strategies run back to back.

    ``start_depths`` is the configuration the targets were measured at (the paced-mode peaks
    for the live driver), which is feasible by definition and serves as the default seed.
    """

    def __init__(
        self,
        oracle: Oracle,
        feasibility: FeasibilityCheck,
        cost_model: CostModel,
        start_depths: Sequence[int],
        widths: Sequence[int],
        cache: Optional[EvaluationCache] = None,
        lattice: Optional[Lattice] = None,
        budget: Optional[SearchBudget] = None,
        log: Callable[[str], None] = print,
        rng=random,
        reuse_binary_evaluations: bool = False,
    ):
        """Bundle oracle, predicate, cost model, lattice, cache and budget for the searches."""
        self.oracle = oracle
        self.feasibility = feasibility
        self.cost_model = cost_model
        self.start_depths = tuple(int(d) for d in start_depths)
        self.widths = list(widths)
        self.cache = cache if cache is not None else EvaluationCache(oracle, cost_model)
        self.lattice = (
            lattice
            if lattice is not None
            else Lattice([1] * len(self.start_depths), self.start_depths)
        )
        self.budget = budget if budget is not None else SearchBudget()
        self.log = log
        self.rng = rng
        # The binary strategies re-measure every configuration like the original driver did,
        # so that their evaluation sequence (and jitter exposure) is unchanged.
        self.reuse_binary_evaluations = reuse_binary_evaluations

    @property
    def num_fifos(self) -> int:
        """Number of FIFOs."""
        return len(self.start_depths)

    def feasible(self, entry: LogEntry) -> bool:
        """Shortcut for the feasibility predicate on a log entry."""
        return self.feasibility.feasible(entry.result)

    def cost(self, depths: Sequence[int]) -> float:
        """Shortcut for the cost model."""
        return self.cost_model.cost(depths)

    def start_entry(self) -> Optional[LogEntry]:
        """Log entry of the starting configuration (the target measurement), if evaluated."""
        return self.cache.get(self.start_depths)

    def budget_exhausted(self) -> bool:
        """Return whether the evaluation/time budget is used up."""
        return self.budget.exhausted(self.cache.num_evaluations)


# ---------------------------------------------------------------------------------------
# Binary search (coordinate descent) in all FIFO orders of the original driver
# ---------------------------------------------------------------------------------------

BINARY_ORDERS = ("forward", "reverse", "largest_first", "deepest_first", "alternating", "random")


def binary_fifo_order(order: str, start_depths: Sequence[int], widths: Sequence[int], rng=random):
    """FIFO visiting order of the binary search strategies (identical to the original driver)."""
    n = len(start_depths)
    if order == "forward":
        return list(range(n))
    if order == "reverse":
        return list(range(n - 1, -1, -1))
    if order == "largest_first":
        return sorted(range(n), key=lambda i: -start_depths[i] * widths[i])
    if order == "deepest_first":
        return sorted(range(n), key=lambda i: -start_depths[i])
    if order == "alternating":
        fifo_order = []
        left, right = 0, n - 1
        while left <= right:
            fifo_order.append(left)
            if left != right:
                fifo_order.append(right)
            left += 1
            right -= 1
        return fifo_order
    if order == "random":
        fifo_order = list(range(n))
        rng.shuffle(fifo_order)
        return fifo_order
    raise ValueError(f"Unknown binary search order: {order}")


def search_binary(ctx: SearchContext, order: str = "largest_first", **_ignored) -> SearchResult:
    """Per-FIFO binary search for the minimum depth, visiting the FIFOs in ``order``.

    This is the original ``size_iteratively_binary_search`` of the live driver expressed on the
    oracle: starting from the configuration the targets were measured at, each FIFO in turn is
    reduced by binary search in ``[1, start]`` while all others keep their current depth.
    """
    t0 = time.time()
    fifo_depths = list(ctx.start_depths)
    fifo_order = binary_fifo_order(order, ctx.start_depths, ctx.widths, ctx.rng)
    fb = ctx.feasibility
    iteration = 0
    budget_exhausted = False

    for fifo_id in fifo_order:
        if budget_exhausted:
            break
        ctx.log(f"Binary searching for FIFO {fifo_id}...")
        low = 1
        high = fifo_depths[fifo_id]
        best_working_depth = high

        while low <= high:
            if ctx.budget_exhausted():
                budget_exhausted = True
                break
            mid = ctx.lattice.mid(fifo_id, low, high)
            if mid is None:
                # no candidate left in [low, high]: every depth there costs the same as the
                # best working depth
                break
            test_depths = fifo_depths.copy()
            test_depths[fifo_id] = mid
            entry = ctx.cache.evaluate(
                test_depths,
                reuse=ctx.reuse_binary_evaluations,
                phase="binary",
                tested_fifo=fifo_id,
                tested_depth=mid,
            )
            if ctx.feasible(entry):
                best_working_depth = mid
                high = mid - 1
                status = "PASS"
            else:
                low = mid + 1
                status = "FAIL"
            iteration += 1
            entry.info.update(
                status=status,
                search_bounds=[low, high],
                best_working_depth=best_working_depth,
            )
            r = entry.result
            ctx.log(f"  Iteration {iteration}: Testing depth {mid} - {status}")
            ctx.log(f"    Binary search bounds: [{low}, {high}]")
            ctx.log(f"    Best working depth so far: {best_working_depth}")
            if fb.stop_condition in ("interval", "both"):
                ctx.log(
                    f"    Interval: {r.interval}, "
                    f"Threshold: {fb.relaxed_interval_threshold:.1f} "
                    f"(Target: {fb.target_interval})"
                )
            if fb.stop_condition in ("latency", "both"):
                ctx.log(
                    f"    Latency: {r.latency}, "
                    f"Threshold: {fb.relaxed_latency_threshold:.1f} "
                    f"(Target: {fb.target_latency})"
                )

        fifo_depths[fifo_id] = best_working_depth
        ctx.log(f"  FIFO {fifo_id} minimized to depth {best_working_depth}")
        ctx.log(f"  Total FIFO cost ({_unit(ctx)}): {ctx.cost(fifo_depths)}")

    final = tuple(fifo_depths)
    final_entry = ctx.cache.get(final)
    return SearchResult(
        strategy=f"binary_{order}",
        depths=final,
        cost=ctx.cost(final),
        result=final_entry.result if final_entry is not None else None,
        optimal_proven=False,
        num_evaluations=ctx.cache.num_evaluations,
        duration_s=time.time() - t0,
        budget_exhausted=budget_exhausted,
        seed_strategy=None,
        seed_depths=ctx.start_depths,
        seed_cost=ctx.cost(ctx.start_depths),
    )


# ---------------------------------------------------------------------------------------
# Shared helpers of the exact searches
# ---------------------------------------------------------------------------------------


def compute_lower_bounds(ctx: SearchContext) -> Tuple[int, ...]:
    """Per-FIFO lower bounds: the minimal depth of each FIFO with all others unbounded.

    By monotonicity every feasible configuration satisfies ``d >= lb`` component-wise, so the
    cost of ``lb`` is a global lower bound on the optimum. "Others unbounded" is deliberately not
    "others at their start depth": shrinking one FIFO can raise the peak occupancy of its
    neighbours above the start depth.

    If the budget runs out, the bounds of the unfinished FIFOs fall back to the smallest depth
    not yet proven infeasible, which keeps them valid (if loose) lower bounds.
    """
    lb = []
    exhausted = False
    for fifo_id in range(ctx.num_fifos):
        start = ctx.start_depths[fifo_id]
        low = ctx.lattice.lower[fifo_id]
        high = start
        best = start
        ctx.log(f"Lower bound for FIFO {fifo_id} (all others unbounded)...")
        while low <= high:
            if exhausted or ctx.budget_exhausted():
                exhausted = True
                best = low
                break
            mid = ctx.lattice.mid(fifo_id, low, high)
            if mid is None:
                break
            probe = [UNBOUNDED_DEPTH] * ctx.num_fifos
            probe[fifo_id] = mid
            entry = ctx.cache.evaluate(
                probe, phase="lower_bound", tested_fifo=fifo_id, tested_depth=mid
            )
            if ctx.feasible(entry):
                best = mid
                high = mid - 1
                entry.info["status"] = "PASS"
            else:
                low = mid + 1
                entry.info["status"] = "FAIL"
            entry.info["search_bounds"] = [low, high]
            ctx.log(f"  depth {mid}: {entry.info['status']}")
        lb.append(best)
        ctx.log(f"  FIFO {fifo_id} lower bound: {best}{' (budget exhausted)' if exhausted else ''}")
    return tuple(lb)


def _upper_bounds(ctx: SearchContext, upper_bound_factor: float) -> Tuple[int, ...]:
    """Upper corner of the search box: ``factor * start`` per FIFO, at least the start depth."""
    return tuple(
        max(int(math.ceil(upper_bound_factor * d)), d, lo)
        for d, lo in zip(ctx.start_depths, ctx.lattice.lower)
    )


def cost_corner(
    ctx: SearchContext, lb: Sequence[int], seed_depths: Sequence[int], seed_cost: float
) -> Tuple[Tuple[int, ...], bool]:
    """Upper corner of the box that holds every configuration cheaper than the seed.

    Every feasible configuration satisfies ``d >= lb`` (``compute_lower_bounds``) and the cost
    is additive and non-decreasing per FIFO, so a feasible ``d`` costs at least
    ``cost_fifo(e, d_e) + cost(lb) - cost_fifo(e, lb_e)`` for every FIFO ``e``. A configuration
    cheaper than the seed ``s`` therefore has ``cost_fifo(e, d_e) < cost(s) - cost(lb) +
    cost_fifo(e, lb_e)`` for every ``e``; the largest depth within that budget is the corner.
    Nothing outside the box ``[lb, corner]`` is cheaper than the seed, and the corner dominates
    the seed (``s >= lb``), so it is feasible: a search that is exact on this box is exact
    overall. The depth within the budget is found by bisection on the (monotone) per-FIFO cost;
    it lands on the top of a cost plateau by itself.

    Returns the corner and whether any FIFO hit ``MAX_SEARCH_DEPTH`` (the budget could not
    bound it; the claim is then relative to the cap).
    """
    cost_fifo = ctx.cost_model.cost_fifo
    lb_cost = ctx.cost(lb)
    corner = []
    capped = False
    for e in range(ctx.num_fifos):
        budget = seed_cost - lb_cost + cost_fifo(e, lb[e]) + 1e-9
        lo, hi = int(lb[e]), MAX_SEARCH_DEPTH
        if cost_fifo(e, hi) <= budget:
            depth, capped = hi, True
        else:
            # largest depth in [lo, hi) within the budget; lo itself always is
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if cost_fifo(e, mid) <= budget:
                    lo = mid
                else:
                    hi = mid
            depth = lo
        corner.append(max(depth, int(seed_depths[e]), int(lb[e])))
    return tuple(corner), capped


def _search_box(
    ctx: SearchContext,
    lb: Tuple[int, ...],
    seed: "SearchResult",
    upper_bound_factor: Optional[float],
) -> Tuple[Tuple[int, ...], bool, bool]:
    """Upper corner of the exact searches' box, whether it was capped and whether it is exact.

    ``upper_bound_factor`` None takes the cost-derived corner (``cost_corner``, exact overall);
    a number keeps the heuristic box ``factor * start`` (exact only within it). The box is
    exact when the cost model is exact up to the corner (``exact_up_to``, e.g. the end of the
    primitive cost tables; ``None`` means everywhere).
    """
    if upper_bound_factor is None:
        ub, capped = cost_corner(ctx, lb, seed.depths, seed.cost)
    else:
        ub, capped = _upper_bounds(ctx, upper_bound_factor), False
    exact_up_to = getattr(ctx.cost_model, "exact_up_to", None)
    exact = not capped and (
        exact_up_to is None
        or all(exact_up_to(e) is None or u <= exact_up_to(e) for e, u in enumerate(ub))
    )
    return ub, capped, exact


def _run_seed(ctx: SearchContext, seed_strategy: Optional[str], **kwargs) -> SearchResult:
    """Run the seed strategy (or take the start configuration) to obtain a feasible incumbent."""
    if seed_strategy is None:
        start_entry = ctx.start_entry()
        return SearchResult(
            strategy="start",
            depths=ctx.start_depths,
            cost=ctx.cost(ctx.start_depths),
            result=start_entry.result if start_entry is not None else None,
        )
    ctx.log(f"Seeding with strategy {seed_strategy}...")
    return run_search(seed_strategy, ctx, **kwargs)


def _lower_bound_entry_cost(ctx: SearchContext, lb: Tuple[int, ...]) -> float:
    """Cost of the lower-bound corner."""
    return ctx.cost(lb)


def _unit(ctx: SearchContext) -> str:
    """Unit of the cost model for log lines."""
    return getattr(ctx.cost_model, "unit", "kB")


# ---------------------------------------------------------------------------------------
# bottom_up_exact: best-first search from the lower bounds upwards (Stuijk et al. 2008)
# ---------------------------------------------------------------------------------------


def search_bottom_up_exact(
    ctx: SearchContext,
    upper_bound_factor: Optional[float] = None,
    seed_strategy: Optional[str] = None,
    pareto: bool = False,
    pareto_cost_limit: Optional[float] = None,
    lower_bounds: Optional[Sequence[int]] = None,
    **_ignored,
) -> SearchResult:
    """Best-first search over depth configurations ordered by cost, from the lower bounds up.

    Every popped configuration is evaluated; if it is infeasible, only the FIFOs that blocked
    their producer (``producer_blocked``) are enlarged by one lattice step. Any FIFO that never
    blocked its producer could be made unbounded without changing a single event of the
    execution, so every feasible configuration above the popped one must enlarge a blocked
    FIFO: the expansion is complete and the first feasible configuration popped from the
    cost-ordered heap is a global optimum. The search runs on the box ``[lb, corner]`` of
    ``cost_corner`` (``upper_bound_factor`` None), which holds every configuration cheaper
    than the seed; once the cheapest open configuration costs as much as the seed, the seed
    itself is the proven optimum. A numeric ``upper_bound_factor`` keeps the heuristic box
    ``factor * start`` instead, exact only within it.

    ``producer_blocked`` comes from the run-sticky stall flags of the gauges (the per-frame
    flags are stale in a deadlock, where most of the visited configurations end up); an
    oracle that provides none makes the search abort with its seed.

    With ``pareto`` the search does not stop at the first feasible point but keeps popping until
    the cost exceeds ``pareto_cost_limit`` (default: the cost of the seed) and records interval
    and latency of every evaluated configuration, i.e. the cost/performance trade-off curve.
    """
    t0 = time.time()
    seed = _run_seed(ctx, seed_strategy)
    seed_result_cost = seed.cost

    lb = tuple(lower_bounds) if lower_bounds is not None else compute_lower_bounds(ctx)
    ub, box_capped, box_exact = _search_box(ctx, lb, seed, upper_bound_factor)
    lattice = ctx.lattice.restrict(lb, ub)
    lb_cost = _lower_bound_entry_cost(ctx, lb)
    ctx.log(
        f"Lower bounds: {list(lb)} (cost {lb_cost:.3f} {_unit(ctx)}), "
        f"box upper corner: {list(ub)}{' (capped)' if box_capped else ''}"
    )

    heap: List[Tuple[float, Tuple[int, ...]]] = [(round(lb_cost, 9), lb)]
    visited = {lb}
    cost_model = ctx.cost_model
    cap_hit = False
    num_popped = 0
    abort_reason = None
    budget_exhausted = False
    found: Optional[LogEntry] = None
    seed_optimal = False
    pareto_points: List[Dict] = []
    if pareto and pareto_cost_limit is None:
        pareto_cost_limit = seed_result_cost
    incumbent_trace: List[Tuple[int, float]] = []

    while heap:
        if ctx.budget_exhausted():
            budget_exhausted = True
            break
        cost, depths = heapq.heappop(heap)
        if found is None and cost >= seed_result_cost - 1e-9:
            # every configuration cheaper than the seed has been popped and found infeasible:
            # the (feasible) seed is the optimum (pareto mode keeps enumerating up to its limit)
            seed_optimal = True
            if not pareto or cost > pareto_cost_limit:
                heapq.heappush(heap, (cost, depths))
                break
        if found is not None and pareto and cost > pareto_cost_limit:
            heapq.heappush(heap, (cost, depths))
            break
        num_popped += 1
        entry = ctx.cache.evaluate(depths, need_flags=True, phase="bottom_up", popped=num_popped)
        feasible = ctx.feasible(entry)
        entry.info["status"] = "PASS" if feasible else "FAIL"
        r = entry.result
        ctx.log(
            f"  Pop {num_popped}: cost {cost:.3f} {_unit(ctx)} depths {list(depths)} -> "
            f"{entry.info['status']} (interval {r.interval}, latency {r.latency}, "
            f"deadlock {r.deadlock}, open {len(heap)})"
        )
        if pareto:
            pareto_points.append(
                {
                    "depths": list(depths),
                    "cost": cost,
                    "interval": r.interval,
                    "latency": r.latency,
                    "min_latency": r.min_latency,
                    "deadlock": r.deadlock,
                    "feasible": feasible,
                }
            )
        if feasible:
            if found is None:
                found = entry
                incumbent_trace.append((entry.index, cost))
                if not pareto:
                    break
            continue

        blocked = r.producer_blocked
        if blocked is None:
            abort_reason = (
                f"the oracle reports no producer-blocked flags for {list(depths)}; " "cannot expand"
            )
            break
        dependency_set = [e for e, b in enumerate(blocked) if b]
        if not dependency_set:
            # An infeasible configuration without any blocked producer executes identically
            # to the unbounded one, which meets the target: the measurement is noisy.
            # Re-measure once before giving up.
            retry = ctx.cache.evaluate(
                depths, reuse=False, need_flags=True, phase="bottom_up", popped=num_popped
            )
            retry_feasible = ctx.feasible(retry)
            retry.info["status"] = "PASS" if retry_feasible else "FAIL"
            retry.info["retry"] = True
            if retry_feasible:
                if pareto:
                    pareto_points[-1].update(feasible=True, retried=True)
                if found is None:
                    found = retry
                    incumbent_trace.append((retry.index, cost))
                    if not pareto:
                        break
                continue
            blocked = retry.result.producer_blocked or ()
            dependency_set = [e for e, b in enumerate(blocked) if b]
            if not dependency_set:
                abort_reason = (
                    f"infeasible configuration {list(depths)} reports no blocked producer "
                    "twice: the stall flags are unreliable"
                )
                break

        # A child differs from its parent in one FIFO, so its cost is the parent's cost plus
        # the cost difference of that FIFO; recomputing it over all FIFOs made every pop
        # O(num_fifos * |dependency_set|) in Python, comparable to the hardware time on
        # large DUTs.
        for e in dependency_set:
            cur = depths[e]
            nxt = lattice.next_up(e, cur)
            if nxt is None:
                cap_hit = True
                continue
            child_t = depths[:e] + (nxt,) + depths[e + 1 :]
            if child_t not in visited:
                visited.add(child_t)
                # rounded well below the cost of a single bit so that accumulated rounding
                # cannot reorder configurations of equal cost relative to a direct computation
                child_cost = round(
                    cost + cost_model.cost_fifo(e, nxt) - cost_model.cost_fifo(e, cur), 9
                )
                heapq.heappush(heap, (child_cost, child_t))

    heap_min = heap[0][0] if heap else None
    if found is not None:
        depths = found.depths
        result = SearchResult(
            strategy="bottom_up_exact",
            depths=depths,
            cost=ctx.cost(depths),
            result=found.result,
            optimal_proven=box_exact,
            lower_bound_cost=ctx.cost(depths),
        )
    elif seed_optimal and abort_reason is None:
        # Nothing cheaper than the seed is feasible: the seed is the optimum
        result = SearchResult(
            strategy="bottom_up_exact",
            depths=seed.depths,
            cost=seed.cost,
            result=seed.result,
            optimal_proven=box_exact,
            lower_bound_cost=seed.cost,
        )
    else:
        # No feasible configuration found: return the seed. Nothing cheaper than the heap
        # minimum is feasible, which is the proven lower bound of this partial search.
        result = SearchResult(
            strategy="bottom_up_exact",
            depths=seed.depths,
            cost=seed.cost,
            result=seed.result,
            optimal_proven=False,
            lower_bound_cost=min(seed.cost, heap_min) if heap_min is not None else lb_cost,
        )
    result.lower_bounds = lb
    result.lower_bounds_cost = lb_cost
    result.num_evaluations = ctx.cache.num_evaluations
    result.duration_s = time.time() - t0
    result.open_nodes = len(heap)
    result.budget_exhausted = budget_exhausted
    result.seed_strategy = seed_strategy
    result.seed_depths = seed.depths
    result.seed_cost = seed.cost
    result.abort_reason = abort_reason
    result.incumbent_trace = incumbent_trace
    result.pareto = pareto_points
    result.extra = {
        "num_popped": num_popped,
        "box_upper": list(ub),
        "box_cap_hit": cap_hit,
        "box_capped": box_capped,
        "box_exact": box_exact,
        "seed_optimal": seed_optimal,
        "num_cache_hits": ctx.cache.num_cache_hits,
    }
    return result


# ---------------------------------------------------------------------------------------
# top_down_bnb: branch-and-bound over boxes of depth vectors
# ---------------------------------------------------------------------------------------


def _replayable(hi: Sequence[int], run: Sequence[int], peaks: Sequence[int], configured) -> bool:
    """Whether a run measured at ``run`` with ``peaks`` is, event for event, the run at ``hi``.

    Compared in configured register units: for every FIFO either both configurations apply the
    same register (same hardware), or the FIFO's peak fill stayed strictly below both registers,
    so it never blocked its producer in the measured run and cannot block in the run at ``hi``;
    every other FIFO is unchanged, hence no event differs. A gauge with register ``c`` blocks
    only at a fill of ``c + 1``, so ``peak < register`` is conservative by one. Configured
    registers are never smaller than the requested ones, so the test in requested units would be
    sound as well, only blind to the depths that build the same FIFO.
    """
    hi_c = configured(hi)
    run_c = configured(run)
    return all(h == r or p < min(h, r) for h, r, p in zip(hi_c, run_c, peaks))


def _add_minimal(points: List[Tuple[int, ...]], f: Tuple[int, ...]) -> None:
    """Add ``f`` to a set of component-wise minimal points (drop points it is below)."""
    if any(all(g_e <= f_e for g_e, f_e in zip(g, f)) for g in points):
        return
    points[:] = [g for g in points if not all(f_e <= g_e for f_e, g_e in zip(f, g))]
    points.append(f)


def search_top_down_bnb(
    ctx: SearchContext,
    upper_bound_factor: Optional[float] = None,
    seed_strategy: Optional[str] = "binary_largest_first",
    node_order: str = "dfs",
    lower_bounds: Optional[Sequence[int]] = None,
    infer_feasible: bool = True,
    feasible_floor: str = "peaks",
    verify_inferred: bool = False,
    witness_window: int = 512,
    **_ignored,
) -> SearchResult:
    """Branch-and-bound over boxes ``[lo, hi]`` of depth vectors.

    A box is pruned when its lower corner is not cheaper than the incumbent, or when its upper
    corner is infeasible (by monotonicity no point in the box is feasible then). Otherwise the
    upper corner is a feasible candidate, and the box is split along the FIFO with the largest
    cost range: a "shrink" child (``hi_e = m``) and a "keep large" child (``lo_e = m + 1``).
    With only the shrink children in a fixed order, this is the per-FIFO binary search; the
    keep-large children plus the bound pruning make it complete.

    The peak occupancies of a feasible upper corner give a cheaper configuration with the exact
    same execution (``min(hi, max(lo, peak))``), which improves the incumbent early. It does
    not shrink the box itself: other points of the box with smaller depths elsewhere can need
    more than the observed peak of a FIFO, so the box must be kept for completeness.

    The search box is ``[lb, corner]`` with the cost-derived corner of ``cost_corner``
    (``upper_bound_factor`` None), which holds every configuration cheaper than the seed, so a
    completed search is exact overall; a numeric ``upper_bound_factor`` keeps the heuristic
    box ``factor * start``, exact only within it. On budget exhaustion the incumbent and the
    proven lower bound are reported.

    With ``infer_feasible`` an upper corner whose outcome follows from earlier measurements is
    not measured (the root corner always is): a corner is *replayed* from a measured feasible
    run when every FIFO has the same configured register or stayed strictly below both
    registers in that run (``_replayable``; verdict, interval, latency and peaks carry over),
    or it is feasible by *monotonicity* when it is component-wise at least a known feasible
    point (then without peaks). The known feasible points are the measured feasible
    configurations and, with ``feasible_floor="peaks"``, the peak vectors of the measured
    feasible runs (a register equal to the peak fill reproduces the run; ``"measured"`` leaves
    them out). Neither rule closes or shrinks a box: an inferred corner is split like a
    measured one and enters the incumbent as inferred, so the confirmation at the end covers
    it; the inferred verdicts cannot produce a wrong proof. ``verify_inferred`` measures the
    skipped corners anyway and counts verdict and peak mismatches (``extra``), for a check on
    hardware; the measured result is then used. The witnesses of both rules are the
    ``witness_window`` most recent ones (a replay almost always comes from an ancestor corner,
    which the depth-first order measured shortly before; dropping older witnesses loses skips,
    never correctness), compared with one vectorised pass per node.

    Every node carries the cost of its two corners and the per-FIFO cost ranges; a split
    changes one FIFO, so the children's values follow from the parent's by one cost-model
    call per corner (the cost is additive), and the branch FIFO is an argmax over the carried
    ranges. The carried sums are exact up to floating-point rounding, which is many orders
    below the smallest cost step (one bit, or one LUT), so no bound or incumbent decision can
    turn on it; an improving incumbent is nevertheless re-costed from scratch.
    """
    if feasible_floor not in ("measured", "peaks"):
        raise ValueError(f"Unknown feasible_floor: {feasible_floor} (measured, peaks)")
    t0 = time.time()
    seed = _run_seed(ctx, seed_strategy)
    seed_num_evaluations = ctx.cache.num_evaluations

    lb = tuple(lower_bounds) if lower_bounds is not None else compute_lower_bounds(ctx)
    ub, box_capped, box_exact = _search_box(ctx, lb, seed, upper_bound_factor)
    lattice = ctx.lattice.restrict(lb, ub)
    lb_cost = _lower_bound_entry_cost(ctx, lb)
    ctx.log(
        f"Lower bounds: {list(lb)} (cost {lb_cost:.3f} {_unit(ctx)}), "
        f"box upper corner: {list(ub)}{' (capped)' if box_capped else ''}"
    )

    # Incumbent: the seed. ``inferred`` marks an incumbent derived from peaks that has not been
    # evaluated directly; it is confirmed at the end.
    incumbent = tuple(seed.depths)
    incumbent_cost = seed.cost
    incumbent_result = seed.result
    incumbent_inferred = False
    best_evaluated = (incumbent, incumbent_cost, incumbent_result)
    incumbent_trace: List[Tuple[int, float]] = [(ctx.cache.num_evaluations, incumbent_cost)]

    def improve(depths, cost, result, inferred):
        """Update the incumbent (and the best directly evaluated point) with a feasible point.

        ``cost`` may be a carried (incrementally updated) value; an improving point is costed
        from scratch before it becomes the incumbent.
        """
        nonlocal incumbent, incumbent_cost, incumbent_result, incumbent_inferred, best_evaluated
        if cost < incumbent_cost:
            cost = ctx.cost(depths)
        if cost < incumbent_cost:
            incumbent, incumbent_cost, incumbent_result = depths, cost, result
            incumbent_inferred = inferred
            incumbent_trace.append((ctx.cache.num_evaluations, cost))
            ctx.log(f"  New incumbent: cost {cost:.3f} {_unit(ctx)} depths {list(depths)}")
        if not inferred and cost < best_evaluated[1]:
            best_evaluated = (depths, cost, result)

    # Node = (lo, hi, cost(lo), cost(hi), ranges): the corner costs are carried and updated
    # for the one FIFO a split changes; ranges (cost_fifo(hi_e) - cost_fifo(lo_e) per FIFO,
    # the basis of the branch choice) are carried on the dfs stack, which stays small, and
    # recomputed on pop for best_bound, whose heap can hold many open nodes.
    cost_fifo = ctx.cost_model.cost_fifo
    keep_ranges = node_order == "dfs"

    def box_ranges(lo, hi):
        """Per-FIFO cost range of a box."""
        return np.array([cost_fifo(e, h) - cost_fifo(e, l) for e, (l, h) in enumerate(zip(lo, hi))])

    root = (lb, ub, lb_cost, ctx.cost(ub), box_ranges(lb, ub))
    # candidate depths per FIFO and their costs, aligned, for the peak-tightened corner (a
    # corner's depths are candidates, so a cost difference is a difference of two entries)
    cand_lists = [lattice.cands(e) for e in range(ctx.num_fifos)]
    cand_costs = [
        None if cs is None else [cost_fifo(e, c) for c in cs] for e, cs in enumerate(cand_lists)
    ]
    if node_order == "dfs":
        nodes: list = [root]
        push = nodes.append
        pop = nodes.pop
    elif node_order == "best_bound":
        nodes = []
        counter = [0]

        def push(node):
            """Queue a node keyed by its bound."""
            counter[0] += 1
            heapq.heappush(nodes, (node[2], counter[0], node))

        def pop():
            """Take the node with the smallest bound."""
            return heapq.heappop(nodes)[2]

        push(root)
    else:
        raise ValueError(f"Unknown node_order: {node_order}")

    num_nodes = 0
    num_pruned_bound = 0
    num_pruned_infeasible = 0
    budget_exhausted = False
    abort_reason = None

    # Witnesses of the skip rules: measured feasible runs with peaks (replay; their configured
    # registers and peaks as rows of two arrays) and the minimal known feasible points
    # (monotonicity): the measured start configuration, the seed if it was measured, every
    # measured feasible corner and, with feasible_floor "peaks", their peaks. Both sets keep
    # the witness_window most recent entries.
    feasible_runs: List[LogEntry] = []
    run_regs: List[Tuple[int, ...]] = []
    run_peaks: List[Tuple[int, ...]] = []
    known_feasible: List[Tuple[int, ...]] = []
    arrays: Dict[str, Optional[np.ndarray]] = {"regs": None, "peaks": None, "known": None}
    skipped_corners: List[Dict] = []
    num_skipped = {"replay": 0, "monotone": 0}
    verify_mismatches = {"verdict": 0, "peak": 0}

    def configured(depths):
        """Register values the oracle applies for a configuration."""
        return configured_depths(ctx.oracle, depths)

    def witness(entry: LogEntry) -> None:
        """Record a measured feasible evaluation for the skip rules."""
        if entry.result.peak is not None:
            feasible_runs.append(entry)
            regs = entry.result.configured
            run_regs.append(tuple(regs) if regs is not None else configured(entry.depths))
            run_peaks.append(tuple(int(p) for p in entry.result.peak))
            if len(feasible_runs) > witness_window:
                del feasible_runs[0], run_regs[0], run_peaks[0]
            arrays["regs"] = arrays["peaks"] = None
            if feasible_floor == "peaks":
                _add_minimal(known_feasible, run_peaks[-1])
        _add_minimal(known_feasible, entry.depths)
        if len(known_feasible) > witness_window:
            del known_feasible[0]
        arrays["known"] = None

    for witness_depths in (ctx.start_depths, tuple(seed.depths)):
        witness_entry = ctx.cache.get(witness_depths)
        if witness_entry is not None and ctx.feasible(witness_entry):
            witness(witness_entry)

    def infer(lo, hi):
        """Rule and witness for a corner whose outcome is known, or None.

        The replay test of ``_replayable`` over all witness runs in one array pass: a run
        replays ``hi`` when, for every FIFO, both apply the same configured register or the
        run's peak stayed strictly below both registers. The most recent witness wins.
        """
        if feasible_runs:
            if arrays["regs"] is None:
                arrays["regs"] = np.array(run_regs, dtype=np.int64)
                arrays["peaks"] = np.array(run_peaks, dtype=np.int64)
            regs, peaks = arrays["regs"], arrays["peaks"]
            hi_c = np.array(configured(hi), dtype=np.int64)
            ok = ((regs == hi_c) | (peaks < np.minimum(regs, hi_c))).all(axis=1)
            hits = np.flatnonzero(ok)
            if hits.size:
                return "replay", int(hits[-1])
        if known_feasible:
            if arrays["known"] is None:
                arrays["known"] = np.array(known_feasible, dtype=np.int64)
            if (arrays["known"] <= np.array(hi, dtype=np.int64)).all(axis=1).any():
                return "monotone", None
        return None

    def open_bound():
        """Smallest bound among the open nodes (None when there are none)."""
        if node_order == "dfs":
            return min((n[2] for n in nodes), default=None)
        return nodes[0][0] if nodes else None

    while nodes:
        if ctx.budget_exhausted():
            budget_exhausted = True
            break
        lo, hi, cost_lo, cost_hi, ranges = pop()
        num_nodes += 1
        if cost_lo >= incumbent_cost:
            num_pruned_bound += 1
            continue
        inferred = None
        if infer_feasible and num_nodes > 1 and ctx.cache.get(hi) is None:
            inferred = infer(lo, hi)
        if inferred is not None:
            rule, k = inferred
            replayed = feasible_runs[k].result if rule == "replay" else None
            # compact record (the log of a large search holds 1e5 of them): the corner, the
            # rule and the log index of the witness run; the box follows from the node tree
            record = {
                "node": num_nodes,
                "depths": list(hi),
                "rule": rule,
                "witness_index": feasible_runs[k].index if k is not None else None,
            }
            if verify_inferred:
                entry = ctx.cache.evaluate(
                    hi, need_peaks=True, cost=cost_hi, phase="bnb_verify", node=num_nodes
                )
                measured_feasible = ctx.feasible(entry)
                record["verified_feasible"] = measured_feasible
                if not measured_feasible:
                    verify_mismatches["verdict"] += 1
                if replayed is not None and entry.result.peak != replayed.peak:
                    verify_mismatches["peak"] += 1
                    record["measured_peak"] = list(entry.result.peak or ())
                    record["replayed_peak"] = list(replayed.peak)
                skipped_corners.append(record)
                if not measured_feasible:
                    # the inference was wrong: treat the corner as measured infeasible
                    entry.info["status"] = "FAIL"
                    num_pruned_infeasible += 1
                    continue
                entry.info["status"] = "PASS"
                witness(entry)
                improve(hi, entry.cost, entry.result, inferred=False)
                peak = entry.result.peak
            else:
                skipped_corners.append(record)
                num_skipped[rule] += 1
                improve(hi, cost_hi, replayed, inferred=True)
                peak = replayed.peak if replayed is not None else None
        else:
            entry = ctx.cache.evaluate(
                hi, need_peaks=True, cost=cost_hi, phase="bnb", node=num_nodes
            )
            feasible = ctx.feasible(entry)
            if not feasible and num_nodes == 1:
                # The root corner dominates the feasible start configuration; a failure here is
                # measurement noise. Re-measure once, then give up rather than "prove" anything.
                entry = ctx.cache.evaluate(hi, reuse=False, need_peaks=True, phase="bnb", node=1)
                entry.info["retry"] = True
                feasible = ctx.feasible(entry)
                if not feasible:
                    abort_reason = (
                        f"the upper corner {list(hi)} of the search box measured infeasible"
                    )
                    entry.info["status"] = "FAIL"
                    break
            entry.info["box_lo"] = list(lo)
            entry.info["status"] = "PASS" if feasible else "FAIL"
            if not feasible:
                num_pruned_infeasible += 1
                continue
            witness(entry)
            improve(hi, entry.cost, entry.result, inferred=False)
            peak = entry.result.peak
        if peak is not None:
            # the peaks snapped up to the lattice candidates: same cost, more slack; only the
            # FIFOs whose peak lies below the corner change, and the cost follows from cost(hi)
            tight = list(hi)
            tight_cost = cost_hi
            for e in np.flatnonzero(np.less(peak, hi)):
                e = int(e)
                d, h, cs = max(lo[e], int(peak[e])), hi[e], cand_lists[e]
                if cs is None:
                    # integer lattice: d already lies within the box
                    t = d
                    if t != h:
                        tight[e] = t
                        tight_cost += cost_fifo(e, t) - cost_fifo(e, h)
                else:
                    k = bisect.bisect_left(cs, d)
                    t = cs[k]
                    if t != h:
                        tight[e] = t
                        tight_cost += cand_costs[e][k] - cand_costs[e][bisect.bisect_left(cs, h)]
            tight = tuple(tight)
            if tight != hi:
                cached = ctx.cache.get(tight)
                if cached is not None:
                    if ctx.feasible(cached):
                        improve(tight, cached.cost, cached.result, inferred=False)
                else:
                    improve(tight, tight_cost, None, inferred=True)
        if lo == hi:
            continue
        # branch on the FIFO with the largest cost range; none positive means every point of
        # the box costs the same as its (just evaluated) upper corner
        if ranges is None:
            ranges = box_ranges(lo, hi)
        e = int(np.argmax(ranges))
        if ranges[e] <= 0:
            continue
        # a positive cost range in e implies a candidate in [lo_e, hi_e) (the cost is
        # constant between candidates), so m < hi_e exists
        m = lattice.mid(e, lo[e], hi[e])
        if m is None or m >= hi[e]:
            m = lattice.next_down(e, hi[e])
        if m is None or m < lo[e]:
            continue
        c_lo, c_hi = cost_fifo(e, lo[e]), cost_fifo(e, hi[e])
        c_m, c_m1 = cost_fifo(e, m), cost_fifo(e, m + 1)
        keep_lo = lo[:e] + (m + 1,) + lo[e + 1 :]
        shrink_hi = hi[:e] + (m,) + hi[e + 1 :]
        if keep_ranges:
            keep_r, shrink_r = ranges.copy(), ranges.copy()
            keep_r[e], shrink_r[e] = c_hi - c_m1, c_m - c_lo
        else:
            keep_r = shrink_r = None
        # dfs explores the shrink child first (pushed last)
        push((keep_lo, hi, cost_lo + c_m1 - c_lo, cost_hi, keep_r))
        push((lo, shrink_hi, cost_lo, cost_hi + c_m - c_hi, shrink_r))

    # Confirm an incumbent that was only inferred from peak occupancies.
    confirmed = True
    if incumbent_inferred and abort_reason is None:
        entry = ctx.cache.evaluate(incumbent, need_peaks=True, phase="bnb_confirm")
        if ctx.feasible(entry):
            entry.info["status"] = "PASS"
            incumbent_result = entry.result
        else:
            entry.info["status"] = "FAIL"
            confirmed = False
            ctx.log(
                f"  Inferred incumbent {list(incumbent)} failed its confirmation; "
                "falling back to the best directly evaluated configuration."
            )
            incumbent, incumbent_cost, incumbent_result = best_evaluated

    remaining = open_bound()
    if abort_reason is not None:
        optimal_proven = False
        lower_bound_cost = lb_cost
    elif nodes:
        optimal_proven = False
        lower_bound_cost = min(incumbent_cost, remaining) if remaining is not None else lb_cost
    else:
        optimal_proven = confirmed and box_exact
        lower_bound_cost = incumbent_cost if confirmed else lb_cost

    return SearchResult(
        strategy="top_down_bnb",
        depths=tuple(incumbent),
        cost=incumbent_cost,
        result=incumbent_result,
        optimal_proven=optimal_proven,
        lower_bound_cost=lower_bound_cost,
        lower_bounds=lb,
        lower_bounds_cost=lb_cost,
        num_evaluations=ctx.cache.num_evaluations,
        duration_s=time.time() - t0,
        open_nodes=len(nodes),
        budget_exhausted=budget_exhausted,
        seed_strategy=seed_strategy,
        seed_depths=tuple(seed.depths),
        seed_cost=seed.cost,
        abort_reason=abort_reason,
        incumbent_trace=incumbent_trace,
        extra={
            "node_order": node_order,
            "num_nodes": num_nodes,
            "num_pruned_bound": num_pruned_bound,
            "num_pruned_infeasible": num_pruned_infeasible,
            "box_upper": list(ub),
            "box_capped": box_capped,
            "box_exact": box_exact,
            "infer_feasible": infer_feasible,
            "feasible_floor": feasible_floor,
            "witness_window": witness_window,
            "num_skipped_replay": num_skipped["replay"],
            "num_skipped_monotone": num_skipped["monotone"],
            "skipped_corners": skipped_corners,
            "verify_inferred": verify_inferred,
            "verify_mismatches": verify_mismatches if verify_inferred else None,
            "seed_num_evaluations": seed_num_evaluations,
            "incumbent_confirmed": confirmed,
            "num_cache_hits": ctx.cache.num_cache_hits,
        },
    )


# ---------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------


def _binary_strategy(order):
    """Bind a FIFO order to ``search_binary``."""

    def strategy(ctx, **kwargs):
        """Binary search in a fixed FIFO order."""
        return search_binary(ctx, order=order, **kwargs)

    strategy.__name__ = f"binary_{order}"
    strategy.__doc__ = f"Per-FIFO binary search in {order} order."
    return strategy


SEARCH_STRATEGIES: Dict[str, Callable[..., SearchResult]] = {
    **{f"binary_{order}": _binary_strategy(order) for order in BINARY_ORDERS},
    "bottom_up_exact": search_bottom_up_exact,
    "top_down_bnb": search_top_down_bnb,
}


def run_search(strategy: str, ctx: SearchContext, **kwargs) -> SearchResult:
    """Run a strategy from the registry on a search context."""
    if strategy not in SEARCH_STRATEGIES:
        raise ValueError(
            f"Unknown search_strategy: {strategy} (available: {sorted(SEARCH_STRATEGIES)})"
        )
    result = SEARCH_STRATEGIES[strategy](ctx, **kwargs)
    result.cost_unit = _unit(ctx)
    return result


def resolve_strategy_name(
    search_strategy=None, fifo_search_order=None, default="binary_largest_first"
):
    """Map the kwargs ``search_strategy`` / deprecated ``fifo_search_order`` to a strategy name."""
    if search_strategy is not None:
        return search_strategy
    if fifo_search_order is not None:
        return f"binary_{fifo_search_order}"
    return default


def _finite(x):
    """JSON-safe float: ``None`` for infinite or missing values."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return x


def cache_to_iterations(cache: EvaluationCache) -> Dict[str, Dict]:
    """Export the search log in the ``all_iterations`` format of the live driver report.

    Entry ``"0"`` is the first evaluation (the target measurement at the start configuration);
    the others follow in evaluation order with the bookkeeping their strategy attached.
    """
    iterations = {}
    for entry in cache.log:
        r = entry.result
        record = {
            **entry.info,
            "interval": r.interval,
            "min_latency": r.min_latency,
            "latency": r.latency,
            "deadlock": r.deadlock,
            "total_fifo_size_kB": _finite(entry.cost),
            "fifo_depths": list(entry.depths),
        }
        if r.producer_blocked is not None:
            record["producer_blocked"] = list(r.producer_blocked)
        if r.stall_flags is not None:
            record["stall_flags"] = list(r.stall_flags)
        if r.peak is not None:
            record["peak"] = list(r.peak)
        if r.configured is not None:
            record["configured"] = list(r.configured)
        if r.decided_by is not None:
            record["decided_by"] = r.decided_by
        if r.frames is not None:
            record["frames"] = r.frames
        if r.eval_time_s is not None:
            record["eval_time_s"] = round(r.eval_time_s, 6)
        if r.undecided:
            record["undecided"] = True
        iterations[str(entry.index)] = record
    return iterations


def decision_counts(cache: EvaluationCache) -> Dict[str, int]:
    """Number of evaluations in the log per rule that decided them (``EvalResult.decided_by``)."""
    counts: Dict[str, int] = {}
    for entry in cache.log:
        rule = entry.result.decided_by
        if rule is not None:
            counts[rule] = counts.get(rule, 0) + 1
    return counts


def search_result_to_dict(result: SearchResult) -> Dict:
    """JSON-serialisable summary of a search result (without the log)."""
    return {
        "search_strategy": result.strategy,
        "fifo_depths": list(result.depths),
        # the *_kB keys are kept for the consumers of the report; with a primitive cost model
        # they hold that model's scalar (see cost_unit)
        "cost_unit": result.cost_unit,
        "total_kB": _finite(result.cost),
        "optimal_proven": result.optimal_proven,
        "lower_bound_total_kB": _finite(result.lower_bound_cost),
        "optimality_gap_kB": _finite(
            result.cost - result.lower_bound_cost if result.lower_bound_cost is not None else None
        ),
        "lower_bounds": list(result.lower_bounds) if result.lower_bounds is not None else None,
        "lower_bounds_total_kB": _finite(result.lower_bounds_cost),
        "num_evaluations": result.num_evaluations,
        "duration_s": result.duration_s,
        "open_nodes": result.open_nodes,
        "budget_exhausted": result.budget_exhausted,
        "seed_strategy": result.seed_strategy,
        "seed_fifo_depths": list(result.seed_depths) if result.seed_depths is not None else None,
        "seed_total_kB": _finite(result.seed_cost),
        "abort_reason": result.abort_reason,
        "incumbent_trace": [[i, _finite(c)] for i, c in result.incumbent_trace],
        "pareto": result.pareto,
        **result.extra,
    }
