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

"""Per-FIFO monotone depth minimisation on the abstract simulator (SimFIFO's algorithm).

Phases (LiveFIFO Section 4.4 / SimFIFO Section IV):

1. Measure the bottleneck interval ``I*`` with unbounded external FIFOs and free-running
   sources.
2. Pace the sources at ``I*`` and simulate again with unbounded FIFOs; the maximum occupancies
   are a safe (over-)estimate of the depths (formal model notes, Section 5.2) and become the
   starting point, exactly as ``RunLayerParallelSimulation.create_starting_fifo_depths`` does.
3. Minimise every external FIFO in turn with the tier search of
   ``finn.transformation.fpgadataflow.fifo_depth_search`` over the candidate depths of its
   ``FIFOLadder``; the oracle for a candidate depth is one abstract simulation, with the
   capacities ``fifo.sv`` builds for the depths, whose interval must not exceed ``I*``.
4. Validate the joint result with one more simulation.

The search in phase 3 is identical to the distributed simulation's; only the oracle differs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from finn.analysis.fpgadataflow.teg.model import TEGModel
from finn.analysis.fpgadataflow.teg.simulate import Backend, SimResult, simulate
from finn.transformation.fpgadataflow.fifo_depth_search import (
    SHIFT_FLOOR_DEPTH,
    FIFOLadder,
    MinimizationOrder,
    binary_search,
    minimize_fifo_depth,
)
from finn.util.exception import FINNInternalError, FINNUserError
from finn.util.fifo_cost import MIN_DEPTH
from finn.util.logging import log

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass
class SearchResult:
    """Result of :func:`minimize_depths`."""

    #: nominal depths (as configured on the FIFO nodes) per external edge
    depths: dict[str, int]
    #: bottleneck interval measured with unbounded FIFOs
    target_interval: float
    #: interval of the validation run with the final depths
    final_interval: float
    #: maximum occupancy per external edge with unbounded FIFOs and paced sources
    peak_occupancy: dict[str, int]
    #: cycle of the first write per external edge in the paced run
    first_valid: dict[str, int]
    #: number of simulations per edge
    iterations: dict[str, int] = field(default_factory=dict)
    #: wall-clock seconds spent per edge
    times: dict[str, float] = field(default_factory=dict)
    #: total number of simulations
    simulations: int = 0
    #: total wall-clock seconds of the search
    total_time: float = 0.0
    #: unbounded/paced run for reporting
    baseline: SimResult | None = None
    #: scalar cost of the result under the ladders' cost model
    cost: float = 0.0


#: candidate depth of the MILP: (depth as configured on the FIFO node, token capacity)
Candidate = tuple[int, int]


def default_ladders(widths: dict[str, int], **options: object) -> dict[str, FIFOLadder]:
    """Return one :class:`FIFOLadder` per external edge (``options``: ``ladder_options``)."""
    return {e: FIFOLadder(w, **options) for e, w in widths.items()}  # type: ignore[arg-type]


def capacities_for(depths: dict[str, int], ladders: dict[str, FIFOLadder]) -> dict[str, int | None]:
    """Translate depths of the external edges into the token capacities ``fifo.sv`` builds."""
    return {e: ladders[e].capacity(d) for e, d in depths.items()}


def starting_depths_for(peak: dict[str, int], ladders: dict[str, FIFOLadder]) -> dict[str, int]:
    """Return the known-good starting depth per edge for the paced peak occupancies."""
    return {e: ladders[e].start_depth(p) for e, p in peak.items()}


def milp_candidates(
    upper: dict[str, int], ladders: dict[str, FIFOLadder], fine: bool = True
) -> dict[str, list[Candidate]]:
    """Return the search's candidate depths per edge up to ``upper`` as MILP candidates.

    With ``fine`` the cost steps below the shift-register floor are offered as well. A MILP
    over these candidates is optimal only among the configurations with ``depth <= upper``;
    see :func:`cost_bounded_box` for the candidate sets of a global optimum.
    """
    floor = MIN_DEPTH if fine else SHIFT_FLOOR_DEPTH  # a start at or below the floor stays
    return {
        e: [(d, ladders[e].capacity(d)) for d in ladders[e].candidates(upper[e], floor)]
        for e in upper
    }


@dataclass
class CandidateBox:
    """Candidate depths of an exact search that hold every configuration cheaper than a seed."""

    #: candidates ``(depth, capacity)`` per external edge, ascending
    candidates: dict[str, list[Candidate]]
    #: the feasible configuration the box is derived from, and its cost
    seed: dict[str, int]
    seed_cost: float
    #: per edge, the smallest candidate depth that works with all other FIFOs unbounded
    lower: dict[str, int]
    #: sum over the edges of the cheapest cost at or above ``lower``
    lower_cost: float
    #: per edge, the largest depth whose cost fits the slack ``seed_cost - lower_cost``
    corner: dict[str, int]
    #: edges whose corner hit the depth cap (a cheaper configuration beyond it is possible)
    capped: list[str] = field(default_factory=list)
    #: simulations spent on the lower bounds
    simulations: int = 0
    #: cycle budget of a lower-bound run (0: no runs)
    max_cycles: int = 0
    #: lower-bound runs stopped by the cycle budget (counted as not reaching the target)
    timeouts: int = 0

    @property
    def slack(self) -> float:
        """Cost a single FIFO may spend above its lower bound in a configuration no more
        expensive than the seed."""
        return self.seed_cost - self.lower_cost

    def to_dict(self) -> dict[str, object]:
        """Return the box as report data (without the candidate lists)."""
        return {
            "seed_cost": self.seed_cost,
            "lower_bound_cost": self.lower_cost,
            "slack": self.slack,
            "capped_fifos": list(self.capped),
            "lower_bound_simulations": self.simulations,
            "lower_bound_max_cycles": self.max_cycles,
            "lower_bound_timeouts": self.timeouts,
            "fifos": {
                e: {
                    "seed": self.seed[e],
                    "lower": self.lower[e],
                    "corner": self.corner[e],
                    "candidates": len(self.candidates[e]),
                }
                for e in self.candidates
            },
        }


def cost_bounded_box(
    model: TEGModel,
    ladders: dict[str, FIFOLadder],
    target: int,
    seed: dict[str, int],
    *,
    fine: bool = True,
    lower_bounds: bool = True,
    max_frames: int = 64,
    max_cycles: int | None = None,
    backend: Backend | None = None,
) -> CandidateBox:
    """Build candidate sets that contain a globally cost-optimal configuration.

    The peak occupancies of the unbounded run are a feasible configuration, not an upper bound
    of an optimal one: an optimum may move capacity from a wide FIFO to a narrow one and
    exceed the occupancy there. What does bound an optimum is its cost. With a feasible
    configuration ``s`` (the seed) and per-FIFO lower bounds ``l`` (no feasible configuration
    has less than ``l_e`` on edge ``e``), every configuration that costs at most ``cost(s)``
    spends at most::

        cost_e(l_e) + cost(s) - sum(cost_x(l_x))

    on edge ``e``, the other edges cost at least their lower bounds. The candidates of ``e``
    are therefore all cost steps between ``l_e`` and the largest depth within that budget,
    reduced to the steps no deeper one in the box undercuts (feasibility is monotone in the
    depth, so a dominated step is never needed). This is the box of the exact live FIFO sizing
    searches, here for the MILP.

    Args:
        model: validated TEG model.
        ladders: capacity and cost per external edge.
        target: target interval in cycles.
        seed: a configuration known to reach the target (e.g. the result of
            :func:`minimize_depths`, or the starting depths of the paced run). A cheaper seed
            gives a smaller box.
        fine: offer the cost steps below the shift-register floor as well. Without it the
            result is optimal among the configurations at or above the floor.
        lower_bounds: determine ``l_e`` with one binary search per edge, all other FIFOs
            unbounded (the trivial bound, the smallest candidate, when False: a larger box).
        max_frames: frame cap of every simulation.
        max_cycles: cycle cap of every lower-bound run; None: four times the oracle budget
            of :func:`minimize_depths` (from an unbounded baseline run) plus ``max_frames``
            frames at the target interval, the budget of its validation run. A run is
            needed: the sources may run ahead of the sinks without bound, so a FIFO that
            throttles a fork (a residual branch) fills the unbounded FIFOs upstream for as
            long as the run lasts (ResNet-18 exhausted 700 GB without a cap). A run that
            reaches the target interval ends well within the budget; one stopped by it
            counts as not reaching the target.
        backend: simulator backend.
    """
    ext = model.external_edges
    floor = MIN_DEPTH if fine else SHIFT_FLOOR_DEPTH
    simulations = 0
    timeouts = 0
    budget = 0
    lower: dict[str, int] = {}
    for e in ext:
        below = ladders[e].candidates(seed[e], floor)
        if not lower_bounds or len(below) <= 1:
            lower[e] = below[0]
            continue
        if not budget:
            if max_cycles is None:
                base = measure_bottleneck(model, max_frames=max_frames, backend=backend)
                simulations += 1
                oracle = math.ceil(base.cycles * 1.05) + 10 * len(ext)
                budget = 4 * oracle + max_frames * target
            else:
                budget = max_cycles

        def alone(depth: int, edge: str = e, cap: int = budget) -> tuple[bool, bool]:
            """Return whether ``edge`` at ``depth`` reaches the target with all others unbounded."""
            nonlocal simulations, timeouts
            caps: dict[str, int | None] = dict.fromkeys(ext, None)
            caps[edge] = ladders[edge].capacity(depth)
            res = simulate(
                model,
                caps,
                max_frames=max_frames,
                max_cycles=cap,
                stable_occupancy=False,
                backend=backend,
            )
            simulations += 1
            timeouts += int(res.timeout)
            return not (res.timeout or res.deadlock) and res.interval <= target, res.timeout

        idx, _ = binary_search(below, 0, len(below) - 1, alone)
        lower[e] = below[idx]
    # cheapest cost of any depth at or above the lower bound (a deeper tier may be cheaper)
    lower_costs = {e: ladders[e].cost(ladders[e].realize(lower[e])) for e in ext}
    seed_cost = sum(ladders[e].cost(seed[e]) for e in ext)
    slack = seed_cost - sum(lower_costs.values())
    corner: dict[str, int] = {}
    capped: list[str] = []
    candidates: dict[str, list[Candidate]] = {}
    for e in ext:
        corner[e], hit_cap = ladders[e].largest_depth_within(lower_costs[e] + slack, seed[e])
        if hit_cap:
            capped.append(e)
        depths = [d for d, _ in ladders[e].envelope(corner[e]) if d >= lower[e]]
        candidates[e] = [(d, ladders[e].capacity(d)) for d in depths or [corner[e]]]
    return CandidateBox(
        candidates,
        dict(seed),
        seed_cost,
        lower,
        sum(lower_costs.values()),
        corner,
        capped,
        simulations,
        budget,
        timeouts,
    )


def order_edges(model: TEGModel, order: MinimizationOrder, widths: dict[str, int]) -> list[str]:
    """Order the external edges for the per-FIFO search.

    ``NODE_ORDER`` is the insertion order of the external edges (producer order of the ONNX
    graph), ``REVERSE_NODE_ORDER`` its reverse. The bitwidth-difference orders sort the edges
    by the width difference between the producing chain's inputs and outputs, which for a
    single edge per producer reduces to sorting by the edge width (largest / smallest first).
    """
    ext = model.external_edges
    match order:
        case MinimizationOrder.NODE_ORDER:
            return list(ext)
        case MinimizationOrder.REVERSE_NODE_ORDER:
            return list(reversed(ext))
        case MinimizationOrder.LARGEST_BITWIDTH_DIFF_FIRST:
            return sorted(ext, key=lambda e: -widths[e])
        case MinimizationOrder.SMALLEST_BITWIDTH_DIFF_FIRST:
            return sorted(ext, key=lambda e: widths[e])
        case _:
            raise NotImplementedError(f"Minimization order {order} not supported")


def measure_bottleneck(
    model: TEGModel,
    max_frames: int = 64,
    max_cycles: int | None = None,
    backend: Backend | None = None,
) -> SimResult:
    """Phase 1: interval with unbounded external FIFOs and free-running sources."""
    depths: dict[str, int | None] = dict.fromkeys(model.external_edges, None)
    res = simulate(
        model,
        depths,
        max_frames=max_frames,
        max_cycles=max_cycles,
        stable_occupancy=False,
        backend=backend,
    )
    if res.deadlock:
        raise FINNUserError(
            "The abstract model deadlocks even with unbounded FIFOs; this points at a modelling "
            "error in an operator template (a cycle without tokens)."
        )
    if not res.stable:
        log.warning(
            f"Bottleneck measurement did not reach a stable state within {res.frames} frames; "
            f"using the mean interval {res.interval:.1f}"
        )
    return res


def measure_peak_occupancy(
    model: TEGModel,
    interval: int,
    max_frames: int = 64,
    max_cycles: int | None = None,
    backend: Backend | None = None,
) -> SimResult:
    """Phase 2: sources paced at ``interval``, unbounded FIFOs; occupancy is the safe bound."""
    paced = TEGModel(chains=dict(model.chains), edges=model.edges, meta=model.meta)
    for name in model.sources:
        c = model.chains[name]
        c2 = type(c)(
            name,
            kind=c.kind,
            pattern=c.pattern,
            period=interval,
            history_window=c.history_window,
            freeze_group=c.freeze_group,
            freezer=c.freezer,
            start=c.start,
            freeze_until_empty=c.freeze_until_empty,
        )
        c2.gaps, c2.reads, c2.writes, c2.arcs = c.gaps, c.reads, c.writes, c.arcs
        paced.chains[name] = c2
    depths: dict[str, int | None] = dict.fromkeys(model.external_edges, None)
    res = simulate(paced, depths, max_frames=max_frames, max_cycles=max_cycles, backend=backend)
    if res.deadlock:
        raise FINNInternalError("Paced simulation with unbounded FIFOs deadlocked")
    if not res.stable:
        log.warning(
            f"Peak-occupancy measurement did not settle within {res.frames} frames; the "
            "starting depths may be too small"
        )
    return res


def minimize_depths(
    model: TEGModel,
    widths: dict[str, int],
    *,
    ladders: dict[str, FIFOLadder] | None = None,
    minimization_orders: Sequence[MinimizationOrder] = (MinimizationOrder.NODE_ORDER,),
    max_frames: int = 64,
    target_interval: float | None = None,
    starting_depths: dict[str, int] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    backend: Backend | None = None,
) -> SearchResult:
    """Run the full abstract-simulation FIFO sizing and return nominal depths.

    Args:
        model: validated TEG model whose external edges are to be sized.
        widths: token width in bits per external edge.
        ladders: capacity, cost and candidate depths per external edge (the default
            ``FIFOLadder`` of the width when None).
        minimization_orders: search orders to try; the cheapest result (ladder cost) wins.
        max_frames: frame cap for every simulation.
        target_interval: override the measured bottleneck interval (e.g. a relaxed target).
        starting_depths: override the safe starting depths.
        progress: optional callback ``(edge, done, total)``.
        backend: simulator backend (``simulate.default_backend()`` when None).
    """
    ext = model.external_edges
    if not ext:
        raise FINNUserError("Model has no external FIFO edges to size")
    if ladders is None:
        ladders = default_ladders(widths)
    t_start = time.time()
    simulations = 0

    # ---- phase 1/2
    base = measure_bottleneck(model, max_frames=max_frames, backend=backend)
    simulations += 1
    interval = float(target_interval) if target_interval is not None else base.interval
    if not math.isfinite(interval):
        raise FINNUserError("Could not determine a finite bottleneck interval")
    target = math.ceil(interval)
    paced = measure_peak_occupancy(model, target, max_frames=max_frames, backend=backend)
    simulations += 1
    peak = {e: paced.max_occupancy[e] for e in ext}
    first_valid = {e: paced.first_valid[e] for e in ext}
    if starting_depths is None:
        starting_depths = starting_depths_for(peak, ladders)
    log.info(
        f"abstract_sim: bottleneck interval {target} cycles, "
        f"starting depths {sum(starting_depths.values())} tokens over {len(ext)} FIFOs"
    )
    # cycle budget per oracle run: like SimFIFO, a little more than the baseline run
    sim_cycles = max(base.cycles, paced.cycles)
    max_cycles = math.ceil(sim_cycles * 1.05) + 10 * len(ext)

    def make_oracle(current: dict[str, int], edge: str) -> Callable[[int], tuple[bool, bool]]:
        """Build the oracle of ``minimize_fifo_depth``.

        It answers whether ``edge`` at a given depth keeps the target interval (and whether
        the simulation finishes) with all other depths as in ``current``.
        """

        def test_depth(depth: int) -> tuple[bool, bool]:
            nonlocal simulations
            trial = dict(current)
            trial[edge] = depth
            # interval stability only: with bounded FIFOs and free-running sources the
            # occupancies keep growing until the FIFOs are full, which would defer the
            # stable-state stop and turn the cycle budget into a false failure
            res = simulate(
                model,
                capacities_for(trial, ladders),
                max_frames=max_frames,
                max_cycles=max_cycles,
                stable_occupancy=False,
                backend=backend,
            )
            simulations += 1
            if res.timeout or res.deadlock:
                return False, res.timeout
            return res.interval <= target, False

        return test_depth

    # ---- phase 3
    results: dict[MinimizationOrder, tuple[dict[str, int], dict[str, int], dict[str, float]]] = {}
    for order in minimization_orders:
        current = dict(starting_depths)
        iterations: dict[str, int] = {}
        times: dict[str, float] = {}
        edge_order = order_edges(model, order, widths)
        log.info(f"abstract_sim: minimising in order {order.name}")
        for n, edge in enumerate(edge_order):
            # The distributed simulation skips FIFOs that start on the cheapest step of a
            # memory tier (FIFOLadder.needs_minimization): its starting depths are the
            # occupancies of a throttled run, so a deep start is a strong hint. Our starting
            # depths are the peaks of phase 2, whose sources emit every frame as a burst at
            # the bottleneck interval; a consumer slower than that burst piles up a whole
            # frame behind a FIFO that runs fine at the shift-register floor once the real
            # producer paces it. The floor and the top of the LUT tier (the first two tests
            # of minimize_fifo_depth) must therefore always be tried; only FIFOs without a
            # cheaper candidate are skipped.
            if len(ladders[edge].candidates(current[edge])) <= 1:
                iterations[edge] = 0
                times[edge] = 0.0
                if progress is not None:
                    progress(edge, n + 1, len(edge_order))
                continue
            t0 = time.time()
            depth, its = minimize_fifo_depth(
                current[edge], ladders[edge], make_oracle(current, edge)
            )
            current[edge] = depth
            iterations[edge] = its
            times[edge] = time.time() - t0
            log.debug(f"abstract_sim: {edge} -> depth {depth} after {its} simulations")
            if progress is not None:
                progress(edge, n + 1, len(edge_order))
        results[order] = (current, iterations, times)

    def cost_of(order: MinimizationOrder) -> float:
        """Return the ladder cost of an order's result."""
        return sum(ladders[e].cost(results[order][0][e]) for e in ext)

    # ---- pick the cheapest order (like RunLayerParallelSimulation)
    best_order = min(results, key=cost_of)
    depths, iterations, times = results[best_order]

    # ---- phase 4: validation (a generous cycle budget: this run only has to confirm the
    # interval, it is not an oracle whose timeout means "too slow")
    final = simulate(
        model,
        capacities_for(depths, ladders),
        max_frames=max_frames,
        max_cycles=4 * max_cycles + max_frames * target,
        stable_occupancy=False,
        backend=backend,
    )
    simulations += 1
    if final.deadlock or final.timeout or final.interval > target:
        raise FINNUserError(
            "Final validation with the jointly-minimised FIFO depths failed "
            f"(interval {final.interval} vs target {target}, deadlock={final.deadlock}, "
            f"timeout={final.timeout}, frames={final.frames})."
        )
    return SearchResult(
        depths=depths,
        target_interval=interval,
        final_interval=final.interval,
        peak_occupancy=peak,
        first_valid=first_valid,
        iterations=iterations,
        times=times,
        simulations=simulations,
        total_time=time.time() - t_start,
        baseline=paced,
        cost=cost_of(best_order),
    )
