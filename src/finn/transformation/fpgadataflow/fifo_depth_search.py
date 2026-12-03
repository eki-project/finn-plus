# Copyright (C) 2025-2026, Paderborn University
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

"""Simulator-independent parts of the per-FIFO depth minimisation.

The distributed RTL simulation (``simulation_connected``, "SimFIFO"), the abstract TEG simulation
(``finn.analysis.fpgadataflow.teg.search``, "TEG-Sim") and the TEG MILP size the same FIFOs and
are meant to be compared, so they share

- :class:`FIFOLadder`: what ``finn-rtllib/fifo/hdl/fifo.sv`` builds for a depth (the realized
  capacity an oracle has to evaluate), what it costs (FPGA primitives scalarized by the
  capacity of the target device, or realized bits) and the candidate depths of a search, all
  taken from :mod:`finn.util.fifo_cost`, which the live sizing on the board uses as well;
- :func:`minimize_fifo_depth`: the per-FIFO search of the two simulations. It differs between
  them only in the oracle that decides whether a candidate depth sustains the target
  throughput, passed in as a callable ``test_depth(depth) -> (success, timeout)``.

The search is a heuristic: it probes the cheapest shift-register depth first, then the top of
the LUT-based tier, and only then searches the memory tier, where it gives up as soon as the
step below the known-good start fails. It minimises one FIFO with all others fixed; the globally
optimal strategies of the live sizing (hundreds to thousands of evaluations) are out of reach
for simulations that take seconds to minutes per evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING

from finn.util.basic import is_versal
from finn.util.fifo_cost import (
    MIN_DEPTH,
    RESOURCES,
    FIFOCost,
    capacity_steps,
    cost_steps,
    device_weights,
    fifo_cost,
    geometry,
    resolve_style,
    scalarize,
)

if TYPE_CHECKING:
    from finn.builder.build_dataflow_config import DataflowBuildConfig

#: The result of ``test_depth``: (success, timeout)
DepthTest = Callable[[int], tuple[bool, bool]]

#: Depth of a shift-register FIFO with one SRLC32E per bit (32 stages plus the output
#: register). Below it only the occupancy counter and its comparators shrink (about 20 LUTs
#: and 10 flip-flops down to the smallest FIFO), which is not worth a simulation per step: it
#: is the first probe of a search and a FIFO that starts at or below it is not searched. Such
#: a FIFO keeps its starting depth, the cheapest one that holds its observed peak occupancy.
#: (The SRL16E model used 32 in the same role, and as the smallest starting depth as well.)
SHIFT_FLOOR_DEPTH = 33

#: A FIFO that starts on the cheapest step of a memory tier is not searched if its start is
#: more than this factor above the next cheaper candidate (the top of the tier below): the
#: start is an observed occupancy, so a reduction of more than 10 % is unlikely to succeed.
SKIP_MARGIN = 1.1

#: Largest depth the cost-derived box of an exact search extends to: the fitted primitive
#: model of ``fifo_cost`` was calibrated on depths up to 2**18. A box corner at this cap is
#: reported, since a cheaper configuration beyond it cannot be excluded.
DEPTH_CAP = 2**18

#: Cost models of a search: FPGA primitives or realized bits (capacity times stream width).
COST_MODELS = ("primitives", "bits")


class MinimizationOrder(Enum):
    """The order in which the search algorithm minimizes the FIFO depths."""

    NODE_ORDER = 0
    REVERSE_NODE_ORDER = 1
    LARGEST_BITWIDTH_DIFF_FIRST = 2
    SMALLEST_BITWIDTH_DIFF_FIRST = 3

    # Non black-box model orders
    AFTER_THRESHOLDS_FIRST = 4
    AFTER_DWC_FIRST = 5

    # Half black-box
    # If we ran a sim before, we know the largest FIFOs, so start with these.
    # This strategy might work, if the changes to the model are small enough
    REUSE_PREVIOUS_ORDER = 6


# --------------------------------------------------------------------------- cost and capacity
class FIFOLadder:
    """Capacity, cost and candidate depths of one FIFO as ``fifo.sv`` builds it.

    Args:
        width: stream width in bits (unpadded; the RTL is instantiated with the width padded
            to a multiple of 8, which is what the storage style and the primitives depend on).
        cost_model: ``"primitives"`` (LUT, flip-flop, RAMB18 and URAM288 counts of
            ``fifo_cost``, scalarized with ``weights``) or ``"bits"`` (realized capacity times
            ``width``).
        style: requested ``ram_style`` of the FIFO (``auto`` lets ``fifo.sv`` decide).
        large_style: the build's ``large_fifo_mem_style``: where ``auto`` would pick block RAM
            or URAM the build pins this style after sizing, so the ladder costs it that way.
        versal: target is a Versal part (aspect tables and LUT terms of the fitted model).
        weights: LUT equivalents per primitive (``fifo_cost.device_weights``); the defaults of
            ``fifo_cost.scalarize`` when None.
    """

    def __init__(
        self,
        width: int,
        *,
        cost_model: str = "primitives",
        style: str = "auto",
        large_style: str = "auto",
        versal: bool = False,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        """Store the parameters; ladders are computed on demand and cached."""
        if cost_model not in COST_MODELS:
            raise ValueError(f"unknown FIFO cost model {cost_model!r}, expected {COST_MODELS}")
        self.width = int(width)
        self.padded_width = max(8, (self.width + 7) // 8 * 8)
        self.cost_model = cost_model
        self.style = style
        self.large_style = large_style
        self.versal = versal
        self.weights = None if weights is None else {r: float(weights[r]) for r in RESOURCES}
        #: where the weights come from (for the reports)
        self.weights_source = "default" if weights is None else str(weights.get("source", "given"))
        self._envelopes: dict[int, list[tuple[int, float]]] = {}

    def requested_style(self, depth: int) -> str:
        """Return the ``ram_style`` the built FIFO of this depth carries."""
        if self.style != "auto" or self.large_style == "auto":
            return self.style
        memory = resolve_style(depth, self.padded_width, "auto") in ("block", "ultra")
        return self.large_style if memory else "auto"

    def resolved_style(self, depth: int) -> str:
        """Return the storage ``fifo.sv`` elaborates (srl, distributed, block, ultra)."""
        return resolve_style(depth, self.padded_width, self.requested_style(depth))

    def is_memory(self, depth: int) -> bool:
        """Return whether a FIFO of this depth is backed by block RAM or URAM."""
        return self.resolved_style(depth) in ("block", "ultra")

    def capacity(self, depth: int) -> int:
        """Return the number of items the built FIFO holds with its output stalled.

        This is the capacity an oracle evaluates (``FIFOGeometry.holding_capacity``).
        """
        if depth < MIN_DEPTH:
            return max(depth, 0)
        return geometry(
            depth, self.padded_width, self.requested_style(depth), self.versal
        ).holding_capacity

    def realized_capacity(self, depth: int) -> int:
        """Return ``DEPTH_ACTUAL`` of ``fifo.sv``, the capacity the reports and the ``bits``
        cost refer to (as in the build's FIFO report and the live sizing)."""
        if depth < MIN_DEPTH:
            return max(depth, 0)
        return geometry(depth, self.padded_width, self.requested_style(depth), self.versal).capacity

    def primitives(self, depth: int) -> FIFOCost:
        """Return the primitive vector of the built FIFO (reported with every cost model)."""
        return fifo_cost(depth, self.padded_width, self.requested_style(depth), self.versal)

    def cost(self, depth: int) -> float:
        """Return the scalar cost the searches minimise."""
        if self.cost_model == "bits":
            return float(self.realized_capacity(depth) * self.width)
        return scalarize(self.primitives(depth), self.weights)

    def _tops(self, upper: int) -> list[int]:
        """Return the largest depth of every constant-cost step up to ``upper`` (included)."""
        steps = capacity_steps if self.cost_model == "bits" else cost_steps
        styles = {self.style}
        if self.style == "auto" and self.large_style != "auto":
            styles.add(self.large_style)
        tops = {upper}
        for style in styles:
            tops.update(d for d, _ in steps(self.padded_width, upper, style, self.versal))
        return sorted(tops)

    def envelope(self, upper: int) -> list[tuple[int, float]]:
        """Return ``(depth, cost)`` of the steps up to ``upper`` that no deeper one undercuts.

        The cost of ``fifo.sv`` is not monotone in the depth (one URAM above 2028 is cheaper
        than eight RAMB18 below it). Feasibility is, so a search only ever wants the steps of
        the envelope ``min(cost(d') for d <= d' <= upper)``: ascending depth, strictly ascending
        cost, ``upper`` last.
        """
        cached = self._envelopes.get(upper)
        if cached is None:
            cached = []
            best = math.inf
            for depth in reversed(self._tops(upper)):
                cost = self.cost(depth)
                if cost < best:
                    cached.append((depth, cost))
                    best = cost
            cached.reverse()
            self._envelopes[upper] = cached
        return cached

    def candidates(self, upper: int, floor: int = SHIFT_FLOOR_DEPTH) -> list[int]:
        """Return the depths a search may return for a FIFO known to work at ``upper``.

        These are the envelope steps from ``floor`` up, ascending, ``upper`` last. A depth in
        between costs as much as the next candidate above it and has less capacity.
        """
        if upper <= floor:
            return [upper]
        return [d for d, _ in self.envelope(upper) if d >= floor]

    def realize(self, depth: int, max_depth: int | None = None) -> int:
        """Return the depth to build for a FIFO that needs at least ``depth``.

        This is the cheapest depth at or above it, searched up to ``max_depth`` (default: four
        times the next power of two, which reaches the next URAM step).
        """
        if depth < MIN_DEPTH:
            return depth
        if max_depth is None:
            max_depth = 4 * 2 ** max(depth, 1).bit_length()
        best_depth, best_cost = depth, math.inf
        for top in reversed(self._tops(max_depth)):
            if top < depth:
                break
            cost = self.cost(top)
            if cost < best_cost:
                best_depth, best_cost = top, cost
        return best_depth

    def largest_depth_within(
        self, bound: float, at_least: int = MIN_DEPTH, cap: int = DEPTH_CAP
    ) -> tuple[int, bool]:
        """Return the largest depth whose cost is at most ``bound``, and whether it hit ``cap``.

        This is the per-FIFO corner of the box that holds every configuration of a given total
        cost: no deeper FIFO fits the cost budget ``bound``. ``at_least`` is a depth known to
        fit. The realized bits never decrease with the depth, so the ``bits`` model bisects;
        the primitive cost is not monotone across the storage tiers, so its steps are scanned
        octave by octave until two octaves beyond the last tier threshold fit nothing.
        """
        tol = 1e-9 * max(1.0, abs(bound))
        best = max(at_least, MIN_DEPTH)
        if self.cost(cap) <= bound + tol:
            return cap, True
        if self.cost_model == "bits":
            lo, hi = best, cap  # cost(lo) fits, cost(hi) does not
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if self.cost(mid) <= bound + tol:
                    lo = mid
                else:
                    hi = mid
            return lo, False
        lower, upper, quiet = best, max(64, 2 * best), 0
        while True:
            upper = min(upper, cap)
            fits = [d for d in self._tops(upper) if d > lower and self.cost(d) <= bound + tol]
            if fits:
                best, quiet = max(fits), 0
            else:
                quiet += 1
            if upper >= cap or (quiet >= 2 and upper >= 8192):
                return best, False
            lower, upper = upper, 2 * upper

    def start_depth(self, peak: int, floor: int = MIN_DEPTH) -> int:
        """Return the known-good starting depth for an observed peak occupancy.

        The cheapest depth whose capacity holds ``peak + 1`` items (and that is at least
        ``floor``). The capacity never decreases with the depth, so this is the cheapest depth
        at or above the first one of the capacity plateau that holds the peak.
        """
        need = peak + 1
        first = MIN_DEPTH
        for top, capacity in capacity_steps_of(self, max(need, MIN_DEPTH)):
            if capacity >= need:
                break
            first = top + 1
        return self.realize(max(first, floor))

    def needs_minimization(self, start: int) -> bool:
        """Return whether the distributed simulation should search below ``start`` at all.

        False if there is no cheaper candidate, and for a start on the cheapest step of its
        memory tier that lies more than :data:`SKIP_MARGIN` above the next cheaper candidate.
        """
        cands = self.candidates(start)
        if len(cands) <= 1:
            return False
        below = cands[-2]
        other_tier = self.resolved_style(below) != self.resolved_style(start)
        return not (
            self.is_memory(start) and other_tier and start > math.floor(SKIP_MARGIN * below)
        )


def capacity_steps_of(ladder: FIFOLadder, upper: int) -> list[tuple[int, int]]:
    """Return ``(largest depth, capacity)`` of the capacity plateaus of a ladder up to ``upper``."""
    styles = {ladder.style}
    if ladder.style == "auto" and ladder.large_style != "auto":
        styles.add(ladder.large_style)
    tops = {upper}
    for style in styles:
        tops.update(d for d, _ in capacity_steps(ladder.padded_width, upper, style, ladder.versal))
    return [(d, ladder.capacity(d)) for d in sorted(tops)]


def total_cost(ladders: Sequence[FIFOLadder], depths: Sequence[int]) -> float:
    """Return the summed scalar cost of a configuration (the figure the searches compare)."""
    return sum(ladder.cost(d) for ladder, d in zip(ladders, depths, strict=True))


def total_primitives(ladders: Sequence[FIFOLadder], depths: Sequence[int]) -> FIFOCost:
    """Return the summed primitive vector of a configuration."""
    total = FIFOCost()
    for ladder, depth in zip(ladders, depths, strict=True):
        total = total + ladder.primitives(depth)
    return total


def ladder_options(cfg: DataflowBuildConfig) -> dict[str, object]:
    """Return the :class:`FIFOLadder` keyword arguments of a build.

    The cost model and memory style pin of the configuration, and the part: Versal flag and
    the weights that express the primitives in LUT equivalents of the device's capacity.
    """
    fpgapart = cfg._resolve_fpga_part()  # noqa: SLF001 - the builder's own part lookup
    return {
        "cost_model": cfg.fifo_cost_model.value,
        "large_style": cfg.large_fifo_mem_style.value,
        "versal": is_versal(fpgapart),
        "weights": device_weights(fpgapart=fpgapart, board=cfg.board),
    }


def configuration_report(
    ladders: Mapping[str, FIFOLadder], depths: Mapping[str, int]
) -> dict[str, object]:
    """Return the cost summary of a sized configuration, identical for every sizing strategy.

    Per FIFO: depth, the capacity the oracle evaluated (``capacity``), ``DEPTH_ACTUAL``
    (``realized_capacity``), storage style, scalar cost and primitive vector. In total: the
    scalar cost the search minimised, the primitive vector, and the requested and realized bits.
    """
    names = list(depths)
    first = ladders[names[0]] if names else None
    fifos = {}
    for name in names:
        ladder, depth = ladders[name], depths[name]
        fifos[name] = {
            "depth": depth,
            "width": ladder.width,
            "style": ladder.resolved_style(depth) if depth >= MIN_DEPTH else "none",
            "capacity": ladder.capacity(depth),
            "realized_capacity": ladder.realized_capacity(depth),
            "cost": ladder.cost(depth),
            "primitives": ladder.primitives(depth).as_dict(),
        }
    seq = [ladders[n] for n in names]
    dseq = [depths[n] for n in names]
    return {
        "cost_model": first.cost_model if first else None,
        "weights": first.weights if first else None,
        "weights_source": first.weights_source if first else None,
        "total_cost": total_cost(seq, dseq),
        "total_primitives": total_primitives(seq, dseq).as_dict(),
        "requested_bits": sum(depths[n] * ladders[n].width for n in names),
        "realized_bits": sum(
            ladders[n].realized_capacity(depths[n]) * ladders[n].width for n in names
        ),
        "fifos": fifos,
    }


# --------------------------------------------------------------------------- search skeleton
def binary_search(cands: Sequence[int], lo: int, hi: int, test_depth: DepthTest) -> tuple[int, int]:
    """Return the smallest working index in ``[lo, hi]`` (``hi`` is known to work) and the
    number of tests."""
    iterations = 0
    while lo < hi:
        mid = (lo + hi) // 2
        success, _ = test_depth(cands[mid])
        iterations += 1
        if success:
            hi = mid
        else:
            lo = mid + 1
    return hi, iterations


def _exponential_search(
    cands: Sequence[int], lo: int, hi: int, test_depth: DepthTest
) -> tuple[int, int]:
    """Search ``[lo, hi]`` (``hi`` is known to work) from the cheap end.

    Probes ``lo``, ``lo + 1``, ``lo + 2``, ``lo + 4``, ... until one works (small solutions are
    the likely ones), then binary-searches between the last failure and that index.
    """
    iterations = 0
    last_failed = lo - 1
    idx = lo
    while idx < hi:
        success, _ = test_depth(cands[idx])
        iterations += 1
        if success:
            hi = idx
            break
        last_failed = idx
        offset = idx - lo
        idx = min(lo + (2 * offset if offset else 1), hi)
    best, more = binary_search(cands, last_failed + 1, hi, test_depth)
    return best, iterations + more


def minimize_fifo_depth(start: int, ladder: FIFOLadder, test_depth: DepthTest) -> tuple[int, int]:
    """Minimize a single FIFO depth over the candidate depths of its ladder.

    1. The shift-register floor (:data:`SHIFT_FLOOR_DEPTH`): if it works, it is the result.
    2. If the start is in the LUT-based tier (shift register, LUTRAM): binary search there.
    3. Otherwise the top of the LUT-based tier; if it works, binary search below it.
    4. Otherwise the memory tier: the candidate just below the start first. If that fails or
       times out the start stays, else exponential plus binary search from the cheap end.

    Args:
        start: safe starting depth (known to work)
        ladder: candidate depths and storage tiers of the FIFO
        test_depth: oracle ``depth -> (success, timeout)``; success means the depth sustains
            the target throughput without deadlock

    Returns:
        Tuple: Minimized FIFO depth, Iterations required to arrive at the result
    """
    cands = ladder.candidates(start)
    top = len(cands) - 1
    if top < 1:
        return start, 0
    iterations = 1
    success, _ = test_depth(cands[0])
    if success:
        return cands[0], iterations
    lut_top = max((i for i, d in enumerate(cands) if not ladder.is_memory(d)), default=0)
    if lut_top >= top:
        best, more = binary_search(cands, 1, top, test_depth)
        return cands[best], iterations + more
    if lut_top > 0:
        success, _ = test_depth(cands[lut_top])
        iterations += 1
        if success:
            best, more = binary_search(cands, 1, lut_top, test_depth)
            return cands[best], iterations + more
    first_memory = lut_top + 1
    if first_memory >= top:
        return start, iterations
    success, timeout = test_depth(cands[top - 1])
    iterations += 1
    if timeout or not success:
        return start, iterations
    best, more = _exponential_search(cands, first_memory, top - 1, test_depth)
    return cands[best], iterations + more
