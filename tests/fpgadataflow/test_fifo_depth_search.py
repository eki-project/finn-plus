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

"""Tests of the per-FIFO depth search shared by the simulation- and model-based FIFO sizing.

``FIFOLadder`` (capacity, cost, candidate depths of one FIFO as ``fifo.sv`` builds it) and
``minimize_fifo_depth`` (the tier search of the distributed and the TEG simulation) are
checked against brute-force scans over the depths.
"""

import pytest

import importlib.util
import math
from pathlib import Path

from finn.transformation.fpgadataflow.fifo_depth_search import (
    SHIFT_FLOOR_DEPTH,
    FIFOLadder,
    configuration_report,
    minimize_fifo_depth,
)
from finn.util.fifo_cost import MIN_DEPTH, capacity_steps, geometry

#: (stream width, cost model, large_fifo_mem_style)
LADDERS = [
    (2, "primitives", "auto"),
    (8, "primitives", "auto"),
    (24, "primitives", "auto"),
    (64, "primitives", "auto"),
    (64, "primitives", "block"),
    (36, "primitives", "ultra"),
    (8, "bits", "auto"),
    (64, "bits", "auto"),
    (64, "bits", "block"),
]


def _ladder(width: int, cost_model: str, large_style: str) -> FIFOLadder:
    return FIFOLadder(width, cost_model=cost_model, large_style=large_style)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    ("width", "style"), [(8, "auto"), (64, "auto"), (64, "block"), (4, "auto")]
)
def test_capacity_steps_match_scan_and_driver_mirror(width: int, style: str) -> None:
    """``capacity_steps`` are the plateaus of ``geometry().capacity`` and of the driver mirror."""
    top = 9000
    steps = capacity_steps(width, top, style)
    scan = []
    for depth in range(MIN_DEPTH, top + 1):
        cap = geometry(depth, width, style).capacity
        if scan and scan[-1][1] == cap:
            scan[-1] = (depth, cap)
        else:
            scan.append((depth, cap))
    assert steps == scan
    path = (
        Path(__file__).parents[2] / "driver" / "finn_plus_driver" / "overlays" / "fifo_capacity.py"
    )
    spec = importlib.util.spec_from_file_location("fifo_capacity", path)
    assert spec is not None and spec.loader is not None
    mirror = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mirror)
    assert [d for d, _ in steps] == mirror.plateau_tops(width, top, style)


@pytest.mark.fpgadataflow
def test_holding_capacity_of_memory_styles() -> None:
    """The capacity an oracle evaluates excludes the read pipeline slots that never hold a
    stalled item (measured in XSI, see ``teg/test_teg_fifo_capacity.py``)."""
    assert geometry(33, 8).holding_capacity == geometry(33, 8).capacity == 33
    assert geometry(200, 8).holding_capacity == 200
    block = geometry(512, 24)
    assert (block.style, block.capacity, block.holding_capacity) == ("block", 515, 514)
    ultra = geometry(4096, 64)
    assert (ultra.style, ultra.capacity, ultra.holding_capacity) == ("ultra", 4116, 4113)
    ladder = FIFOLadder(24)
    assert ladder.capacity(512) == 514 and ladder.realized_capacity(512) == 515
    assert ladder.capacity(2) == 5 and ladder.capacity(0) == 0


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(("width", "cost_model", "large_style"), LADDERS)
def test_candidates_are_the_cost_envelope(width: int, cost_model: str, large_style: str) -> None:
    """No depth up to the start is cheaper than the next candidate at or above it."""
    ladder = _ladder(width, cost_model, large_style)
    for upper in (40, 257, 300, 2000, 2028, 2100, 5000):
        cands = ladder.candidates(upper)
        costs = [ladder.cost(d) for d in cands]
        caps = [ladder.capacity(d) for d in cands]
        assert cands[-1] == upper and cands[0] == SHIFT_FLOOR_DEPTH
        assert cands == sorted(set(cands))
        assert all(a < b for a, b in zip(costs, costs[1:], strict=False)), (upper, cands, costs)
        assert all(a <= b for a, b in zip(caps, caps[1:], strict=False)), (upper, cands, caps)
        idx = 0
        for depth in range(SHIFT_FLOOR_DEPTH, upper + 1):
            while cands[idx] < depth:
                idx += 1
            assert costs[idx] <= ladder.cost(depth) + 1e-9, (upper, depth, cands[idx])
            assert caps[idx] >= ladder.capacity(depth)


@pytest.mark.fpgadataflow
def test_memory_style_pin_and_uram_step() -> None:
    """``large_fifo_mem_style`` is costed where the build applies it; URAM undercuts wide BRAM."""
    auto, pinned = FIFOLadder(64), FIFOLadder(64, large_style="block")
    assert auto.resolved_style(3000) == "ultra" and pinned.resolved_style(3000) == "block"
    assert pinned.resolved_style(200) == "distributed" == auto.resolved_style(200)
    assert pinned.primitives(3000).uram == 0 and pinned.primitives(3000).bram18 > 0
    # eight RAMB18 just below the URAM threshold cost more than one URAM above it
    assert auto.cost(2029) < auto.cost(2028)
    assert auto.realize(2000) > 2028 and auto.resolved_style(auto.realize(2000)) == "ultra"
    assert pinned.resolved_style(pinned.realize(2000)) == "block"
    with pytest.raises(ValueError, match="cost model"):
        FIFOLadder(8, cost_model="luts")


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(("width", "cost_model", "large_style"), LADDERS)
def test_start_depth_covers_the_peak(width: int, cost_model: str, large_style: str) -> None:
    """The starting depth holds the observed peak plus one and is the cheapest such depth."""
    ladder = _ladder(width, cost_model, large_style)
    for peak in (0, 3, 31, 32, 33, 100, 256, 257, 300, 513, 1500, 2027, 2040, 4000, 20000):
        start = ladder.start_depth(peak)
        assert ladder.capacity(start) >= peak + 1
        assert ladder.start_depth(peak, floor=SHIFT_FLOOR_DEPTH) >= max(start, SHIFT_FLOOR_DEPTH)
        cheaper = [
            d
            for d in range(MIN_DEPTH, min(start, 6000))
            if ladder.capacity(d) >= peak + 1 and ladder.cost(d) < ladder.cost(start) - 1e-9
        ]
        assert not cheaper, (peak, start, cheaper[:3])


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(("width", "cost_model", "large_style"), LADDERS)
def test_search_finds_the_cheapest_feasible_candidate(
    width: int, cost_model: str, large_style: str
) -> None:
    """For a monotone oracle the tier search returns the cheapest feasible candidate."""
    ladder = _ladder(width, cost_model, large_style)
    for peak in (40, 150, 256, 400, 1000, 2500, 9000):
        start = ladder.start_depth(peak)
        cands = ladder.candidates(start)
        for need in sorted({1, 20, 33, 34, 60, 200, 257, 258, 500, 1025, 2051, peak, peak + 1}):
            if need > ladder.capacity(start):
                continue
            tested: list[int] = []

            def test_depth(depth: int, need: int = need, tested: list[int] = tested) -> tuple:
                tested.append(depth)
                return ladder.capacity(depth) >= need, False

            depth, iterations = minimize_fifo_depth(start, ladder, test_depth)
            expected = next(d for d in cands if ladder.capacity(d) >= need)
            assert depth == expected, (peak, need, start, depth, expected)
            assert iterations == len(tested)
            assert set(tested) <= set(cands)
            # floor, LUT-tier top and step below the start, then exponential plus binary search
            assert iterations <= 2 * math.ceil(math.log2(len(cands) + 1)) + 3, (len(cands), tested)


@pytest.mark.fpgadataflow
def test_search_probe_order_and_early_stop() -> None:
    """Floor first, then the top of the LUT tier, then the step below a memory-tier start."""
    ladder = FIFOLadder(64, large_style="block")
    start = ladder.start_depth(1500)
    cands = ladder.candidates(start)
    lut_top = max(d for d in cands if not ladder.is_memory(d))
    assert ladder.is_memory(start) and lut_top == 257
    tested: list[int] = []

    def nothing_works(depth: int) -> tuple[bool, bool]:
        tested.append(depth)
        return False, False

    assert minimize_fifo_depth(start, ladder, nothing_works) == (start, 3)
    assert tested == [SHIFT_FLOOR_DEPTH, lut_top, cands[-2]]
    # a timeout of the step below the start ends the search as well
    tested.clear()

    def below_times_out(depth: int) -> tuple[bool, bool]:
        tested.append(depth)
        return (False, depth == cands[-2])

    assert minimize_fifo_depth(start, ladder, below_times_out) == (start, 3)
    # nothing to search at or below the floor
    assert minimize_fifo_depth(SHIFT_FLOOR_DEPTH, ladder, nothing_works) == (SHIFT_FLOOR_DEPTH, 0)


@pytest.mark.fpgadataflow
def test_needs_minimization_skips_cheapest_memory_step() -> None:
    """The distributed simulation skips the floor and a deep start on the cheapest memory step."""
    ladder = FIFOLadder(16, large_style="block")
    assert not ladder.needs_minimization(SHIFT_FLOOR_DEPTH)
    assert ladder.needs_minimization(ladder.start_depth(100))
    below = ladder.start_depth(260)  # one RAMB18, only LUT-tier candidates are cheaper
    cands = ladder.candidates(below)
    assert not ladder.is_memory(cands[-2]) and below > 1.1 * cands[-2]
    assert not ladder.needs_minimization(below)
    assert ladder.needs_minimization(ladder.start_depth(5000))  # cheaper memory steps exist


@pytest.mark.fpgadataflow
def test_configuration_report_totals() -> None:
    """The report sums cost, primitives and bits over the FIFOs."""
    ladders = {"a": FIFOLadder(8), "b": FIFOLadder(64)}
    depths = {"a": 33, "b": 513}
    report = configuration_report(ladders, depths)
    assert report["cost_model"] == "primitives" and report["weights_source"] == "default"
    assert report["total_cost"] == pytest.approx(ladders["a"].cost(33) + ladders["b"].cost(513))
    assert report["requested_bits"] == 33 * 8 + 513 * 64
    assert report["realized_bits"] == 33 * 8 + 515 * 64
    assert report["fifos"]["b"]["capacity"] == 514 and report["fifos"]["b"]["style"] == "block"
    assert report["total_primitives"]["bram18"] == ladders["b"].primitives(513).bram18
