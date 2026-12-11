"""Tests of the FIFO depth search strategies against a synthetic oracle (no board required).

Run from the driver directory with: python -m pytest tests
"""

import pytest

import itertools
import numpy as np
import random
from finn_plus_driver.overlays.fifo_search import (
    BINARY_ORDERS,
    MAX_SEARCH_DEPTH,
    SEARCH_STRATEGIES,
    UNBOUNDED_DEPTH,
    EvalResult,
    EvaluationCache,
    FeasibilityCheck,
    Lattice,
    PrimitiveCost,
    SearchBudget,
    SearchContext,
    TotalBitsCost,
    _add_minimal,
    _replayable,
    cache_to_iterations,
    compute_lower_bounds,
    cost_corner,
    producer_blocked_from_stall,
    resolve_strategy_name,
    run_search,
    search_result_to_dict,
)

FEASIBLE_INTERVAL = 100
DEGRADED_INTERVAL = 150
FEASIBLE_LATENCY = 1000
DEGRADED_LATENCY = 1200


class MockOracle:
    """Monotone feasibility predicate built from inequalities ``sum(d[e] for e in T) >= b``.

    ``producer_blocked`` marks every FIFO that appears in a violated inequality, which is a sound
    storage-dependency set: any feasible configuration above the evaluated one must enlarge one
    of them. ``peak`` is a feasible configuration below the evaluated one obtained by lowering
    the FIFOs one after the other as far as the inequalities allow (a stand-in for "the smallest
    capacities that reproduce the same execution"). Severe violations are reported as deadlocks.
    """

    def __init__(self, num_fifos, constraints, report_flags=True, report_peaks=True):
        """``constraints`` is a list of ``(fifo_set, bound)`` pairs."""
        self.num_fifos = num_fifos
        self.constraints = [(tuple(sorted(T)), b) for T, b in constraints]
        self.report_flags = report_flags
        self.report_peaks = report_peaks
        self.calls = 0

    def feasible(self, depths):
        """Plain predicate on a depth vector."""
        return all(sum(depths[e] for e in T) >= b for T, b in self.constraints)

    def peak(self, depths):
        """Lower every FIFO in turn to the minimum the constraints allow given the others."""
        p = list(depths)
        for e in range(self.num_fifos):
            need = 1
            for T, b in self.constraints:
                if e in T:
                    need = max(need, b - sum(p[f] for f in T if f != e))
            p[e] = min(p[e], max(1, need))
        assert self.feasible(p)
        return tuple(p)

    def evaluate(self, depths, need_flags=False, need_peaks=False):
        """Evaluate one configuration."""
        self.calls += 1
        depths = tuple(depths)
        feasible = self.feasible(depths)
        violated = [T for T, b in self.constraints if sum(depths[e] for e in T) < b]
        severe = any(sum(depths[e] for e in T) * 2 < b for T, b in self.constraints)
        blocked = tuple(any(e in T for T in violated) for e in range(self.num_fifos))
        if feasible:
            interval, latency = FEASIBLE_INTERVAL, FEASIBLE_LATENCY
        elif severe:
            interval, latency = 0, 0
        else:
            interval, latency = DEGRADED_INTERVAL, DEGRADED_LATENCY
        return EvalResult(
            depths=depths,
            interval=interval,
            latency=latency,
            min_latency=latency,
            deadlock=interval == 0,
            producer_blocked=blocked if (need_flags and self.report_flags) else None,
            stall_flags=None,
            peak=(self.peak(depths) if feasible else depths)
            if (need_peaks and self.report_peaks)
            else None,
        )


def brute_force_optimum(oracle, cost_model, max_depths):
    """Minimum cost over the full box ``[1, max_depths]``."""
    best = None
    for d in itertools.product(*(range(1, m + 1) for m in max_depths)):
        if oracle.feasible(d):
            c = cost_model.cost(d)
            if best is None or c < best:
                best = c
    return best


def random_instance(rng, num_fifos=None, box_limit=30000):
    """Random monotone instance whose all-max configuration is feasible."""
    n = num_fifos or rng.choice([3, 4, 5])
    max_depth = {3: rng.randint(6, 12), 4: rng.randint(5, 10), 5: rng.randint(4, 7)}[n]
    while max_depth**n > box_limit:
        max_depth -= 1
    max_depths = [max_depth] * n
    widths = [rng.choice([8, 16, 32, 64]) for _ in range(n)]
    constraints = []
    for e in range(n):  # a singleton bound for most FIFOs
        if rng.random() < 0.8:
            constraints.append(({e}, rng.randint(1, max_depth)))
    for _ in range(rng.randint(1, n)):  # a few chain/fork couplings
        size = rng.randint(2, min(3, n))
        T = set(rng.sample(range(n), size))
        constraints.append((T, rng.randint(size, size * max_depth)))
    return MockOracle(n, constraints), widths, max_depths


def synthetic_tables(widths, max_depth=64, rng=None):
    """Cost tables in the ``fifo_cost_tables`` format with a non-monotone ladder per FIFO.

    Depths are real FIFO depths (register value + 1). Every few depths the LUTs grow; now and
    then a "memory tier" adds a RAMB18 and drops LUTs, sometimes by more than the tile costs,
    so that a deeper step can be cheaper than a shallower one (as in the real ladder).
    """
    rng = rng or random.Random(0)
    fifos = {}
    for i, w in enumerate(widths):
        steps = []
        d = rng.randint(2, 5)
        lut, bram = w // 2 + 10, 0
        while d < max_depth:
            steps.append([d, [lut, w, bram, 0]])
            d += rng.randint(2, 8)
            if rng.random() < 0.3:
                bram += 1
                lut = max(10, lut - rng.randint(0, 45))
            else:
                lut += rng.randint(1, 10)
        steps.append([max_depth, [lut, w, bram, 0]])
        fifos[str(i)] = {"width": w, "ram_style": "auto", "steps": steps}
    return {
        "resources": ["lut", "ff", "bram18", "uram"],
        "weights": {"lut": 1.0, "ff": 0.5, "bram18": 30.0, "uram": 400.0},
        "weights_source": "test",
        "fpgapart": None,
        "versal": False,
        "max_depth": max_depth,
        "fifos": fifos,
    }


def make_context(
    oracle, widths, start_depths, stop_condition="both", budget=None, cost_model=None, **kwargs
):
    """Search context with the targets measured at ``start_depths``."""
    cost_model = cost_model if cost_model is not None else TotalBitsCost(widths)
    cache = EvaluationCache(oracle, cost_model)
    target = cache.evaluate(start_depths, role="target")
    assert oracle.feasible(start_depths)
    feasibility = FeasibilityCheck.from_result(stop_condition, 0.0, target.result)
    return SearchContext(
        oracle,
        feasibility,
        cost_model,
        start_depths,
        widths,
        cache=cache,
        budget=budget,
        log=lambda *_: None,
        rng=random.Random(0),
        **kwargs,
    )


# ---------------------------------------------------------------------------------------


def test_feasibility_thresholds_match_original_formulas():
    """Both thresholds are target*(1+relaxation), without any hidden tolerance."""
    target = EvalResult((1,), 200, 4000, 3000, False)
    fb = FeasibilityCheck.from_result("both", 0.1, target)
    assert fb.relaxed_interval_threshold == pytest.approx(220.0)
    assert fb.relaxed_latency_threshold == pytest.approx(4400.0)
    assert fb.stall_bound == pytest.approx(4620.0)
    assert fb.feasible(EvalResult((1,), 220, 4400, 1, False))
    assert not fb.feasible(EvalResult((1,), 221, 4000, 1, False))
    assert not fb.feasible(EvalResult((1,), 200, 4401, 1, False))
    assert not fb.feasible(EvalResult((1,), 200, 4000, 1, True))
    assert not fb.feasible(EvalResult((1,), 200, 4000, 1, False, undecided=True))
    assert FeasibilityCheck("both", 0.0, 200, 4000).feasible(EvalResult((1,), 200, 4000, 1, False))
    assert not FeasibilityCheck("both", 0.0, 200, 4000).feasible(
        EvalResult((1,), 200, 4001, 1, False)
    )
    assert FeasibilityCheck("interval", 0.0, 200, 4000).feasible(
        EvalResult((1,), 200, 9999, 1, False)
    )
    assert FeasibilityCheck("latency", 0.0, 200, 4000).feasible(
        EvalResult((1,), 9999, 4000, 1, False)
    )
    with pytest.raises(ValueError):
        FeasibilityCheck("foo", 0.0, 1, 1)


def test_stall_byte_decoding():
    """Bit 1 of the sticky nibble is the producer-blocked flag."""
    assert producer_blocked_from_stall(0b0010_0000)
    assert not producer_blocked_from_stall(0b0000_0010)
    assert not producer_blocked_from_stall(0b1101_1101)


def test_cost_model_and_lattice():
    """kB cost with the depth offset; unbounded is infinite; lattice bounds are respected."""
    cm = TotalBitsCost([8, 16], offset=1)
    assert cm.cost([1, 1]) == pytest.approx((2 * 8 + 2 * 16) / 8 / 1000)
    assert cm.cost([UNBOUNDED_DEPTH, 1]) == float("inf")
    lat = Lattice([1, 2], [4, 2])
    assert lat.next_up(0, 4) is None and lat.next_up(0, 3) == 4
    assert lat.next_down(1, 2) is None
    assert lat.clamp([0, 9]) == (1, 2)
    assert lat.mid(0, 1, 4) == 2
    assert lat.contains((2, 2)) and not lat.contains((5, 2))


def test_resolve_strategy_name():
    """The deprecated fifo_search_order maps onto the binary strategies."""
    assert resolve_strategy_name() == "binary_largest_first"
    assert resolve_strategy_name(fifo_search_order="reverse") == "binary_reverse"
    assert resolve_strategy_name("top_down_bnb", "reverse") == "top_down_bnb"
    assert set(f"binary_{o}" for o in BINARY_ORDERS) <= set(SEARCH_STRATEGIES)


def reference_binary_search(oracle, widths, start_depths, order):
    """Port of the original size_iteratively_binary_search loop for the mock predicate."""
    from finn_plus_driver.overlays.fifo_search import binary_fifo_order

    fifo_depths = list(start_depths)
    sequence = []
    for fifo_id in binary_fifo_order(order, start_depths, widths, random.Random(0)):
        low, high = 1, fifo_depths[fifo_id]
        best = high
        while low <= high:
            mid = (low + high) // 2
            test = fifo_depths.copy()
            test[fifo_id] = mid
            sequence.append(tuple(test))
            if oracle.feasible(test):
                best = mid
                high = mid - 1
            else:
                low = mid + 1
        fifo_depths[fifo_id] = best
    return fifo_depths, sequence


@pytest.mark.parametrize("order", BINARY_ORDERS)
def test_binary_search_matches_reference(order):
    """The re-expressed binary search tests the same configurations in the same order."""
    rng = random.Random(1)
    for _ in range(20):
        oracle, widths, max_depths = random_instance(rng)
        ctx = make_context(oracle, widths, tuple(max_depths))
        res = run_search(f"binary_{order}", ctx)
        ref_depths, ref_sequence = reference_binary_search(oracle, widths, max_depths, order)
        assert list(res.depths) == ref_depths
        sequence = [e.depths for e in ctx.cache.log if e.info.get("phase") == "binary"]
        assert sequence == ref_sequence
        assert oracle.feasible(res.depths)
        assert not res.optimal_proven
        assert res.num_evaluations == len(ref_sequence) + 1  # plus the target measurement
        # all_iterations format of the original driver
        its = cache_to_iterations(ctx.cache)
        assert its["0"]["fifo_depths"] == max_depths and its["0"]["role"] == "target"
        for k, it in its.items():
            if k != "0":
                assert {"tested_fifo", "tested_depth", "status", "search_bounds"} <= set(it)
                assert it["status"] in ("PASS", "FAIL")


def test_exact_strategies_find_the_brute_force_optimum():
    """bottom_up_exact and top_down_bnb return the optimum on 200 random instances."""
    rng = random.Random(1234)
    stats = {
        "bottom_up_exact": [],
        "top_down_bnb": [],
        "top_down_bnb_no_infer": [],
        "top_down_bnb_best_bound": [],
        "binary": [],
    }
    for _ in range(200):
        oracle, widths, max_depths = random_instance(rng)
        cost_model = TotalBitsCost(widths)
        optimum = brute_force_optimum(oracle, cost_model, max_depths)
        assert optimum is not None

        ctx = make_context(oracle, widths, tuple(max_depths))
        lb = compute_lower_bounds(ctx)
        assert all(1 <= b <= m for b, m in zip(lb, max_depths))
        assert cost_model.cost(lb) <= optimum + 1e-12
        # every feasible configuration lies above the lower bounds
        for d in itertools.product(*(range(1, m + 1) for m in max_depths[:3])):
            full = tuple(d) + tuple(max_depths[3:])
            if oracle.feasible(full):
                assert all(x >= b for x, b in zip(full, lb))

        res = run_search("bottom_up_exact", ctx, upper_bound_factor=1.0)
        assert res.optimal_proven, res.abort_reason
        assert oracle.feasible(res.depths)
        assert res.cost == pytest.approx(optimum)
        assert res.lower_bounds == lb
        stats["bottom_up_exact"].append(res.num_evaluations)

        evaluations = {}
        for node_order, infer in (("dfs", True), ("dfs", False), ("best_bound", True)):
            ctx = make_context(oracle, widths, tuple(max_depths))
            res = run_search(
                "top_down_bnb",
                ctx,
                upper_bound_factor=1.0,
                node_order=node_order,
                infer_feasible=infer,
            )
            assert res.optimal_proven, res.abort_reason
            assert res.open_nodes == 0
            assert oracle.feasible(res.depths)
            assert res.cost == pytest.approx(optimum)
            assert res.lower_bound_cost == pytest.approx(optimum)
            assert res.seed_strategy == "binary_largest_first"
            assert res.cost <= res.seed_cost + 1e-12
            evaluations[(node_order, infer)] = res.num_evaluations
            if infer:
                key = "top_down_bnb" if node_order == "dfs" else "top_down_bnb_best_bound"
                stats[key].append(res.num_evaluations)
            else:
                stats["top_down_bnb_no_infer"].append(res.num_evaluations)
        # the skip rules never add oracle calls
        assert evaluations[("dfs", True)] <= evaluations[("dfs", False)]

        for order in BINARY_ORDERS:
            ctx = make_context(oracle, widths, tuple(max_depths))
            res = run_search(f"binary_{order}", ctx)
            assert oracle.feasible(res.depths)
            assert res.cost >= optimum - 1e-12
            stats["binary"].append(res.num_evaluations)

    for name, counts in stats.items():
        print(f"{name}: mean evaluations {sum(counts) / len(counts):.1f}, max {max(counts)}")


def test_top_down_bnb_without_peaks_or_seed():
    """The B&B is exact without peak information and with the start configuration as seed."""
    rng = random.Random(7)
    for _ in range(30):
        oracle, widths, max_depths = random_instance(rng)
        oracle.report_peaks = False
        optimum = brute_force_optimum(oracle, TotalBitsCost(widths), max_depths)
        ctx = make_context(oracle, widths, tuple(max_depths))
        res = run_search("top_down_bnb", ctx, upper_bound_factor=1.0, seed_strategy=None)
        assert res.optimal_proven and res.cost == pytest.approx(optimum)
        assert res.seed_depths == tuple(max_depths)


def test_bottom_up_aborts_without_flags():
    """Without producer-blocked flags the bottom-up search returns its seed and says why."""
    # the coupled constraint makes the lower-bound corner (1, 1, 2) infeasible
    oracle = MockOracle(3, [({0, 1}, 6), ({2}, 2)], report_flags=False)
    widths, max_depths = [8, 16, 32], [5, 5, 5]
    ctx = make_context(oracle, widths, tuple(max_depths))
    res = run_search("bottom_up_exact", ctx, upper_bound_factor=1.0)
    assert not res.optimal_proven
    assert res.abort_reason is not None
    assert res.depths == tuple(max_depths) and oracle.feasible(res.depths)


def test_cost_corner_box_is_exact_over_all_depths():
    """With the cost-derived corner the exact searches find the optimum over all depths.

    Equal widths keep the corner small enough for a brute force over a box that extends
    beyond it, which checks that nothing outside the box is cheaper.
    """
    rng = random.Random(5)
    for _ in range(30):
        n = rng.choice([2, 3])
        max_depth = rng.randint(4, 7)
        widths = [rng.choice([8, 16])] * n
        constraints = [({e}, rng.randint(1, max_depth)) for e in range(n) if rng.random() < 0.8]
        constraints.append((set(rng.sample(range(n), 2)), rng.randint(2, 2 * max_depth)))
        oracle = MockOracle(n, constraints)
        start = tuple([max_depth] * n)
        for strategy in ("bottom_up_exact", "top_down_bnb"):
            ctx = make_context(oracle, widths, start)
            res = run_search(strategy, ctx)
            assert res.optimal_proven, (strategy, constraints, res.abort_reason)
            assert res.extra["box_exact"] and not res.extra["box_capped"]
            corner = res.extra["box_upper"]
            assert all(c >= s_e for c, s_e in zip(corner, res.seed_depths))
            optimum = brute_force_optimum(oracle, TotalBitsCost(widths), [c + 2 for c in corner])
            assert res.cost == pytest.approx(optimum), (strategy, constraints)
            assert all(lo <= d <= c for d, lo, c in zip(res.depths, res.lower_bounds, corner))


def test_cost_corner_budget():
    """The corner spends the seed's slack over the lower-bound corner on one FIFO at a time."""
    oracle = MockOracle(3, [({0}, 2), ({1}, 3), ({2}, 1), ({0, 1}, 7)])
    widths = [8, 16, 32]
    ctx = make_context(oracle, widths, (6, 6, 6))
    lb = (2, 3, 1)  # the coupled bound is met by the unbounded partner
    cost = TotalBitsCost(widths)
    corner, capped = cost_corner(ctx, lb, (6, 6, 6), cost.cost((6, 6, 6)))
    assert not capped
    slack = cost.cost((6, 6, 6)) - cost.cost(lb)
    for e in range(3):
        # the largest register value whose cost stays within lb_e's cost plus the slack
        assert cost.cost_fifo(e, corner[e]) <= cost.cost_fifo(e, lb[e]) + slack + 1e-9
        assert cost.cost_fifo(e, corner[e] + 1) > cost.cost_fifo(e, lb[e]) + slack + 1e-9
    # the seed is 4, 3 and 5 elements above the lower bounds: 4 + 6 + 20 = 30 bytes of slack,
    # spent on 1, 2 or 4 bytes per element
    assert corner == (2 + 30, 3 + 15, 1 + 7)


def test_cost_corner_capped_voids_the_proof():
    """A FIFO whose cost never exhausts the budget is capped and the claim is dropped."""

    class FreeFirstFIFO(TotalBitsCost):
        """Bits cost with FIFO 0 free of charge."""

        def cost_fifo(self, i, depth):
            """Zero for FIFO 0."""
            return 0.0 if i == 0 else super().cost_fifo(i, depth)

    oracle = MockOracle(2, [({0}, 2), ({1}, 2)])
    widths = [8, 8]
    ctx = make_context(oracle, widths, (4, 4), cost_model=FreeFirstFIFO(widths))
    corner, capped = cost_corner(ctx, (2, 2), (4, 4), ctx.cost((4, 4)))
    assert capped and corner[0] == MAX_SEARCH_DEPTH and corner[1] == 4
    for strategy in ("bottom_up_exact", "top_down_bnb"):
        ctx = make_context(oracle, widths, (4, 4), cost_model=FreeFirstFIFO(widths))
        res = run_search(strategy, ctx, seed_strategy=None)
        assert res.extra["box_capped"] and not res.optimal_proven
        assert oracle.feasible(res.depths)


def test_bottom_up_returns_an_optimal_seed_without_searching_above_it():
    """Once every configuration cheaper than the seed is popped, the seed is proven optimal."""
    oracle = MockOracle(3, [({0}, 4), ({1}, 3), ({2}, 2)])
    widths = [8, 8, 8]
    ctx = make_context(oracle, widths, (4, 3, 2))  # the start is the lower-bound corner
    res = run_search("bottom_up_exact", ctx)
    assert res.optimal_proven and res.depths == (4, 3, 2) and res.extra["seed_optimal"]
    assert res.extra["num_popped"] == 0 and res.lower_bound_cost == pytest.approx(res.cost)
    # a seed above the optimum is replaced by the optimum, found before the seed's cost
    ctx = make_context(oracle, widths, (6, 6, 6))
    res = run_search("bottom_up_exact", ctx)
    assert res.optimal_proven and res.depths == (4, 3, 2) and not res.extra["seed_optimal"]


def test_replayable_rule():
    """A run replays a corner iff every FIFO is unchanged or stayed strictly below both registers."""
    ident = tuple
    # run at (26, 8) with peaks (8, 8): FIFO 0 never filled, so (14, 8) is the same run ...
    assert _replayable((14, 8), (26, 8), (8, 8), ident)
    # ... but (8, 8) is not (FIFO 0 would be full at its peak), nor is a different FIFO 1
    assert not _replayable((8, 8), (26, 8), (8, 8), ident)
    assert not _replayable((14, 7), (26, 8), (8, 8), ident)
    # the plan's negative case: run (14, 5) with peaks (5, 5) says nothing about (5, 8)
    assert not _replayable((5, 8), (14, 5), (5, 5), ident)
    # configured units: registers 1..4 build the same 5-slot FIFO, so (3, 8) replays (1, 8)
    # although the peak 3 is not below the requested register 1

    def floor(depths):
        """Shift-register floor of fifo.sv in register units."""
        return tuple(max(d, 4) for d in depths)

    assert not _replayable((3, 8), (1, 8), (3, 2), ident)
    assert _replayable((3, 8), (1, 8), (3, 2), floor)
    assert not _replayable((5, 8), (1, 8), (4, 2), floor)  # peak 4 == register 4: full


def test_vectorised_replay_matches_the_scalar_rule():
    """The search's array pass over the witnesses agrees with ``_replayable`` run by run."""
    rng = random.Random(3)
    n = 5
    runs = [tuple(rng.randint(1, 12) for _ in range(n)) for _ in range(40)]
    peaks = [tuple(rng.randint(1, d + 1) for d in run) for run in runs]
    regs, pk = np.array(runs, dtype=np.int64), np.array(peaks, dtype=np.int64)
    for _ in range(200):
        hi = tuple(rng.randint(1, 12) for _ in range(n))
        hi_c = np.array(hi, dtype=np.int64)
        vec = ((regs == hi_c) | (pk < np.minimum(regs, hi_c))).all(axis=1)
        for k, (run, p) in enumerate(zip(runs, peaks)):
            assert bool(vec[k]) == _replayable(hi, run, p, tuple)


def test_witness_window_bounds_the_witnesses_without_changing_the_optimum():
    """A tiny witness window still gives the optimum; it only loses skips."""
    oracle = MockOracle(3, [({0, 1}, 10), ({1, 2}, 9), ({0}, 2), ({1}, 2), ({2}, 2)])
    widths = [8, 32, 16]
    results = {}
    for window in (1, 512):
        ctx = make_context(oracle, widths, (8, 8, 8))
        res = run_search("top_down_bnb", ctx, seed_strategy=None, witness_window=window)
        assert res.optimal_proven and oracle.feasible(res.depths)
        results[window] = res
    assert results[1].cost == pytest.approx(results[512].cost)
    skips = lambda r: r.extra["num_skipped_replay"] + r.extra["num_skipped_monotone"]
    assert skips(results[1]) <= skips(results[512])


def test_add_minimal_keeps_the_minimal_points():
    """The feasible-point set keeps only component-wise minimal elements."""
    points = []
    _add_minimal(points, (5, 5))
    _add_minimal(points, (6, 6))  # above (5, 5): dropped
    _add_minimal(points, (4, 7))  # incomparable: kept
    _add_minimal(points, (4, 5))  # below (5, 5) and (4, 7): replaces both
    assert points == [(4, 5)]


@pytest.mark.parametrize("feasible_floor", ["measured", "peaks"])
def test_skip_rules_save_oracle_calls_and_keep_the_optimum(feasible_floor):
    """The toy instance of the plan: replays and monotone corners replace measurements."""
    # feasible iff d0 + d1 >= 10 and both >= 2; the wide FIFO 1 should shrink
    oracle = MockOracle(2, [({0, 1}, 10), ({0}, 2), ({1}, 2)])
    widths = [8, 32]
    results = {}
    for infer in (False, True):
        ctx = make_context(oracle, widths, (8, 8))
        res = run_search(
            "top_down_bnb",
            ctx,
            seed_strategy=None,
            infer_feasible=infer,
            feasible_floor=feasible_floor,
        )
        assert res.optimal_proven and oracle.feasible(res.depths)
        results[infer] = res
    on, off = results[True], results[False]
    assert on.cost == pytest.approx(off.cost) and on.depths == off.depths
    assert on.num_evaluations < off.num_evaluations
    assert on.extra["num_skipped_replay"] + on.extra["num_skipped_monotone"] > 0
    assert len(on.extra["skipped_corners"]) == (
        on.extra["num_skipped_replay"] + on.extra["num_skipped_monotone"]
    )
    assert off.extra["num_skipped_replay"] == off.extra["num_skipped_monotone"] == 0
    for record in on.extra["skipped_corners"]:
        assert oracle.feasible(record["depths"])  # every inferred verdict was right
        assert (record["witness_index"] is not None) == (record["rule"] == "replay")
    # verification mode measures the skipped corners and finds no verdict mismatch
    ctx = make_context(oracle, widths, (8, 8))
    res = run_search(
        "top_down_bnb",
        ctx,
        seed_strategy=None,
        feasible_floor=feasible_floor,
        verify_inferred=True,
    )
    assert res.optimal_proven and res.cost == pytest.approx(off.cost)
    assert res.extra["verify_mismatches"]["verdict"] == 0
    assert res.extra["num_skipped_replay"] == res.extra["num_skipped_monotone"] == 0
    assert all("verified_feasible" in r for r in res.extra["skipped_corners"])
    assert res.num_evaluations >= on.num_evaluations


def test_skip_rules_on_random_instances_match_brute_force():
    """Both floors give the brute-force optimum with the cost-derived box on random instances."""
    rng = random.Random(77)
    for _ in range(40):
        n = rng.choice([2, 3])
        max_depth = rng.randint(4, 7)
        widths = [rng.choice([8, 16])] * n
        constraints = [({e}, rng.randint(1, max_depth)) for e in range(n) if rng.random() < 0.8]
        constraints.append((set(rng.sample(range(n), 2)), rng.randint(2, 2 * max_depth)))
        oracle = MockOracle(n, constraints)
        start = tuple([max_depth] * n)
        reference = None
        for infer, floor in ((False, "peaks"), (True, "measured"), (True, "peaks")):
            ctx = make_context(oracle, widths, start)
            res = run_search("top_down_bnb", ctx, infer_feasible=infer, feasible_floor=floor)
            assert res.optimal_proven, (constraints, infer, floor, res.abort_reason)
            if reference is None:
                corner = res.extra["box_upper"]
                reference = brute_force_optimum(
                    oracle, TotalBitsCost(widths), [c + 2 for c in corner]
                )
                calls_off = res.num_evaluations
            assert res.cost == pytest.approx(reference), (constraints, infer, floor)
            assert res.num_evaluations <= calls_off


def test_budget_exhaustion_returns_a_feasible_configuration():
    """With a tiny budget both exact searches return a feasible point and a valid bound."""
    rng = random.Random(11)
    for strategy in ("bottom_up_exact", "top_down_bnb"):
        oracle, widths, max_depths = random_instance(rng, num_fifos=4)
        optimum = brute_force_optimum(oracle, TotalBitsCost(widths), max_depths)
        ctx = make_context(
            oracle, widths, tuple(max_depths), budget=SearchBudget(max_evaluations=12)
        )
        res = run_search(strategy, ctx, upper_bound_factor=1.0, seed_strategy=None)
        assert oracle.feasible(res.depths)
        assert res.cost >= optimum - 1e-12
        assert res.budget_exhausted or res.optimal_proven
        assert res.lower_bound_cost <= optimum + 1e-12
        assert ctx.cache.num_evaluations <= 12 + 1  # the confirmation may add one
        d = search_result_to_dict(res)
        assert d["optimality_gap_kB"] >= 0


def test_bottom_up_pareto_records_trade_off_curve():
    """In pareto mode the search records every evaluated point up to the cost limit."""
    rng = random.Random(5)
    oracle, widths, max_depths = random_instance(rng, num_fifos=3)
    optimum = brute_force_optimum(oracle, TotalBitsCost(widths), max_depths)
    ctx = make_context(oracle, widths, tuple(max_depths))
    res = run_search("bottom_up_exact", ctx, upper_bound_factor=1.0, pareto=True)
    assert res.optimal_proven and res.cost == pytest.approx(optimum)
    assert len(res.pareto) >= 1
    costs = [p["cost"] for p in res.pareto]
    assert costs == sorted(costs)
    assert all(p["cost"] <= res.seed_cost + 1e-12 for p in res.pareto)
    feasible_points = [p for p in res.pareto if p["feasible"]]
    assert feasible_points[0]["cost"] == pytest.approx(optimum)


def test_lower_bound_probes_use_unbounded_depths():
    """The lower-bound phase probes one FIFO with all others unbounded."""
    rng = random.Random(9)
    oracle, widths, max_depths = random_instance(rng, num_fifos=3)
    ctx = make_context(oracle, widths, tuple(max_depths))
    compute_lower_bounds(ctx)
    probes = [e for e in ctx.cache.log if e.info.get("phase") == "lower_bound"]
    assert probes
    for e in probes:
        assert sum(1 for d in e.depths if d == UNBOUNDED_DEPTH) == 2
        assert cache_to_iterations(ctx.cache)[str(e.index)]["total_fifo_size_kB"] is None


def test_cache_reuses_evaluations_only_with_requested_data():
    """A cached result without flags is not reused for a request that needs flags."""
    oracle = MockOracle(2, [({0}, 2), ({1}, 2)])
    cache = EvaluationCache(oracle, TotalBitsCost([8, 8]))
    cache.evaluate((3, 3))
    assert oracle.calls == 1
    cache.evaluate((3, 3))
    assert oracle.calls == 1 and cache.num_cache_hits == 1
    cache.evaluate((3, 3), need_flags=True)
    assert oracle.calls == 2
    cache.evaluate((3, 3), need_flags=True)
    assert oracle.calls == 2
    cache.evaluate((3, 3), reuse=False)
    assert oracle.calls == 3 and cache.num_evaluations == 3


# ---------------------------------------------------------------------------------------
# Primitive cost tables and the candidate lattice
# ---------------------------------------------------------------------------------------


def test_primitive_cost_table_lookup():
    """Envelope lookup, realization, breakpoints, vectors and extrapolation on a small table."""
    tables = {
        "resources": ["lut", "ff", "bram18", "uram"],
        "weights": {"lut": 1, "ff": 0, "bram18": 100, "uram": 1000},
        "fifos": {
            "0": {
                "width": 8,
                "ram_style": "block",
                # scalars 10, 20, 150, 130, 140: the third step is dominated by the fourth
                "steps": [
                    [4, [10, 5, 0, 0]],
                    [8, [20, 5, 0, 0]],
                    [12, [150, 5, 0, 0]],
                    [16, [30, 5, 1, 0]],
                    [24, [40, 5, 1, 0]],
                ],
            }
        },
    }
    cm = PrimitiveCost(tables, offset=1)
    assert cm.num_fifos == 1 and cm.unit == "LUTeq" and cm.ram_styles == ["block"]
    # register value + offset is the depth looked up
    assert cm.cost_fifo(0, 0) == 10 and cm.cost_fifo(0, 3) == 10 and cm.cost_fifo(0, 4) == 20
    assert cm.cost_fifo(0, 9) == 130 and cm.cost_fifo(0, 15) == 130 and cm.cost_fifo(0, 16) == 140
    assert cm.vector_fifo(0, 9) == [30, 5, 1, 0]
    assert cm.realize([9]) == (15,) and cm.realize([3]) == (3,) and cm.realize([16]) == (23,)
    assert cm.breakpoints(0) == [3, 7, 15, 23]
    assert cm.cost_fifo(0, UNBOUNDED_DEPTH) == float("inf")
    assert cm.realize([UNBOUNDED_DEPTH]) == (UNBOUNDED_DEPTH,)
    # beyond the table: the last step continued with the slope of the last two
    assert cm.cost_fifo(0, 31) == pytest.approx(50 + 100)
    assert cm.realize([31]) == (31,)
    assert cm.cost([15]) == 130 and cm.vector([15]) == {"lut": 30, "ff": 5, "bram18": 1, "uram": 0}
    assert cm.describe()["weights"]["bram18"] == 100
    # the envelope is non-decreasing in the register value
    costs = [cm.cost_fifo(0, r) for r in range(0, 40)]
    assert all(a <= b for a, b in zip(costs, costs[1:]))
    with pytest.raises(ValueError):
        PrimitiveCost({"resources": ["lut"], "weights": {}, "fifos": {"0": {"steps": []}}})


def test_total_bits_cost_with_capacity_model():
    """Realized bits: capacity of fifo.sv times width, plateau tops as realization and lattice."""
    from finn_plus_driver.overlays.fifo_capacity import CapacityModel

    cm = TotalBitsCost([8, 32, 4], offset=1, capacities=CapacityModel([8, 32, 4], ["auto"] * 3))
    # register value 1 is depth 2, which fifo.sv builds with 5 slots
    assert cm.capacity(0, 1) == 5 and cm.capacity(0, 4) == 5 and cm.capacity(0, 5) == 6
    assert cm.cost_fifo(0, 1) == pytest.approx(5 * 8 / 8000)
    assert cm.cost_fifo(1, 257) == pytest.approx(514 * 32 / 8000)  # depth 258: 512 BRAM rows
    assert cm.cost_fifo(2, 999) == pytest.approx(1000 * 4 / 8000)  # narrow: LUTRAM, exact
    assert cm.cost_fifo(0, UNBOUNDED_DEPTH) == float("inf")
    assert cm.realize([1, 299, 999]) == (4, 512, 999)
    assert cm.realize([UNBOUNDED_DEPTH, 4, 5]) == (UNBOUNDED_DEPTH, 4, 5)
    assert cm.min_depth(0) == 4 and cm.min_depth(2) == 4
    assert cm.breakpoints(0, 40) == list(range(4, 41))
    bp = cm.breakpoints(1, 600)  # register values: depth 5, 6, ..., 33, then 513, 515, ...
    assert bp[:3] == [4, 5, 6] and bp[-1] == 600
    assert [b for b in bp if 256 <= b < 530] == [256, 512, 514, 516, 520, 528]
    assert cm.breakpoints(2, 600) is None  # identity above the floor: integer lattice
    # the cost is non-decreasing in the register value
    costs = [cm.cost_fifo(1, r) for r in range(1, 3000)]
    assert all(a <= b for a, b in zip(costs, costs[1:]))
    with pytest.raises(ValueError):
        TotalBitsCost([8], capacities=CapacityModel([8, 8]))
    # without a model the storage of the requested depth is counted and nothing is realized
    plain = TotalBitsCost([8, 32])
    assert plain.capacity(0, 1) == 2 and plain.realize([1, 7]) == (1, 7)
    assert plain.breakpoints(0, 10) is None and plain.min_depth(0) == 1


def test_lattice_with_per_fifo_integer_range():
    """A None candidate list keeps the integer range for that FIFO only."""
    lat = Lattice([4, 1], [20, 10], candidates=[[5, 8, 12], None])
    assert lat.cands(0) == [4, 5, 8, 12, 16, 20] and lat.cands(1) is None
    assert lat.next_up(1, 3) == 4 and lat.mid(1, 1, 10) == 5 and lat.clamp([6, 0]) == (8, 1)
    assert lat.restrict([5, 2], [12, 4]).cands(1) is None


def test_lattice_with_candidates():
    """Candidates inside the bounds plus the bounds; the last spacing continues beyond."""
    lat = Lattice([1, 3], [20, 10], candidates=[[4, 8, 12], [2, 5, 9, 30]])
    assert lat.cands(0) == [1, 4, 8, 12, 16, 20]
    assert lat.cands(1) == [3, 5, 9, 10]
    assert lat.next_up(0, 1) == 4 and lat.next_up(0, 5) == 8 and lat.next_up(0, 20) is None
    assert lat.next_down(0, 8) == 4 and lat.next_down(0, 5) == 4 and lat.next_down(0, 1) is None
    assert lat.mid(0, 1, 20) == 8 and lat.mid(0, 5, 7) is None and lat.mid(0, 9, 12) == 12
    assert lat.clamp([5, 0]) == (8, 3) and lat.clamp([99, 10]) == (20, 10)
    restricted = lat.restrict([4, 5], [12, 9])
    assert restricted.cands(0) == [4, 8, 12] and restricted.cands(1) == [5, 9]
    assert restricted.contains((8, 9)) and not restricted.contains((13, 9))
    # the integer lattice is unchanged
    plain = Lattice([1], [4])
    assert plain.cands(0) is None and plain.mid(0, 1, 4) == 2 and plain.mid(0, 5, 4) is None
    assert plain.restrict([2], [3]).next_up(0, 3) is None


def test_exact_strategies_find_the_optimum_with_primitive_cost():
    """With a non-monotone primitive ladder the searches minimise the cost envelope exactly."""
    rng = random.Random(99)
    num_candidates, num_total = 0, 0
    for _ in range(60):
        oracle, widths, max_depths = random_instance(rng, box_limit=4000)
        tables = synthetic_tables(widths, max_depth=max(max_depths) + 8, rng=rng)
        cost_model = PrimitiveCost(tables, offset=1)
        optimum = brute_force_optimum(oracle, cost_model, max_depths)
        candidates = [cost_model.breakpoints(i) for i in range(len(widths))]
        lattice = Lattice([1] * len(widths), max_depths, candidates=candidates)
        num_candidates += sum(len(lattice.cands(i)) for i in range(len(widths)))
        num_total += sum(max_depths)

        for strategy, kwargs in (
            ("bottom_up_exact", {}),
            ("top_down_bnb", {"node_order": "dfs"}),
            ("top_down_bnb", {"node_order": "best_bound", "seed_strategy": None}),
        ):
            ctx = make_context(
                oracle, widths, tuple(max_depths), cost_model=cost_model, lattice=lattice
            )
            res = run_search(strategy, ctx, upper_bound_factor=1.0, **kwargs)
            assert res.optimal_proven, res.abort_reason
            assert res.cost_unit == "LUTeq"
            assert oracle.feasible(res.depths)
            assert res.cost == pytest.approx(optimum)
            realized = cost_model.realize(res.depths)
            assert all(r >= d for r, d in zip(realized, res.depths))
            assert oracle.feasible(realized) and cost_model.cost(realized) == pytest.approx(optimum)
            # the true (non-envelope) cost of the realized configuration is the envelope cost
            true_cost = sum(
                cost_model._scalars[i][cost_model._step(i, d)] for i, d in enumerate(realized)
            )
            assert true_cost == pytest.approx(optimum)

        for order in ("largest_first", "random"):
            ctx = make_context(
                oracle, widths, tuple(max_depths), cost_model=cost_model, lattice=lattice
            )
            res = run_search(f"binary_{order}", ctx)
            assert oracle.feasible(res.depths) and res.cost >= optimum - 1e-9
            # the binary search only tests candidate depths
            for entry in ctx.cache.log[1:]:
                i, d = entry.info["tested_fifo"], entry.info["tested_depth"]
                assert d in lattice.cands(i)
    assert num_candidates < num_total / 2
