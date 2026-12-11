"""Multi-objective metrics that stay comparable across search runs, arms and seeds.

The hypervolume in a search summary is computed on the raw objective values with a reference
point taken from the run itself: a product of a proxy score spanning ten decades and a LUT
count says nothing across runs. The functions here work on *normalized losses* instead: every
objective is transformed (log10 for proxy scores, parameter counts and resources, the accuracy
itself for a trained quality signal), mapped to ``[0, 1]`` with bounds that are fixed for all
runs under comparison (:class:`Normalization`) and oriented so that 0 is the ideal and 1 the
nadir. The hypervolume with respect to the nadir is then a number in ``[0, 1]`` with the same
meaning for every run that shares the normalization.

Also here: the empirical attainment function of two objectives (which cost/quality trade-offs
are reached by at least ``k`` of ``n`` runs), the standard way to summarize the fronts of
repeated stochastic searches. Everything is plain Python on small point sets.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from finn.nas.search import is_sentinel, quality_score

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from finn.nas.evaluate import CandidateEvaluation

#: Key of the block RAM estimate in a resource dictionary.
BRAM = "BRAM_18K"


def _finite(value: Any) -> bool:
    """Tell whether ``value`` is a real, finite number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def record_resources(
    record: CandidateEvaluation, cost_model: str | None = None
) -> dict[str, float]:
    """Total resource estimates of a record, optionally under another cost model.

    Without ``cost_model`` these are the record's own ``resources_total`` (the cost model the
    run optimized). With a name, the totals of ``result.estimates[name]`` are returned when the
    record has them, the record's own totals otherwise (records written before the cost models
    existed, or not re-scored with that model).
    """
    if cost_model:
        total = (record.result.estimates.get(cost_model) or {}).get("total")
        if total:
            return total
    return record.result.resources_total


def has_cost_model(record: CandidateEvaluation, cost_model: str) -> bool:
    """Tell whether ``record`` carries total estimates of ``cost_model``."""
    return bool((record.result.estimates.get(cost_model) or {}).get("total"))


def quality_label(spec: str) -> str:
    """Short name of a quality signal (``proxy:synflow`` -> ``synflow``, ``train:3`` as is)."""
    kind, _, arg = spec.partition(":")
    return arg if kind == "proxy" else spec


@dataclass
class Scale:
    """Transform and bounds of one objective; maps a raw value to a loss in ``[0, 1]``."""

    lo: float = 0.0
    hi: float = 1.0
    #: ``"log10"`` (positive values), ``"log1p"`` (``log10(1 + value)``, values >= 0) or
    #: ``"identity"``.
    transform: str = "identity"
    maximize: bool = False

    def transformed(self, value: Any) -> float | None:
        """Apply the transform; ``None`` when the value is missing or outside its domain."""
        if not _finite(value):
            return None
        if self.transform == "log10":
            return math.log10(value) if value > 0 else None
        if self.transform == "log1p":
            return math.log10(1.0 + value) if value >= 0 else None
        return float(value)

    def loss(self, value: Any) -> float | None:
        """Return the normalized loss of ``value``: 0 at the ideal bound, 1 at the nadir bound.

        Values beyond the ideal bound are clipped to 0; values beyond the nadir are returned
        as they are (> 1), so the hypervolume ignores them. An axis without spread (``hi <=
        lo``) carries no information and gives 0 for every value.
        """
        t = self.transformed(value)
        if t is None:
            return None
        span = self.hi - self.lo
        if span <= 0:
            return 0.0
        position = (t - self.lo) / span
        return max(0.0, 1.0 - position if self.maximize else position)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class Normalization:
    """Bounds of the quality signals, the LUT and the BRAM axis shared by a set of runs.

    Quality bounds are kept per quality signal (``proxy:synflow``, ``params``, ``train:3``):
    hypervolumes of runs with different quality signals live in different spaces and are only
    comparable within one signal.
    """

    quality: dict[str, Scale] = field(default_factory=dict)
    lut: Scale = field(default_factory=lambda: Scale(0.0, 0.0, "log10"))
    bram: Scale = field(default_factory=lambda: Scale(0.0, 0.0, "log1p"))
    #: Where the upper LUT bound comes from: ``"explicit"``, ``"budget"`` (the resource budget
    #: recorded in the run configurations) or ``"maximum"`` (largest feasible candidate).
    lut_reference: str = "maximum"
    #: Cost model the resource bounds were fitted on (``None``: every record's own).
    cost_model: str | None = None

    def losses(
        self, record: CandidateEvaluation, quality_spec: str, cost_model: str | None = None
    ) -> tuple[float, float, float] | None:
        """Return the normalized (quality, LUT, BRAM) losses of a feasible record, if usable.

        Unusable are records without a real quality value (missing, a sentinel, or not
        positive where the signal is log-scaled) or without a positive LUT estimate.
        """
        scale = self.quality.get(quality_spec)
        if scale is None or not record.result.feasible:
            return None
        score = quality_score(record, quality_spec)
        if score is None or is_sentinel(score):
            return None
        resources = record_resources(record, cost_model)
        q = scale.loss(score)
        lut = self.lut.loss(resources.get("LUT"))
        bram = self.bram.loss(resources.get(BRAM, 0.0))
        if q is None or lut is None:
            return None
        return (q, lut, 0.0 if bram is None else bram)

    def describe(self) -> str:
        """One sentence per axis for the notes under a table."""
        parts = []
        for spec, scale in sorted(self.quality.items()):
            if scale.transform == "identity":
                parts.append(f"{quality_label(spec)}: accuracy in [{scale.lo:g}, {scale.hi:g}]")
            else:
                parts.append(
                    f"{quality_label(spec)}: log10 score in [{scale.lo:.3g}, {scale.hi:.3g}]"
                )
        model = f", cost model {self.cost_model}" if self.cost_model else ""
        parts.append(
            f"LUT: log10 in [{self.lut.lo:.3g}, {self.lut.hi:.3g}] = "
            f"{10**self.lut.lo:,.0f}..{10**self.lut.hi:,.0f} LUTs "
            f"(upper bound: {self.lut_reference}{model})"
        )
        parts.append(f"BRAM: log10(1 + BRAM) in [0, {self.bram.hi:.3g}]")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Normalization:
        """Reconstruct from :meth:`to_dict` output."""
        return cls(
            quality={k: Scale(**v) for k, v in data.get("quality", {}).items()},
            lut=Scale(**data["lut"]),
            bram=Scale(**data["bram"]),
            lut_reference=data.get("lut_reference", "maximum"),
            cost_model=data.get("cost_model"),
        )


def fit_normalization(
    runs: Iterable[tuple[str, Iterable[CandidateEvaluation]]],
    reference_lut: float | None = None,
    budget: dict[str, float] | None = None,
    cost_model: str | None = None,
) -> Normalization:
    """Fix the bounds over the feasible records of ``runs`` (pairs of quality signal, records).

    Quality: the accuracy range ``[0, 1]`` for a trained signal, otherwise the range of the
    log10 of the positive scores. LUT: log10 from the smallest feasible candidate up to
    ``reference_lut`` if given, else the LUT ``budget`` of the runs, else the largest feasible
    candidate. BRAM: ``log10(1 + BRAM)`` from 0 up to the budget or the largest value.
    """
    quality: dict[str, list[float]] = {}
    luts: list[float] = []
    brams: list[float] = []
    lut_scale, bram_scale = Scale(transform="log10"), Scale(transform="log1p")
    for spec, records in runs:
        values = quality.setdefault(spec, [])
        log_scale = Scale(transform="log10")
        trained = spec.partition(":")[0] == "train"
        for record in records:
            if not record.result.feasible:
                continue
            resources = record_resources(record, cost_model)
            lut = lut_scale.transformed(resources.get("LUT"))
            if lut is not None:
                luts.append(lut)
            bram = bram_scale.transformed(resources.get(BRAM, 0.0))
            if bram is not None:
                brams.append(bram)
            if trained:
                continue
            score = quality_score(record, spec)
            if score is None or is_sentinel(score):
                continue
            t = log_scale.transformed(score)
            if t is not None:
                values.append(t)
    scales = {}
    for spec, values in quality.items():
        if spec.partition(":")[0] == "train":
            scales[spec] = Scale(0.0, 1.0, "identity", maximize=True)
        else:
            scales[spec] = Scale(
                min(values, default=0.0), max(values, default=0.0), "log10", maximize=True
            )
    budget = budget or {}
    source = "maximum"
    lut_hi = max(luts, default=0.0)
    if reference_lut:
        lut_hi, source = math.log10(reference_lut), "explicit"
    elif budget.get("LUT"):
        lut_hi, source = math.log10(budget["LUT"]), "budget"
    bram_hi = math.log10(1.0 + budget[BRAM]) if budget.get(BRAM) else max(brams, default=0.0)
    return Normalization(
        quality=scales,
        lut=Scale(min(luts, default=0.0), lut_hi, "log10"),
        bram=Scale(0.0, bram_hi, "log1p"),
        lut_reference=source,
        cost_model=cost_model,
    )


# --- hypervolume in the unit box -----------------------------------------------------------


def hypervolume_unit_2d(points: Iterable[Sequence[float]]) -> float:
    """Area dominated by 2-D loss vectors inside the unit box (reference point ``(1, 1)``).

    Exact: sweep the points by the first coordinate and add the rectangle each one adds
    below the best second coordinate seen so far. Dominated points and points at or beyond
    the reference add nothing.
    """
    area = 0.0
    best = 1.0
    for x, y in sorted((p[0], p[1]) for p in points):
        if x >= 1.0:
            break
        if y < best:
            area += (1.0 - x) * (best - y)
            best = y
    return area


def _staircase_insert(stairs: list[tuple[float, float]], point: tuple[float, float]) -> bool:
    """Insert ``point`` into a 2-D non-dominated set in place; False if it is dominated."""
    x, y = point
    if any(sx <= x and sy <= y for sx, sy in stairs):
        return False
    stairs[:] = [s for s in stairs if not (x <= s[0] and y <= s[1])]
    stairs.append(point)
    return True


def hypervolume_unit_3d(points: Iterable[Sequence[float]]) -> float:
    """Volume dominated by 3-D loss vectors inside the unit box (reference ``(1, 1, 1)``).

    Exact slicing: sweep the points by the third coordinate; between two consecutive values
    the cross-section is the 2-D hypervolume of all points seen so far.
    """
    inside = sorted(
        (tuple(p[:3]) for p in points if p[0] < 1.0 and p[1] < 1.0 and p[2] < 1.0),
        key=lambda p: p[2],
    )
    stairs: list[tuple[float, float]] = []
    area = 0.0
    volume = 0.0
    for i, (x, y, z) in enumerate(inside):
        if _staircase_insert(stairs, (x, y)):
            area = hypervolume_unit_2d(stairs)
        upper = inside[i + 1][2] if i + 1 < len(inside) else 1.0
        volume += area * (upper - z)
    return volume


def hypervolume_history(
    points: Iterable[tuple[int, Sequence[float]]], generations: int
) -> list[float]:
    """2-D unit-box hypervolume of the points up to and including each generation.

    ``points`` are ``(generation, losses)`` pairs; the first two loss components are used.
    """
    by_generation: dict[int, list[tuple[float, float]]] = {}
    for generation, losses in points:
        by_generation.setdefault(generation, []).append((losses[0], losses[1]))
    stairs: list[tuple[float, float]] = []
    history: list[float] = []
    value = 0.0
    for generation in range(generations):
        changed = False
        for point in by_generation.get(generation, ()):
            if point[0] < 1.0 and point[1] < 1.0:
                changed |= _staircase_insert(stairs, point)
        if changed:
            value = hypervolume_unit_2d(stairs)
        history.append(value)
    return history


# --- empirical attainment ------------------------------------------------------------------


def _envelope(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Cost/quality staircase of one run: the points that improve on everything cheaper."""
    envelope: list[tuple[float, float]] = []
    best = -math.inf
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            envelope.append((x, y))
            best = y
    return envelope


def staircase_value(surface: Sequence[tuple[float, float]], x: float) -> float:
    """Value of a staircase at ``x``: the last vertex at or left of ``x`` (NaN before it)."""
    value = math.nan
    for vx, vy in surface:
        if vx > x:
            break
        value = vy
    return value


def attainment_surface(
    runs: Sequence[Iterable[tuple[float, float]]], k: int
) -> list[tuple[float, float]]:
    """Compute the ``k``-of-``n`` empirical attainment surface of two objectives.

    Every run is a set of ``(cost, quality)`` points, cost minimized and quality maximized. A
    run attains a point of the plane if one of its points is at most as expensive and at
    least as good. The returned staircase (vertices sorted by cost, quality increasing) is
    the boundary of the region attained by at least ``k`` of the runs: at every cost on the
    grid of all costs that occur, the ``k``-th best of the runs' best qualities within that
    cost. ``k = 1`` is the best over the runs (the front of their union), ``k = n`` the worst
    (what every run reached).
    """
    if not 1 <= k <= len(runs):
        raise ValueError(f"k must be within 1..{len(runs)}, got {k}")
    envelopes = [_envelope(points) for points in runs]
    grid = sorted({x for envelope in envelopes for x, _ in envelope})
    surface: list[tuple[float, float]] = []
    previous = -math.inf
    for x in grid:
        values = []
        for envelope in envelopes:
            value = staircase_value(envelope, x)
            values.append(-math.inf if math.isnan(value) else value)
        y = sorted(values, reverse=True)[k - 1]
        if y > previous:
            surface.append((x, y))
            previous = y
    return surface


def median_level(n: int) -> int:
    """Return the ``k`` of the median attainment surface of ``n`` runs (at least half)."""
    return max(1, math.ceil(n / 2))


def attainment_summary(
    runs: Sequence[Iterable[tuple[float, float]]],
) -> dict[str, list[tuple[float, float]]]:
    """Best, median and worst attainment surfaces of ``runs`` (empty lists without runs)."""
    runs = [list(points) for points in runs]
    if not runs:
        return {"best": [], "median": [], "worst": []}
    return {
        "best": attainment_surface(runs, 1),
        "median": attainment_surface(runs, median_level(len(runs))),
        "worst": attainment_surface(runs, len(runs)),
    }
