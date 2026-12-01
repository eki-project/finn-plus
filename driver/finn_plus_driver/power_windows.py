"""Average power and energy per frame of measurement windows.

The power is sampled outside of the driver: the experiment manager of the CI records the
board rails about once per second in a thread of its own process, while the driver function
runs in a child process. Both share the wall clock, so the driver marks the time span of
every measured point with a ``power_window`` entry and the experiment manager adds the power
of the samples in that span to the report once the function has finished.
"""

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

#: Key of a measurement window in a report entry.
WINDOW_KEY = "power_window"
#: Recorder column with the sample time (seconds since the epoch, ``time.time()``).
TIMESTAMP_KEY = "timestamp"
#: Recorder column with the sum of all recorded rails.
TOTAL_POWER_KEY = "total_power"


def power_window(t_start: float, t_end: float, frames: int) -> dict:
    """Describe a measurement window for ``annotate_power_windows``.

    Args:
        t_start: Start of the window, ``time.time()``.
        t_end: End of the window, ``time.time()``.
        frames: Frames the accelerator completed within the window.

    Returns:
        The ``power_window`` entry.
    """
    return {"t_start": t_start, "t_end": t_end, "frames": int(frames)}


def _number(value: Any) -> float | None:
    """Return the value as float, or None if it is missing or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def window_power(window: Mapping, samples: Iterable[Mapping]) -> dict:
    """Average the power samples that fall into a measurement window.

    Args:
        window: A ``power_window`` entry.
        samples: Recorder rows with a ``timestamp`` and ``<rail>_power`` columns.

    Returns:
        ``avg_power_w`` (mean of ``total_power``), ``avg_rail_power_w`` (mean per rail),
        ``power_samples`` (number of samples in the window) and ``energy_per_frame_j``
        (average power times window length per completed frame). Values without samples
        or frames are ``None``.
    """
    t_start, t_end = float(window["t_start"]), float(window["t_end"])
    inside = []
    for sample in samples:
        t = _number(sample.get(TIMESTAMP_KEY))
        if t is not None and t_start <= t <= t_end:
            inside.append(sample)
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for sample in inside:
        for key, value in sample.items():
            number = _number(value)
            if key.endswith("_power") and number is not None:
                sums[key] = sums.get(key, 0.0) + number
                counts[key] = counts.get(key, 0) + 1
    means = {key: sums[key] / counts[key] for key in sums}
    total = means.get(TOTAL_POWER_KEY)
    frames = int(window.get("frames", 0))
    energy = total * (t_end - t_start) / frames if total is not None and frames > 0 else None
    return {
        "avg_power_w": total,
        "avg_rail_power_w": {
            key[: -len("_power")]: mean
            for key, mean in sorted(means.items())
            if key != TOTAL_POWER_KEY
        },
        "power_samples": len(inside),
        "energy_per_frame_j": energy,
    }


def annotate_power_windows(report: Any, samples: list[Mapping]) -> int:
    """Add the power of its window to every report entry that has a ``power_window``.

    Args:
        report: A report as loaded from JSON, changed in place.
        samples: Recorder rows with a ``timestamp`` and ``<rail>_power`` columns.

    Returns:
        Number of annotated entries.
    """
    count = 0
    if isinstance(report, dict):
        window = report.get(WINDOW_KEY)
        if isinstance(window, dict) and "t_start" in window and "t_end" in window:
            report.update(window_power(window, samples))
            count += 1
        for key, value in report.items():
            if key != WINDOW_KEY:
                count += annotate_power_windows(value, samples)
    elif isinstance(report, list):
        for value in report:
            count += annotate_power_windows(value, samples)
    return count


def annotate_power_window_reports(report_dir: str | Path, samples: list[Mapping]) -> list[Path]:
    """Add the power of their windows to the JSON reports in a directory (recursively).

    Args:
        report_dir: Directory with the reports of the driver functions.
        samples: Recorder rows with a ``timestamp`` and ``<rail>_power`` columns.

    Returns:
        The reports that were changed.
    """
    changed = []
    for path in sorted(Path(report_dir).rglob("*.json")):
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if annotate_power_windows(report, samples) > 0:
            path.write_text(json.dumps(report, indent=2))
            changed.append(path)
    return changed
