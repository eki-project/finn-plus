#!/usr/bin/env python3
"""Write the board experiment of the SNR-adaptive RadioML use case from channel traces.

The traces (finn-radioml, branch feature/snr_adaptive, results/snr_adaptive/traces/*.json)
hold 60 s of per-frame SNR for three channel scenarios and the variant schedule a
controller derives from it (true or estimated SNR, K = 3 SNR specialists), as
[variant, frames] runs. The instrumentation replays at most SCHED_MAX = 64 runs
cyclically, so every schedule is cut to the 64 consecutive runs whose mean run length is
closest to that of the whole trace (all variants present where possible). Frames arrive
in real time: 1 MS/s, 1024 samples per frame, so one frame every 1.024 ms
(release_period 204800 cycles at 200 MHz).

Usage: make_snr_experiment.py <traces dir> <output json>
"""

import json
import numpy as np
import sys
from pathlib import Path

SCHED_MAX = 64
RELEASE_PERIOD = 204800  # cycles at 200 MHz: 1.024 ms, 1024 samples at 1 MS/s
DEADLINE_MS = 20.0
SCENARIOS = ("pedestrian", "vehicle", "static_interference")


def excerpt(runs: list[list[int]], length: int = SCHED_MAX) -> tuple[list[list[int]], int]:
    """Return the window of `length` consecutive runs whose mean run length is closest to
    the whole schedule's (preferring windows that contain every variant) and its start."""
    if len(runs) <= length:
        return runs, 0
    frames = np.array([r[1] for r in runs], dtype=float)
    target = frames.mean()
    variants = {r[0] for r in runs}
    best = None
    for start in range(len(runs) - length + 1):
        window = runs[start : start + length]
        covers = {r[0] for r in window} == variants
        err = abs(frames[start : start + length].mean() - target) / target
        key = (not covers, err)
        if best is None or key < best[0]:
            best = (key, start)
    start = best[1]
    return runs[start : start + length], start


def main(traces: Path, out: Path) -> None:
    """Write the experiment config."""
    schedules = [
        {
            "name": "free_fixed_0",
            "schedule": [[0, 1]],
            "comment": "low-SNR specialist alone, free-running: fps0",
        },
        {
            "name": "free_rr_20",
            "round_robin": 20,
            "comment": "all specialists, 20 frames each, free-running: t_sw",
        },
        {
            "name": "rt_fixed_0",
            "schedule": [[0, 1]],
            "release_period": RELEASE_PERIOD,
            "deadline_ms": DEADLINE_MS,
            "comment": "one specialist at 1 MS/s: latency without switching",
        },
    ]
    meta = {}
    for scenario in SCENARIOS:
        trace = json.loads((traces / f"{scenario}.json").read_text())
        cfg = trace["configurations"]["k3"]
        for controller in ("true", "est"):
            runs = cfg[f"schedule_{controller}"]
            window, start = excerpt(runs)
            stats = cfg[f"stats_{controller}"]
            frames = sum(r[1] for r in window)
            name = f"{scenario}_{controller}"
            schedules.append(
                {
                    "name": name,
                    "schedule": window,
                    "release_period": RELEASE_PERIOD,
                    "deadline_ms": DEADLINE_MS,
                    "comment": (
                        f"{scenario}, {controller} SNR: runs {start}..{start + len(window) - 1} "
                        f"of {len(runs)}, {len(window) / (frames * 1.024e-3):.1f} switches/s "
                        f"in the excerpt, {stats['switch_rate_hz']:.1f} in the whole trace"
                    ),
                }
            )
            meta[name] = {
                "trace_runs": len(runs),
                "excerpt_start": start,
                "excerpt_runs": len(window),
                "excerpt_frames": frames,
                "excerpt_switch_rate_hz": len(window) / (frames * 1.024e-3),
                "trace_switch_rate_hz": stats["switch_rate_hz"],
                "trace_run_length_median_frames": stats["run_length_frames"]["median"],
                "time_fraction_per_variant": stats["time_fraction_per_variant"],
            }
    config = {
        "description": [
            "SNR-adaptive RadioML (ci/cfg/multi_dnn_snr.yml): K = 3 VGG-10 SNR specialists",
            "(variants 0/1/2 = low/mid/high SNR, finn-radioml feature/snr_adaptive). The variant",
            "schedules come from 60 s channel traces (pedestrian, vehicle, static user with",
            "interference; controller on the true or the estimated SNR, +-1 dB hysteresis, at",
            "least 5 frames per run), each cut to 64 consecutive runs (the schedule table),",
            "replayed cyclically with frames released in real time at 1 MS/s (1.024 ms per",
            f"frame) and a {DEADLINE_MS:g} ms deadline. Written by",
            "scripts/multi_dnn_snr/make_snr_experiment.py.",
        ],
        "global": {
            "bitfile_name": "bitfile/finn-accel.bit",
            "report_path": "report",
            "PAF": {"rails": ["0V85", "3V3"], "sensors": []},
        },
        "experiments": [
            {
                "name": "multi_dnn_experiment",
                "warmup": 1,
                "num_runs": 1,
                "functions": [
                    {
                        "function_name": "experiment_schedule",
                        "kwargs": {
                            "instr_runtime": 1,
                            "avg_window_size": 64,
                            "num_measurements": 10,
                            "idle_power_runtime": 5,
                            # The low and mid specialists both predict class 17 for the
                            # instrumentation's LFSR frame (the checksum is the top-1
                            # label), although all their stages differ: tolerate the equal
                            # calibration checksums, observed checksums are still checked.
                            "variants_identical_ok": True,
                            "schedules": schedules,
                        },
                    }
                ],
            }
        ],
        "trace_excerpts": meta,
    }
    out.write_text(json.dumps(config, indent=2) + "\n")
    for name, m in meta.items():
        print(
            f"{name:28s} {m['excerpt_runs']:3d} runs from {m['trace_runs']:5d}: "
            f"{m['excerpt_switch_rate_hz']:6.1f} Hz (trace {m['trace_switch_rate_hz']:5.1f} Hz)"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
