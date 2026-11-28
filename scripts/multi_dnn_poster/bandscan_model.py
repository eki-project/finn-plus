#!/usr/bin/env python3
"""Queueing model of time-sliced band scanning with partial reconfiguration (PR).

A receiver scans K bands, dwelling T on each in turn; every band has its own classifier.
Frames arrive in real time at f frames/s and the accelerator processes them at fps0 when
busy. A PR design reloads its region at every band change, which stalls the pipeline for
t_sw (partial bitstream bytes / ICAP bandwidth, 800 MB/s for a 32-bit ICAP at 200 MHz);
the frames that arrive meanwhile wait in the instrumentation's release backlog and are
caught up afterwards at fps0 - f.

Closed form (for T >> 1/f):
    utilisation   u = f / fps0 + t_sw / T          (busy time per dwell / T)
    keeps up      u < 1, i.e.  T > T_min = t_sw / (1 - f / fps0)
    backlog       about t_sw * f frames per switch, drained in t_sw * f / (fps0 - f)
    latency       max t_sw + L0 (the first frame of a band), L0 once the backlog is gone
With u >= 1 the backlog and the latency grow by (u - 1) * T per dwell without bound.

``simulate`` replays the experiment frame by frame like the instrumentation of
ci/experiments/multi_dnn_bandscan.json (release mode, round robin over K bands, a run of
10 s) and returns what the driver reports per point (max latency, release backlog,
deadline misses, completed frames). Weight switching and co-location are the case
t_sw = 0.

Usage:
    bandscan_model.py --fps0 48828 --f 2000 --bitstream-bytes 6.5e6 --bands 8
    bandscan_model.py --report <report_pr_schedule.json> [--partial-bitstreams <json>]

With ``--report`` fps0, f, K, the pipeline latency L0 and the switch time are taken from
the measured points free_fixed_0, rt_fixed_0 and free_scan_20 (unless given), and every
scan_dwell_* point is printed next to its prediction. ``--json`` writes the predictions.
No FINN dependency: plain Python.
"""

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

#: ICAP bandwidth: 32 bit at 200 MHz (measured on the RFSoC 4x2 within 1 %)
ICAP_BYTES_PER_S = 800e6
#: Dwell times of ci/experiments/multi_dnn_bandscan.json
DEFAULT_DWELL_MS = (2, 5, 10, 20, 50, 100)


def default_deadline(dwell_s: float) -> float:
    """Return the deadline of ci/experiments/multi_dnn_bandscan.json: 2 T + 10 ms."""
    return 2 * dwell_s + 0.010


def switch_time(bitstream_bytes: float, icap_bytes_per_s: float = ICAP_BYTES_PER_S) -> float:
    """Return the reconfiguration time in s of a partial bitstream of the given size."""
    return bitstream_bytes / icap_bytes_per_s


def reconfiguration_from_free_running(t_switch_s: float, fps0: float, latency_s: float) -> float:
    """Return the pure reconfiguration time from a free-running switch time.

    Free-running, the DFX wrapper first waits for the frames in flight to leave the region
    (the pipeline drains: L0 - 1/fps0 longer than one frame interval) and then
    reconfigures, so the measured time per switch (estimated_time_per_switch_ms of
    free_scan_20) is t_reconf + L0 - 1/fps0. With released frames at f << fps0 the region
    is idle when a band changes, and only t_reconf remains.

    Args:
        t_switch_s: Measured time per switch, free-running, in s.
        fps0: Throughput without switching in frames/s.
        latency_s: Pipeline latency L0 of a single frame in s.

    Returns:
        The reconfiguration time in s.
    """
    return max(0.0, t_switch_s - max(0.0, latency_s - 1.0 / fps0))


def utilisation(fps0: float, f: float, t_sw: float, dwell_s: float) -> float:
    """Return the busy fraction u = f / fps0 + t_sw / T of a PR band scan."""
    return f / fps0 + t_sw / dwell_s


def min_dwell(fps0: float, f: float, t_sw: float) -> float:
    """Return the shortest dwell T_min = t_sw / (1 - f / fps0) that keeps up (inf if none)."""
    return t_sw / (1.0 - f / fps0) if f < fps0 else math.inf


def closed_form(
    fps0: float,
    f: float,
    t_sw: float,
    dwell_s: float,
    latency_s: float = 0.0,
    deadline_s: float | None = None,
) -> dict:
    """Return the steady-state prediction of one dwell time (valid while u < 1).

    Frame k after a band change (released k / f after it) completes at about
    t_sw + k / fps0 + L0, so its latency is max(L0, t_sw + L0 - k (1/f - 1/fps0)).

    Args:
        fps0: Throughput without switching in frames/s.
        f: Frame arrival rate in frames/s.
        t_sw: Stall per band change in s.
        dwell_s: Dwell time T in s.
        latency_s: Pipeline latency L0 of a single frame in s.
        deadline_s: Latency limit for the deadline misses, None for none.

    Returns:
        Dict with n (frames per band), u, keeps_up, t_min_s, backlog_frames, drain_s,
        max_latency_s, mean_latency_s and, with a deadline, misses_per_dwell and
        miss_rate.
    """
    n = max(1, round(dwell_s * f))
    u = utilisation(fps0, f, t_sw, dwell_s)
    gap = 1.0 / f - 1.0 / fps0
    extra = [max(0.0, t_sw - k * gap) for k in range(n)] if gap > 0 else [t_sw] * n
    result = {
        "dwell_s": dwell_s,
        "n": n,
        "u": u,
        "keeps_up": u < 1.0,
        "t_min_s": min_dwell(fps0, f, t_sw),
        "backlog_frames": t_sw * f,
        "drain_s": t_sw * f / (fps0 - f) if f < fps0 else math.inf,
        "max_latency_s": t_sw + latency_s,
        "mean_latency_s": latency_s + sum(extra) / n,
    }
    if deadline_s is not None:
        misses = sum(1 for e in extra if e + latency_s > deadline_s)
        result.update(misses_per_dwell=misses, miss_rate=misses / n)
    return result


def simulate(
    fps0: float,
    f: float | None,
    t_sw: float,
    dwell_s: float,
    num_bands: int,
    latency_s: float = 0.0,
    duration_s: float = 10.0,
    deadline_s: float | None = None,
) -> dict:
    """Replay a K-band round robin frame by frame, as the instrumentation does.

    Frame i is released at i / f (all at once with ``f`` None: free-running) and belongs
    to band (i // n) mod K, n = round(T f). It starts when released and 1/fps0 after the
    previous one; the first frame of a band waits until the previous frame has left the
    region (completion) and then t_sw for the reconfiguration. It completes L0 after its
    start. The run starts with band 0 loaded and ends after ``duration_s``.

    Args:
        fps0: Throughput without switching in frames/s.
        f: Frame arrival rate in frames/s, None for free-running input.
        t_sw: Reconfiguration time per band change in s (0: weight switching).
        dwell_s: Dwell time T in s (with free-running input: n = round(T * 2000)).
        num_bands: Number of bands K.
        latency_s: Pipeline latency L0 of a single frame in s.
        duration_s: Length of the run in s.
        deadline_s: Latency limit for the deadline misses, None for none.

    Returns:
        Dict with the completed frames, their throughput, the latency (max, mean, of the
        last completed frame), the maximum release backlog, the band changes and the
        deadline misses, like the fields of the driver's report.
    """
    n = max(1, round(dwell_s * (f if f else 2000.0)))
    interval = 1.0 / fps0
    max_frames = int(duration_s * f) + 1 if f else int(duration_s * fps0) + 1
    starts: list[float] = []
    releases: list[float] = []
    latencies: list[float] = []
    prev_start = -math.inf
    prev_done = -math.inf
    prev_band = 0
    switches = 0
    for i in range(max_frames):
        release = i / f if f else 0.0
        band = (i // n) % num_bands
        start = max(release, prev_start + interval)
        if band != prev_band:
            # the wrapper sees the new variant, lets the region drain and reconfigures
            start = max(start, prev_done) + t_sw
            switches += 1
        if start > duration_s:
            break
        done = start + latency_s
        starts.append(start)
        releases.append(release)
        if done <= duration_s:
            latencies.append(done - release)
        prev_start, prev_done, prev_band = start, done, band
    # backlog: released frames that have not started, sampled at every release
    backlog_max = 0
    first_waiting = 0
    for i, release in enumerate(releases):
        while first_waiting <= i and starts[first_waiting] <= release:
            first_waiting += 1
        backlog_max = max(backlog_max, i - first_waiting + 1)
    if f:
        # frames released by the end of the run that never started
        released_total = int(duration_s * f) + 1
        backlog_max = max(backlog_max, released_total - len(starts))
    completed = len(latencies)
    result = {
        "dwell_s": dwell_s,
        "n": n,
        "num_bands": num_bands,
        "released": f is not None,
        "run_frames": completed,
        "throughput_fps": completed / duration_s,
        "switches": switches,
        "max_latency_s": max(latencies) if latencies else math.nan,
        "mean_latency_s": sum(latencies) / completed if completed else math.nan,
        "last_latency_s": latencies[-1] if latencies else math.nan,
        "release_backlog_max_frames": backlog_max if f else None,
    }
    if deadline_s is not None:
        misses = sum(1 for lat in latencies if lat > deadline_s)
        result.update(deadline_misses=misses, deadline_miss_rate=misses / max(completed, 1))
    return result


def predict(
    fps0: float,
    f: float,
    num_bands: int,
    dwell_times_s: Sequence[float],
    t_sw: float | None = None,
    bitstream_bytes: float | None = None,
    latency_s: float = 0.0,
    duration_s: float = 10.0,
    deadline: Callable[[float], float] | None = default_deadline,
    icap_bytes_per_s: float = ICAP_BYTES_PER_S,
) -> dict:
    """Return the closed-form and simulated prediction of every dwell time.

    Args:
        fps0: Throughput without switching in frames/s.
        f: Frame arrival rate in frames/s.
        num_bands: Number of bands K.
        dwell_times_s: Dwell times T in s.
        t_sw: Reconfiguration time per band change in s; or give ``bitstream_bytes``.
        bitstream_bytes: Size of the partial bitstream(s) loaded per band change.
        latency_s: Pipeline latency L0 of a single frame in s.
        duration_s: Length of a measured run in s.
        deadline: Deadline in s as a function of T, None for none.
        icap_bytes_per_s: Reconfiguration bandwidth in bytes/s.

    Returns:
        Dict with the inputs, t_min_s and one entry per dwell time in ``points`` (the
        closed form, plus the simulation under ``sim``).
    """
    if t_sw is None:
        if bitstream_bytes is None:
            raise ValueError("Give t_sw or bitstream_bytes")
        t_sw = switch_time(bitstream_bytes, icap_bytes_per_s)
    points = []
    for dwell in dwell_times_s:
        limit = deadline(dwell) if deadline is not None else None
        point = closed_form(fps0, f, t_sw, dwell, latency_s, limit)
        point["deadline_s"] = limit
        point["sim"] = simulate(fps0, f, t_sw, dwell, num_bands, latency_s, duration_s, limit)
        points.append(point)
    return {
        "fps0": fps0,
        "f": f,
        "num_bands": num_bands,
        "t_sw_s": t_sw,
        "bitstream_bytes": bitstream_bytes,
        "latency_s": latency_s,
        "duration_s": duration_s,
        "t_min_s": min_dwell(fps0, f, t_sw),
        "points": points,
    }


def bitstream_bytes_per_switch(partial_bitstreams_json: Path) -> float:
    """Return the bytes the ICAP loads per band change from report/partial_bitstreams.json.

    Every socket loads one ``partial_<prefix>_<socket>_<rm>_icap.bin`` per switch; the
    largest one per socket is taken.
    """
    sizes = json.loads(Path(partial_bitstreams_json).read_text())
    per_socket: dict[str, int] = {}
    for name, size in sizes.items():
        if not name.endswith("_icap.bin"):
            continue
        socket = name.rsplit("_", 3)[-3]
        per_socket[socket] = max(per_socket.get(socket, 0), int(size))
    if not per_socket:
        raise ValueError(f"No *_icap.bin partial bitstreams in {partial_bitstreams_json}")
    return float(sum(per_socket.values()))


def _from_report(report_path: Path) -> tuple[dict, dict]:
    """Return the model inputs measured in a schedule report and its scan_dwell_* points."""
    report = json.loads(Path(report_path).read_text())
    points = report["test"]
    inputs: dict = {}
    free = points.get("free_fixed_0")
    if free:
        inputs["fps0"] = free["run_avg_throughput_fps"]
    rt = points.get("rt_fixed_0")
    if rt:
        inputs["f"] = rt.get("release_fps")
        inputs["latency_s"] = rt["min_latency_ms"] * 1e-3
    scan = points.get("free_scan_20")
    if scan:
        inputs["num_bands"] = len(scan["schedule"])
        per_switch = scan.get("estimated_time_per_switch_ms")
        if per_switch is not None and "fps0" in inputs:
            inputs["t_switch_free_s"] = per_switch * 1e-3
    measured = {k: v for k, v in points.items() if k.startswith("scan_dwell_")}
    return inputs, measured


def _table(result: dict, measured: dict | None = None) -> str:
    """Return the prediction (and the measured points) as a text table."""
    lines = [
        f"fps0 {result['fps0']:.0f} fr/s, f {result['f']:.0f} fr/s, K {result['num_bands']}, "
        f"t_sw {result['t_sw_s'] * 1e3:.3f} ms, L0 {result['latency_s'] * 1e3:.3f} ms: "
        f"T_min {result['t_min_s'] * 1e3:.2f} ms"
    ]
    head = (
        f"{'T ms':>6} {'n':>4} {'u':>6} {'ok':>3} {'backlog':>8} {'maxlat ms':>10} "
        f"{'meanlat ms':>10} {'deadl ms':>8} {'misses':>7} {'fps':>7}"
    )
    if measured:
        head += f" | {'meas maxlat':>11} {'backlog':>7} {'misses':>7} {'fps':>7}"
    lines.append(head)
    for p in result["points"]:
        sim = p["sim"]
        deadline_ms = p["deadline_s"] * 1e3 if p["deadline_s"] is not None else math.nan
        row = (
            f"{p['dwell_s'] * 1e3:6.0f} {p['n']:4d} {p['u']:6.3f} {'yes' if p['keeps_up'] else 'no':>3} "
            f"{sim['release_backlog_max_frames']:8d} {sim['max_latency_s'] * 1e3:10.3f} "
            f"{sim['mean_latency_s'] * 1e3:10.3f} {deadline_ms:8.0f} "
            f"{sim.get('deadline_misses', 0):7d} {sim['throughput_fps']:7.0f}"
        )
        if measured:
            m = measured.get(f"scan_dwell_{p['dwell_s'] * 1e3:.0f}ms", {})
            row += (
                f" | {m.get('max_latency_ms', math.nan):11.3f} "
                f"{m.get('release_backlog_max_frames', -1):7d} "
                f"{m.get('deadline_misses') if m.get('deadline_misses') is not None else -1:7d} "
                f"{m.get('run_avg_throughput_fps', math.nan):7.0f}"
            )
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    """Command line interface, see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fps0", type=float, help="throughput without switching, frames/s")
    parser.add_argument("--f", type=float, help="frame arrival rate, frames/s (default 2000)")
    parser.add_argument("--bands", type=int, help="number of bands K (default 8)")
    parser.add_argument("--t-sw-ms", type=float, help="reconfiguration time per band change")
    parser.add_argument("--bitstream-bytes", type=float, help="partial bitstream bytes/switch")
    parser.add_argument("--partial-bitstreams", type=Path, help="report/partial_bitstreams.json")
    parser.add_argument("--latency-ms", type=float, help="pipeline latency L0 of one frame")
    parser.add_argument("--dwell-ms", type=float, nargs="+", default=list(DEFAULT_DWELL_MS))
    parser.add_argument("--duration-s", type=float, default=10.0, help="run length")
    parser.add_argument("--icap-mb-s", type=float, default=ICAP_BYTES_PER_S / 1e6)
    parser.add_argument("--report", type=Path, help="report_<mode>_schedule.json to compare")
    parser.add_argument("--json", type=Path, help="write the prediction to this file")
    args = parser.parse_args()

    inputs: dict = {}
    measured = None
    if args.report:
        inputs, measured = _from_report(args.report)
    fps0 = args.fps0 or inputs.get("fps0")
    if not fps0:
        parser.error("--fps0 is needed (or a --report with free_fixed_0)")
    f = args.f or inputs.get("f") or 2000.0
    bands = args.bands or inputs.get("num_bands") or 8
    latency = args.latency_ms * 1e-3 if args.latency_ms is not None else inputs.get("latency_s", 0)
    bitstream_bytes = args.bitstream_bytes
    if args.partial_bitstreams:
        bitstream_bytes = bitstream_bytes_per_switch(args.partial_bitstreams)
    t_sw = args.t_sw_ms * 1e-3 if args.t_sw_ms is not None else None
    if t_sw is None and bitstream_bytes is None:
        if "t_switch_free_s" not in inputs:
            parser.error("--t-sw-ms, --bitstream-bytes or --partial-bitstreams is needed")
        t_sw = reconfiguration_from_free_running(inputs["t_switch_free_s"], fps0, latency)
    result = predict(
        fps0,
        f,
        bands,
        [d * 1e-3 for d in args.dwell_ms],
        t_sw=t_sw,
        bitstream_bytes=bitstream_bytes,
        latency_s=latency,
        duration_s=args.duration_s,
        icap_bytes_per_s=args.icap_mb_s * 1e6,
    )
    print(_table(result, measured))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
