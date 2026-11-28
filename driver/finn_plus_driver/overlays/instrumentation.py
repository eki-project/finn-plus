"""Driver for instrumentation-only accelerators without DMA."""

import json
import time
from collections.abc import Iterable, Sequence
from finn_plus_driver.hwh import get_clk_wiz_params_from_hwh
from pathlib import Path
from pynq import Overlay
from pynq.ps import Clocks
from typing import Any

#: Largest frame count of one schedule table entry (24-bit field).
SCHEDULE_MAX_FRAMES = (1 << 24) - 1
#: Largest tUSER value of one schedule table entry (8-bit field).
SCHEDULE_MAX_VARIANT = 0xFF


def normalize_schedule(schedule: Iterable[Sequence[int]]) -> list[tuple[int, int]]:
    """Validate a tUSER schedule given as ``[(variant, frames), ...]``.

    Args:
        schedule: Pairs of variant (tUSER value) and number of consecutive frames.

    Returns:
        The schedule as a list of integer tuples.

    Raises:
        ValueError: If the schedule is empty or an entry is out of range.
    """
    entries = []
    for entry in schedule:
        if len(entry) != 2:
            raise ValueError(f"Schedule entries must be [variant, frames] pairs, got {entry!r}")
        variant, frames = int(entry[0]), int(entry[1])
        if not 0 <= variant <= SCHEDULE_MAX_VARIANT:
            raise ValueError(f"Schedule variant {variant} is outside 0..{SCHEDULE_MAX_VARIANT}")
        if frames < 1:
            raise ValueError(f"Schedule entry {entry!r} must hold its variant for >= 1 frame")
        entries.append((variant, frames))
    if not entries:
        raise ValueError("A schedule needs at least one entry")
    return entries


def encode_schedule(schedule: Iterable[Sequence[int]]) -> list[int]:
    """Encode a schedule into instrumentation schedule table words.

    Each word holds the variant in bits [31:24] and the number of frames in bits [23:0].
    Entries longer than ``SCHEDULE_MAX_FRAMES`` frames are split into several words with
    the same variant, which replay identically.

    Args:
        schedule: Pairs of variant (tUSER value) and number of consecutive frames.

    Returns:
        The table words in replay order.
    """
    words = []
    for variant, frames in normalize_schedule(schedule):
        remaining = frames
        while remaining > 0:
            chunk = min(remaining, SCHEDULE_MAX_FRAMES)
            words.append((variant << 24) | chunk)
            remaining -= chunk
    return words


class FINNInstrumentationOverlay(Overlay):
    """FINN overlay for instrumentation."""

    def __init__(
        self,
        bitfile_name: str,
        platform: str = "zynq-iodma",
        fclk_mhz: float = 100.0,
        device: Any = None,
        download: bool = True,
        seed: int = 1,
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        """Initialize instrumentation overlay."""
        super().__init__(bitfile_name, download=download, device=device)

        self.platform = platform
        self.fclk_mhz = fclk_mhz  # currently ignored (TODO: make clocking wizard configurable)
        self.seed = seed

        # configure clock (for ZYNQ platforms)
        if self.platform == "zynq-iodma":
            clk_wiz_params = get_clk_wiz_params_from_hwh(bitfile_name)
            Clocks.fclk0_mhz = 100.0  # Clocking Wizard is configured for fixed 100 MHz input clock
            self.fclk_mhz_actual = float(
                clk_wiz_params.get(
                    "CLKOUT1_OUT_FREQ",
                    clk_wiz_params.get("CLKOUT1_REQUESTED_OUT_FREQ", str(self.fclk_mhz)),
                )
            )

    def instrumentation_read(self, name: str) -> int:
        """Read instrumentation register."""
        return self.instrumentation_wrap_0.read(
            offset=self.ip_dict["instrumentation_wrap_0"]["registers"][name]["address_offset"]
        )

    def instrumentation_write(self, name: str, value: int) -> None:
        """Write instrumentation register."""
        return self.instrumentation_wrap_0.write(
            offset=self.ip_dict["instrumentation_wrap_0"]["registers"][name]["address_offset"],
            value=value,
        )

    def has_instrumentation_register(self, name: str) -> bool:
        """Whether the instrumentation IP of the loaded bitstream has the named register."""
        return name in self.ip_dict["instrumentation_wrap_0"]["registers"]

    def instrumentation_capabilities(self) -> dict:
        """Describe the instrumentation features of the loaded bitstream.

        Returns:
            Dict with ``num_tuser_values`` (variants selectable through tUSER, ``None`` if
            the bitstream does not report it), ``sched_max`` (entries of the schedule
            table, 0 without a table) and ``release`` (whether the real-time release mode
            exists).
        """
        if not self.has_instrumentation_register("capabilities"):
            return {"num_tuser_values": None, "sched_max": 0, "release": False}
        caps = self.instrumentation_read("capabilities")
        return {
            "num_tuser_values": caps & 0xFF,
            "sched_max": (caps >> 8) & 0xFFFF if caps & (1 << 24) else 0,
            "release": bool(caps & (1 << 25)),
        }

    def program_release(self, release_period: int | None, deadline: int | None) -> None:
        """Configure the real-time release mode of the instrumentation.

        Frame k of a run is released ``k * release_period`` cycles after the start and
        starts once released and accepted by the input; the latencies then count from the
        release. The instrumentation counts the frames whose latency exceeds ``deadline``
        cycles. Takes effect with the next start.

        Args:
            release_period: Cycles between two releases, ``None`` or 0 for free-running
                input.
            deadline: Latency limit in cycles for the deadline misses, ``None`` or 0 for
                none.

        Raises:
            RuntimeError: If a release period or deadline is given but the bitstream has
                no release mode.
            ValueError: If a value is out of range.
        """
        for name, value in (("rt_period", release_period), ("rt_deadline", deadline)):
            value = int(value or 0)
            # the release time is compared as a signed 32-bit cycle difference
            limit = (1 << 31) if name == "rt_period" else (1 << 32)
            if not 0 <= value < limit:
                raise ValueError(f"{name} must be in 0..{limit - 1} cycles, got {value}")
            if self.has_instrumentation_register(name):
                self.instrumentation_write(name, value)
            elif value:
                raise RuntimeError(
                    "The instrumentation of this bitstream has no real-time release mode."
                )

    def observe_release(self) -> dict:
        """Read the latency maximum, the release backlog and the deadline misses.

        Returns:
            Dict with ``max_latency`` (cycles since the reset), ``backlog`` (released frames
            that have not started), ``backlog_max`` (its maximum since the start) and
            ``misses`` (frames since the start whose latency exceeded the deadline), or an
            empty dict if the bitstream does not have these registers.
        """
        if not self.has_instrumentation_register("rt_misses"):
            return {}
        return {
            "max_latency": self.instrumentation_read("max_latency"),
            "backlog": self.instrumentation_read("rt_backlog"),
            "backlog_max": self.instrumentation_read("rt_backlog_max"),
            "misses": self.instrumentation_read("rt_misses"),
        }

    def program_schedule(self, schedule: Iterable[Sequence[int]] | None) -> int:
        """Load a tUSER schedule into the instrumentation, or switch back to the round robin.

        The instrumentation replays the entries in order, wrapping around, and starts at
        the first entry with the first frame after the next start. ``None`` clears the
        schedule, so that ``mux_interval`` selects the variants again.

        Args:
            schedule: Pairs of variant (tUSER value) and number of consecutive frames, or
                ``None``.

        Returns:
            Number of table entries in use (0 without a schedule).

        Raises:
            RuntimeError: If a schedule is given but the bitstream has no schedule table.
            ValueError: If the schedule does not fit into the table.
        """
        if schedule is None:
            # bitstreams without a schedule table always use the round robin
            if self.has_instrumentation_register("sched_len"):
                self.instrumentation_write("sched_len", 0)
            return 0
        words = encode_schedule(schedule)
        sched_max = self.instrumentation_capabilities()["sched_max"]
        if sched_max == 0:
            raise RuntimeError(
                "The instrumentation of this bitstream has no tUSER schedule table (it was "
                "built without it, or the design has a single variant)."
            )
        if len(words) > sched_max:
            raise ValueError(
                f"The schedule needs {len(words)} table entries, the instrumentation has "
                f"{sched_max}."
            )
        # an entry is written while sched_waddr[31] is set, so change the data only while
        # the write enable is clear
        self.instrumentation_write("sched_len", 0)
        for index, word in enumerate(words):
            self.instrumentation_write("sched_waddr", 0)
            self.instrumentation_write("sched_wdata", word)
            self.instrumentation_write("sched_waddr", (1 << 31) | index)
        self.instrumentation_write("sched_waddr", 0)
        # a change of sched_len restarts the replay at entry 0 with the next frame
        self.instrumentation_write("sched_len", len(words))
        return len(words)

    def reset_accelerator(self) -> None:
        """Reset the accelerator."""
        self.axi_gpio_0.write(
            offset=self.ip_dict["axi_gpio_0"]["registers"]["GPIO_DATA"]["address_offset"], value=0
        )

    def start_accelerator(
        self,
        throttle_interval: int = 0,
        avg_window_size: int = 64,
        mux_interval: int = 0,
        schedule: Iterable[Sequence[int]] | None = None,
        release_period: int | None = None,
        deadline: int | None = None,
    ) -> None:
        """Start the accelerator.

        Input is throttled to the specified interval (in cycles) by pausing after each
        FM transmission. A throttle_interval of 0 means no throttling. mux_interval
        controls tUSER round-robin scheduling: 0 = fixed tUSER=0, N = advance tUSER
        every N frames. A schedule ``[(variant, frames), ...]`` replaces the round robin:
        the instrumentation replays it from its first entry, wrapping around, and a single
        entry selects one variant for every frame. A release_period (cycles) releases
        frame k at k * release_period cycles after the start instead of feeding frames
        as fast as possible (throttle_interval is ignored then), see program_release;
        deadline (cycles) is the latency limit of the deadline-miss counter.
        """
        # Load or clear the schedule table first, the replay restarts with the run start
        self.program_schedule(schedule)
        self.program_release(release_period, deadline)
        # Set seed
        lfsr_seed = (self.seed << 16) & 0xFFFF0000  # upper 16 bits
        self.instrumentation_write("seed", lfsr_seed)

        # Set average measurement window size (in frames),
        # maximum is configured in build config, default value = 64
        self.instrumentation_write("avg_n", avg_window_size)

        # Set tUSER multiplexing interval (frames per tUSER value, 0 = fixed)
        self.instrumentation_write("mux_interval", mux_interval)

        # Start operation
        self.instrumentation_write("cfg", (throttle_interval << 1) | 1)  # bit 0 = start

    def stop_accelerator(self) -> None:
        """Stop the accelerator."""
        self.instrumentation_write("cfg", 0)  # bit 0 = stop

    def observe_instrumentation(self, debug_print: bool = True) -> tuple:
        """Read and report instrumentation metrics."""
        status_reg = self.instrumentation_read("status")
        chksum_reg = self.instrumentation_read("checksum")
        min_latency = self.instrumentation_read("min_latency")
        latency = self.instrumentation_read("latency")
        interval = self.instrumentation_read("interval")
        lat_sum_lo = self.instrumentation_read("lat_sum_lo")
        lat_sum_hi = self.instrumentation_read("lat_sum_hi")
        int_sum_lo = self.instrumentation_read("int_sum_lo")
        int_sum_hi = self.instrumentation_read("int_sum_hi")
        avg_fill = self.instrumentation_read("avg_fill")
        run_cycles_lo = self.instrumentation_read("run_cycles_lo")
        run_cycles_hi = self.instrumentation_read("run_cycles_hi")
        run_frames = self.instrumentation_read("run_frames")

        frame = (chksum_reg >> 24) & 0x000000FF
        checksum = chksum_reg & 0x00FFFFFF
        overflow_err = (status_reg & 0x00000001) != 0
        underflow_err = (status_reg & 0x00000002) != 0
        run_cycles = (run_cycles_hi << 32) | run_cycles_lo
        lat_sum = (lat_sum_hi << 32) | lat_sum_lo
        int_sum = (int_sum_hi << 32) | int_sum_lo
        avg_latency = lat_sum // avg_fill if avg_fill > 0 else 0
        avg_interval = int_sum // avg_fill if avg_fill > 0 else 0

        if debug_print:
            print("---INSTRUMENTATION_REPORT---")
            if overflow_err or underflow_err:
                print("Status ERROR")
                print(f"Overflow error: {overflow_err}")
                print(f"Underflow error: {underflow_err}")
            else:
                print("Status OK")
            print(f"Frame number (8-bit): {frame}")
            print(f"Checksum: 0x{checksum:06x}")
            print(f"Min Latency (cycles): {min_latency}")
            print(f"Latency (cycles): {latency}")
            print(f"Interval (cycles): {interval}")
            print(f"Average Latency (cycles): {avg_latency}")
            print(f"Average Interval (cycles): {avg_interval}")
            print(f"Run Cycles: {run_cycles}")
            print(f"Run Frames: {run_frames}")
            if run_frames > 0:
                print(f"Run Average Interval (cycles): {run_cycles / run_frames:.1f}")
            print("----------------------------")

        return (
            overflow_err,
            underflow_err,
            frame,
            checksum,
            min_latency,
            latency,
            interval,
            avg_latency,
            avg_interval,
            run_cycles,
            run_frames,
        )

    def experiment_instrumentation(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Run instrumentation experiment and save report."""
        runtime = kwargs.get("runtime")
        report_dir = kwargs.get("report_dir")
        mux_interval = kwargs.get("mux_interval", 0)

        # start accelerator
        print(f"Running accelerator for {int(runtime)} seconds..")
        self.start_accelerator(mux_interval=mux_interval)

        # let it run for specified runtime
        time.sleep(runtime)

        # read measurement from instrumentation
        (
            overflow_err,
            underflow_err,
            _frame,
            checksum,
            min_latency,
            latency,
            interval,
            avg_latency,
            avg_interval,
            run_cycles,
            run_frames,
        ) = self.observe_instrumentation()

        # write report to file
        fclk = self.fclk_mhz_actual * 1e6
        report = {
            "error": overflow_err or underflow_err or interval == 0,
            "checksum": checksum,
            "min_latency_cycles": min_latency,
            "latency_cycles": latency,
            "interval_cycles": interval,
            "avg_latency_cycles": avg_latency,
            "avg_interval_cycles": avg_interval,
            "run_cycles": run_cycles,
            "run_frames": run_frames,
            "frequency_mhz": round(self.fclk_mhz_actual),
            "min_latency_ms": round(min_latency * (1 / fclk) * 1e3, 6),
            "latency_ms": round(latency * (1 / fclk) * 1e3, 6),
            "avg_latency_ms": round(avg_latency * (1 / fclk) * 1e3, 6),
            "throughput_fps": round(fclk / interval) if interval != 0 else 0,
            "avg_throughput_fps": round(fclk / avg_interval) if avg_interval != 0 else 0,
            "run_avg_throughput_fps": round(run_frames / (run_cycles / fclk))
            if run_cycles > 0
            else 0,
            "min_pipeline_depth": round(min_latency / interval, 2) if interval != 0 else 0,
            "pipeline_depth": round(latency / interval, 2) if interval != 0 else 0,
        }
        reportfile = Path(report_dir) / "report_experiment_instrumentation.json"
        with reportfile.open("w") as f:
            json.dump(report, f, indent=2)

        print("Done.")

    def idle(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Run idle for specified time."""
        runtime = kwargs.get("time")
        print(f"Running idle for {int(runtime)} seconds..")
        time.sleep(runtime)
        print("Done.")
