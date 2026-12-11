"""Driver for instrumentation-only accelerators without DMA."""

import json
import numpy as np
import time
from finn_plus_driver.hwh import get_clk_wiz_params_from_hwh
from pathlib import Path
from pynq import Overlay
from pynq.ps import Clocks
from typing import Any


def _stamp(t0, msg):
    """Print a driver log line with the seconds elapsed since ``t0``.

    The board trace carries no timestamps, so these stamps attribute the measurement time.
    """
    print(f"[DRV +{time.monotonic() - t0:5.1f}s] {msg}", flush=True)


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

    #: Registers of the steady-state extension of the instrumentation wrapper (sliding-window
    #: extremes, idle cycles, age of the oldest pending frame); absent from older bitfiles.
    STEADY_STATE_REGISTERS = (
        "lat_win_min",
        "lat_win_max",
        "int_win_min",
        "int_win_max",
        "idle_cycles",
        "oldest_pending_age",
    )

    #: Registers one poll of the steady-state detection reads, in one block access.
    POLLED_REGISTERS = (
        "status",
        "run_frames",
        "avg_fill",
        "run_cycles_lo",
    ) + STEADY_STATE_REGISTERS

    def read_registers(self, names):
        """Read several instrumentation registers with one access to the mapped register block.

        PYNQ exposes the mapped AXI-lite region of the IP as a numpy array (``mmio.array``);
        one fancy-index read of that array fetches every requested word in one C loop of
        aligned 32-bit loads, i.e. the same AXI-lite read per register as ``read()`` issues,
        without the Python call overhead per register (tens of microseconds each on the
        board). Falls back to one ``read()`` per register when no array is available.
        """
        ip = self.instrumentation_wrap_0
        array = getattr(getattr(ip, "mmio", None), "array", None)
        if array is None:
            return {name: self.instrumentation_read(name) for name in names}
        registers = self.ip_dict["instrumentation_wrap_0"]["registers"]
        index = np.fromiter(
            (registers[name]["address_offset"] // 4 for name in names), dtype=np.intp
        )
        values = array[index]
        return {name: int(v) for name, v in zip(names, values)}

    def observe_steady_state(self):
        """Read the registers polled for steady-state detection (see ``live_fifo``).

        Returns a dict with ``overflow``, ``underflow``, ``run_frames``, ``avg_fill``,
        ``run_cycles`` (cycles since the start of the run, low word), ``int_win_min``,
        ``int_win_max``, ``lat_win_min``, ``lat_win_max``, ``idle_cycles`` and
        ``oldest_pending_age``. The window extremes lag a completed frame by up to two window
        lengths (sequential scan in hardware) and the interval of the first frame of a run is
        excluded from them. All registers are fetched with one block access
        (``read_registers``).
        """
        regs = self.read_registers(self.POLLED_REGISTERS)
        status_reg = regs.pop("status")
        regs["overflow"] = (status_reg & 0x00000001) != 0
        regs["underflow"] = (status_reg & 0x00000002) != 0
        regs["run_cycles"] = regs.pop("run_cycles_lo")
        return regs

    def reset_accelerator(self) -> None:
        """Reset the accelerator."""
        self.axi_gpio_0.write(
            offset=self.ip_dict["axi_gpio_0"]["registers"]["GPIO_DATA"]["address_offset"], value=0
        )

    def start_accelerator(
        self, throttle_interval: int = 0, avg_window_size: int = 64, mux_interval: int = 0
    ) -> None:
        """Start the accelerator.

        Input is throttled to the specified interval (in cycles) by pausing after each
        FM transmission. A throttle_interval of 0 means no throttling. mux_interval
        controls tUSER round-robin scheduling: 0 = fixed tUSER=0, N = advance tUSER
        every N frames.
        """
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
        t0 = time.monotonic()
        print(f"Running accelerator for {int(runtime)} seconds..")
        self.start_accelerator(mux_interval=mux_interval)
        _stamp(t0, "accelerator started")

        # let it run for specified runtime
        time.sleep(runtime)
        _stamp(t0, "runtime elapsed")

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
        _stamp(t0, "instrumentation read")
        reportfile = Path(report_dir) / "report_experiment_instrumentation.json"
        with reportfile.open("w") as f:
            json.dump(report, f, indent=2)
        _stamp(t0, "report written")

        print("Done.")

    def idle(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Run idle for specified time."""
        runtime = kwargs.get("time")
        print(f"Running idle for {int(runtime)} seconds..")
        time.sleep(runtime)
        print("Done.")
