"""Driver combining DMA data movement with instrumentation."""

import json
import math
import numpy as np
import os
import re
import time
from collections.abc import Sequence
from finn_plus_driver.overlays.dma import FINNDMAOverlay
from finn_plus_driver.overlays.instrumentation import FINNInstrumentationOverlay, normalize_schedule
from finn_plus_driver.power_windows import power_window
from pathlib import Path
from pynq import Bitstream, allocate
from typing import Any

#: Multi-DNN modes whose variants are selected per frame through tUSER.
SWEEP_MODES = ("PartialReconfiguration", "SelectableWeights")

#: Default round-robin intervals of experiment_ma, in frames per variant (0: variant 0 only).
DEFAULT_MUX_INTERVALS = [
    0,
    200000,
    100000,
    50000,
    20000,
    10000,
    5000,
    2000,
    1000,
    500,
    200,
    100,
    50,
    20,
    10,
    5,
    2,
    1,
]


def schedule_frame_stats(
    schedule: Sequence[Sequence[int]], num_frames: int
) -> tuple[dict[int, int], int]:
    """Count the frames per variant and the variant switches of a schedule replay.

    The instrumentation replays the schedule from its first entry, wrapping around, and the
    pipeline completes frames in order, so the first ``num_frames`` frames of the replay are
    exactly the completed ones.

    Args:
        schedule: Pairs of variant and number of consecutive frames.
        num_frames: Number of frames replayed.

    Returns:
        Frames per variant and the number of frames whose variant differs from the one of
        the frame before.
    """
    entries = normalize_schedule(schedule)
    period = sum(frames for _, frames in entries)
    full, rest = divmod(max(num_frames, 0), period)
    counts: dict[int, int] = {}
    for variant, frames in entries:
        counts[variant] = counts.get(variant, 0) + full * frames
    for variant, frames in entries:
        take = min(frames, rest)
        counts[variant] += take
        rest -= take
        if rest == 0:
            break
    # a switch happens at the first frame of every entry whose variant differs from the one
    # of the entry before it (cyclically), except at the very first frame of the replay
    switches = 0
    offset = 0
    for i, (variant, frames) in enumerate(entries):
        if variant != entries[i - 1][0] and num_frames - 1 >= offset:
            first_k = 1 if offset == 0 else 0
            last_k = (num_frames - 1 - offset) // period
            switches += max(0, last_k - first_k + 1)
        offset += frames
    return counts, switches


#: Keys of the real-time release settings, in kwargs and in schedule dicts.
RELEASE_KEYS = ("release_period", "release_fps", "deadline", "deadline_ms")


def release_settings(settings: dict, fclk_hz: float) -> tuple[int, int]:
    """Convert release settings to cycles.

    Args:
        settings: May hold ``release_period`` (cycles) or ``release_fps`` (frames per
            second), and ``deadline`` (cycles) or ``deadline_ms``.
        fclk_hz: Clock frequency of the accelerator.

    Returns:
        Release period and deadline in cycles, 0 if not set.

    Raises:
        ValueError: If both forms of a setting are given or a value is not positive.
    """

    def cycles(raw_key: str, scaled_key: str, scale: Any) -> int:
        """Cycles from the raw setting, or from the scaled one converted by ``scale``."""
        raw, scaled = settings.get(raw_key), settings.get(scaled_key)
        if raw is not None and scaled is not None:
            raise ValueError(f"Give either {raw_key} or {scaled_key}, not both")
        if raw is not None:
            if int(raw) < 0:
                raise ValueError(f"{raw_key} must not be negative, got {raw}")
            return int(raw)
        if scaled is None:
            return 0
        value = round(scale(float(scaled))) if float(scaled) > 0 else 0
        if value < 1:
            raise ValueError(f"{scaled_key}={scaled} is not a positive number of cycles")
        return value

    period = cycles("release_period", "release_fps", lambda fps: fclk_hz / fps)
    deadline = cycles("deadline", "deadline_ms", lambda ms: ms * 1e-3 * fclk_hz)
    return period, deadline


def round_robin_schedule(frames: int, num_variants: int | None) -> list[tuple[int, int]]:
    """Return the schedule that runs every variant for ``frames`` frames in turn.

    Args:
        frames: Consecutive frames per variant.
        num_variants: Number of variants of the design.

    Returns:
        ``[(0, frames), (1, frames), ..., (num_variants - 1, frames)]``.

    Raises:
        ValueError: If the number of variants is unknown.
    """
    if not num_variants:
        raise ValueError(
            "A round_robin schedule needs the number of variants: the bitstream does not "
            "report it, set the num_variants kwarg"
        )
    return [(variant, int(frames)) for variant in range(int(num_variants))]


def _schedule_entry(spec: dict, num_variants: int | None) -> Any:
    """The schedule of a dict spec: its ``schedule``, or its ``round_robin`` expanded."""
    if "round_robin" in spec:
        if "schedule" in spec:
            raise ValueError("Give either schedule or round_robin, not both")
        return round_robin_schedule(spec["round_robin"], num_variants)
    return spec["schedule"]


def load_schedules(
    specs: Sequence[Any], search_dirs: Sequence[Path], num_variants: int | None = None
) -> list[tuple[str, list[tuple[int, int]], dict]]:
    """Resolve the schedules given to ``experiment_schedule``.

    Each item is an inline list ``[[variant, frames], ...]``, a JSON string of such a list, the
    path of a JSON file holding such a list (or a dict with a ``schedule`` and optional
    ``name`` entry), or a dict ``{"name": ..., "schedule": <any of the above>}``. In a dict,
    ``"round_robin": frames`` may replace the schedule: every variant of the design for
    ``frames`` frames in turn, so the same spec fits designs with any number of variants.
    Dicts may also hold release settings (``RELEASE_KEYS``) for their schedule.

    Args:
        specs: The schedule specifications.
        search_dirs: Directories that relative file paths are looked up in, in order.
        num_variants: Number of variants of the design, for ``round_robin`` schedules.

    Returns:
        Unique names, the validated schedules and their release settings.

    Raises:
        FileNotFoundError: If a schedule file is not found in any of the search dirs.
        ValueError: If a schedule is malformed.
    """
    resolved = []
    names: set[str] = set()
    for index, spec in enumerate(specs):
        name = None
        options: dict = {}
        if isinstance(spec, dict):
            name = spec.get("name")
            options = {k: spec[k] for k in RELEASE_KEYS if k in spec}
            spec = _schedule_entry(spec, num_variants)
        if isinstance(spec, str) and spec.lstrip().startswith(("[", "{")):
            spec = json.loads(spec)
        if isinstance(spec, str):
            path = Path(spec)
            candidates = [path] if path.is_absolute() else [d / path for d in search_dirs]
            found = next((c for c in candidates if c.is_file()), None)
            if found is None:
                tried = ", ".join(str(c) for c in candidates)
                raise FileNotFoundError(f"Schedule file {spec} not found, tried: {tried}")
            content = json.loads(found.read_text())
            if name is None:
                name = content.get("name", found.stem) if isinstance(content, dict) else found.stem
            spec = content
        if isinstance(spec, dict):
            if name is None:
                name = spec.get("name")
            options = {**{k: spec[k] for k in RELEASE_KEYS if k in spec}, **options}
            spec = _schedule_entry(spec, num_variants)
        if name is None:
            name = f"schedule_{index}"
        unique = str(name)
        suffix = 2
        while unique in names:
            unique = f"{name}_{suffix}"
            suffix += 1
        names.add(unique)
        resolved.append((unique, normalize_schedule(spec), options))
    return resolved


class FINNDMAInstrumentationOverlay(FINNDMAOverlay, FINNInstrumentationOverlay):
    """FINN overlay for DMA and instrumentation (with Switch Block)."""

    class DFXController:
        """Manages the DFX Controller IP for partial reconfiguration."""

        # Note: sockets have to ordered correctly.
        def __init__(
            self,
            dfx_controller_inst: Any,
            sockets: list[str],
            bitstream_folder: str | None = None,
        ) -> None:
            """Initialize DFXController, load bitstreams and configure the hardware."""
            self.dfx_controller_inst = dfx_controller_inst
            self.bitstream_folder = bitstream_folder
            if not Path(self.bitstream_folder).is_dir():
                raise ValueError(f"Bitstream folder does not exist: {self.bitstream_folder}")

            self.socket_map = {socket: idx for idx, socket in enumerate(sockets)}

            # Expected pattern: partial_<socket_name>_<bs_id>_icap.bin
            self.socket_dict_paths = {}
            for socket in sockets:
                pattern = re.compile(rf"^partial_{re.escape(socket)}_(\d+)_icap\.bin$")
                socket_files = {}
                for entry in Path(self.bitstream_folder).iterdir():
                    m = pattern.match(entry.name)
                    if m:
                        bs_id = int(m.group(1))
                        socket_files[bs_id] = str(entry)
                self.socket_dict_paths[socket] = socket_files

            # Allocate Pynq Buffers for every bitstream
            self.socket_buffers = {}
            for socket, bs_dict in self.socket_dict_paths.items():
                self.socket_buffers[socket] = {}
                for bs_id, path in bs_dict.items():
                    raw = np.fromfile(path, dtype=np.uint32)
                    buf = allocate(shape=(len(raw),), dtype=np.uint32)
                    buf[:] = raw
                    buf.flush()
                    self.socket_buffers[socket][bs_id] = buf

            # Compute Address Layout
            self.max_num_rm = max(
                len(bs_dict.keys()) for bs_dict in self.socket_dict_paths.values()
            )
            self.num_sockets = len(self.socket_dict_paths)
            # Address encoding: [Virtual Socket Manager Select] [Bank Select] [Register Select] [00]
            self.reg_select_shift = 2
            bank0_bits = 1
            bank1_bits = math.ceil(math.log2(self.max_num_rm))  # We assume one trigger per RM
            bank2_bits = math.ceil(math.log2(self.max_num_rm)) + 1
            bank3_bits = math.ceil(math.log2(self.max_num_rm)) + 2
            self.reg_select_bits = max(bank0_bits, bank1_bits, bank2_bits, bank3_bits)
            self.bank_select_shift = self.reg_select_shift + self.reg_select_bits
            self.vsm_select_shift = self.bank_select_shift + 2

            # Initialize the DFX Controller
            for socket in self.socket_dict_paths.keys():
                self.shutdown(vsm=socket)

            for socket, rm in self.socket_buffers.items():
                for bs_id, buf in rm.items():
                    self.set_rm_bs_index(rm_id=bs_id, bs_index=bs_id, clear_bs_index=0, vsm=socket)
                    self.set_bs_address(bs_row=bs_id, address=buf.device_address, vsm=socket)
                    self.set_bs_size(bs_row=bs_id, size=len(buf) * 4, vsm=socket)

            for socket in self.socket_dict_paths.keys():
                self.restart_with_status(vsm=socket, is_full=True, rm_id=0)
            # status state of a socket with its RM loaded and active (RM 0 from the full
            # bitstream), the state load_rm waits for after a reconfiguration
            self.active_state = {
                socket: self.get_status(vsm=socket)["state"]
                for socket in self.socket_dict_paths.keys()
            }

        def _map_socket(self, socket_name: str | int) -> int:
            """Map a socket name or integer index to its numeric index."""
            if isinstance(socket_name, int):
                return socket_name
            return self.socket_map[socket_name]

        def _reg_addr(self, vsm: int, bank: int, reg_select: int) -> int:
            """Compute the register address from VSM, bank and register-select fields."""
            return (
                (vsm << self.vsm_select_shift)
                | (bank << self.bank_select_shift)
                | (reg_select << self.reg_select_shift)
            )

        def _extract_bits(self, value: int, high: int, low: int) -> int:
            """Extract a bit field from value between positions high and low (inclusive)."""
            mask = (1 << (high - low + 1)) - 1
            return (value >> low) & mask

        def get_status(self, vsm: str | int) -> dict:
            """Return a status dict for the given virtual socket manager."""
            vsm = self._map_socket(vsm)
            addr = self._reg_addr(vsm, bank=0, reg_select=0)
            raw = self.dfx_controller_inst.read(addr)
            shutdown = bool(self._extract_bits(raw, 7, 7))
            state_val = self._extract_bits(raw, 2, 0)
            err_code = self._extract_bits(raw, 6, 3)
            return {
                "raw": hex(raw),
                "rm_id": self._extract_bits(raw, 23, 8),
                "shutdown": shutdown,
                "error": err_code != 0,
                "error_code": err_code,
                "state": state_val,
            }

        def set_control(
            self, cmd: int, vsm: str | int, byte_field: int = 0, halfword_field: int = 0
        ) -> None:
            """Write a control word to the DFX controller for the given VSM."""
            vsm = self._map_socket(vsm)
            control_value = (
                ((halfword_field & 0xFFFF) << 16) | ((byte_field & 0xFF) << 8) | (cmd & 0xFF)
            )
            addr = self._reg_addr(vsm, bank=0, reg_select=0)
            self.dfx_controller_inst.write(addr, control_value)

        def shutdown(self, vsm: str | int) -> None:
            """Shutdown the given virtual socket manager."""
            self.set_control(0, vsm=vsm)

        def restart_with_status(
            self, vsm: str | int, is_full: bool = False, rm_id: int = 0
        ) -> None:
            """Restart the VSM, optionally with a full reconfiguration for a given RM."""
            byte_field = 1 if is_full else 0
            self.set_control(2, vsm=vsm, byte_field=byte_field, halfword_field=rm_id)

        def set_rm_bs_index(
            self, rm_id: int, bs_index: int, vsm: str | int, clear_bs_index: int = 0
        ) -> None:
            """Map a reconfigurable module ID to a bitstream index in the controller."""
            vsm = self._map_socket(vsm)
            reg_sel = (rm_id << 1) | 0
            addr = self._reg_addr(vsm, bank=2, reg_select=reg_sel)
            value = ((clear_bs_index & 0xFFFF) << 16) | (bs_index & 0xFFFF)
            self.dfx_controller_inst.write(addr, value)

        def set_rm_control(
            self,
            rm_id: int,
            vsm: str | int,
            shutdown_required: int = 0,
            startup_required: int = 0,
            reset_required: int = 0,
            reset_duration: int = 1,
        ) -> None:
            """Write control flags for a reconfigurable module to the controller."""
            vsm = self._map_socket(vsm)
            reg_sel = (rm_id << 1) | 1
            addr = self._reg_addr(vsm, bank=2, reg_select=reg_sel)
            value = (
                (((reset_duration - 1) & 0xFF) << 5)
                | ((reset_required & 0x3) << 3)
                | ((startup_required & 0x1) << 2)
                | (shutdown_required & 0x3)
            )
            self.dfx_controller_inst.write(addr, value)

        def set_bs_id(self, bs_row: int, bs_id: int, vsm: str | int) -> None:
            """Write the bitstream ID for the given row to the controller."""
            vsm = self._map_socket(vsm)
            reg_sel = (bs_row << 2) | 0
            addr = self._reg_addr(vsm, bank=3, reg_select=reg_sel)
            value = bs_id & 0x1
            self.dfx_controller_inst.write(addr, value)

        def set_bs_address(self, bs_row: int, address: int, vsm: str | int) -> None:
            """Write the bitstream memory address for the given row to the controller."""
            vsm = self._map_socket(vsm)
            reg_sel = (bs_row << 2) | 1
            addr = self._reg_addr(vsm, bank=3, reg_select=reg_sel)
            self.dfx_controller_inst.write(addr, address)

        def set_bs_size(self, bs_row: int, size: int, vsm: str | int) -> None:
            """Write the bitstream byte size for the given row to the controller."""
            vsm = self._map_socket(vsm)
            reg_sel = (bs_row << 2) | 2
            addr = self._reg_addr(vsm, bank=3, reg_select=reg_sel)
            self.dfx_controller_inst.write(addr, size)

        def trigger(self, trigger_id: int, vsm: str | int) -> None:
            """Issue a software trigger (bank 0, register 1, see PG374)."""
            vsm = self._map_socket(vsm)
            addr = self._reg_addr(vsm, bank=0, reg_select=1)
            self.dfx_controller_inst.write(addr, trigger_id)

        def load_rm(self, rm_id: int, vsm: str | int, timeout_s: float = 2.0) -> bool:
            """Load an RM into a socket unless it is loaded already.

            The build maps trigger i to RM i. Waits until the controller reports the RM
            active. The body is not reset; reset the accelerator afterwards.

            Args:
                rm_id: RM to load.
                vsm: Socket name or index.
                timeout_s: Time to wait for the reconfiguration.

            Returns:
                Whether a reconfiguration was necessary.
            """
            socket = vsm if isinstance(vsm, str) else list(self.socket_map)[vsm]
            active = self.active_state[socket]
            status = self.get_status(vsm=socket)
            if status["rm_id"] == rm_id and status["state"] == active and not status["error"]:
                return False
            self.trigger(rm_id, vsm=socket)
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                status = self.get_status(vsm=socket)
                if status["error"]:
                    break
                if status["rm_id"] == rm_id and status["state"] == active:
                    return True
                time.sleep(0.001)
            raise RuntimeError(f"Loading RM {rm_id} into {socket} failed, status {status}")

        def print_status(self, vsm: str | int) -> None:
            """Print the current status of the given virtual socket manager."""
            s = self.get_status(vsm=vsm)
            print(f"VSM {vsm} Status: {s['raw']}")
            print(f"RM ID: {s['rm_id']}")
            print(f"Shutdown: {s['shutdown']}")
            print(f"Error: {s['error']}")
            print(f"State: {s['state']}")

    def get_config_reg(self) -> str:
        """Read and return the ZynqMP configuration register value."""
        os.system("echo 0xffca3008 > /sys/firmware/zynqmp/config_reg")
        result = os.popen("cat /sys/firmware/zynqmp/config_reg").read()
        return result.strip()

    def enable_icap(self) -> None:
        """Enable ICAP as the configuration source."""
        os.system("echo 0xffca3008 0xff 0x0 > /sys/firmware/zynqmp/config_reg")

    def enable_pcap(self) -> None:
        """Enable PCAP as the configuration source."""
        os.system("echo 0xffca3008 0xff 0x1 > /sys/firmware/zynqmp/config_reg")

    def __init__(
        self,
        bitfile_name: str,
        io_shape_dict: dict,
        platform: str = "zynq-iodma",
        fclk_mhz: float = 100.0,
        device: Any = None,
        download: bool = True,
        runtime_weight_dir: str = "runtime_weights/",
        mlo_weight_dir: str = "mlo_weights/",
        runtime_weights: bool = False,
        validation_dataset: str | None = None,
        batch_size: int = 1,
        seed: int = 1,
        multidnn_mode: str | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        """Initialize DMA instrumentation overlay."""
        super().__init__(
            bitfile_name,
            io_shape_dict=io_shape_dict,
            platform=platform,
            fclk_mhz=fclk_mhz,
            device=device,
            download=download,
            runtime_weight_dir=runtime_weight_dir,
            mlo_weight_dir=mlo_weight_dir,
            runtime_weights=runtime_weights,
            validation_dataset=validation_dataset,
            batch_size=batch_size,
            seed=seed,
        )
        self.multidnn_mode = multidnn_mode

    def set_current_mode(self, mode: str) -> None:
        """Set accelerator mode ('dma' or 'instr')."""
        if self.get_current_mode() != mode:
            self.reset_accelerator()
            val = 1 if mode == "instr" else 0
            self.axi_gpio_0.write(
                offset=self.ip_dict["axi_gpio_0"]["registers"]["GPIO2_DATA"]["address_offset"],
                value=val,
            )

    def get_current_mode(self) -> str:
        """Get accelerator mode."""
        val = self.axi_gpio_0.read(
            offset=self.ip_dict["axi_gpio_0"]["registers"]["GPIO2_DATA"]["address_offset"]
        )
        return "instr" if val == 1 else "dma"

    def throughput_test(self, **kwargs: Any) -> dict:
        """Run throughput test (DMA mode)."""
        self.set_current_mode("dma")
        return super().throughput_test(**kwargs)

    def execute(self, input_npy: np.ndarray | list[np.ndarray]) -> np.ndarray | list[np.ndarray]:
        """Execute (DMA mode)."""
        self.set_current_mode("dma")
        return super().execute(input_npy)

    def experiment_instrumentation(self, **kwargs: Any) -> None:
        """Run instrumentation experiment (instrumentation mode)."""
        self.set_current_mode("instr")
        if self.multidnn_mode == "SelectableWeights":
            selector = self.Selector(self.ip_dict["StreamingDataflowPartition_1_selector"])
            selector.set_schedule(schedule=[1, 1])
            selector.start()
        return super().experiment_instrumentation(**kwargs)

    def validate(self, *args: Any, **kwargs: Any) -> None:
        """Run validation in DMA mode."""
        self.set_current_mode("dma")
        return super().validate(*args, **kwargs)

    def _setup_reconfiguration(
        self, pr_bitstream_folder: str, socket_prefix: str
    ) -> tuple[list[str], Any]:
        """Find the PR sockets and set up the DFX Controller (partial reconfiguration only).

        Args:
            pr_bitstream_folder: Folder holding the partial bitstreams.
            socket_prefix: Name prefix of the reconfigurable partitions.

        Returns:
            The socket names in index order and the DFX Controller, or ``([], None)`` for
            other multi-DNN modes. The controller is set up once per driver instance: setting
            it up declares RM 0 loaded, which is only true right after the full bitstream.
        """
        if self.multidnn_mode != "PartialReconfiguration":
            return [], None
        # instance dict: pynq's Overlay.__getattr__ would look the name up as an IP
        cached = vars(self).get("_reconfiguration")
        if cached is not None:
            return cached
        socket_names = []
        pattern = rf".*_{re.escape(socket_prefix)}_(\d+)_"
        for entry in Path(pr_bitstream_folder).iterdir():
            match = re.search(pattern, entry.name)
            if match:
                name = f"{socket_prefix}_{match.group(1)}"
                if name not in socket_names:
                    socket_names.append(name)
        socket_names = sorted(socket_names, key=lambda x: int(x.split("_")[-1]))
        self.enable_icap()
        dfx = self.DFXController(
            self.dfx_controller_0, sockets=socket_names, bitstream_folder=pr_bitstream_folder
        )
        self._reconfiguration = (socket_names, dfx)
        return socket_names, dfx

    def set_variant(self, variant: int, **kwargs: Any) -> None:
        """Select the variant that the DMA path (execute, validate, throughput_test) runs.

        DMA frames carry no tUSER, every wrapper sees variant 0. For partial reconfiguration,
        RM ``variant`` is loaded into every socket with the software trigger of the DFX
        Controller and the accelerator is reset: the DFX wrappers then take the loaded RM
        for their current one and never reconfigure on the DMA path. Selectable weights
        choose the weight set from the tUSER of every frame and cannot be switched from
        the host.

        Args:
            variant: Variant (RM index) to run.
            **kwargs: May hold ``pr_bitstream_prefix``.

        Raises:
            ValueError: If the variant does not exist.
            RuntimeError: For a variant other than 0 of selectable weights.
        """
        if self.multidnn_mode == "PartialReconfiguration":
            socket_names, dfx = self._setup_reconfiguration(
                str(Path(self.bitfile_name).parent / "partial_bitstreams"),
                kwargs.get("pr_bitstream_prefix", "StreamingDataflowPartition"),
            )
            if not 0 <= variant < dfx.max_num_rm:
                raise ValueError(f"Variant {variant} does not exist, {dfx.max_num_rm} RMs")
            for socket in socket_names:
                if dfx.load_rm(variant, vsm=socket):
                    print(f"Loaded RM {variant} into {socket}")
            # like before every sweep point: reset the freshly configured bodies, which also
            # returns every DFX wrapper to RM 0 = the tUSER of the DMA path
            self.reset_accelerator()
            self.set_current_mode("dma")
        elif variant != 0:
            if self.multidnn_mode == "SelectableWeights":
                raise RuntimeError(
                    "Selectable weights select the weight set by the tUSER of each frame, which "
                    "is 0 on the DMA path: only variant 0 can run through the DMA."
                )
            raise ValueError(f"Variant {variant} does not exist in a {self.multidnn_mode} design")
        self.dma_variant = variant

    def validate_variants(self, **kwargs: Any) -> None:
        """Validate the accuracy of every variant through the DMA path.

        Runs ``validate`` once per variant after ``set_variant`` and collects the reports
        (the one of variant k stays in ``variant_k/`` of the report directory) in
        ``report_dma_validate_variants.json``.

        Keyword Args:
            variants: Variants to validate (default: every RM).
            report_dir: Directory of the report.
            pr_bitstream_prefix: Name prefix of the PR sockets.
            **kwargs: Passed on to ``validate`` (dataset, passes, ...).
        """
        from finn_plus_driver.validate.common import REPORT_NAME

        report_dir = Path(kwargs.pop("report_dir"))
        variants = kwargs.pop("variants", None)
        if variants is None:
            if self.multidnn_mode != "PartialReconfiguration":
                variants = [0]
            else:
                _, dfx = self._setup_reconfiguration(
                    str(Path(self.bitfile_name).parent / "partial_bitstreams"),
                    kwargs.get("pr_bitstream_prefix", "StreamingDataflowPartition"),
                )
                variants = list(range(dfx.max_num_rm))
        results = {}
        for variant in variants:
            self.set_variant(int(variant), **kwargs)
            variant_dir = report_dir / f"variant_{variant}"
            variant_dir.mkdir(parents=True, exist_ok=True)
            self.validate(
                **{k: v for k, v in kwargs.items() if k != "pr_bitstream_prefix"},
                report_dir=str(variant_dir),
            )
            report = variant_dir / REPORT_NAME
            results[str(variant)] = json.loads(report.read_text()) if report.is_file() else None
        with (report_dir / "report_dma_validate_variants.json").open("w") as f:
            json.dump({"multidnn_mode": self.multidnn_mode, "variants": results}, f, indent=2)

    def _run_avg_fps(self, point: dict) -> float:
        """Average throughput of a measured point over its whole run, in frames/s."""
        run_cycles = point["run_cycles"]
        if run_cycles <= 0:
            return 0.0
        return point["run_frames"] / (run_cycles / (self.fclk_mhz_actual * 1e6))

    def _measure_point(
        self,
        label: str,
        *,
        instr_runtime: float,
        num_measurements: int,
        avg_window_size: int,
        mux_interval: int = 0,
        schedule: list[tuple[int, int]] | None = None,
        socket_names: list[str] | tuple = (),
        dfx: Any = None,
        release_period: int = 0,
        deadline: int = 0,
    ) -> dict:
        """Run the instrumentation with one tUSER schedule and summarize the readings.

        Reloads RM 0 into every PR socket, resets the accelerator, runs it for
        ``num_measurements`` reads ``instr_runtime`` seconds apart and stops it again.

        Args:
            label: Name of the point in log messages.
            instr_runtime: Seconds between two reads of the instrumentation.
            num_measurements: Number of reads.
            avg_window_size: Sliding averaging window of the instrumentation in frames.
            mux_interval: Round-robin interval, used if ``schedule`` is ``None``.
            schedule: Schedule table ``[(variant, frames), ...]`` to replay instead.
            socket_names: PR sockets that have to be reset to RM 0 first.
            dfx: DFX Controller of the PR sockets.
            release_period: Cycles between frame releases (0: free-running input).
            deadline: Latency limit in cycles for the deadline misses (0: none).

        Returns:
            The report entry of the point.
        """
        # The previous point may have ended with another RM loaded, while the reset
        # below returns every dfx_wrapper to RM 0: load RM 0 again first, so that the
        # first frames of this point do not run on the wrong RM.
        for socket in socket_names:  # partial reconfiguration only
            if dfx.load_rm(0, vsm=socket):
                print(f"{label}: reloaded RM 0 into {socket}")
        # reset instrumentation and accelerator (not DFX controller) for clean measurement:
        self.reset_accelerator()
        self.set_current_mode("instr")  # need to set FINN_switch mode again after reset
        self.start_accelerator(
            avg_window_size=avg_window_size,
            mux_interval=mux_interval,
            schedule=schedule,
            release_period=release_period,
            deadline=deadline,
        )
        # wall-clock span of the run, to attribute the power samples of the experiment
        # manager to this point (see finn_plus_driver.power_windows)
        t_start = time.time()
        t_end = t_start
        samples = []
        any_error = False
        # A stalled pipeline stops completing frames. The overhead of a switch is not
        # known in advance (it is what the sweep measures), but any running pipeline
        # completes frames between two reads that lie further apart than one
        # reconfiguration, so run_frames (cumulative since the start) must grow
        # between consecutive reads.
        stalled = False
        prev_run_frames = 0
        for _ in range(num_measurements):
            time.sleep(instr_runtime)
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
            ) = self.observe_instrumentation(debug_print=False)
            t_end = time.time()
            any_error = any_error or overflow_err or underflow_err or interval == 0
            stalled = stalled or run_frames <= prev_run_frames
            prev_run_frames = run_frames
            samples.append(
                (
                    min_latency,
                    latency,
                    interval,
                    avg_latency,
                    avg_interval,
                    checksum,
                    run_cycles,
                    run_frames,
                )
            )
        release = self.observe_release()
        self.stop_accelerator()
        time.sleep(1)  # ensure accelerator is flushed and DFX controller is idle before reset
        fclk = self.fclk_mhz_actual * 1e6
        n = len(samples)
        avg_min_latency = sum(s[0] for s in samples) / n
        avg_latency_mean = sum(s[1] for s in samples) / n
        avg_interval_mean = sum(s[2] for s in samples) / n
        avg_avg_latency = sum(s[3] for s in samples) / n
        avg_avg_interval = sum(s[4] for s in samples) / n
        # Use last checksum (frame counter) as reference
        last_checksum = samples[-1][5]
        # run_cycles/run_frames are cumulative since start; use last sample
        last_run_cycles = samples[-1][6]
        last_run_frames = samples[-1][7]
        run_avg_fps = last_run_frames / (last_run_cycles / fclk) if last_run_cycles > 0 else 0.0
        if stalled:
            print(f"{label}: the pipeline stalled after {last_run_frames} frames")
        return {
            "error": any_error or stalled,
            "stalled": stalled,
            "checksum": last_checksum,
            # every frame checksum read while frames completed: one value per variant
            "observed_checksums": sorted({s[5] for s in samples if s[7] > 0}),
            "num_measurements": num_measurements,
            "min_latency_cycles": avg_min_latency,
            "latency_cycles": avg_latency_mean,
            "interval_cycles": avg_interval_mean,
            "avg_latency_cycles": avg_avg_latency,
            "avg_interval_cycles": avg_avg_interval,
            "run_cycles": last_run_cycles,
            "run_frames": last_run_frames,
            "frequency_mhz": round(self.fclk_mhz_actual),
            "min_latency_ms": round(avg_min_latency / fclk * 1e3, 6),
            "latency_ms": round(avg_latency_mean / fclk * 1e3, 6),
            "avg_latency_ms": round(avg_avg_latency / fclk * 1e3, 6),
            "throughput_fps": round(fclk / avg_interval_mean) if avg_interval_mean != 0 else 0,
            "avg_throughput_fps": round(fclk / avg_avg_interval) if avg_avg_interval != 0 else 0,
            "run_avg_throughput_fps": round(run_avg_fps),
            "min_pipeline_depth": round(avg_min_latency / avg_interval_mean, 2)
            if avg_interval_mean != 0
            else 0,
            "pipeline_depth": round(avg_latency_mean / avg_interval_mean, 2)
            if avg_interval_mean != 0
            else 0,
            # the experiment manager adds avg_power_w and energy_per_frame_j for this span
            "power_window": power_window(t_start, t_end, last_run_frames),
            **self._release_fields(release, release_period, deadline, last_run_frames),
        }

    def _release_fields(
        self, release: dict, release_period: int, deadline: int, run_frames: int
    ) -> dict:
        """Report fields of the release mode, empty for bitstreams without it."""
        if not release:
            return {}
        fclk = self.fclk_mhz_actual * 1e6
        return {
            # the latencies count from the release of a frame in release mode
            "latency_reference": "release" if release_period else "start",
            "release_period_cycles": release_period,
            "release_fps": round(fclk / release_period, 3) if release_period else None,
            "deadline_cycles": deadline,
            "deadline_ms": round(deadline / fclk * 1e3, 6) if deadline else None,
            "max_latency_cycles": release["max_latency"],
            "max_latency_ms": round(release["max_latency"] / fclk * 1e3, 6),
            # released frames that had not started at the last read, and the maximum
            "release_backlog_frames": release["backlog"],
            "release_backlog_max_frames": release["backlog_max"],
            "deadline_misses": release["misses"] if deadline else None,
            "deadline_miss_rate": round(release["misses"] / run_frames, 6)
            if deadline and run_frames
            else None,
        }

    def _measure_idle(self, runtime: float) -> dict:
        """Hold the stopped accelerator for a power baseline.

        Args:
            runtime: Seconds to wait.

        Returns:
            Report entry with the ``power_window`` of the idle time.
        """
        self.reset_accelerator()
        self.set_current_mode("instr")
        self.stop_accelerator()
        t_start = time.time()
        time.sleep(runtime)
        return {"runtime_s": runtime, "power_window": power_window(t_start, time.time(), 0)}

    def _num_variants(self, kwargs: dict, dfx: Any) -> int | None:
        """Number of variants: kwarg ``num_variants``, the bitstream or the PR modules."""
        if kwargs.get("num_variants") is not None:
            return int(kwargs["num_variants"])
        num_variants = self.instrumentation_capabilities()["num_tuser_values"]
        if num_variants:
            return num_variants
        return dfx.max_num_rm if dfx is not None else None

    def _calibrate_variant_checksums(
        self,
        *,
        num_variants: int | None,
        runtime: float,
        avg_window_size: int,
        variants_identical_ok: bool,
        socket_names: list[str],
        dfx: Any,
    ) -> dict:
        """Run every variant on its own and record the checksum of its frames.

        All generated input frames are identical, so the frame checksum identifies the
        variant that computed a frame. Variant k runs with the schedule ``[(k, 1)]`` for
        two reads ``runtime / 2`` apart (for PR the first frame reconfigures to RM k
        through the tUSER path, like every switch of the sweep).

        Args:
            num_variants: Number of variants, ``None`` if unknown.
            runtime: Run time per variant in seconds.
            avg_window_size: Sliding averaging window of the instrumentation in frames.
            variants_identical_ok: Whether variants are meant to compute identical outputs.
            socket_names: PR sockets that have to be reset to RM 0 first.
            dfx: DFX Controller of the PR sockets.

        Returns:
            The ``checksum_calibration`` report entry. ``variant_checksums`` maps each
            variant to its checksum (``None`` if it completed no frames).
        """
        if self.instrumentation_capabilities()["sched_max"] == 0:
            print("Checksum calibration skipped: the instrumentation has no schedule table")
            return {"skipped": "the instrumentation has no schedule table"}
        if not num_variants:
            print("Checksum calibration skipped: the number of variants is unknown")
            return {"skipped": "the number of variants is unknown, set num_variants"}
        points = {}
        checksums: dict[int, int | None] = {}
        error = False
        for k in range(num_variants):
            point = self._measure_point(
                f"checksum calibration variant {k}",
                instr_runtime=runtime / 2,
                num_measurements=2,
                avg_window_size=avg_window_size,
                schedule=[(k, 1)],
                socket_names=socket_names,
                dfx=dfx,
            )
            observed = point["observed_checksums"]
            # more than one checksum while a single variant runs: the outputs are not
            # deterministic, or the variant did not switch in before the first read
            point["checksum_unstable"] = len(observed) > 1
            point["throughput_run_fps"] = self._run_avg_fps(point)
            checksums[k] = point["checksum"] if observed else None
            error = error or point["error"] or not observed or point["checksum_unstable"]
            points[str(k)] = point
        known = [c for c in checksums.values() if c is not None]
        identical = len(set(known)) < len(known)
        if identical:
            print(
                "Checksum calibration: variants compute identical outputs: "
                + ", ".join(f"{k}: 0x{c:06x}" for k, c in checksums.items() if c is not None)
            )
        return {
            "variant_checksums": {str(k): c for k, c in checksums.items()},
            "variant_checksums_hex": {
                str(k): None if c is None else f"0x{c:06x}" for k, c in checksums.items()
            },
            "variants_identical": identical,
            "variants_identical_ok": variants_identical_ok,
            "error": error or (identical and not variants_identical_ok),
            "runtime_s": runtime,
            "points": points,
        }

    def _check_point(
        self, point: dict, calibration: dict, schedule: list[tuple[int, int]] | None
    ) -> None:
        """Add the variant accounting and the checksum check to a measured point.

        Args:
            point: Report entry of the point, updated in place.
            calibration: The ``checksum_calibration`` entry.
            schedule: Schedule equivalent to the tUSER sequence of the point, ``None`` if
                it is not known.
        """
        variant_checksums = {
            int(k): c for k, c in calibration.get("variant_checksums", {}).items() if c is not None
        }
        if schedule is not None:
            frames_per_variant, switches = schedule_frame_stats(schedule, point["run_frames"])
            point["switches"] = switches
            point["frames_per_variant"] = {str(v): n for v, n in sorted(frames_per_variant.items())}
            # Time the frames of each variant take at the throughput of that variant on its
            # own; the rest of the run time is spent switching
            fps = {
                int(k): p["throughput_run_fps"]
                for k, p in calibration.get("points", {}).items()
                if p.get("throughput_run_fps")
            }
            # with released frames the pipeline also idles between frames
            if all(v in fps for v in frames_per_variant) and not point.get("release_period_cycles"):
                per_variant = {v: n / fps[v] for v, n in frames_per_variant.items()}
                run_time_s = point["run_cycles"] / (self.fclk_mhz_actual * 1e6)
                switching_s = run_time_s - sum(per_variant.values())
                point["estimated_time_per_variant_s"] = {
                    str(v): round(t, 6) for v, t in sorted(per_variant.items())
                }
                point["estimated_switching_time_s"] = round(switching_s, 6)
                point["estimated_time_per_switch_ms"] = (
                    round(switching_s / switches * 1e3, 6) if switches > 0 else None
                )
        if variant_checksums:
            observed = point["observed_checksums"]
            unknown = [c for c in observed if c not in variant_checksums.values()]
            point["checksum_mismatch"] = bool(unknown)
            point["unknown_checksums"] = unknown
            point["variants_seen"] = sorted(
                k for k, c in variant_checksums.items() if c in observed
            )
            if unknown:
                print(
                    f"Checksum mismatch: frame checksum(s) "
                    f"{', '.join(f'0x{c:06x}' for c in unknown)} belong to no variant"
                )
                point["error"] = True

    def experiment_ma(self, **kwargs: Any) -> int:
        """Run a multi-DNN reconfiguration experiment and save results.

        Sweeps the round-robin interval ``mux_intervals``. Before the sweep every variant
        runs on its own to record its frame checksum (``checksum_check``), every sweep point
        then flags checksums that belong to no variant.

        Keyword Args:
            mux_intervals: Frames per variant of the round robin (0: variant 0 only).
            instr_runtime: Seconds between two reads of the instrumentation (default 1).
            num_measurements: Reads per point (default 10).
            avg_window_size: Sliding averaging window in frames (default 64).
            checksum_check: Calibrate and check the per-variant checksums (default True).
            checksum_calibration_runtime: Run time per variant of the calibration in s
                (default 1).
            variants_identical_ok: Variants are meant to compute identical outputs, so equal
                checksums are no error (default False).
            num_variants: Number of variants, if the bitstream does not report it.
            idle_power_runtime: Seconds to hold the stopped accelerator before the sweep, for
                a power baseline in the ``idle`` entry (default 0: none).
            release_period, release_fps: Real-time release mode for every sweep point: frame
                k is released k * release_period cycles (or at release_fps frames per
                second) after the start, latencies count from the release, and the points
                report the maximum latency and backlog (default: free-running input). The
                checksum calibration always runs free.
            deadline, deadline_ms: Latency limit for the deadline misses of every point.
            measure_reconfiguration_time: Also time full and partial reconfigurations.
            pr_bitstream_prefix: Name prefix of the PR sockets.
            report_dir: Directory of the report.

        Every point (and ``idle``) has a ``power_window`` with its wall-clock span and
        completed frames; the experiment manager of the CI adds ``avg_power_w``,
        ``avg_rail_power_w``, ``power_samples`` and ``energy_per_frame_j`` from the board
        power it samples meanwhile.

        Returns:
            0 on completion; problems are flagged in the report.
        """
        report_dir = kwargs.get("report_dir")
        Path(report_dir).mkdir(parents=True, exist_ok=True)
        report = {}
        pr_bitstream_folder = str(Path(self.bitfile_name).parent / "partial_bitstreams")
        socket_prefix = kwargs.get("pr_bitstream_prefix", "StreamingDataflowPartition")
        instr_runtime = kwargs.get("instr_runtime", 1)
        avg_window_size = kwargs.get("avg_window_size", 64)
        num_measurements = kwargs.get("num_measurements", 10)
        # Optional: also measure full vs. partial reconfiguration times.
        # Enable via the driver CLI with: -fk measure_reconfiguration_time=True Bool
        measure_reconfiguration_time = kwargs.get("measure_reconfiguration_time", False)

        self.set_current_mode("instr")

        if self.multidnn_mode not in SWEEP_MODES:
            # co-location (or a single DNN): nothing to switch, one measurement
            self.start_accelerator(avg_window_size=avg_window_size)
            t_start = time.time()
            # read num_measurements times, the pipeline must complete frames in between
            stalled = False
            prev_run_frames = 0
            for _ in range(num_measurements):
                time.sleep(instr_runtime)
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
                ) = self.observe_instrumentation(debug_print=False)
                stalled = stalled or run_frames <= prev_run_frames
                prev_run_frames = run_frames
            t_end = time.time()
            self.stop_accelerator()
            fclk = self.fclk_mhz_actual * 1e6
            report = {
                "error": overflow_err or underflow_err or interval == 0 or stalled,
                "stalled": stalled,
                "checksum": checksum,
                "min_latency_cycles": min_latency,
                "latency_cycles": latency,
                "interval_cycles": interval,
                "avg_latency_cycles": avg_latency,
                "avg_interval_cycles": avg_interval,
                "run_cycles": run_cycles,
                "run_frames": run_frames,
                "frequency_mhz": round(self.fclk_mhz_actual),
                "min_latency_ms": round(min_latency / fclk * 1e3, 6),
                "latency_ms": round(latency / fclk * 1e3, 6),
                "avg_latency_ms": round(avg_latency / fclk * 1e3, 6),
                "throughput_fps": round(fclk / interval) if interval != 0 else 0,
                "avg_throughput_fps": round(fclk / avg_interval) if avg_interval != 0 else 0,
                "run_avg_throughput_fps": round(run_frames / (run_cycles / fclk))
                if run_cycles > 0
                else 0,
                "min_pipeline_depth": round(min_latency / interval, 2) if interval != 0 else 0,
                "pipeline_depth": round(latency / interval, 2) if interval != 0 else 0,
                "power_window": power_window(t_start, t_end, run_frames),
            }
            mode_tag = (self.multidnn_mode or "single").lower()
            reportfile = Path(report_dir) / f"report_{mode_tag}.json"
            with reportfile.open("w") as f:
                json.dump(report, f, indent=2)
            return 0

        partial_reconfiguration = self.multidnn_mode == "PartialReconfiguration"
        release_period, deadline = release_settings(kwargs, self.fclk_mhz_actual * 1e6)
        report_name = (
            "report_pr.json" if partial_reconfiguration else "report_selectableweights.json"
        )
        reportfile = Path(report_dir) / report_name
        socket_names, dfx = self._setup_reconfiguration(pr_bitstream_folder, socket_prefix)
        num_variants = self._num_variants(kwargs, dfx)
        calibration = {"skipped": "disabled by checksum_check"}
        if kwargs.get("checksum_check", True):
            calibration = self._calibrate_variant_checksums(
                num_variants=num_variants,
                runtime=kwargs.get("checksum_calibration_runtime", 1.0),
                avg_window_size=avg_window_size,
                variants_identical_ok=kwargs.get("variants_identical_ok", False),
                socket_names=socket_names,
                dfx=dfx,
            )
        report["checksum_calibration"] = calibration
        if kwargs.get("idle_power_runtime", 0) > 0:
            report["idle"] = self._measure_idle(kwargs["idle_power_runtime"])

        # Sweep mux_interval: how many frames each tUSER value is held before the
        # instrumentation wrapper advances to the next one in round-robin order.
        # The dfx_wrapper detects the tUSER change and triggers partial reconfiguration,
        # the sw_wrapper selects the other weight set for the next frame.
        # mux_interval=0 means tUSER stays at 0 (no switching, baseline measurement).
        mux_intervals = kwargs.get("mux_intervals", DEFAULT_MUX_INTERVALS)

        test_results = {}
        report["test"] = test_results
        report["fclk_mhz"] = self.fclk_mhz
        for mux_interval in mux_intervals:
            point = self._measure_point(
                f"mux_interval {mux_interval}",
                instr_runtime=instr_runtime,
                num_measurements=num_measurements,
                avg_window_size=avg_window_size,
                mux_interval=mux_interval,
                socket_names=socket_names,
                dfx=dfx,
                release_period=release_period,
                deadline=deadline,
            )
            run_avg_fps = self._run_avg_fps(point)
            point = {
                "mux_interval": mux_interval,
                # switches of the selected RM per second (F_mux)
                "mux_frequency_hz": round(run_avg_fps / mux_interval, 3)
                if mux_interval > 0
                else 0.0,
                **point,
            }
            # the round robin as a schedule: num_variants entries of mux_interval frames
            if mux_interval == 0:
                equivalent = [(0, 1)]
            elif num_variants:
                equivalent = [(k, mux_interval) for k in range(num_variants)]
            else:
                equivalent = None
            self._check_point(point, calibration, equivalent)
            test_results[mux_interval] = point
            # after every point, so that an aborted sweep keeps the points measured so far
            with reportfile.open("w") as f:
                json.dump(report, f, indent=2)
        del dfx

        if measure_reconfiguration_time and partial_reconfiguration:
            # PCAP test - dry run to buffer bitstreams in RAM
            self.enable_pcap()

            full_bs = []
            full_bs_pattern = re.compile(r"^config_(\d+)\.bit$")
            for entry in sorted(Path(pr_bitstream_folder).iterdir()):
                m = full_bs_pattern.match(entry.name)
                if m:
                    full_bs += [str(entry)]

            for p in full_bs:
                pb = Bitstream(p, None, False)
                pb.download()

            full_configuration_time = []
            for _ in range(num_measurements):
                for p in full_bs:
                    pb = Bitstream(p, None, False)
                    start = time.time()
                    pb.download()
                    end = time.time()
                    full_configuration_time.append(end - start)
            fct = sorted(full_configuration_time)
            fn = len(fct)
            full_configuration_report = {
                "avg": sum(fct) / fn,
                "min": fct[0],
                "q1": fct[fn // 4],
                "q3": fct[(3 * fn) // 4],
                "max": fct[-1],
                "bitfile_sizes_bytes": {Path(p).name: Path(p).stat().st_size for p in full_bs},
            }
            report["full_configuration"] = full_configuration_report

            partial_bs_by_rm = {}
            partial_bs_pattern = re.compile(
                rf"^partial_{re.escape(socket_prefix)}_(\d+)_(\d+)\.bit$"
            )
            for entry in sorted(Path(pr_bitstream_folder).iterdir()):
                m = partial_bs_pattern.match(entry.name)
                if m:
                    socket_id = int(m.group(1))
                    rm_id = int(m.group(2))
                    partial_bs_by_rm.setdefault(rm_id, []).append((socket_id, str(entry)))
            for rm_id in partial_bs_by_rm:
                partial_bs_by_rm[rm_id].sort(key=lambda t: t[0])

            # Dry run
            for _rm_id, sockets in sorted(partial_bs_by_rm.items()):
                for _, path in sockets:
                    pb = Bitstream(path, None, True)
                    pb.download()

            # Measure reconfiguration time for one full id (all sockets for a given RM id)
            partial_configuration_time = []
            for _ in range(num_measurements):
                for _rm_id, sockets in sorted(partial_bs_by_rm.items()):
                    start = time.time()
                    for _, path in sockets:
                        pb = Bitstream(path, None, True)
                        pb.download()
                    end = time.time()
                    partial_configuration_time.append(end - start)
            pct = sorted(partial_configuration_time)
            pn = len(pct)
            partial_configuration_report = {
                "avg": sum(pct) / pn,
                "min": pct[0],
                "q1": pct[pn // 4],
                "q3": pct[(3 * pn) // 4],
                "max": pct[-1],
                "bitfile_sizes_bytes": {
                    Path(path).name: Path(path).stat().st_size
                    for sockets in partial_bs_by_rm.values()
                    for _, path in sockets
                },
            }
            report["partial_configuration"] = partial_configuration_report

        report["fclk_mhz"] = self.fclk_mhz
        with reportfile.open("w") as f:
            json.dump(report, f, indent=2)
        return 0

    def _schedule_search_dirs(self, schedule_dir: str | None) -> list[Path]:
        """Directories that relative schedule file paths are looked up in, in order."""
        bitfile = Path(self.bitfile_name).resolve()
        # deployment package layout: <deploy dir>/bitfile/finn-accel.bit
        dirs = [bitfile.parent.parent, bitfile.parent, Path.cwd()]
        if schedule_dir is not None:
            dirs.insert(0, Path(schedule_dir))
        return dirs

    def experiment_schedule(self, **kwargs: Any) -> int:
        """Replay tUSER schedules of a multi-DNN design, measuring each like a sweep point.

        The instrumentation replays every schedule ``[[variant, frames], ...]`` from its first
        entry, wrapping around, for ``num_measurements`` reads ``instr_runtime`` seconds
        apart. The report ``report_<pr|selectableweights>_schedule.json`` holds one entry per
        schedule with the fields of an ``experiment_ma`` sweep point plus the schedule, the
        frames completed per variant and the number of variant switches.

        A design without per-frame variant selection (co-location, a single DNN) runs every
        model on every frame: each schedule then only sets the release settings of its
        point (``schedule_applied`` false, no switches, no checksum calibration), so that
        one experiment config measures all multi-DNN modes alike. Its report is
        ``report_<parallel|single>_schedule.json``.

        Keyword Args:
            schedules: List of schedules. Each is an inline list ``[[variant, frames], ...]``,
                a JSON string of one, the path of a JSON file holding one (relative paths are
                looked up in ``schedule_dir``, the deployment directory, the bitfile directory
                and the working directory), or ``{"name": ..., "schedule": ...}``; in a dict,
                ``"round_robin": frames`` runs every variant of the design for ``frames``
                frames in turn.
            schedule: A single schedule, used if ``schedules`` is not given.
            schedule_dir: Additional directory for relative schedule file paths.
            instr_runtime: Seconds between two reads of the instrumentation (default 1).
            num_measurements: Reads per schedule (default 10).
            avg_window_size: Sliding averaging window in frames (default 64).
            checksum_check, checksum_calibration_runtime, variants_identical_ok,
            num_variants: Per-variant checksum calibration and check, see
                ``experiment_ma``. With the calibration, every schedule also reports the
                time its frames take at the throughput of their variant alone and the
                switching time that remains.
            idle_power_runtime: Power baseline, see ``experiment_ma``.
            release_period, release_fps, deadline, deadline_ms: Real-time release mode and
                deadline, see ``experiment_ma``, for every schedule unless its dict sets
                its own.
            pr_bitstream_prefix: Name prefix of the PR sockets.
            report_dir: Directory of the report.

        Returns:
            0 on completion; problems are flagged in the report.
        """
        report_dir = kwargs.get("report_dir")
        Path(report_dir).mkdir(parents=True, exist_ok=True)
        # without per-frame variant selection every frame runs every (co-located) model
        selectable = self.multidnn_mode in SWEEP_MODES
        specs = kwargs.get("schedules")
        if specs is None and kwargs.get("schedule") is not None:
            specs = [kwargs["schedule"]]
        if not specs:
            raise ValueError("experiment_schedule needs the 'schedules' or 'schedule' kwarg")
        num_variants = self._num_variants(kwargs, None) if selectable else 1
        schedules = load_schedules(
            specs, self._schedule_search_dirs(kwargs.get("schedule_dir")), num_variants
        )
        for name, schedule, _ in schedules:
            unknown = sorted({v for v, _ in schedule if num_variants and v >= num_variants})
            if unknown and selectable:
                raise ValueError(
                    f"Schedule {name} selects variant(s) {unknown}, the design has "
                    f"{num_variants} variants."
                )
        fclk = self.fclk_mhz_actual * 1e6
        # resolve the release settings before measuring anything
        release = {}
        for name, _, options in schedules:
            # a schedule's own release period or deadline replaces the global one
            settings = {}
            for pair in (("release_period", "release_fps"), ("deadline", "deadline_ms")):
                source = options if any(k in options for k in pair) else kwargs
                settings.update({k: source[k] for k in pair if k in source})
            release[name] = release_settings(settings, fclk)
        pr_bitstream_folder = str(Path(self.bitfile_name).parent / "partial_bitstreams")
        socket_prefix = kwargs.get("pr_bitstream_prefix", "StreamingDataflowPartition")
        instr_runtime = kwargs.get("instr_runtime", 1)
        avg_window_size = kwargs.get("avg_window_size", 64)
        num_measurements = kwargs.get("num_measurements", 10)
        partial_reconfiguration = self.multidnn_mode == "PartialReconfiguration"
        if selectable:
            mode_tag = "pr" if partial_reconfiguration else "selectableweights"
        else:
            mode_tag = (self.multidnn_mode or "single").lower()
        reportfile = Path(report_dir) / f"report_{mode_tag}_schedule.json"

        self.set_current_mode("instr")
        socket_names, dfx = self._setup_reconfiguration(pr_bitstream_folder, socket_prefix)
        calibration = {"skipped": "disabled by checksum_check"}
        if not selectable:
            calibration = {"skipped": "no per-frame variant selection"}
        elif kwargs.get("checksum_check", True):
            num_variants = self._num_variants(kwargs, dfx)
            calibration = self._calibrate_variant_checksums(
                num_variants=num_variants,
                runtime=kwargs.get("checksum_calibration_runtime", 1.0),
                avg_window_size=avg_window_size,
                variants_identical_ok=kwargs.get("variants_identical_ok", False),
                socket_names=socket_names,
                dfx=dfx,
            )

        test_results = {}
        report = {
            "test": test_results,
            "checksum_calibration": calibration,
            "fclk_mhz": self.fclk_mhz,
        }
        if kwargs.get("idle_power_runtime", 0) > 0:
            report["idle"] = self._measure_idle(kwargs["idle_power_runtime"])

        for name, schedule, _ in schedules:
            release_period, deadline = release[name]
            point = self._measure_point(
                f"schedule {name}",
                instr_runtime=instr_runtime,
                num_measurements=num_measurements,
                avg_window_size=avg_window_size,
                schedule=schedule if selectable else None,
                socket_names=socket_names,
                dfx=dfx,
                release_period=release_period,
                deadline=deadline,
            )
            switches, switches_per_period = 0, 0
            if selectable:
                _, switches = schedule_frame_stats(schedule, point["run_frames"])
                switches_per_period = sum(
                    1 for i, (v, _) in enumerate(schedule) if v != schedule[i - 1][0]
                )
            run_time_s = point["run_cycles"] / fclk
            point = {
                "schedule_name": name,
                "schedule": [list(entry) for entry in schedule],
                "schedule_applied": selectable,
                "schedule_period_frames": sum(f for _, f in schedule),
                "schedule_switches_per_period": switches_per_period,
                # no round robin: the schedule selects the variants
                "mux_interval": None,
                # measured variant switches per second (F_mux)
                "mux_frequency_hz": round(switches / run_time_s, 3) if run_time_s > 0 else 0.0,
                **point,
            }
            # adds switches and frames_per_variant
            self._check_point(point, calibration, schedule if selectable else None)
            point.setdefault("switches", switches)
            test_results[name] = point
            # after every point, so that an aborted run keeps the points measured so far
            with reportfile.open("w") as f:
                json.dump(report, f, indent=2)
        del dfx
        with reportfile.open("w") as f:
            json.dump(report, f, indent=2)
        return 0
