"""Tests for the multi-DNN experiments of the DMA + instrumentation driver.

The overlay is created without a bitstream and talks to a register-level model of the
instrumentation IP, with a simulated clock instead of ``time.sleep``. On a PYNQ board the
real ``pynq`` package is used, elsewhere a minimal stand-in is installed for the duration of
the tests.

Run from the driver directory with: python -m pytest tests
"""

import pytest

import importlib
import json
import sys
import time
import types

GPIO_DATA = 0x0
GPIO2_DATA = 0x8
FCLK_MHZ = 200.0

BASE_REGISTERS = [
    "cfg",
    "seed",
    "avg_n",
    "mux_interval",
    "status",
    "latency",
    "interval",
    "checksum",
    "min_latency",
    "lat_sum_lo",
    "lat_sum_hi",
    "int_sum_lo",
    "int_sum_hi",
    "avg_fill",
    "run_cycles_lo",
    "run_cycles_hi",
    "run_frames",
]
SCHEDULE_REGISTERS = ["sched_len", "sched_waddr", "sched_wdata", "capabilities"]
RELEASE_REGISTERS = [
    "rt_period",
    "rt_deadline",
    "max_latency",
    "rt_backlog",
    "rt_backlog_max",
    "rt_misses",
]
BASE_LATENCY = 5000


def _stub_pynq() -> dict:
    """Minimal pynq replacement: just enough for the overlay modules to import."""

    class Overlay:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("the stub cannot load bitstreams")

    pynq = types.ModuleType("pynq")
    pynq.Overlay = Overlay
    pynq.Bitstream = Overlay
    pynq.allocate = lambda *args, **kwargs: None
    pynq.PL = types.SimpleNamespace(reset=lambda: None)
    ps = types.ModuleType("pynq.ps")
    ps.Clocks = types.SimpleNamespace(fclk0_mhz=100.0)
    pynq.ps = ps
    return {"pynq": pynq, "pynq.ps": ps}


@pytest.fixture
def drv(monkeypatch):
    """The dma_instrumentation module, imported with a stub pynq if necessary."""
    try:
        importlib.import_module("pynq")
        stubbed = False
    except ImportError:
        stubbed = True
        for name, module in _stub_pynq().items():
            monkeypatch.setitem(sys.modules, name, module)
        # import the overlays against the stub (monkeypatch restores earlier imports)
        for name in [n for n in sys.modules if n.startswith("finn_plus_driver.overlays")]:
            monkeypatch.delitem(sys.modules, name)
    yield importlib.import_module("finn_plus_driver.overlays.dma_instrumentation")
    if stubbed:
        for name in [n for n in sys.modules if n.startswith("finn_plus_driver.overlays")]:
            del sys.modules[name]


class Clock:
    """Simulated time, advanced by the patched time.sleep."""

    def __init__(self):
        self.t = 1000.0

    def sleep(self, seconds):
        self.t += seconds

    def time(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "sleep", c.sleep)
    monkeypatch.setattr(time, "time", c.time)
    return c


class FakeInstrumentation:
    """Register model of the instrumentation IP and of the instrumented accelerator.

    Frames complete at ``fps`` per second after a start (cfg[0] rising edge), the variant of
    frame i follows the round robin or the schedule table, and the checksum register holds
    the checksum of the variant of the last completed frame.
    """

    def __init__(self, clock, *, num_variants=2, sched_max=64, legacy=False):
        self.clock = clock
        self.num_variants = num_variants
        self.sched_max = sched_max
        self.names = BASE_REGISTERS + ([] if legacy else SCHEDULE_REGISTERS + RELEASE_REGISTERS)
        self.offsets = {name: 0x10 + 8 * i for i, name in enumerate(self.names)}
        self.by_offset = {off: name for name, off in self.offsets.items()}
        self.regs = dict.fromkeys(self.names, 0)
        self.table = [0] * sched_max
        self.fps = 1000.0
        # pipeline time lost per variant switch
        self.switch_cost_s = 0.0
        self.variant_checksums = {v: 0x100 * (v + 1) + 7 for v in range(num_variants)}
        # frames after which the pipeline stops completing frames (None: never)
        self.stall_after_frames = None
        # starts (points) from which on frames of this variant produce a wrong checksum
        self.corrupt_variant = None
        self.corrupt_from_start = 0
        self.starts = 0
        self.t_start = None
        self.written_words = []
        self.reset()

    # -- accelerator state
    def reset(self):
        self.t_start = None
        self.regs["cfg"] = 0

    def period(self):
        """Frames and variant switches of one period of the current tUSER sequence."""
        sched_len = self.regs.get("sched_len", 0)
        if sched_len:
            words = self.table[: min(sched_len, self.sched_max)]
            variants = [w >> 24 for w in words]
            frames = sum(max(w & 0xFFFFFF, 1) for w in words)
            return frames, sum(1 for i, v in enumerate(variants) if v != variants[i - 1])
        m = self.regs["mux_interval"]
        if m == 0 or self.num_variants == 1:
            return 1, 0
        return m * self.num_variants, self.num_variants

    def frames(self):
        if self.t_start is None:
            return 0
        frames, switches = self.period()
        fps = frames / (frames / self.fps + switches * self.switch_cost_s)
        if self.regs.get("rt_period"):
            # released frames: the offered rate, if the pipeline keeps up
            fps = min(fps, FCLK_MHZ * 1e6 / self.regs["rt_period"])
        n = int(fps * (self.clock.t - self.t_start) + 1e-6)
        if self.stall_after_frames is not None:
            n = min(n, self.stall_after_frames)
        return n

    def variant_of(self, frame):
        sched_len = self.regs.get("sched_len", 0)
        if sched_len:
            words = self.table[: min(sched_len, self.sched_max)]
            period = sum(max(w & 0xFFFFFF, 1) for w in words)
            pos = frame % period
            for w in words:
                pos -= max(w & 0xFFFFFF, 1)
                if pos < 0:
                    return w >> 24
        m = self.regs["mux_interval"]
        return (frame // m) % self.num_variants if m > 0 else 0

    # -- AXI-lite
    def read(self, offset):
        name = self.by_offset[offset]
        n = self.frames()
        cycles = int((self.clock.t - self.t_start) * FCLK_MHZ * 1e6) if self.t_start else 0
        if name == "run_frames":
            return n
        if name == "run_cycles_lo":
            return cycles & 0xFFFFFFFF
        if name == "run_cycles_hi":
            return cycles >> 32
        if name == "checksum":
            if n == 0:
                return 0
            v = self.variant_of(n - 1)
            c = self.variant_checksums[v]
            if v == self.corrupt_variant and self.starts > self.corrupt_from_start:
                c = 0xBAD000 + v
            return (((n - 1) & 0xFF) << 24) | c
        if name == "interval":
            return int(FCLK_MHZ * 1e6 / self.fps) if n else 0
        if name in ("latency", "min_latency"):
            return BASE_LATENCY if n else 0
        # in release mode a switch delays the frames released meanwhile
        _, switches = self.period()
        stall_cycles = int(self.switch_cost_s * FCLK_MHZ * 1e6) if switches else 0
        if name == "max_latency":
            return BASE_LATENCY + stall_cycles if n else 0
        if name in ("rt_backlog", "rt_backlog_max"):
            period = self.regs["rt_period"]
            return -(-stall_cycles // period) if period and name == "rt_backlog_max" else 0
        if name == "rt_misses":
            deadline = self.regs["rt_deadline"]
            late = deadline and BASE_LATENCY + stall_cycles > deadline
            return n * switches // self.period()[0] if late else 0
        if name == "capabilities":
            return (3 << 24) | (self.sched_max << 8) | self.num_variants
        return self.regs[name]

    def write(self, offset, value):
        name = self.by_offset[offset]
        if name == "sched_wdata":
            assert not self.regs["sched_waddr"] >> 31, "schedule data changed while writing"
        if name == "sched_waddr" and value >> 31:
            index = value & 0x7FFFFFFF
            if index < self.sched_max:
                self.table[index] = self.regs["sched_wdata"]
                self.written_words.append((index, self.regs["sched_wdata"]))
        if name == "cfg" and value & 1 and not self.regs["cfg"] & 1:
            self.t_start = self.clock.t
            self.starts += 1
        if name == "cfg" and not value & 1:
            # stopped: frames in flight complete, no new ones
            self.stopped_frames = self.frames()
        self.regs[name] = value


class FakeGpio:
    def __init__(self, hw):
        self.hw = hw
        self.mode = 0

    def write(self, offset, value):
        if offset == GPIO_DATA:
            self.hw.reset()
        elif offset == GPIO2_DATA:
            self.mode = value

    def read(self, offset):
        assert offset == GPIO2_DATA
        return self.mode


def make_overlay(drv, hw, tmp_path, multidnn_mode="SelectableWeights"):
    cls = drv.FINNDMAInstrumentationOverlay
    inst = cls.__new__(cls)
    inst.ip_dict = {
        "instrumentation_wrap_0": {
            "registers": {n: {"address_offset": o} for n, o in hw.offsets.items()}
        },
        "axi_gpio_0": {
            "registers": {
                "GPIO_DATA": {"address_offset": GPIO_DATA},
                "GPIO2_DATA": {"address_offset": GPIO2_DATA},
            }
        },
    }
    inst.instrumentation_wrap_0 = hw
    inst.axi_gpio_0 = FakeGpio(hw)
    inst.fclk_mhz_actual = FCLK_MHZ
    inst.fclk_mhz = FCLK_MHZ
    inst.seed = 1
    inst.multidnn_mode = multidnn_mode
    bitfile = tmp_path / "deploy" / "bitfile" / "finn-accel.bit"
    bitfile.parent.mkdir(parents=True)
    inst.bitfile_name = str(bitfile)
    return inst


# -- schedule encoding


def test_encode_schedule_splits_long_entries(drv):
    from finn_plus_driver.overlays.instrumentation import SCHEDULE_MAX_FRAMES, encode_schedule

    words = encode_schedule([[1, 3], (0, SCHEDULE_MAX_FRAMES + 5)])
    assert words == [(1 << 24) | 3, SCHEDULE_MAX_FRAMES, 5]


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[256, 1]], [[-1, 1]], [[0, 1, 2]]])
def test_invalid_schedules_are_rejected(drv, bad):
    from finn_plus_driver.overlays.instrumentation import encode_schedule

    with pytest.raises(ValueError):
        encode_schedule(bad)


@pytest.mark.parametrize(
    "schedule",
    [[(0, 1)], [(0, 3), (1, 2)], [(1, 2), (1, 1), (0, 4), (2, 1)], [(0, 1), (0, 5)], [(2, 7)]],
)
@pytest.mark.parametrize("num_frames", [0, 1, 2, 5, 6, 7, 13, 100])
def test_schedule_frame_stats_matches_replay(drv, schedule, num_frames):
    seq = []
    while len(seq) < num_frames:
        for v, n in schedule:
            seq += [v] * n
    seq = seq[:num_frames]
    counts, switches = drv.schedule_frame_stats(schedule, num_frames)
    expected = {v: seq.count(v) for v, _ in schedule}
    assert counts == expected
    assert switches == sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def test_program_schedule_writes_the_table(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    assert ov.program_schedule([(1, 10), (0, 2)]) == 2
    assert hw.table[:2] == [(1 << 24) | 10, 2]
    assert hw.regs["sched_len"] == 2 and hw.regs["sched_waddr"] == 0
    ov.program_schedule(None)
    assert hw.regs["sched_len"] == 0


def test_schedule_must_fit_the_table(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, sched_max=4)
    ov = make_overlay(drv, hw, tmp_path)
    with pytest.raises(ValueError):
        ov.program_schedule([(i % 2, 1) for i in range(5)])


def test_load_schedules_resolves_files_and_names(drv, tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([[0, 5], [1, 5]]))
    (tmp_path / "b.json").write_text(json.dumps({"name": "dwell", "schedule": [[1, 2]]}))
    specs = [
        "a.json",
        "b.json",
        [[0, 1]],
        {"name": "dwell", "schedule": "[[1, 3]]", "release_fps": 1000, "comment": "x"},
        "[[0, 2], [1, 2]]",
    ]
    loaded = drv.load_schedules(specs, [tmp_path / "missing", tmp_path])
    assert [name for name, _, _ in loaded] == [
        "a",
        "dwell",
        "schedule_2",
        "dwell_2",
        "schedule_4",
    ]
    assert loaded[0][1] == [(0, 5), (1, 5)]
    assert loaded[3][1] == [(1, 3)]
    assert loaded[3][2] == {"release_fps": 1000}
    assert loaded[0][2] == {}
    with pytest.raises(FileNotFoundError):
        drv.load_schedules(["nope.json"], [tmp_path])


# -- experiments


def _read_report(tmp_path, name):
    return json.loads((tmp_path / "report" / name).read_text())


def test_sweep_reports_every_point(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 100, 1],
        instr_runtime=1,
        num_measurements=3,
    )
    report = _read_report(tmp_path, "report_selectableweights.json")
    calibration = report["checksum_calibration"]
    assert calibration["variant_checksums"] == {"0": 0x107, "1": 0x207}
    assert not calibration["error"] and not calibration["variants_identical"]
    assert calibration["points"]["1"]["observed_checksums"] == [0x207]
    points = report["test"]
    assert list(points) == ["0", "100", "1"]
    for point in points.values():
        assert not point["error"] and not point["stalled"]
        assert not point["checksum_mismatch"]
        assert point["run_frames"] == 3000
    assert points["0"]["observed_checksums"] == [hw.variant_checksums[0]]
    assert points["0"]["variants_seen"] == [0]
    assert points["0"]["frames_per_variant"] == {"0": 3000}
    assert points["100"]["frames_per_variant"] == {"0": 1500, "1": 1500}
    assert points["100"]["switches"] == 29
    assert points["100"]["mux_frequency_hz"] == pytest.approx(10.0)
    # the sweep leaves the schedule table unused
    assert hw.regs["sched_len"] == 0


def test_stalled_point_is_flagged(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    hw.stall_after_frames = 1500
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"), mux_intervals=[1], instr_runtime=1, num_measurements=3
    )
    point = _read_report(tmp_path, "report_selectableweights.json")["test"]["1"]
    assert point["stalled"] and point["error"]


def test_schedule_experiment(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    (tmp_path / "deploy" / "band_scan.json").write_text(json.dumps([[0, 300], [1, 700]]))
    ov.experiment_schedule(
        report_dir=str(tmp_path / "report"),
        schedules=["band_scan.json", {"name": "fixed_1", "schedule": [[1, 1]]}],
        instr_runtime=1,
        num_measurements=2,
    )
    points = _read_report(tmp_path, "report_selectableweights_schedule.json")["test"]
    scan = points["band_scan"]
    assert scan["run_frames"] == 2000 and not scan["error"]
    assert scan["frames_per_variant"] == {"0": 600, "1": 1400}
    assert scan["switches"] == 3 and scan["schedule_switches_per_period"] == 2
    assert scan["mux_frequency_hz"] == pytest.approx(1.5)
    assert scan["schedule"] == [[0, 300], [1, 700]]
    fixed = points["fixed_1"]
    assert fixed["frames_per_variant"] == {"1": 2000} and fixed["switches"] == 0
    assert fixed["observed_checksums"] == [hw.variant_checksums[1]]


def test_switch_time_is_estimated(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    hw.switch_cost_s = 0.002
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 50],
        instr_runtime=1,
        num_measurements=4,
    )
    points = _read_report(tmp_path, "report_selectableweights.json")["test"]
    assert points["0"]["estimated_switching_time_s"] == pytest.approx(0.0, abs=2e-3)
    assert points["0"]["estimated_time_per_switch_ms"] is None
    # 4 s at 100 frames + 2 switches per 0.104 s
    assert points["50"]["switches"] > 70
    assert points["50"]["estimated_time_per_switch_ms"] == pytest.approx(2.0, rel=0.05)


def test_checksum_mismatch_is_flagged(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    # wrong outputs of variant 1 after the two calibration runs
    hw.corrupt_variant = 1
    hw.corrupt_from_start = 2
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_schedule(
        report_dir=str(tmp_path / "report"),
        # reads after 500, 1000 and 1500 frames see variants 0, 1 and 0
        schedules=[[[0, 1]], [[1, 1]], [[0, 700], [1, 300]]],
        instr_runtime=0.5,
        num_measurements=3,
    )
    report = _read_report(tmp_path, "report_selectableweights_schedule.json")
    assert not report["checksum_calibration"]["error"]
    points = report["test"]
    assert not points["schedule_0"]["checksum_mismatch"] and not points["schedule_0"]["error"]
    assert points["schedule_1"]["checksum_mismatch"] and points["schedule_1"]["error"]
    assert points["schedule_1"]["unknown_checksums"] == [0xBAD001]
    assert points["schedule_2"]["checksum_mismatch"]
    assert points["schedule_2"]["variants_seen"] == [0]


@pytest.mark.parametrize("identical_ok", [False, True])
def test_identical_variants(drv, clock, tmp_path, identical_ok):
    hw = FakeInstrumentation(clock)
    hw.variant_checksums = {0: 0x4242, 1: 0x4242}
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[1],
        instr_runtime=1,
        num_measurements=2,
        variants_identical_ok=identical_ok,
    )
    report = _read_report(tmp_path, "report_selectableweights.json")
    calibration = report["checksum_calibration"]
    assert calibration["variants_identical"]
    assert calibration["error"] is not identical_ok
    # identical variants still match their (common) checksum
    assert not report["test"]["1"]["checksum_mismatch"]


def test_unstable_calibration_is_an_error(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    hw.stall_after_frames = 0
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"), mux_intervals=[0], instr_runtime=1, num_measurements=2
    )
    calibration = _read_report(tmp_path, "report_selectableweights.json")["checksum_calibration"]
    # no frames at all: no checksum to record
    assert calibration["error"] and calibration["variant_checksums"] == {"0": None, "1": None}


def test_partial_reconfiguration_reloads_rm0(drv, clock, tmp_path, monkeypatch):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode="PartialReconfiguration")
    loads = []

    class FakeDFX:
        max_num_rm = 2

        def load_rm(self, rm_id, vsm):
            loads.append((rm_id, vsm, hw.starts))
            return False

    monkeypatch.setattr(
        type(ov), "_setup_reconfiguration", lambda self, folder, prefix: (["sock_1"], FakeDFX())
    )
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 10],
        instr_runtime=1,
        num_measurements=2,
    )
    report = _read_report(tmp_path, "report_pr.json")
    assert set(report["test"]) == {"0", "10"}
    # RM 0 before each of the two calibration runs and the two sweep points
    assert loads == [(0, "sock_1", 0), (0, "sock_1", 1), (0, "sock_1", 2), (0, "sock_1", 3)]


def test_schedule_variant_out_of_range(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, num_variants=2)
    ov = make_overlay(drv, hw, tmp_path)
    with pytest.raises(ValueError):
        ov.experiment_schedule(report_dir=str(tmp_path / "report"), schedule=[[2, 1]])


def test_release_settings(drv):
    fclk = 200e6
    assert drv.release_settings({}, fclk) == (0, 0)
    assert drv.release_settings({"release_fps": 1000, "deadline_ms": 5}, fclk) == (200000, 10**6)
    assert drv.release_settings({"release_period": 123, "deadline": 7}, fclk) == (123, 7)
    for bad in (
        {"release_fps": 1, "release_period": 2},
        {"release_fps": 0},
        {"release_fps": 1e9},
        {"deadline": -1},
    ):
        with pytest.raises(ValueError):
            drv.release_settings(bad, fclk)


def test_sweep_with_released_frames(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    hw.switch_cost_s = 0.002
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 100],
        instr_runtime=1,
        num_measurements=2,
        release_fps=500,
        deadline_ms=1,
    )
    report = _read_report(tmp_path, "report_selectableweights.json")
    # the calibration runs free
    calibration_point = report["checksum_calibration"]["points"]["0"]
    assert calibration_point["release_period_cycles"] == 0
    assert calibration_point["run_frames"] == 1000
    for mux, point in report["test"].items():
        assert point["latency_reference"] == "release"
        assert point["release_period_cycles"] == 400000 and point["release_fps"] == 500
        assert point["deadline_cycles"] == 200000 and point["deadline_ms"] == 1
        assert point["run_frames"] == 1000
        # no switching-time estimate: the input idles between released frames
        assert "estimated_switching_time_s" not in point
    fixed, switching = report["test"]["0"], report["test"]["100"]
    assert fixed["max_latency_cycles"] == 5000 and fixed["deadline_misses"] == 0
    assert fixed["release_backlog_max_frames"] == 0
    assert switching["max_latency_cycles"] == 5000 + 400000
    assert switching["release_backlog_max_frames"] == 1
    assert switching["deadline_misses"] == 10 and switching["deadline_miss_rate"] == 0.01
    # the instrumentation is configured for free-running input again afterwards
    ov.start_accelerator()
    assert hw.regs["rt_period"] == 0 and hw.regs["rt_deadline"] == 0


def test_schedule_with_own_release_settings(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_schedule(
        report_dir=str(tmp_path / "report"),
        schedules=[
            {"name": "band_scan", "schedule": [[0, 20], [1, 20]], "release_fps": 400},
            {"name": "free", "schedule": [[0, 1]], "deadline_ms": 2},
        ],
        deadline_ms=1,
        instr_runtime=1,
        num_measurements=2,
    )
    points = _read_report(tmp_path, "report_selectableweights_schedule.json")["test"]
    scan, free = points["band_scan"], points["free"]
    assert scan["release_period_cycles"] == 500000 and scan["deadline_ms"] == 1
    assert scan["run_frames"] == 800 and scan["frames_per_variant"] == {"0": 400, "1": 400}
    assert free["release_period_cycles"] == 0 and free["release_fps"] is None
    assert free["latency_reference"] == "start" and free["deadline_ms"] == 2
    assert free["run_frames"] == 2000


def test_legacy_bitstream(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, legacy=True)
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 2],
        instr_runtime=1,
        num_measurements=2,
    )
    report = _read_report(tmp_path, "report_selectableweights.json")
    assert "skipped" in report["checksum_calibration"]
    points = report["test"]
    assert not points["2"]["error"] and "checksum_mismatch" not in points["2"]
    assert "max_latency_cycles" not in points["2"]
    with pytest.raises(RuntimeError):
        ov.program_schedule([(0, 1)])
    with pytest.raises(RuntimeError):
        ov.program_release(1000, None)
    ov.program_release(None, 0)


# -- power per point


def test_window_power():
    from finn_plus_driver.power_windows import window_power

    samples = [
        {"timestamp": t, "0V85_power": 2.0 + t, "3V3_power": 1.0, "total_power": 3.0 + t}
        for t in range(10)
    ]
    samples.append({"timestamp": float("nan"), "total_power": 100.0})
    result = window_power({"t_start": 2.5, "t_end": 5.0, "frames": 500}, samples)
    assert result["power_samples"] == 3
    assert result["avg_power_w"] == pytest.approx(7.0)
    assert result["avg_rail_power_w"] == {"0V85": pytest.approx(6.0), "3V3": 1.0}
    assert result["energy_per_frame_j"] == pytest.approx(7.0 * 2.5 / 500)
    empty = window_power({"t_start": 20, "t_end": 30, "frames": 0}, samples)
    assert empty["power_samples"] == 0
    assert empty["avg_power_w"] is None and empty["energy_per_frame_j"] is None


def test_power_is_added_to_every_point(drv, clock, tmp_path):
    from finn_plus_driver.power_windows import annotate_power_window_reports

    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    t0 = clock.t
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 10],
        instr_runtime=1,
        num_measurements=5,
        idle_power_runtime=3,
    )
    # the experiment manager samples the board once per second meanwhile: 5 W while idle,
    # 8 W with the accelerator running
    report = _read_report(tmp_path, "report_selectableweights.json")
    points = [*report["test"].values(), *report["checksum_calibration"]["points"].values()]
    windows = [(p["power_window"]["t_start"], p["power_window"]["t_end"]) for p in points]
    samples = []
    # off the window boundaries: with the simulated clock a point starts at the very
    # instant the one before ends
    t = t0 + 0.25
    while t < clock.t:
        busy = any(a <= t <= b for a, b in windows)
        samples.append({"timestamp": t, "0V85_power": 6.0 if busy else 3.0, "3V3_power": 2.0})
        samples[-1]["total_power"] = samples[-1]["0V85_power"] + 2.0
        t += 0.5
    changed = annotate_power_window_reports(tmp_path / "report", samples)
    assert [p.name for p in changed] == ["report_selectableweights.json"]
    report = _read_report(tmp_path, "report_selectableweights.json")
    assert report["idle"]["avg_power_w"] == pytest.approx(5.0)
    assert report["idle"]["energy_per_frame_j"] is None
    for point in report["test"].values():
        window = point["power_window"]
        assert window["t_end"] - window["t_start"] == pytest.approx(5.0)
        assert window["frames"] == point["run_frames"] == 5000
        assert point["power_samples"] == 10
        assert point["avg_power_w"] == pytest.approx(8.0)
        assert point["avg_rail_power_w"]["0V85"] == pytest.approx(6.0)
        assert point["energy_per_frame_j"] == pytest.approx(8.0 * 5.0 / 5000)
    # calibration points carry a window as well
    for point in report["checksum_calibration"]["points"].values():
        assert point["avg_power_w"] == pytest.approx(8.0)


# -- variant selection on the DMA path


class FakeDFX:
    """DFX Controller stand-in that tracks the RM loaded by the software trigger."""

    max_num_rm = 2

    def __init__(self, *args, **kwargs):
        self.loaded = 0
        self.loads = []

    def load_rm(self, rm_id, vsm):
        changed = rm_id != self.loaded
        self.loaded = rm_id
        self.loads.append((rm_id, vsm))
        return changed


def test_validate_variants_loads_each_rm(drv, clock, tmp_path, monkeypatch):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode="PartialReconfiguration")
    dfx = FakeDFX()
    monkeypatch.setattr(
        type(ov), "_setup_reconfiguration", lambda self, folder, prefix: (["sock_1"], dfx)
    )
    seen = []

    def fake_validate(self, *args, **kwargs):
        # the DMA path must be selected and the RM of the variant loaded
        seen.append((self.get_current_mode(), dfx.loaded, kwargs.get("validation_dataset")))
        report = {"top-1_accuracy": 50.0 + 10 * dfx.loaded}
        (tmp_path / kwargs["report_dir"] / "report_dma_validate.json").write_text(
            json.dumps(report)
        )

    monkeypatch.setattr(drv.FINNDMAOverlay, "validate", fake_validate)
    ov.axi_gpio_0.mode = 1  # left in instrumentation mode by an experiment
    ov.validate_variants(report_dir=str(tmp_path / "report"), validation_dataset="radioml")
    report = _read_report(tmp_path, "report_dma_validate_variants.json")
    assert report["variants"] == {"0": {"top-1_accuracy": 50.0}, "1": {"top-1_accuracy": 60.0}}
    assert seen == [("dma", 0, "radioml"), ("dma", 1, "radioml")]
    assert (tmp_path / "report" / "variant_1" / "report_dma_validate.json").is_file()
    assert dfx.loads == [(0, "sock_1"), (1, "sock_1")]
    with pytest.raises(ValueError):
        ov.set_variant(2)


def test_selectable_weights_cannot_switch_on_the_dma_path(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    ov.set_variant(0)
    with pytest.raises(RuntimeError):
        ov.set_variant(1)


def test_dfx_controller_is_set_up_once(drv, clock, tmp_path, monkeypatch):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode="PartialReconfiguration")
    folder = tmp_path / "deploy" / "bitfile" / "partial_bitstreams"
    folder.mkdir()
    for socket in (3, 1):
        for rm in (0, 1):
            (folder / f"partial_StreamingDataflowPartition_{socket}_{rm}_icap.bin").touch()
    created = []

    class CountingDFX(FakeDFX):
        def __init__(self, inst, sockets, bitstream_folder):
            super().__init__()
            created.append(sockets)

    monkeypatch.setattr(drv.FINNDMAInstrumentationOverlay, "DFXController", CountingDFX)
    ov.enable_icap = lambda: None
    ov.dfx_controller_0 = object()
    first = ov._setup_reconfiguration(str(folder), "StreamingDataflowPartition")
    again = ov._setup_reconfiguration(str(folder), "StreamingDataflowPartition")
    assert first == again and first[1] is again[1]
    assert created == [["StreamingDataflowPartition_1", "StreamingDataflowPartition_3"]]


def test_aborted_sweep_keeps_the_points_so_far(drv, clock, tmp_path, monkeypatch):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode="PartialReconfiguration")

    class FailingDFX(FakeDFX):
        def load_rm(self, rm_id, vsm):
            # two calibration runs and one sweep point, then the controller fails
            if len(self.loads) == 3:
                raise RuntimeError("Loading RM 0 failed")
            return super().load_rm(rm_id, vsm)

    dfx = FailingDFX()
    monkeypatch.setattr(
        type(ov), "_setup_reconfiguration", lambda self, folder, prefix: (["sock_1"], dfx)
    )
    with pytest.raises(RuntimeError):
        ov.experiment_ma(
            report_dir=str(tmp_path / "report"),
            mux_intervals=[0, 10],
            instr_runtime=1,
            num_measurements=2,
        )
    report = _read_report(tmp_path, "report_pr.json")
    assert list(report["test"]) == ["0"] and "checksum_calibration" in report


@pytest.mark.parametrize("experiment", ["experiment_ma", "experiment_schedule"])
def test_invalid_release_settings_fail_before_measuring(drv, clock, tmp_path, experiment):
    hw = FakeInstrumentation(clock)
    ov = make_overlay(drv, hw, tmp_path)
    with pytest.raises(ValueError):
        getattr(ov, experiment)(
            report_dir=str(tmp_path / "report"),
            schedules=[[[0, 1]], {"schedule": [[1, 1]], "release_fps": 0}],
            mux_intervals=[0],
            release_fps=-1 if experiment == "experiment_ma" else None,
        )
    assert hw.starts == 0


# -- round-robin schedules, co-location, the band-scanning experiment config


def test_round_robin_schedules(drv, tmp_path):
    loaded = drv.load_schedules(
        [{"name": "scan", "round_robin": 3, "release_fps": 100}, [[1, 2]]],
        [tmp_path],
        num_variants=4,
    )
    assert loaded[0] == ("scan", [(0, 3), (1, 3), (2, 3), (3, 3)], {"release_fps": 100})
    assert loaded[1][1] == [(1, 2)]
    with pytest.raises(ValueError):
        drv.load_schedules([{"round_robin": 3}], [tmp_path])
    with pytest.raises(ValueError):
        drv.load_schedules([{"round_robin": 3, "schedule": [[0, 1]]}], [tmp_path], 2)


def test_schedule_experiment_round_robin(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, num_variants=4)
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_schedule(
        report_dir=str(tmp_path / "report"),
        schedules=[{"name": "scan", "round_robin": 50}],
        instr_runtime=1,
        num_measurements=2,
    )
    report = _read_report(tmp_path, "report_selectableweights_schedule.json")
    assert set(report["checksum_calibration"]["variant_checksums"]) == {"0", "1", "2", "3"}
    scan = report["test"]["scan"]
    assert scan["schedule"] == [[0, 50], [1, 50], [2, 50], [3, 50]]
    assert scan["schedule_applied"] and scan["schedule_switches_per_period"] == 4
    assert scan["frames_per_variant"] == {"0": 500, "1": 500, "2": 500, "3": 500}
    # both reads (after 1000 and 2000 frames) see the last variant of a period
    assert scan["variants_seen"] == [3] and not scan["checksum_mismatch"]


def test_schedule_experiment_on_colocation(drv, clock, tmp_path):
    # co-location: no tUSER selection, no schedule table
    hw = FakeInstrumentation(clock, num_variants=1, sched_max=0)
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode="Parallel")
    ov.experiment_schedule(
        report_dir=str(tmp_path / "report"),
        schedules=[
            {"name": "free", "schedule": [[0, 1]]},
            {"name": "scan", "round_robin": 20, "release_fps": 500, "deadline_ms": 1},
            # variant indices of another design do not matter here
            {"name": "explicit", "schedule": [[0, 5], [3, 5]]},
        ],
        instr_runtime=1,
        num_measurements=2,
    )
    report = _read_report(tmp_path, "report_parallel_schedule.json")
    assert "skipped" in report["checksum_calibration"]
    free, scan, explicit = (report["test"][k] for k in ("free", "scan", "explicit"))
    assert hw.regs["sched_len"] == 0 and hw.written_words == []
    for point in (free, scan, explicit):
        assert not point["schedule_applied"] and point["switches"] == 0
        assert not point["error"]
    assert free["run_frames"] == 2000 and free["release_period_cycles"] == 0
    assert scan["run_frames"] == 1000 and scan["release_fps"] == 500
    assert scan["deadline_misses"] == 0 and scan["schedule"] == [[0, 20]]


@pytest.mark.parametrize(
    ("multidnn_mode", "num_variants"),
    [
        ("SelectableWeights", 4),
        ("SelectableWeights", 8),
        ("PartialReconfiguration", 8),
        ("Parallel", 1),
    ],
)
def test_bandscan_experiment_config(drv, clock, tmp_path, monkeypatch, multidnn_mode, num_variants):
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "ci" / "experiments" / "multi_dnn_bandscan.json"
    if not path.is_file():
        pytest.skip("not in a finn-plus checkout")
    config = json.loads(path.read_text())
    hw = FakeInstrumentation(
        clock, num_variants=num_variants, sched_max=0 if num_variants == 1 else 64
    )
    hw.fps = 48828.0
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode=multidnn_mode)
    if multidnn_mode == "PartialReconfiguration":
        dfx = FakeDFX()
        dfx.max_num_rm = num_variants
        monkeypatch.setattr(
            type(ov), "_setup_reconfiguration", lambda self, folder, prefix: (["sock_1"], dfx)
        )
    (function,) = config["experiments"][0]["functions"]
    assert function["function_name"] == "experiment_schedule"
    getattr(ov, function["function_name"])(**function["kwargs"], report_dir=str(tmp_path / "r"))
    tag = {"SelectableWeights": "selectableweights", "PartialReconfiguration": "pr"}
    report_name = f"report_{tag.get(multidnn_mode, 'parallel')}_schedule.json"
    report = json.loads((tmp_path / "r" / report_name).read_text())
    points = report["test"]
    assert "idle" in report and len(points) == 9
    for name, point in points.items():
        assert not point["error"], name
        if name.startswith("scan_dwell_"):
            dwell_ms = int(name[len("scan_dwell_") : -2])
            assert point["release_fps"] == 2000
            assert point["deadline_ms"] == 2 * dwell_ms + 10
            if num_variants > 1:
                assert point["schedule"] == [[v, 2 * dwell_ms] for v in range(num_variants)]
    assert points["free_fixed_0"]["release_period_cycles"] == 0
    assert points["free_scan_20"]["release_period_cycles"] == 0


@pytest.mark.parametrize(
    ("multidnn_mode", "num_variants"),
    [("SelectableWeights", 3), ("PartialReconfiguration", 3), ("Parallel", 1)],
)
def test_snr_experiment_config(drv, clock, tmp_path, monkeypatch, multidnn_mode, num_variants):
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "ci" / "experiments" / "multi_dnn_snr.json"
    if not path.is_file():
        pytest.skip("not in a finn-plus checkout")
    config = json.loads(path.read_text())
    hw = FakeInstrumentation(
        clock, num_variants=num_variants, sched_max=0 if num_variants == 1 else 64
    )
    hw.fps = 48828.0
    ov = make_overlay(drv, hw, tmp_path, multidnn_mode=multidnn_mode)
    if multidnn_mode == "PartialReconfiguration":
        dfx = FakeDFX()
        dfx.max_num_rm = num_variants
        monkeypatch.setattr(
            type(ov), "_setup_reconfiguration", lambda self, folder, prefix: (["sock_1"], dfx)
        )
    (function,) = config["experiments"][0]["functions"]
    assert function["function_name"] == "experiment_schedule"
    getattr(ov, function["function_name"])(**function["kwargs"], report_dir=str(tmp_path / "r"))
    tag = {"SelectableWeights": "selectableweights", "PartialReconfiguration": "pr"}
    report_name = f"report_{tag.get(multidnn_mode, 'parallel')}_schedule.json"
    report = json.loads((tmp_path / "r" / report_name).read_text())
    points = report["test"]
    assert "idle" in report and len(points) == 9
    for name, point in points.items():
        assert not point["error"], name
        if name.endswith(("_true", "_est")):
            assert point["release_period_cycles"] == 204800
            assert point["deadline_ms"] == 20
            if num_variants > 1:
                assert len(point["schedule"]) == 64
    assert points["free_fixed_0"]["release_period_cycles"] == 0
