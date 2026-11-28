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
        self.names = BASE_REGISTERS + ([] if legacy else SCHEDULE_REGISTERS)
        self.offsets = {name: 0x10 + 8 * i for i, name in enumerate(self.names)}
        self.by_offset = {off: name for name, off in self.offsets.items()}
        self.regs = dict.fromkeys(self.names, 0)
        self.table = [0] * sched_max
        self.fps = 1000.0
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

    def frames(self):
        if self.t_start is None:
            return 0
        n = int(self.fps * (self.clock.t - self.t_start))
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
            return 5000 if n else 0
        if name == "capabilities":
            return (1 << 24) | (self.sched_max << 8) | self.num_variants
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
        {"name": "dwell", "schedule": "[[1, 3]]"},
        "[[0, 2], [1, 2]]",
    ]
    loaded = drv.load_schedules(specs, [tmp_path / "missing", tmp_path])
    assert [name for name, _ in loaded] == ["a", "dwell", "schedule_2", "dwell_2", "schedule_4"]
    assert loaded[0][1] == [(0, 5), (1, 5)]
    assert loaded[3][1] == [(1, 3)]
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
    points = report["test"]
    assert list(points) == ["0", "100", "1"]
    for point in points.values():
        assert not point["error"] and not point["stalled"]
        assert point["run_frames"] == 3000
    assert points["0"]["observed_checksums"] == [hw.variant_checksums[0]]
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


def test_schedule_variant_out_of_range(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, num_variants=2)
    ov = make_overlay(drv, hw, tmp_path)
    with pytest.raises(ValueError):
        ov.experiment_schedule(report_dir=str(tmp_path / "report"), schedule=[[2, 1]])


def test_legacy_bitstream(drv, clock, tmp_path):
    hw = FakeInstrumentation(clock, legacy=True)
    ov = make_overlay(drv, hw, tmp_path)
    ov.experiment_ma(
        report_dir=str(tmp_path / "report"),
        mux_intervals=[0, 2],
        instr_runtime=1,
        num_measurements=2,
    )
    points = _read_report(tmp_path, "report_selectableweights.json")["test"]
    assert not points["2"]["error"]
    with pytest.raises(RuntimeError):
        ov.program_schedule([(0, 1)])
