# Copyright (C) 2026, Paderborn University
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the C simulation testbench of the instrumentation wrapper.

custom_hls/instrumentation_csim_tb.cpp drives the instrumentation core cycle by cycle
together with a model of the instrumented accelerator and checks the tUSER schedules (round
robin and schedule table), the per-variant frame checksums and the real-time release mode
(release-based latencies, backlog, deadline misses). Like the cppsim of the HLS layers, it is
compiled with g++ against the Vitis HLS headers.
"""

import pytest

import os
import shutil
import subprocess
from pathlib import Path

from finn.transformation.fpgadataflow.instrumentation import instrumentation_template_source
from finn.util.settings import get_settings


@pytest.mark.vivado
@pytest.mark.parametrize(
    "ilen,olen,defines",
    [
        (4, 2, []),
        # single-beat frames: every beat starts and ends a frame
        (1, 1, ["-DLAT=1"]),
        # a slow pipeline that stalls its input on every variant switch
        (3, 5, ["-DLAT=40", "-DSWITCH_STALL=25"]),
    ],
)
def test_instrumentation_csim(ilen: int, olen: int, defines: list[str], tmp_path: Path) -> None:
    """Fill in the template, run the testbench and require its PASS line."""
    hls_path = os.environ.get("XILINX_HLS")
    if hls_path is None or not (Path(hls_path) / "include" / "hls_stream.h").is_file():
        pytest.skip("Vitis HLS headers not found (XILINX_HLS)")
    if shutil.which("g++") is None:
        pytest.skip("g++ not found")
    source = instrumentation_template_source(
        pending=16,
        ilen=ilen,
        olen=olen,
        ko=1,
        avg_n=8,
        ti="ap_uint<8>",
        to="ap_uint<8>",
        num_tuser_values=3,
        sched_max=8,
    )
    (tmp_path / "top_instrumentation_wrapper.cpp").write_text(source)
    testbench = Path(get_settings().finn_custom_hls) / "instrumentation_csim_tb.cpp"
    compile_cmd = [
        "g++",
        "-std=c++14",
        "-O1",
        f"-I{tmp_path}",
        f"-I{hls_path}/include",
        *defines,
        str(testbench),
        "-o",
        str(tmp_path / "tb"),
    ]
    result = subprocess.run(compile_cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    result = subprocess.run([str(tmp_path / "tb")], cwd=tmp_path, capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-4000:]
    assert "FAIL" not in log and "\nPASS" in log, log[-4000:]
