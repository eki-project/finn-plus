# Copyright (c) 2026, Paderborn University
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the MVAU microbenchmark configuration validation (pure python)."""

import pytest

from finn.benchmarking.dut.mvau import bench_mvau

pytestmark = pytest.mark.qor


def _params(**overrides: object) -> dict:
    """Fully unrolled 64x64 HLS MVAU as in microbenchmark_da_baseline (pipeline 165233 run 39)."""
    params = {
        "dut": "mvau",
        "idt": "UINT4",
        "wdt": "BIPOLAR",
        "act": None,
        "sparsity_type": "none",
        "sparsity_amount": 0,
        "nhw": [1, 8, 8],
        "mw": 64,
        "mh": 64,
        "sf": 1,
        "nf": 1,
        "m": 1,
        "mem_mode": "internal_decoupled",
        "ram_style": "distributed",
        "ram_style_thr": "distributed",
        "backend": "hls",
        "dut_duplication": 1,
        "instrumentation_no_dma": True,
        "generate_outputs": ["estimate_reports", "stitched_ip", "out_of_context_synth"],
    }
    params.update(overrides)
    return params


def test_bipolar_weights_count_two_bits_outside_xnor_mode():
    # minimize_weight_bit_width turns +-1 weights into INT2: 64 x 64 x 2 = 8192 bits
    assert "weight stream too wide" in bench_mvau.validate(_params())
    # embedded weights are not streamed
    assert bench_mvau.validate(_params(mem_mode="internal_embedded")) is None
    # half the tile fits
    assert bench_mvau.validate(_params(mh=32)) is None


def test_bipolar_weights_count_one_bit_in_xnor_mode():
    # XNOR mode exports the weights as BINARY: 64 x 64 x 1 = 4096 bits
    assert bench_mvau.validate(_params(idt="BIPOLAR")) is None
