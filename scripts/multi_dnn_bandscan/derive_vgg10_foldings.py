#!/usr/bin/env python3
"""Derive lower-parallelism VGG-10 RadioML foldings from the quarter-parallelism configs.

The use-case experiments need far less throughput than the quarter folding gives (48.8 k
frames/s at 200 MHz against 2000 for band scanning and 977 for the SNR controller at
1 MS/s). This script folds every MVAU to at most ``target`` cycles per frame with the
smallest SIMD * PE, and sets the neighbours to match so that no width converters are
needed: the sliding window (and its padding) streams SIMD channels per cycle, or the
whole window (parallel_window) if the MVAU takes all k * C inputs at once; thresholds use
the MVAU's PE, pooling (and its window generator) the smallest PE that keeps it within
the target. All other attributes come from the quarter configs:

  variants/vgg10_fc_<name>_embedded.json          embedded weights (co-location, PR)
  type3/vgg10_fc_<name>_type3_decoupled_block.json streamed weights in BRAM (weight
      switching: all variants' weights in one memstream per layer, so BRAM, which holds
      the extra sets far more densely than LUTRAM, once the streams are narrow)

Usage: derive_vgg10_foldings.py <models/multi_dnn/vgg10 dir> <name> <target cycles>
e.g.   derive_vgg10_foldings.py models/multi_dnn/vgg10 sixteenth 16384
"""

import json
import sys
from pathlib import Path

#: Convolutions: (input channels, output channels, output positions); kernel 3
CONVS = [(2, 32, 1024), (32, 32, 512), (32, 32, 256), (32, 32, 128), (32, 32, 64)]
CONVS += [(32, 32, 32), (32, 32, 16)]
#: Fully connected layers: (inputs, outputs)
FCS = [(256, 128), (128, 128), (128, 24)]
KERNEL = 3


def divisors(n: int) -> list[int]:
    """Return the divisors of n in ascending order."""
    return [d for d in range(1, n + 1) if n % d == 0]


def fold_mvau(mw: int, mh: int, positions: int, simds: list[int], target: int) -> tuple:
    """Return (SIMD, PE, cycles) with cycles <= target and the smallest SIMD * PE."""
    best = None
    for simd in simds:
        for pe in divisors(mh):
            cycles = positions * (mw // simd) * (mh // pe)
            if cycles > target:
                continue
            key = (simd * pe, pe, cycles)
            if best is None or key < best[0]:
                best = (key, simd, pe, cycles)
    if best is None:
        raise ValueError(f"MVAU {mw}x{mh} cannot reach {target} cycles")
    return best[1], best[2], best[3]


def plan(target: int) -> dict[str, dict]:
    """Return the per-node folding attributes for the target cycles per frame."""
    nodes: dict[str, dict] = {}
    cycles: dict[str, int] = {}
    for i, (cin, cout, pos) in enumerate(CONVS):
        mw = KERNEL * cin
        simd, pe, cyc = fold_mvau(mw, cout, pos, [*divisors(cin), mw], target)
        window = simd == mw
        swg_simd = cin if window else simd
        nodes[f"FMPadding_rtl_{i}"] = {"SIMD": swg_simd}
        nodes[f"ConvolutionInputGenerator_rtl_{2 * i}"] = {
            "SIMD": swg_simd,
            "parallel_window": int(window),
        }
        nodes[f"MVAU_hls_{i}"] = {"SIMD": simd, "PE": pe}
        thr = "Thresholding_rtl_0" if i == 0 else f"Thresholding_hls_{i - 1}"
        nodes[thr] = {"PE": pe}
        # max pool 2 (and its window generator): about positions * C / PE cycles
        pool_pe = next(p for p in divisors(cout) if p >= pe and pos * cout / p <= target)
        nodes[f"ConvolutionInputGenerator_rtl_{2 * i + 1}"] = {"SIMD": pool_pe}
        nodes[f"Pool_hls_{i}"] = {"PE": pool_pe}
        cycles[f"MVAU_hls_{i}"] = cyc
    for j, (mw, mh) in enumerate(FCS):
        i = len(CONVS) + j
        simd, pe, cyc = fold_mvau(mw, mh, 1, divisors(mw), target)
        nodes[f"MVAU_hls_{i}"] = {"SIMD": simd, "PE": pe}
        if j < len(FCS) - 1:
            nodes[f"Thresholding_hls_{i - 1}"] = {"PE": pe}
        cycles[f"MVAU_hls_{i}"] = cyc
    nodes["_cycles"] = cycles
    return nodes


def derive(template: dict, folding: dict[str, dict], ram_style: str | None) -> dict:
    """Return the template with the folding applied (and the weight RAM style changed)."""
    out = json.loads(json.dumps(template))
    for name, attrs in folding.items():
        if name.startswith("_"):
            continue
        if name not in out:
            raise KeyError(f"{name} is not in the quarter config")
        out[name].update(attrs)
    if ram_style is not None:
        for name, attrs in out.items():
            if name.startswith(("MVAU_hls", "Thresholding_hls")):
                attrs["ram_style"] = ram_style
    return out


def main(root: Path, name: str, target: int) -> None:
    """Write the embedded and the BRAM-streamed folding config."""
    folding = plan(target)
    cyc = folding["_cycles"]
    worst = max(cyc.values())
    print(f"{name}: target {target}, bottleneck {worst} cycles ({200e6 / worst:.0f} fps)")
    for node, c in cyc.items():
        print(f"  {node:12s} SIMD {folding[node]['SIMD']:3d} PE {folding[node]['PE']:2d} {c:6d}")
    emb = json.loads((root / "variants/vgg10_fc_quarter_embedded.json").read_text())
    dec = json.loads((root / "type3/vgg10_fc_quarter_type3_decoupled_distributed.json").read_text())
    files = {
        root / f"variants/vgg10_fc_{name}_embedded.json": derive(emb, folding, None),
        root / f"type3/vgg10_fc_{name}_type3_decoupled_block.json": derive(dec, folding, "block"),
    }
    for path, cfg in files.items():
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
