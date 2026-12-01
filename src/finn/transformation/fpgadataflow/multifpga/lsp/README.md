# LSP

## Requirements

- CMake 3.20 or newer and a C++14 host compiler.
- The Vitis HLS headers (`ap_int.h`, `hls_stream.h`). CMake finds them through `$XILINX_HLS/include`,
  so `XILINX_HLS` must be set, e.g. by sourcing the `settings64.sh` of the Vitis installation.
- Only for the generated receiver top: Python 3 with `jinja2`, e.g. the FINN environment.

## Build and test (C simulation)

The CMake project in `core/` builds the C simulation testbenches with the host compiler and registers
them with CTest:

```bash
cd core
cmake -S . -B build
cmake --build build
ctest --test-dir build                    # all tests
ctest --test-dir build -R parse_beat      # only the tests whose name matches
```

Tests are named `<component>.<scenario>`, e.g. `parse_beat.gap`. Each scenario runs in its own
process, since the kernels keep their state in `static` variables. A test that exits with code 77
is not implemented yet and is reported as skipped. `build/compile_commands.json` is written for
clangd.

## CMake options

Set an option with `-D<NAME>=<value>` when configuring, e.g.
`cmake -S . -B build -DLSP_SKID_BUFFER_STORAGE=2`. Options are cache variables, so they stay set for
later runs in the same build directory until they are changed again.

| Option | Values | Default | Effect |
|---|---|---|---|
| `LSP_ETHERNET_MTU` | Bytes, at least 46 | empty: 1500 from `constants.hpp` | Largest L2 payload, e.g. 9000 for jumbo frames. Everything derived from it (frame and beat limits) follows. Reset to the default with `-DLSP_ETHERNET_MTU=` |
| `LSP_SKID_BUFFER_STORAGE` | `0`, `1`, `2` | `0` | Storage of the skid buffer FIFO in front of each stream ring output: `0` = HLS chooses (impl=auto), `1` = LUTRAM, `2` = SRL. Only synthesis uses it; C simulation ignores the pragma |
| `LSP_RING_WRITE_PIPELINE_DELAY` | Calls, larger than 2 | empty: 6 from `constants.hpp` | Calls by which the read side of a stream ring lags behind its write side, so that a read never hits a BRAM slot whose write is still in the pipeline. Reset to the default with `-DLSP_RING_WRITE_PIPELINE_DELAY=` |
| `LSP_AP_INT_MAX_W` | Bits, positive integer | empty: 1024 (Vitis HLS default) | Passed on as `AP_INT_MAX_W`, the largest `ap_int` / `ap_uint` width. Streams wider than 1024 bits need more, e.g. `-DLSP_AP_INT_MAX_W=4096`. Applies to the targets of this project only |
| `LSP_SAMPLE_CONFIG` | `ON` / `OFF` | `OFF` | Generate the receiver top from `core/receiver/sample_config.json` and compile it |
| `LSP_RECEIVER_CONFIG` | Path to a JSON file | empty | Generate the receiver top from this config instead (see below). Ignored if `LSP_SAMPLE_CONFIG` is on |
| `Python3_EXECUTABLE` | Path to `python` | found by CMake | Python used for the generator; it needs `jinja2`, e.g. `-DPython3_EXECUTABLE=$(which python)` from the FINN environment |

Without `LSP_SAMPLE_CONFIG` or `LSP_RECEIVER_CONFIG`, the receiver top is skipped.

## Build options for HLS builds

The options above (except the receiver config) are C++ macros. Until the CMake project exports the
kernels as `.xo` files itself, a Vitis HLS build passes them in the `-cflags` of its source files,
together with the include paths:

```tcl
add_files receiver_top.cpp -cflags "-std=c++14 -I<lsp>/core/common -I<lsp>/core/receiver -DLSP_ETHERNET_MTU=9000 -DLSP_SKID_BUFFER_STORAGE=0"
```

| Macro | CMake option |
|---|---|
| `LSP_ETHERNET_MTU` | `LSP_ETHERNET_MTU` |
| `LSP_SKID_BUFFER_STORAGE` | `LSP_SKID_BUFFER_STORAGE` |
| `LSP_RING_WRITE_PIPELINE_DELAY` | `LSP_RING_WRITE_PIPELINE_DELAY` |
| `AP_INT_MAX_W` | `LSP_AP_INT_MAX_W` |

## Receiver top

`receiver_top.cpp` is generated from a JSON config of the node's connections and is gitignored.
CMake generates it with `LSP_SAMPLE_CONFIG` or `LSP_RECEIVER_CONFIG`. To generate it by hand, e.g. for an
HLS project:

```bash
python core/receiver/generate_receiver_top.py <config.json> core/receiver/receiver_top.cpp
```

Config format (`core/receiver/sample_config.json`):

```json
{
  "local_mac": "0xA0",
  "nack_repeat_interval": 1000,
  "connections": [
    {"mac": "0xA1", "streams": [{"width": 64, "depth": 512}, {"width": 32, "depth": 256}]},
    {"mac": "0xA2", "streams": [{"width": 128, "depth": 1024}]}
  ]
}
```

- `local_mac`: MAC address of this node, the source of its CTRL frames.
- `nack_repeat_interval`: cycles after which a NACK is repeated while its gap stays open.
- `connections`: one entry per peer. Connection I gets its own parser and CTRL generator and the
  output ports `c<I>_s<J>`, one per stream. `width` is the stream's AXI-Stream width in bits,
  `depth` the capacity of its stream ring in words.
