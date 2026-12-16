# LSP

## Requirements

- CMake 3.20 or newer and a C++14 host compiler.
- The Vitis HLS headers (`ap_int.h`, `hls_stream.h`). CMake finds them through `$XILINX_HLS/include`,
  so `XILINX_HLS` must be set, e.g. by sourcing the `settings64.sh` of the Vitis installation.
- Only for the generated LSP top: Python 3 with `jinja2` and `PyYAML`, e.g. the FINN environment.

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
| `LSP_SAMPLE_CONFIG` | `ON` / `OFF` | `OFF` | Generate the LSP top from `core/top/sample_config.yaml` and compile it |
| `LSP_TOP_CONFIG` | Path to a YAML file | empty | Generate the LSP top from this config (see below). Ignored if `LSP_SAMPLE_CONFIG` is on |
| `Python3_EXECUTABLE` | Path to `python` | found by CMake | Python used for the generators; it needs `jinja2` and `PyYAML`, e.g. `-DPython3_EXECUTABLE=$(which python)` from the FINN environment |

Without a config, the LSP top is skipped. The target `lsp_top` builds it:

```bash
cmake -S . -B build -DLSP_TOP_CONFIG=$PWD/top/sample_config.yaml
cmake --build build --target lsp_top
```

## Build options for HLS builds

The options above (except the configs) are C++ macros. Until the CMake project exports the
kernels as `.xo` files itself, a Vitis HLS build passes them in the `-cflags` of its source files,
together with the include paths:

```tcl
add_files lsp_top.cpp -cflags "-std=c++14 -I<lsp>/core/common -I<lsp>/core/receiver -I<lsp>/core/sender -DLSP_ETHERNET_MTU=9000 -DLSP_SKID_BUFFER_STORAGE=0"
```

| Macro | CMake option |
|---|---|
| `LSP_ETHERNET_MTU` | `LSP_ETHERNET_MTU` |
| `LSP_SKID_BUFFER_STORAGE` | `LSP_SKID_BUFFER_STORAGE` |
| `LSP_RING_WRITE_PIPELINE_DELAY` | `LSP_RING_WRITE_PIPELINE_DELAY` |
| `AP_INT_MAX_W` | `LSP_AP_INT_MAX_W` |

## LSP top

`lsp_top.cpp` holds everything of one CMAC port: the CMAC IO, the receiver connections and the
sender connections. Its only ports are `fromCMAC`, `toCMAC` and the streams of the connections. It is
generated from a YAML config of the port's connections and is gitignored. CMake generates it with
`LSP_SAMPLE_CONFIG` or `LSP_TOP_CONFIG`. To generate it by hand, e.g. for an HLS project:

```bash
python core/top/generate_lsp_top.py <config.yaml> core/top/lsp_top.cpp
```

Config format (`core/top/sample_config.yaml`):

```yaml
local_mac: "0xA0"
nack_repeat_interval: 1000
blocked_repeat_interval: 1000
receivers:
  - mac: "0xA1"
    streams:
      - {width: 64, depth: 512}
      - {width: 32, depth: 256}
  - mac: "0xA2"
    streams:
      - {width: 128, depth: 1024}
senders:
  - mac: "0xA1"
    replay_depth: 256
    streams:
      - {width: 64, initial_credit: 512}
      - {width: 32, initial_credit: 256}
  - mac: "0xA3"
    replay_depth: 256
    streams:
      - {width: 128, initial_credit: 1024}
```

- `local_mac`: MAC address of the CMAC port, the source of every frame it sends. MAC addresses are
  quoted, so that YAML keeps them as hex strings instead of converting them to decimal integers.
- `nack_repeat_interval`: cycles after which a receiver connection repeats a NACK while its gap
  stays open.
- `blocked_repeat_interval`: cycles after which a stream gate repeats its BLOCKED report while the
  stream stays held back by credit.
- `receivers`: one entry per peer that sends streams to this port. Receiver connection I gets its
  own parser and CTRL generator, and the output ports `rx<I>_s<J>`, one per stream. `width` is the
  stream's AXI-Stream width in bits, `depth` the capacity of its stream ring in words.
- `senders`: one entry per peer that this port sends streams to. Sender connection I gets its own
  stream gates, planner, frame closer, frame buffer (replay ring) and CTRL parser, and the input
  ports `tx<I>_s<J>`, one per stream.
  - `replay_depth`: capacity of the replay ring in beats, a power of 2. It must be larger than the
    beats of a maximum-size frame, or the ring never has room for a frame.
  - `initial_credit`: credit limit of the stream before the first credit update, the capacity of
    the peer's stream ring in words.
- Either list may be empty, but not both. A peer may have both a receiver and a sender connection:
  its DATA and PROBE frames go to the receiver connection, its CREDIT_ACK and NACK frames to the
  sender connection.
