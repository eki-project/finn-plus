"""Generate the LSP top function of one CMAC port from a YAML config of its connections.

Config:
    local_mac: "0xA0"
    nack_repeat_interval: 1000
    blocked_repeat_interval: 1000
    receivers:
      - mac: "0xA1"
        streams:
          - {width: 64, depth: 512}
          - ...
      - ...
    senders:
      - mac: "0xA1"
        replay_depth: 64
        streams:
          - {width: 64, initial_credit: 512}
          - ...
      - ...
local_mac is the MAC address of the CMAC port, the source of every frame it sends. MAC addresses are
quoted, so that YAML keeps them as hex strings instead of converting them to decimal integers.
nack_repeat_interval is the number of cycles after which a receiver connection repeats a NACK while
its gap stays open. blocked_repeat_interval is the number of cycles after which a
stream gate repeats
its BLOCKED report while the stream stays held back by credit.

receivers are the connections that receive streams from a peer, senders the connections that send
streams to a peer. Either list may be empty, but not both.
mac is the MAC address of the peer; a peer
may have a receiver and a sender connection. depth is the capacity of a receiver stream's ring in
words. replay_depth is the capacity of a sender connection's replay ring in beats, a power of 2.
initial_credit is the credit limit of a sender stream before the first credit update, the capacity
of the peer's stream ring in words. Stream J of receiver connection I is the output port rx<I>_s<J>,
stream J of sender connection I the input port tx<I>_s<J>.

Usage: python generate_lsp_top.py <config.yaml> <output.cpp>
"""

import jinja2
import sys
import yaml
from pathlib import Path


def render_lsp_top(config: dict, config_name: str) -> str:
    """Return the C++ source of the LSP top function for the given config."""
    receivers, senders = config["receivers"], config["senders"]
    if not receivers and not senders:
        raise ValueError(f"{config_name}: at least one receiver or sender connection is required")
    for kind, connections in (("receiver", receivers), ("sender", senders)):
        for index, connection in enumerate(connections):
            if not connection["streams"]:
                raise ValueError(f"{config_name}: {kind} connection {index} has no streams")

    environment = jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    return environment.get_template("lsp_top.cpp.j2").render(
        receivers=receivers,
        senders=senders,
        config_name=config_name,
        local_mac=config["local_mac"],
        nack_repeat_interval=config["nack_repeat_interval"],
        blocked_repeat_interval=config["blocked_repeat_interval"],
    )


if __name__ == "__main__":
    config_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])
    source = render_lsp_top(yaml.safe_load(config_path.read_text()), config_path.name)
    output_path.write_text(source)
