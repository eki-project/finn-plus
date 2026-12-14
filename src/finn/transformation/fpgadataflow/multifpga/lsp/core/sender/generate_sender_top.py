"""Generate the LSP sender top function from a JSON config of its connections.

Config: {
    "local_mac": "0xA0",
    "blocked_repeat_interval": 1000,
    "connections": [
        {"mac": "0xA1", "replay_depth": 64, "streams": [{"width": 64, "initial_credit": 512}, ...]},
        ...
    ]
}
local_mac is the MAC address of this node. blocked_repeat_interval is the number of cycles after
which a stream gate repeats its BLOCKED report while the stream
stays held back by credit. mac is the
MAC address of the peer. replay_depth is the capacity of the connection's replay ring in beats, a
power of 2. initial_credit is the credit limit of a stream before the first credit update, the
capacity of the peer's stream ring in words. Connection I gets its own stream gates, planner, frame
closer and frame buffer, and the input ports c<I>_s<J>.

Usage: python generate_sender_top.py <config.json> <output.cpp>
"""

import jinja2
import json
import sys
from pathlib import Path


def render_sender_top(config: dict, config_name: str) -> str:
    """Return the C++ source of the sender top function for the given config."""
    connections = config["connections"]
    if not connections:
        raise ValueError(f"{config_name}: at least one connection is required")
    for index, connection in enumerate(connections):
        if not connection["streams"]:
            raise ValueError(f"{config_name}: connection {index} has no streams")

    environment = jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    return environment.get_template("sender_top.cpp.j2").render(
        connections=connections,
        local_mac=config["local_mac"],
        blocked_repeat_interval=config["blocked_repeat_interval"],
        config_name=config_name,
    )


if __name__ == "__main__":
    config_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])
    source = render_sender_top(json.loads(config_path.read_text()), config_path.name)
    output_path.write_text(source)
