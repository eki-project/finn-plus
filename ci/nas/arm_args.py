#!/usr/bin/env python3
"""Print the ``finn nas search`` options of a search arm of the NAS CI pipeline.

The arms (``arms.json`` next to this file) are the search runs a pipeline can be made of: arm
name -> algorithm, feasibility handling, quality signal, cost model, objectives and whether the
run trains candidates on a GPU. ``NAS_ARMS`` selects the arms of a pipeline and
``ci/.gitlab-nas.yml`` has one job per arm, which asks this script for its options.

Standard library only: runs with the system python3, before any environment is prepared.

    arm_args.py ARM                  options of the arm for ``finn nas search``
    arm_args.py --field NAME ARM     one setting of the arm (e.g. cost_model, gpu)
    arm_args.py --list               the arm names, one per line
    arm_args.py --check ARM [ARM...] fail with a message if one of the names is no arm
"""

import argparse
import json
import sys
from pathlib import Path

ARMS_FILE = Path(__file__).resolve().parent / "arms.json"
#: Settings every arm has to define.
REQUIRED = ("algorithm", "feasibility", "violation", "quality", "cost_model", "objectives", "gpu")


def load_arms(path=ARMS_FILE):
    """Return the arms of ``path`` (name -> settings), rejecting incomplete entries."""
    arms = json.loads(Path(path).read_text())
    for name, arm in arms.items():
        missing = [key for key in REQUIRED if key not in arm]
        if missing:
            raise ValueError(f"arm {name!r} in {path} lacks {', '.join(missing)}")
    return arms


def get_arm(name, arms=None):
    """Return the settings of arm ``name``; an unknown name is an error listing the arms."""
    arms = load_arms() if arms is None else arms
    if name not in arms:
        raise KeyError(f"unknown search arm {name!r}, available: {' '.join(sorted(arms))}")
    return arms[name]


def search_args(arm):
    """Return the ``finn nas search`` options (a list of words) that select ``arm``."""
    args = [
        "--algorithm",
        arm["algorithm"],
        "--feasibility",
        arm["feasibility"],
        "--violation",
        arm["violation"],
        "--quality",
        arm["quality"],
        "--objectives",
        ",".join(arm["objectives"]),
        "--cost-model",
        arm["cost_model"],
    ]
    if "proxy" in arm:
        args += ["--proxy", arm["proxy"]]
    args.append("--proxies" if arm.get("proxies", True) else "--no-proxies")
    if arm.get("seeded", False):
        args.append("--seeded")
    return args


def field_text(value):
    """Format one setting for a shell script: booleans as 1/0, lists comma separated."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def main(argv=None):
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print the arm names")
    mode.add_argument("--check", action="store_true", help="only check that the arms exist")
    mode.add_argument("--field", help="print this setting of the arm instead of the options")
    parser.add_argument("arms", nargs="*", metavar="ARM")
    options = parser.parse_args(argv)
    try:
        arms = load_arms()
        if options.list:
            print("\n".join(arms))
            return 0
        if options.check:
            for name in options.arms:
                get_arm(name, arms)
            return 0
        if len(options.arms) != 1:
            parser.error("exactly one ARM is required")
        arm = get_arm(options.arms[0], arms)
        if options.field:
            if options.field not in arm:
                raise KeyError(f"arm {options.arms[0]!r} has no setting {options.field!r}")
            print(field_text(arm[options.field]))
        else:
            print(" ".join(search_args(arm)))
    except (KeyError, ValueError) as exc:
        message = exc.args[0] if exc.args else str(exc)
        print(f"ERROR: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
