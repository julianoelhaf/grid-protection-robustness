"""Installed command for replaying a stress-test plan."""

import argparse
from pathlib import Path

from .runner import run


def main():
    parser = argparse.ArgumentParser(prog="grid-protection-stress", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("replay", help="Run both trip adapters and write a report")
    replay.add_argument("--plan", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--decision-trace", action="store_true",
                        help="Record every decision through the end of each replay episode")
    args = parser.parse_args()
    try:
        cases = run(args.plan, args.out, decision_trace=args.decision_trace)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(f"Wrote {cases} episode comparisons to {args.out}")
