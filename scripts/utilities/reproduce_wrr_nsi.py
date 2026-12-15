"""Replay a matched sample or the full NSI study from an unpacked input directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from scripts.utilities.run_wrr_nsi import ROOT


def cases(full):
    """The control is shared by all draws and uses its own output label."""
    yield "none", 0
    for draw in (range(1, 51) if full else (1, 2, 50)):
        for arm in ("base", "stay"):
            yield arm, draw


def main(argv=None):
    """Stop on the first failure. Only verified cases are eligible for figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Unpacked private input directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the source tree")
    parser.add_argument("--full", action="store_true", help="Run all 50 pairs instead of the three-draw sample")
    parser.add_argument("--figures", action="store_true", help="Also generate private buyer files and figures")
    parser.add_argument("--check-pixels", action="store_true", help="Require exact research image pixels")
    args = parser.parse_args(argv)
    if args.figures and not args.full:
        parser.error("Study figures require --full")
    if args.check_pixels and not args.figures:
        parser.error("Use --figures to check pixels")
    source, target = args.inputs.resolve(), args.output.resolve()
    if source.is_relative_to(ROOT) or target.is_relative_to(ROOT) or target.is_relative_to(source):
        parser.error("Keep inputs and outputs separate and outside the source tree")
    if target.exists():
        parser.error("Use a new output directory")
    household = source / "01_location_and_occupancy/agent_initial_state_fixed_locations_with_fi_52141.csv"
    paths = ["--rental-slots", source / "assumed_shared_rental_slots.csv", "--lookup", source / "lookup.csv"]
    runs = ["--out-root", target / "runs"]
    buyers = ["--include-buyers"] if args.figures else []

    def run(*cmd):
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)

    for arm, draw in cases(args.full):
        flags = buyers if arm == "base" else []
        run("main.py", "--households", household, *paths, *runs, "--arm", arm, "--draw", str(draw), *flags)
    sample = [] if args.full else ["--sample"]
    run("-m", "scripts.utilities.verify_wrr_nsi", *runs, *sample, *buyers, "--tables", target / "tables")
    if args.figures:
        check = ["--check-pixels"] if args.check_pixels else []
        run("-m", "scripts.utilities.render_wrr_nsi", *runs, *buyers, *paths, "--exposure", source,
            "--figures", target / "figures", "--comparison", source / "payout_comparison.csv", *check)


if __name__ == "__main__":
    main()
