"""Render diagnostics from an existing fixed-point run or extracted archive."""
from __future__ import annotations

import argparse
from pathlib import Path

from utils.fixed_point_outputs import render_fixed_point_plots


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Scenario folder containing exposure_manifest.json")
    parser.add_argument("--out-dir", type=Path, help="Figure directory (default: RUN_DIR/visualization)")
    parser.add_argument("--profile", choices=["diagnostic", "all"], default="diagnostic",
                        help="Render two summary figures or regenerate the full plotting suite")
    args = parser.parse_args(argv)
    run_dir = args.run_dir
    if not all((run_dir / name).is_file() for name in ("exposure_manifest.json", "output_summary.json")):
        parser.error("run_dir must contain a completed fixed-point scenario")

    figure_dir = args.out_dir or run_dir / "visualization"
    render_fixed_point_plots(run_dir, figure_dir, all_plots=args.profile == "all")


if __name__ == "__main__":
    main()
