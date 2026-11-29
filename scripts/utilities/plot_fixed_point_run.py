"""Rebuild the plots that a fixed-point output directory supports."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils.plots import plot_all_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Scenario folder containing exposure_manifest.json")
    args = parser.parse_args()
    run_dir = args.run_dir
    if not (run_dir / "exposure_manifest.json").is_file():
        parser.error("run_dir must be a fixed-point scenario output with exposure_manifest.json")

    tp = pd.read_csv(run_dir / "tp_traj.csv", dtype={"tract_geoid": str})
    plot_all_outputs(tp, run_dir / "finance", run_dir / "visualization")


if __name__ == "__main__":
    main()
