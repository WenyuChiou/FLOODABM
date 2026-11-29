"""Shared paths and rendering for fixed-point diagnostic outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

FINANCE = "finance/finance_tract_all_years.csv"
DAMAGE = "vulnerability/flood_damage/flood_damage_tract_ALL_years.csv"
ACTIONS = "decisions/action_share_owner_renter_tract_all_years.csv"
DIAGNOSTIC_PLOTS = ("finance/cumulative_payout.png", "flood/annual_flood_damage.png")
DIAGNOSTIC_PROVENANCE = "diagnostic_sources.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_revision(root: Path) -> dict[str, str | bool | None]:
    """Record the commit and tracked changes for a source checkout."""
    info: dict[str, str | bool | None] = {"commit": None, "tracked_changes": None}
    if not (root / ".git").exists():
        return info
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        info["tracked_changes"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True, timeout=3, stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def render_fixed_point_plots(run_dir: Path, figure_dir: Path, *, all_plots: bool = False) -> None:
    """Render from the run tables. Place optional derived CSVs under the figure directory."""
    from utils import plots

    finance_dir = run_dir / "finance"
    manifest_path = run_dir / "exposure_manifest.json"
    source_hash = file_sha256(manifest_path)
    metadata = json.loads(manifest_path.read_bytes())
    year_map = metadata["source_year_by_year"]
    severe_years = tuple(sorted(int(year) for year, source in year_map.items() if source in (2011, 2014, 2021)))
    if all_plots:
        import pandas as pd

        tp = pd.read_csv(run_dir / "tp_traj.csv", dtype={"tract_geoid": str})
        plots.plot_all_outputs(
            tp, finance_dir, figure_dir, run_dir=run_dir, analysis_dir=figure_dir / "analysis",
            severe_years=severe_years,
            impact_years=tuple(sorted(int(year) for year, source in year_map.items() if source in (2014, 2021))),
        )
        return

    sources = {FINANCE: file_sha256(run_dir / FINANCE), "exposure_manifest.json": source_hash}
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".diagnostic-", dir=figure_dir) as temporary:
        staged = Path(temporary)
        plots.plot_cumulative_payout_from_tract(finance_dir, staged, severe_years, prefer_aggregate=True)
        plots.plot_annual_flood_damage_from_tract(finance_dir, staged, severe_years, prefer_aggregate=True)
        figures = {name: file_sha256(staged / name) for name in DIAGNOSTIC_PLOTS}
        if any(file_sha256(run_dir / name) != digest for name, digest in sources.items()):
            raise ValueError("The fixed-point source changed during plotting")
        (staged / DIAGNOSTIC_PROVENANCE).write_text(
            json.dumps({"sources": sources, "figures": figures}, indent=2) + "\n", encoding="utf-8",
        )
        for name in (*DIAGNOSTIC_PLOTS, DIAGNOSTIC_PROVENANCE):
            target = figure_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(target)
