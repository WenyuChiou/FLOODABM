"""Compact study outputs."""
from pathlib import Path
import pandas as pd
from utils.fixed_point_outputs import ACTIONS, DAMAGE, FINANCE


def save_tract_year_tables(
    output_dir: Path,
    finance_tables: list[pd.DataFrame],
    damage_tables: list[pd.DataFrame],
    action_tables: list[pd.DataFrame],
) -> None:
    """Write the collected fixed-point finance, damage, and action summaries.

    Use the frames collected during the run to avoid reopening annual CSVs.
    All fixed-point modes use the same cross-year paths. A series of empty
    annual frames retains its column schema.
    """
    outputs = {
        FINANCE: finance_tables,
        DAMAGE: damage_tables,
        ACTIONS: action_tables,
    }
    for name, tables in outputs.items():
        if not tables:
            continue
        path = output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        populated = [table for table in tables if not table.empty]
        combined = pd.concat(populated, ignore_index=True) if populated else tables[0]
        combined.to_csv(path, index=False, encoding="utf-8-sig")
