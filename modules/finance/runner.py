"""
Finance Runner - High-level orchestrator for yearly finance processing.

This module provides run_finance_for_year() which:
- Calculates flood damage losses
- Applies insurance payouts
- Calculates premiums
- Aggregates results by tract
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .core import apply_financials
from .aggregation import aggregate_by_tract

__all__ = ["run_finance_for_year"]


def _aggregate_tenure_financials(finance: pd.DataFrame, tract_col: str) -> pd.DataFrame:
    """Summarize owner and renter finance in the existing USD output schema."""
    identity = finance["identity"].astype(str).str.lower()
    known_tenure = identity.isin(("owner", "renter"))
    fields = (
        "premium_structure_kUSD", "premium_contents_kUSD", "payout_total_kUSD", "oop_total_kUSD",
    )
    # Scale each household value before summing to preserve the archived results.
    amounts = finance.loc[known_tenure, list(fields)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    amounts *= 1000.0
    grouped = amounts.groupby(
        [finance.loc[known_tenure, tract_col].astype(str), identity.loc[known_tenure]]
    ).sum()
    columns = {
        "owner_premium_structure_usd": ("premium_structure_kUSD", "owner"),
        "owner_premium_contents_usd": ("premium_contents_kUSD", "owner"),
        "owner_payout_total_usd": ("payout_total_kUSD", "owner"),
        "owner_oop_total_usd": ("oop_total_kUSD", "owner"),
        "renter_premium_contents_usd": ("premium_contents_kUSD", "renter"),
        "renter_payout_total_usd": ("payout_total_kUSD", "renter"),
        "renter_oop_total_usd": ("oop_total_kUSD", "renter"),
    }
    wide = grouped.unstack(fill_value=0.0).reindex(
        columns=pd.MultiIndex.from_tuples(list(columns.values())), fill_value=0.0,
    )
    wide.columns = list(columns)
    wide["owner_premium_total_usd"] = wide["owner_premium_structure_usd"] + wide["owner_premium_contents_usd"]
    wide["renter_premium_total_usd"] = wide["renter_premium_contents_usd"]
    return wide.reset_index()


def run_finance_for_year(
    *,
    year: int,
    state_event: pd.DataFrame,
    depth_map: Dict[str, float],
    ratio_by_tract: Dict[str, float],
    decisions: pd.DataFrame | None,
    policy: Dict,
    idxer: Optional[object] = None,
    gate_by_decisions: bool = True,
    renters_have_structure: bool = False,
    tract_col: str = "tract_geoid",
    modules_root: Path = Path("."),
    output_dir: Optional[Path] = None,
    save_csv: bool = True,
    compact_output: bool = False,
    premium: Optional[Dict[str, Any]] = None,
    owner_contents_ratio: float = 0.57,
    owner_insures_both: bool = False,
    ffe_ft: float = 0.5,
    fixed_point: bool = False,
    save_tract_csv: bool = True,
    include_household_usd: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Settle an event and return the household and tract finance ledgers.

    Fixed-point mode uses the supplied point losses and event-year policy.
    Grid-depth mode supports the legacy decision gating. save_csv enables
    the household export, compact_output trims that CSV, and
    include_household_usd controls USD aliases in the returned household
    ledger. Tract results retain both units.
    """
    if not include_household_usd and save_csv and not compact_output:
        raise ValueError("Full household finance CSVs require household USD columns")
    if fixed_point and not save_csv:
        finance_cols = {
            "i", "group", "identity", tract_col, "has_FI", "event_depth_m",
            "rcv_kUSD", "contents_kUSD", "gross_structure_loss_kUSD", "gross_contents_loss_kUSD",
            "limit_structure_kUSD", "deductible_structure_kUSD", "limit_contents_kUSD",
            "deductible_contents_kUSD",
        }
        df = state_event.loc[:, state_event.columns.isin(finance_cols)].copy()
    else:
        df = state_event.copy()

    # ---- Column and type normalization ----
    if "group" in df.columns and "identity" not in df.columns:
        df = df.rename(columns={"group": "identity"})
    if "identity" not in df.columns:
        raise KeyError("state_event missing 'identity' column (must be 'owner' / 'renter').")

    df[tract_col] = df[tract_col].astype(str)
    df["identity"] = df["identity"].astype(str).str.lower()

    # Event reference
    df["event_year"] = year
    df["event_tract_geoid"] = df[tract_col].astype(str)

    # Map flood depths (vectorized via Series lookup)
    if fixed_point:
        required = ["event_depth_m", "has_FI", "gross_structure_loss_kUSD", "gross_contents_loss_kUSD"]
        if not set(required).issubset(df.columns):
            raise ValueError("Fixed-point finance requires recorded event depths, insurance, and losses")
        values = df[required].apply(pd.to_numeric, errors="raise")
        if (
            not np.isfinite(values.to_numpy(dtype=float)).all()
            or values.lt(0).any().any()
            or not values["has_FI"].isin([0, 1]).all()
            or not df["i"].is_unique
        ):
            raise ValueError("Fixed-point finance requires finite losses, valid insurance and unique households")
        if gate_by_decisions or decisions is not None:
            raise ValueError("Fixed-point finance uses the event insurance state without reapplying decisions")
    elif "event_depth_m" not in df.columns:
        _depth_series = pd.Series(depth_map, dtype=float)
        df["event_depth_m"] = df["event_tract_geoid"].map(_depth_series).astype(float)

    _ratio_series = pd.Series(ratio_by_tract, dtype=float)
    df["event_loss_ratio"] = df["event_tract_geoid"].map(_ratio_series).fillna(0.0).astype(float)

    # Ensure monetary columns exist
    for col in ("rcv_kUSD", "contents_kUSD"):
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Fill missing owner contents
    is_owner = df["identity"].eq("owner")
    need_fill = is_owner & (pd.to_numeric(df["contents_kUSD"], errors="coerce").fillna(0.0) <= 0.0)
    if owner_contents_ratio is not None and need_fill.any():
        df.loc[need_fill, "contents_kUSD"] = owner_contents_ratio * df.loc[need_fill, "rcv_kUSD"]

    # Renter structure loss gating
    is_renter = df["identity"].eq("renter")
    if not renters_have_structure:
        df.loc[is_renter, "gross_structure_loss_kUSD"] = 0.0

    # Sync legacy column names
    df["gross_structure_loss"] = pd.to_numeric(df["gross_structure_loss_kUSD"], errors="coerce").fillna(0.0)
    df["gross_contents_loss"] = pd.to_numeric(df["gross_contents_loss_kUSD"], errors="coerce").fillna(0.0)

    # ---- Apply insurance financials ----
    idxer_for_fin = None if ("i" in getattr(decisions, "columns", [])) else idxer
    FIN_HH = apply_financials(
        df,
        policy=policy,
        dec=decisions,
        idxer=idxer_for_fin,
        year=year,
        gate_by_decisions=gate_by_decisions,
        premium=premium,
        owner_insures_both=owner_insures_both,
        include_usd=include_household_usd,
        colmap={
            "gross_structure_loss": "gross_structure_loss",
            "gross_contents_loss": "gross_contents_loss",
        },
    )

    if fixed_point:
        FIN_HH["uncompensated_loss_kUSD"] = FIN_HH["gross_total_kUSD"] - FIN_HH["payout_total_kUSD"]
        if include_household_usd:
            FIN_HH["uncompensated_loss_usd"] = FIN_HH["uncompensated_loss_kUSD"] * 1000.0

    FIN_TRACT = aggregate_by_tract(
        FIN_HH, tract_col=tract_col, complete_schema=fixed_point, fixed_point_finance=fixed_point,
    )
    if not fixed_point:
        tenure_finance = _aggregate_tenure_financials(FIN_HH, tract_col)
        FIN_TRACT = FIN_TRACT.merge(tenure_finance, on=tract_col, how="left", validate="one_to_one")

    # ---- Save complete CSV outputs ----
    if save_csv and output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        out_hh = FIN_HH
        if compact_output:
            usd_cols = [c for c in out_hh.columns if c.endswith("_usd") or c.endswith("_USD")]
            redundant = [
                "identity_norm", "identity_dec",
                "gross_structure_loss", "gross_contents_loss",
                "event_depth_m", "event_tract_geoid", "event_year",
            ]
            if fixed_point:
                redundant = [c for c in redundant if c not in {"event_depth_m", "event_tract_geoid", "event_year"}]
            cols_to_drop = set(usd_cols + redundant)
            out_hh = out_hh.drop(columns=[c for c in cols_to_drop if c in out_hh.columns])

        out_hh.to_csv(output_dir / f"finance_households_{year}.csv", index=False, encoding="utf-8-sig")
        if save_tract_csv:
            FIN_TRACT.to_csv(output_dir / f"finance_tract_{year}.csv", index=False, encoding="utf-8-sig")

    return FIN_HH, FIN_TRACT
