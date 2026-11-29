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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply insurance financials for a single simulation year.
    
    Args:
        ...
        compact_output: If True, drop redundant columns (e.g. *_usd) to save space
        ...
    """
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
        colmap={
            "gross_structure_loss": "gross_structure_loss",
            "gross_contents_loss": "gross_contents_loss",
        },
    )

    if fixed_point:
        FIN_HH["uncompensated_loss_kUSD"] = FIN_HH["gross_total_kUSD"] - FIN_HH["payout_total_kUSD"]
        FIN_HH["uncompensated_loss_usd"] = FIN_HH["uncompensated_loss_kUSD"] * 1000.0

    # ---- Aggregate to tract level ----
    FIN_TRACT = aggregate_by_tract(FIN_HH, tract_col=tract_col, complete_schema=fixed_point)

    # ---- Tract-level premium breakdown ----
    tmp = FIN_HH.copy()
    tmp["identity"] = tmp["identity"].astype(str).str.lower()
    tmp["tract_geoid"] = tmp["tract_geoid"].astype(str)

    tmp["prem_s_usd"] = pd.to_numeric(tmp.get("premium_structure_kUSD", 0.0), errors="coerce").fillna(0.0) * 1000.0
    tmp["prem_c_usd"] = pd.to_numeric(tmp.get("premium_contents_kUSD", 0.0), errors="coerce").fillna(0.0) * 1000.0
    # Per-tenure payout / OOP — Fig5 finance needs per-HH averages and rate
    # metrics by tenure. Finance module only emits household-level detail
    # (finance_households_*.csv), which is skipped in summary mode, so we must
    # aggregate the tract-level per-tenure totals here.
    # Unit: kUSD columns are in thousands of USD; convert to USD before summing.
    tmp["pay_usd"] = pd.to_numeric(tmp.get("payout_total_kUSD", 0.0), errors="coerce").fillna(0.0) * 1000.0
    tmp["oop_usd"] = pd.to_numeric(tmp.get("oop_total_kUSD", 0.0), errors="coerce").fillna(0.0) * 1000.0

    o = (
        tmp[tmp["identity"] == "owner"]
        .groupby("tract_geoid")[["prem_s_usd", "prem_c_usd", "pay_usd", "oop_usd"]]
        .sum()
        .rename(columns={
            "prem_s_usd": "owner_premium_structure_usd",
            "prem_c_usd": "owner_premium_contents_usd",
            "pay_usd": "owner_payout_total_usd",
            "oop_usd": "owner_oop_total_usd",
        })
    )
    r = (
        tmp[tmp["identity"] == "renter"]
        .groupby("tract_geoid")[["prem_c_usd", "pay_usd", "oop_usd"]]
        .sum()
        .rename(columns={
            "prem_c_usd": "renter_premium_contents_usd",
            "pay_usd": "renter_payout_total_usd",
            "oop_usd": "renter_oop_total_usd",
        })
    )

    prem_tract = o.join(r, how="outer").fillna(0.0).reset_index()
    prem_tract["owner_premium_total_usd"] = (
        prem_tract["owner_premium_structure_usd"] + prem_tract["owner_premium_contents_usd"]
    )
    prem_tract["renter_premium_total_usd"] = prem_tract["renter_premium_contents_usd"]

    FIN_TRACT = FIN_TRACT.merge(prem_tract, on="tract_geoid", how="left")
    if fixed_point:
        uncompensated = FIN_HH.groupby(tract_col, as_index=False)["uncompensated_loss_kUSD"].sum()
        FIN_TRACT = FIN_TRACT.merge(uncompensated, on=tract_col, how="left", validate="one_to_one")
        FIN_TRACT["uncompensated_loss_usd"] = FIN_TRACT["uncompensated_loss_kUSD"] * 1000.0

    # ---- Save complete CSV outputs ----
    if save_csv and output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        out_hh = FIN_HH.copy()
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
