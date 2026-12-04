"""
Finance Aggregation - Tract-level aggregation of household financials.

This module provides:
- detect_tract_column(): Auto-detect tract column name
- aggregate_by_tract(): Aggregate household-level data to tract level
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

__all__ = ["aggregate_by_tract", "detect_tract_column"]


def detect_tract_column(df: pd.DataFrame) -> Optional[str]:
    """
    Auto-detect tract column name from DataFrame.
    
    Searches for common column names like 'CensusTract', 'tract_geoid', 'GEOID'.
    """
    for cand in ["CensusTract", "tract_geoid", "tract_geoid10", "GEOID", "geoid"]:
        if cand in df.columns:
            return cand
    # try to detect GEOID-like
    for c in df.columns:
        if "tract" in c.lower() or "geoid" in c.lower():
            return c
    return None


def aggregate_by_tract(
    hh: pd.DataFrame, tract_col: str = "tract_geoid", *, complete_schema: bool = False,
    fixed_point_finance: bool = False,
) -> pd.DataFrame:
    """Summarize the household event ledger in one row per tract.

    Input money columns are in kUSD. The output keeps kUSD and USD totals.
    Policyholders count event policies, and claims count households with a
    positive paid amount. complete_schema retains the standard columns
    after the last active household exits. fixed_point_finance adds tenure
    finance and uncompensated loss in the same reduction.
    """
    if hh is None or (hh.empty and not complete_schema):
        return pd.DataFrame(columns=[tract_col])

    # Keep only the columns used by the reduction. Household output may
    # also carry depth, policy details, and copies of the amounts in USD.
    amounts = (
        "gross_structure_loss", "gross_contents_loss", "payout_structure", "payout_contents",
        "oop_structure", "oop_contents", "premium_structure", "premium_contents",
    )
    aliases = ("CensusTract", "GEOID", "tract", "geoid", "tract_geoid10")
    source_tract = tract_col
    if tract_col not in hh.columns:
        source_tract = next((column for column in aliases if column in hh.columns), tract_col)
    columns = {source_tract, "identity", "has_FI", "has_claim", *amounts}
    columns.update(f"{column}_kUSD" for column in amounts)
    if fixed_point_finance:
        columns.update(("payout_total_kUSD", "oop_total_kUSD", "uncompensated_loss_kUSD"))
    df = hh.loc[:, hh.columns.isin(columns)].copy()
    if source_tract != tract_col:
        df = df.rename(columns={source_tract: tract_col})
    df[tract_col] = df[tract_col].astype(str)

    # Identity flags
    ident = df.get("identity", "").astype(str).str.lower()
    df["_is_owner"] = (ident == "owner").astype(int)
    df["_is_renter"] = (ident == "renter").astype(int)

    # Helper: Ensure *_kUSD components exist
    def _ensure_kusd(modern: str, legacy: str):
        if modern in df.columns:
            df[modern] = pd.to_numeric(df[modern], errors="coerce").fillna(0.0)
        elif legacy in df.columns:
            df[modern] = pd.to_numeric(df[legacy], errors="coerce").fillna(0.0)
        else:
            df[modern] = 0.0

    for column in amounts:
        _ensure_kusd(f"{column}_kUSD", column)

    # Policy flag
    if "has_FI" in df.columns:
        df["has_FI"] = pd.to_numeric(df["has_FI"], errors="coerce").fillna(0).astype(int)
    else:
        df["has_FI"] = 0

    # has_claim
    if "has_claim" in df.columns:
        df["has_claim"] = pd.to_numeric(df["has_claim"], errors="coerce").fillna(0).astype(int)
    else:
        df["has_claim"] = 0

    # Per-row totals
    df["gross_total_row_kUSD"] = df["gross_structure_loss_kUSD"] + df["gross_contents_loss_kUSD"]
    df["owner_total_row_kUSD"] = df["gross_total_row_kUSD"] * df["_is_owner"]
    df["renter_total_row_kUSD"] = df["gross_total_row_kUSD"] * df["_is_renter"]

    fields = {f"{column}_kUSD": f"{column}_kUSD" for column in amounts}
    fields.update({
        "gross_total_kUSD": "gross_total_row_kUSD",
        "owner_gross_total_kUSD": "owner_total_row_kUSD",
        "renter_gross_total_kUSD": "renter_total_row_kUSD",
        "owner_households": "_is_owner",
        "renter_households": "_is_renter",
        "policyholders": "has_FI",
        "claims": "has_claim",
    })
    tenure_fields = {}
    if fixed_point_finance:
        for tenure, measures in (
            ("owner", ("premium_structure", "premium_contents", "payout_total", "oop_total")),
            ("renter", ("premium_contents", "payout_total", "oop_total")),
        ):
            for measure in measures:
                target = f"{tenure}_{measure}_usd"
                # Preserve the historical order: scale each household before summing.
                df[target] = (df[f"{measure}_kUSD"] * 1000.0).where(ident.eq(tenure), 0.0)
                tenure_fields[target] = target
        fields.update(tenure_fields)
        fields["uncompensated_loss_kUSD"] = "uncompensated_loss_kUSD"

    grp = df.groupby(tract_col, dropna=False)[list(fields.values())].sum()
    grp.columns = list(fields)
    grp = grp.reset_index()
    if fixed_point_finance:
        tenure = grp[list(tenure_fields)]
        # Tracts with neither tenure historically had no tenure finance record.
        tenure = tenure.where((grp["owner_households"] + grp["renter_households"]).gt(0))
        uncompensated = grp.pop("uncompensated_loss_kUSD")
        grp = grp.drop(columns=list(tenure_fields))

    # Derive totals
    grp["payout_total_kUSD"] = grp["payout_structure_kUSD"] + grp["payout_contents_kUSD"]
    grp["oop_total_kUSD"] = grp["oop_structure_kUSD"] + grp["oop_contents_kUSD"]
    grp["premium_total_kUSD"] = grp["premium_structure_kUSD"] + grp["premium_contents_kUSD"]
    grp["gross_total_kUSD"] = grp["gross_structure_loss_kUSD"] + grp["gross_contents_loss_kUSD"]
    grp["households"] = grp["owner_households"].astype(int) + grp["renter_households"].astype(int)

    # Convert to USD
    for col in [c for c in grp.columns if c.endswith("_kUSD")]:
        grp[col.replace("_kUSD", "_usd")] = pd.to_numeric(grp[col], errors="coerce").fillna(0.0) * 1000.0

    # Ensure count columns are integers
    for c in ("owner_households", "renter_households", "households", "policyholders", "claims"):
        if c in grp.columns:
            grp[c] = pd.to_numeric(grp[c], errors="coerce").fillna(0).astype(int)

    if fixed_point_finance:
        grp = pd.concat([grp, tenure], axis=1)
        grp["owner_premium_total_usd"] = grp["owner_premium_structure_usd"] + grp["owner_premium_contents_usd"]
        grp["renter_premium_total_usd"] = grp["renter_premium_contents_usd"]
        grp["uncompensated_loss_kUSD"] = uncompensated
        grp["uncompensated_loss_usd"] = uncompensated * 1000.0

    return grp
