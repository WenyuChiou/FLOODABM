"""Annual settlement using event-year policies only."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from .core import apply_financials
from .aggregation import aggregate_by_tract


def run_finance_for_year(
    *,
    year: int,
    state_event: pd.DataFrame,
    policy: Dict,
    tract_col: str = "tract_geoid",
    premium: Optional[Dict[str, Any]] = None,
    owner_contents_ratio: float = 0.57,
    owner_insures_both: bool = False,
    include_household_usd: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Settle an event and return the household and tract finance ledgers.

    Use the current point and policy before the next decision.
    """
    finance_cols = {
        "i", "group", "identity", tract_col, "has_FI", "event_depth_m",
        "rcv_kUSD", "contents_kUSD", "gross_structure_loss_kUSD", "gross_contents_loss_kUSD",
        "limit_structure_kUSD", "deductible_structure_kUSD", "limit_contents_kUSD",
        "deductible_contents_kUSD",
    }
    df = state_event.loc[:, state_event.columns.isin(finance_cols)].copy()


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

    FIN_HH = apply_financials(
        df,
        policy=policy,
        premium=premium,
        owner_insures_both=owner_insures_both,
        include_usd=include_household_usd,
    )
    FIN_HH["uncompensated_loss_kUSD"] = FIN_HH["gross_total_kUSD"] - FIN_HH["payout_total_kUSD"]
    if include_household_usd:
        FIN_HH["uncompensated_loss_usd"] = FIN_HH["uncompensated_loss_kUSD"] * 1000.0

    return FIN_HH, aggregate_by_tract(FIN_HH, tract_col=tract_col)
