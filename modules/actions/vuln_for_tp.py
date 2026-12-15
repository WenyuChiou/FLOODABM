"""Flood vulnerability at each household’s assigned exposure point."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def compute_losses_quick(
    cat_in: pd.DataFrame,
    modules_root: Path,
    FFE_ft: float,
) -> pd.DataFrame:
    """Compute flood losses for all households using vulnerability curves.

    Args:
        cat_in: Household exposure, depth and first-floor height
        modules_root: Path to modules/ directory
        FFE_ft: Study fallback in feet, already resolved per household by NSIStudy

    Returns:
        DataFrame with original columns plus:
        - gross_structure_loss: Structure damage in kUSD
        - gross_contents_loss: Contents damage in kUSD
        - gross_total: Total damage in kUSD
    """
    from modules.vulnerability.vulnerability import Vulnerability
    # Use ffe_ft=0 here since we pass per-row FFE in damage calls
    v = Vulnerability(ffe_ft=0.0)

    # Vectorized batch computation (Vulnerability accepts arrays)
    depth_m_arr = cat_in["depth_m"].to_numpy(dtype=float)
    ffe_arr = cat_in["ffe_ft_adjust"].to_numpy(dtype=float)
    rcv_arr = cat_in["rcv_kUSD"].to_numpy(dtype=float)
    con_arr = cat_in["contents_kUSD"].to_numpy(dtype=float)

    # Replace NaN with 0 for safe computation
    rcv_arr = np.nan_to_num(rcv_arr, nan=0.0)
    con_arr = np.nan_to_num(con_arr, nan=0.0)

    # Structure damage (batch)
    s_dmg, _ = v.structure_damage(rcv_arr, depth_m_arr, ffe_ft=ffe_arr)
    s_dmg = np.nan_to_num(s_dmg, nan=0.0)
    s_dmg[rcv_arr <= 0] = 0.0

    # Contents damage (batch)
    c_dmg, _ = v.contents_damage(con_arr, depth_m_arr, ffe_ft=ffe_arr)
    c_dmg = np.nan_to_num(c_dmg, nan=0.0)
    c_dmg[con_arr <= 0] = 0.0

    out = cat_in.reset_index(drop=True).copy()
    out["gross_structure_loss"] = s_dmg
    out["gross_contents_loss"] = c_dmg
    out["gross_total"] = s_dmg + c_dmg
    return out


def compute_fixed_point_losses(
    state: pd.DataFrame,
    event_depths: pd.DataFrame,
    *,
    modules_root: Path,
    ffe_ft: float,
    owner_contents_ratio: float,
    foundation_ft: pd.Series,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Join event depths by household ID and calculate gross losses in kUSD.

    Use the current elevation and assets. Owner losses include structure
    and contents, and renter losses cover contents. Return the event ledger
    and a tract loss-to-assets ratio for tract diagnostics.
    """
    if not np.isfinite([ffe_ft, owner_contents_ratio]).all() or min(ffe_ft, owner_contents_ratio) < 0:
        raise ValueError("Fixed-point floor height and contents ratio must be finite and nonnegative")
    if len(state) != len(event_depths) or not state["i"].is_unique:
        raise ValueError("Fixed-point event requires exactly one depth per active household")
    event = state.merge(event_depths, on="i", how="left", sort=False, validate="one_to_one")
    numeric_cols = ["event_depth_m", "elev_ft_total", "rcv_kUSD", "contents_kUSD"]
    numeric = event[numeric_cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or numeric.lt(0).any().any():
        raise ValueError("Fixed-point depths, elevation, and asset values must be finite and nonnegative")
    event[numeric_cols] = numeric
    owner = event["group"].eq("owner")
    if not (owner | event["group"].eq("renter")).all():
        raise ValueError("Fixed-point tenure must be owner or renter")
    fill_contents = owner & event["contents_kUSD"].eq(0)
    event.loc[fill_contents, "contents_kUSD"] = (
        owner_contents_ratio * event.loc[fill_contents, "rcv_kUSD"]
    )
    cat = event[["event_depth_m", "rcv_kUSD", "contents_kUSD"]].rename(
        columns={"event_depth_m": "depth_m"}
    )
    # The study resolves the foundation at the current point after every move.
    base_height = pd.to_numeric(event["i"].map(foundation_ft), errors="raise")
    if not np.isfinite(base_height).all() or base_height.lt(0).any():
        raise ValueError("Foundation heights must be finite and nonnegative")
    event["effective_ffe_ft"] = base_height + event["elev_ft_total"]
    cat["ffe_ft_adjust"] = base_height + event["elev_ft_total"]
    cat.loc[~owner, "rcv_kUSD"] = 0.0
    losses = compute_losses_quick(cat, modules_root, ffe_ft)
    dry = event["event_depth_m"].eq(0)
    event["gross_structure_loss_kUSD"] = losses["gross_structure_loss"].where(~dry, 0.0)
    event["gross_contents_loss_kUSD"] = losses["gross_contents_loss"].where(~dry, 0.0)
    event["gross_total_kUSD"] = event["gross_structure_loss_kUSD"] + event["gross_contents_loss_kUSD"]
    tract = (
        event[["tract_geoid", "gross_total_kUSD"]]
        .assign(eligible_asset_kUSD=cat["rcv_kUSD"] + cat["contents_kUSD"])
        .groupby("tract_geoid")[["gross_total_kUSD", "eligible_asset_kUSD"]]
        .sum()
    )
    ratios = tract["gross_total_kUSD"].div(tract["eligible_asset_kUSD"].where(
        tract["eligible_asset_kUSD"] > 0
    )).fillna(0.0).clip(0.0, 1.0)
    return event, ratios.to_dict()
