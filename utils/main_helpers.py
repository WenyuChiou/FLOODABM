"""Tract diagnostics and action counts derived from household events."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _action_share_owner_renter_by_tract(dec: pd.DataFrame) -> pd.DataFrame:
    """
    Return: Annual x Per Tract "Owner specific column" + "Renter specific column" summary table
    Columns:
      year, tract_geoid,
      owner_N_total, owner_n_FI..owner_n_DN, owner_share_FI..owner_share_DN,
      renter_N_total, renter_n_FI..renter_n_DN, renter_share_FI..renter_share_DN
    """
    d = dec.copy()
    d["tract_geoid"] = d["tract_geoid"].astype(str)
    d["group"] = d["group"].str.lower().map({"owner": "owner", "renter": "renter"}).fillna("owner")
    d["action"] = d["action"].astype(str)

    OWNER_ACTIONS  = ["FI", "EH", "BP", "DN"]
    RENTER_ACTIONS = ["FI", "RL", "DN"]

    out_list = []
    for (yy, tg), gdf in d.groupby(["year", "tract_geoid"]):
        # owner
        g_owner = gdf[gdf["group"].isin(["owner", "homeowner"])]
        cnt_o = g_owner.groupby("action").size().reindex(OWNER_ACTIONS, fill_value=0)
        N_owner = int(cnt_o.sum())
        row = {"year": yy, "tract_geoid": tg, "owner_N_total": N_owner}
        for a in OWNER_ACTIONS:
            row[f"owner_n_{a}"] = int(cnt_o.get(a, 0))
            row[f"owner_share_{a}"] = (row[f"owner_n_{a}"] / N_owner) if N_owner > 0 else 0.0

        # renter
        g_renter = gdf[gdf["group"] == "renter"]
        cnt_r = g_renter.groupby("action").size().reindex(RENTER_ACTIONS, fill_value=0)
        N_renter = int(cnt_r.sum())
        row["renter_N_total"] = N_renter
        for a in RENTER_ACTIONS:
            row[f"renter_n_{a}"] = int(cnt_r.get(a, 0))
            row[f"renter_share_{a}"] = (row[f"renter_n_{a}"] / N_renter) if N_renter > 0 else 0.0

        out_list.append(row)

    return pd.DataFrame(out_list)


def build_flood_bookkeeping_rows(
    year: int, TRACTS: list[str], ratio_raw: dict, ratio_used: dict, dmap: dict,
    THR_OWNER: float, THR_RENTER: float, DEPTH_THRESHOLD_M: float | None
) -> list[dict]:
    """Build flood status rows for each tract in this year."""
    rows = []
    for t in sorted(set(TRACTS) | set(map(str, ratio_raw.keys()))):
        r = float(ratio_raw.get(t, 0.0))
        ru = float(ratio_used.get(t, 0.0))
        dep = float(dmap.get(t, np.nan))
        is_shock = (ru > 0.0)
        is_flood_owner = (ru >= THR_OWNER)
        is_flood_renter = (ru >= THR_RENTER)
        is_flood_any = is_flood_owner or is_flood_renter
        if DEPTH_THRESHOLD_M is not None and np.isfinite(dep):
            is_flood_owner = is_flood_owner and (dep >= float(DEPTH_THRESHOLD_M))
            is_flood_renter = is_flood_renter and (dep >= float(DEPTH_THRESHOLD_M))
            is_flood_any = is_flood_owner or is_flood_renter
        rows.append({
            "year": year, "tract_geoid": t, "ratio": r, "ratio_used": ru,
            "depth_m": dep, "is_shock": is_shock,
            "is_flood_owner": is_flood_owner, "is_flood_renter": is_flood_renter, "is_flood_any": is_flood_any,
        })
    return rows


def fixed_action_panel_row(
    year: int, decisions: pd.DataFrame | None, next_state: pd.DataFrame, *, active: pd.DataFrame
) -> dict[str, int]:
    """Aggregate the live action categories needed by the cumulative-status plot."""
    owned = active["group"].eq("owner")
    owner_n = int(owned.sum())
    renter_n = len(active) - owner_n
    insured = [] if decisions is None else decisions.loc[decisions["action"].eq("FI"), "i"]
    owners_next = next_state.loc[next_state["group"].eq("owner"), ["i", "eh_done"]]
    eh = owners_next["eh_done"].astype(bool)
    fi = owners_next["i"].isin(insured)
    renter_fi = renter_rl = 0
    if decisions is not None:
        renter_dec = decisions.loc[decisions["group"].eq("renter")]
        renter_fi = int(renter_dec["action"].eq("FI").sum())
        renter_rl = int(renter_dec["action_realized"].eq("RL").sum())
    return {
        "year": year, "owner_n": owner_n, "owner_both": int((eh & fi).sum()),
        "owner_eh": int((eh & ~fi).sum()), "owner_fi": int((~eh & fi).sum()),
        "owner_bp": owner_n - len(owners_next), "owner_dn": int((~eh & ~fi).sum()),
        "renter_n": renter_n, "renter_fi": renter_fi, "renter_rl": renter_rl,
        "renter_dn": renter_n - renter_fi - renter_rl,
    }


def action_shares(dec: pd.DataFrame, STATE_NEXT: pd.DataFrame) -> pd.DataFrame:
    """Compute per-tract action shares and elevation coverage."""
    action_columns = ["year", "tract_geoid", "group", "action"]
    actions = dec[action_columns]
    if "action_realized" in dec:
        actions = actions.assign(action=dec["action_realized"])
    if actions.empty:
        groups = {"owner": ("FI", "EH", "BP", "DN"), "renter": ("FI", "RL", "DN")}
        columns = ["year", "tract_geoid"]
        for group, group_actions in groups.items():
            columns.append(f"{group}_N_total")
            for action in group_actions:
                columns += [f"{group}_n_{action}", f"{group}_share_{action}"]
        if "RL_attempted" in dec:
            columns.append("renter_n_RL_attempted")
        return pd.DataFrame(columns=columns + ["eh_coverage_owner_cum"])
    split_tbl = _action_share_owner_renter_by_tract(actions)
    if "RL_attempted" in dec:
        attempts = dec.assign(tract_geoid=dec["tract_geoid"].astype(str)).groupby(
            ["year", "tract_geoid"]
        )["RL_attempted"].sum().rename("renter_n_RL_attempted")
        split_tbl = split_tbl.join(attempts, on=["year", "tract_geoid"], validate="one_to_one")
    owners = STATE_NEXT.loc[
        STATE_NEXT["group"].str.lower().eq("owner"), ["tract_geoid"]
    ].assign(eh_done=STATE_NEXT.get("eh_done", False))
    owners["tract_geoid"] = owners["tract_geoid"].astype(str)
    cov = (
        owners.groupby("tract_geoid", dropna=False)["eh_done"].agg(
            eh_covered=lambda s: s.astype(bool).sum(), n_owner="size"
        ).reset_index()
    )
    cov["eh_coverage_owner_cum"] = (cov["eh_covered"] / cov["n_owner"]).fillna(0.0)
    split_tbl = split_tbl.merge(cov[["tract_geoid","eh_coverage_owner_cum"]], on="tract_geoid", how="left")
    split_tbl["eh_coverage_owner_cum"] = split_tbl["eh_coverage_owner_cum"].fillna(0.0)
    return split_tbl
