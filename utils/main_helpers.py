"""Helper functions for main.py year-loop operations."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from utils._helpers import (
    _standardize_has_FI_from_dec,
    _action_share_owner_renter_by_tract,
    finalize_has_fi,
)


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


def save_decisions_and_update_prev(
    dec: pd.DataFrame, STATE: pd.DataFrame, year: int, DEC_DIR: Path, *, save_detail: bool = True
) -> pd.DataFrame:
    """Return next-year insurance and optionally save household decisions."""
    if save_detail:
        if {"i", "i_orig", "hh_idx_within_group"}.issubset(STATE.columns):
            dec = dec.merge(STATE[["i", "i_orig", "hh_idx_within_group"]], on="i", how="left")
        dec.to_csv(DEC_DIR / f"decisions_mgmix_{year}.csv", index=False, encoding="utf-8-sig")
    return _standardize_has_FI_from_dec(dec).sort_values("i").reset_index(drop=True)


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


def save_action_shares(
    table: pd.DataFrame, year: int, decisions_dir: Path,
) -> None:
    table.to_csv(decisions_dir / f"action_share_owner_renter_tract_{year}.csv", index=False, encoding="utf-8-sig")


def append_tp_trajectory(
    psy_df: pd.DataFrame, year: int, tp_rows: list[dict]
) -> None:
    """Append TP trajectory records for this year."""
    tprec = psy_df[["tract_geoid","TP_owner","TP_renter"]].copy()
    tprec["year"] = year
    tprec["phase"] = "after"
    tp_rows.extend(tprec[["year","tract_geoid","TP_owner","TP_renter","phase"]].to_dict("records"))


def advance_state_for_next_year(
    STATE: pd.DataFrame, STATE_NEXT: pd.DataFrame, year: int,
    OWNER_SHARE: dict | None = None,
) -> pd.DataFrame:
    """Mark backfill households and prepare state for next year.

    Backfill households (from RL/BP dynamics) get default psych values
    sampled from their group's Beta distributions.
    """
    prev_ids = set(STATE["i"].astype(int))
    STATE = STATE_NEXT.copy()
    STATE["tract_geoid"] = STATE["tract_geoid"].astype(str)
    if "elev_ft_total" not in STATE.columns:
        STATE["elev_ft_total"] = 0.0
    STATE["elev_ft_total"] = pd.to_numeric(STATE["elev_ft_total"], errors="coerce").fillna(0.0)
    new_mask = ~STATE["i"].astype(int).isin(prev_ids)
    if "is_backfill" not in STATE.columns:
        STATE["is_backfill"] = False
    if "year_created" not in STATE.columns:
        STATE["year_created"] = np.nan
    STATE.loc[new_mask, "is_backfill"] = True
    STATE.loc[new_mask, "year_created"] = year
    STATE.loc[new_mask, "elev_ft_total"] = 0.0

    # Initialize psych columns for backfill households
    if new_mask.any():
        from modules.actions.tp import (
            BETA_PARAMS_OWNER_DEFAULT, BETA_PARAMS_RENTER_DEFAULT,
        )
        rng_bf = np.random.RandomState(int(year) * 1000 + new_mask.sum())
        new_idx = STATE.index[new_mask]
        new_grp = STATE.loc[new_idx, "group"].astype(str).str.lower()
        for var in ["TP", "CP", "SP", "SC", "PA"]:
            init_col = f"{var}_init"
            if init_col not in STATE.columns:
                continue
            for grp_name, beta_dict in [("owner", BETA_PARAMS_OWNER_DEFAULT),
                                         ("renter", BETA_PARAMS_RENTER_DEFAULT)]:
                grp_mask = new_grp.eq(grp_name)
                n_grp = grp_mask.sum()
                if n_grp > 0:
                    a, b = beta_dict.get(var, (2.0, 2.0))
                    STATE.loc[new_idx[grp_mask], init_col] = rng_bf.beta(
                        max(a, 1e-6), max(b, 1e-6), size=n_grp
                    )
        # Set live TP = TP_init for backfill; t_clock = 0
        if "TP" in STATE.columns and "TP_init" in STATE.columns:
            STATE.loc[new_idx, "TP"] = STATE.loc[new_idx, "TP_init"].astype(float)
        if "t_clock" in STATE.columns:
            STATE.loc[new_idx, "t_clock"] = 0.0

    return STATE


def save_next_year_state(
    STATE: pd.DataFrame, year: int, dec_prev: pd.DataFrame, STATES_DIR: Path
) -> None:
    """Save next-year state snapshot with sticky FI."""
    STATE_OUT = STATE.copy()
    STATE_OUT["tract_geoid"] = STATE_OUT["tract_geoid"].astype(str)
    STATE_OUT.insert(1, "year", year + 1)
    STATE_OUT = finalize_has_fi(STATE_OUT, dec_prev=dec_prev, sticky=False)
    STATE_OUT.to_csv(STATES_DIR / f"state_next_{year+1}.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Final state (year {year+1}) saved to: {STATES_DIR / f'state_next_{year+1}.csv'}")


def handle_no_action_year(
    STATE: pd.DataFrame, year: int, DEC_DIR: Path, tp_rows: list[dict], TRACT_PSY: pd.DataFrame | None,
    *, save_detail: bool = True, include_annual_counts: bool = False,
    action_tables: list[pd.DataFrame] | None = None,
    save_annual_shares: bool | None = None,
) -> pd.DataFrame:
    """Record a no-adaptation year and carry event policies into the next year.

    Fixed-point counts retain the active household denominators. Collect
    tract action shares for the cross-year table when requested and write
    the annual compatibility CSV according to save_annual_shares.
    """
    dec = pd.DataFrame({
        "i": STATE["i"].astype(int),
        "tract_geoid": STATE["tract_geoid"].astype(str),
        "group": STATE["group"],
        "action": "None",
        "has_FI": pd.to_numeric(STATE.get("has_FI", 0), errors="coerce").fillna(0).astype(int),
    })
    if save_detail:
        dec.to_csv(DEC_DIR / f"decisions_mgmix_{year}.csv", index=False, encoding="utf-8-sig")

    if include_annual_counts:
        # A no-action year still has an active population and actual denominators.
        shares = action_shares(dec.assign(year=year, action="DN"), STATE)
        if action_tables is not None:
            action_tables.append(shares)
        write_year = action_tables is None if save_annual_shares is None else save_annual_shares
        if write_year:
            save_action_shares(shares, year, DEC_DIR)
        return dec[["i", "has_FI"]].sort_values("i").reset_index(drop=True)

    split_tbl = pd.DataFrame({"tract_geoid": sorted(set(STATE["tract_geoid"].astype(str)))})
    for col in [
        "owner_share_FI","owner_share_EH","owner_share_BP","owner_share_DN",
        "renter_share_FI","renter_share_RL","renter_share_DN","eh_coverage_owner_cum",
    ]:
        split_tbl[col] = 0.0
    split_tbl.to_csv(DEC_DIR / f"action_share_owner_renter_tract_{year}.csv", index=False, encoding="utf-8-sig")

    if TRACT_PSY is not None:
        append_tp_trajectory(TRACT_PSY, year, tp_rows)

    return dec[["i","has_FI"]].sort_values("i").reset_index(drop=True)
