"""Fixed exposure-point action dynamics.

This module deliberately does not synthesize households or locations.  Every
realized renter move consumes one of the supplied, eligible rental units.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


_POINT_COLUMNS = (
    "tract_geoid",
    "group",
    "longitude",
    "latitude",
    "inside_SFHA",
    "site_id",
    "location_source",
)


def _stable_key(value: Any) -> tuple[str, str]:
    """Sort mixed identifiers without depending on input row order."""
    return (type(value).__name__, str(value))


def _rng_for(destination_seed: int, year: int, household_id: Any) -> np.random.Generator:
    payload = f"{int(destination_seed)}\0{int(year)}\0{household_id!r}".encode("utf-8")
    entropy = np.frombuffer(hashlib.sha256(payload).digest()[:16], dtype=np.uint32)
    return np.random.default_rng(entropy)


def _points_by_id(points: pd.DataFrame) -> pd.DataFrame:
    pts = points.copy()
    if "exposure_point_id" in pts.columns:
        pts = pts.set_index("exposure_point_id", drop=True)
    if pts.index.name != "exposure_point_id":
        pts.index = pts.index.rename("exposure_point_id")
    missing = [column for column in _POINT_COLUMNS if column not in pts.columns]
    if missing:
        raise ValueError(f"points missing required columns: {missing}")
    if pts.index.has_duplicates or pts.index.isna().any():
        raise ValueError("points exposure_point_id index must be unique and non-null")
    return pts


def apply_fixed_point_actions(
    dec: pd.DataFrame,
    state: pd.DataFrame,
    *,
    points: pd.DataFrame,
    point_depths: pd.Series,
    rental_slots: pd.DataFrame,
    destination_seed: int,
    year: int,
    elevation_ft: float,
    apply_rl: bool = True,
    apply_bp: bool = True,
    k_best: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Apply EH, BP and RL after the current event at fixed exposure points.

    The returned decision table contains immutable origin audit fields plus the
    attempted/realized relocation result.  A relocation is possible only from
    a valid real rental unit into a currently available real rental unit at a
    distinct exposure point with a permitted current-event depth.
    """
    pts = _points_by_id(points)
    required_slots = {"unit_id", "exposure_point_id"}
    if not required_slots.issubset(rental_slots.columns):
        raise ValueError(f"rental_slots missing required columns: {sorted(required_slots - set(rental_slots.columns))}")
    slots = rental_slots.loc[:, ["unit_id", "exposure_point_id"]].copy()
    if slots["unit_id"].isna().any() or slots["unit_id"].duplicated().any():
        raise ValueError("rental_slots unit_id must be unique and non-null")
    unknown_slot_points = ~slots["exposure_point_id"].isin(pts.index)
    if unknown_slot_points.any():
        raise ValueError("rental_slots references unknown exposure_point_id values")
    if "i" not in state.columns or state["i"].duplicated().any():
        raise ValueError("state.i must be present and unique")
    if "i" not in dec.columns or dec["i"].duplicated().any():
        raise ValueError("dec.i must be present and unique")
    if "action" not in dec.columns or "group" not in dec.columns:
        raise ValueError("dec must contain action and group")
    if "exposure_point_id" not in state.columns:
        raise ValueError("state must contain exposure_point_id")
    state_ids = set(state["i"].tolist())
    decision_ids = set(dec["i"].tolist())
    if state_ids != decision_ids:
        raise ValueError("state.i and dec.i must contain the same household IDs")
    state_groups = state.set_index("i")["group"].astype(str).str.lower()
    decision_groups = dec.set_index("i")["group"].astype(str).str.lower()
    if not state_groups.isin({"owner", "renter"}).all() or not decision_groups.isin({"owner", "renter"}).all():
        raise ValueError("state and dec groups must contain only owner/renter")
    if not state_groups.sort_index().equals(decision_groups.sort_index()):
        raise ValueError("state and decision groups do not match by household ID")
    known_state_points = state["exposure_point_id"].isin(pts.index)
    expected_groups = state.loc[known_state_points, "exposure_point_id"].map(pts["group"]).astype(str).str.lower()
    actual_groups = state.loc[known_state_points, "group"].astype(str).str.lower()
    if not actual_groups.reset_index(drop=True).equals(expected_groups.reset_index(drop=True)):
        raise ValueError("state household group conflicts with its exposure point group")
    if not slots["exposure_point_id"].map(pts["group"]).astype(str).str.lower().eq("renter").all():
        raise ValueError("rental_slots must reference renter exposure points")
    if int(k_best) < 1:
        raise ValueError("k_best must be at least 1")
    if not np.isfinite(float(elevation_ft)) or float(elevation_ft) < 0:
        raise ValueError("elevation_ft must be finite and non-negative")

    depths = pd.to_numeric(point_depths, errors="coerce").reindex(pts.index)
    st = state.copy().reset_index(drop=True)
    out = dec.copy().reset_index(drop=True)
    state_by_i = st.set_index("i", drop=False)

    # Origin fields are copied before any mutation and remain available after BP.
    origin_fields = {
        "origin_i": "i",
        "origin_site_id": "site_id",
        "origin_unit_id": "unit_id",
        "origin_exposure_point_id": "exposure_point_id",
    }
    for audit_column, state_column in origin_fields.items():
        if state_column in state_by_i.columns:
            out[audit_column] = out["i"].map(state_by_i[state_column])
        else:
            out[audit_column] = pd.NA

    out["RL_attempted"] = False
    out["RL_realized"] = False
    out["RL_reason"] = pd.NA
    for column in ("destination_unit_id", "destination_exposure_point_id", "destination_site_id"):
        out[column] = pd.NA

    changes = {
        "moved_rl": 0,
        "backfilled_rl": 0,
        "removed_bp": 0,
        "backfilled_bp": 0,
        "elevated_eh": 0,
    }

    # EH is a one-time, fixed increment and never changes the exposure point.
    if "elev_ft_total" not in st.columns:
        st["elev_ft_total"] = 0.0
    if "eh_done" not in st.columns:
        st["eh_done"] = False
    st_by_i = st.set_index("i", drop=False)
    eh_rows = out.index[out["group"].astype(str).str.lower().eq("owner") & out["action"].eq("EH")]
    for row_index in eh_rows:
        household_id = out.at[row_index, "i"]
        if household_id not in st_by_i.index:
            continue
        if bool(st_by_i.at[household_id, "eh_done"]):
            out.at[row_index, "action"] = "DN"
            out.at[row_index, "ELEV_FT"] = 0.0
            out.at[row_index, "EH_recounted_as_DN"] = True
            continue
        base = pd.to_numeric(pd.Series([st_by_i.at[household_id, "elev_ft_total"]]), errors="coerce").fillna(0.0).iloc[0]
        st_by_i.at[household_id, "elev_ft_total"] = float(base) + float(elevation_ft)
        st_by_i.at[household_id, "eh_done"] = True
        out.at[row_index, "ELEV_FT"] = elevation_ft
        changes["elevated_eh"] += 1
    st = st_by_i.reset_index(drop=True)

    # Determine actual unit occupancy from active renters.  Duplicate occupancy
    # is invalid input because availability would otherwise be ambiguous.
    slot_point = slots.set_index("unit_id")["exposure_point_id"].to_dict()
    renter_mask = st["group"].astype(str).str.lower().eq("renter")
    occupied: dict[Any, Any] = {}
    if slot_point and "unit_id" in st.columns:
        for unit_id, household_id in st.loc[renter_mask, ["unit_id", "i"]].itertuples(
            index=False, name=None,
        ):
            if pd.isna(unit_id) or unit_id not in slot_point:
                continue
            if unit_id in occupied:
                raise ValueError(f"rental unit {unit_id!r} is occupied by multiple active renters")
            occupied[unit_id] = household_id
    free_by_point: dict[Any, set[Any]] = {}
    for unit_id, point_id in slot_point.items():
        if unit_id not in occupied:
            free_by_point.setdefault(point_id, set()).add(unit_id)

    # Stable household order and household-specific RNG make each choice immune
    # to decision/rental-slot input row ordering.
    rl_indices = out.index[
        out["group"].astype(str).str.lower().eq("renter") & out["action"].eq("RL")
    ].tolist()
    rl_indices.sort(key=lambda idx: _stable_key(out.at[idx, "i"]))
    st_by_i = st.set_index("i", drop=False)
    for row_index in rl_indices:
        household_id = out.at[row_index, "i"]
        out.at[row_index, "RL_attempted"] = True
        if not apply_rl:
            out.at[row_index, "RL_reason"] = "disabled"
            continue
        if household_id not in st_by_i.index:
            out.at[row_index, "RL_reason"] = "missing_household"
            continue
        origin = st_by_i.loc[household_id]
        origin_point = origin.get("exposure_point_id", pd.NA)
        origin_unit = origin.get("unit_id", pd.NA)
        if pd.isna(origin_point) or origin_point not in pts.index:
            out.at[row_index, "RL_reason"] = "invalid_origin_point"
            continue
        is_proxy_origin = (
            pd.isna(origin_unit)
            and origin.get("position_status", pd.NA) == "proxy_exposure"
            and pd.isna(origin.get("site_id", pd.NA))
            and origin.get("donor_site_id", pd.NA) == origin_point
        )
        is_real_origin = (
            not pd.isna(origin_unit)
            and origin.get("position_status", pd.NA) == "assigned_building"
            and origin_unit in slot_point
            and slot_point[origin_unit] == origin_point
            and occupied.get(origin_unit) == household_id
        )
        if not is_proxy_origin and not is_real_origin:
            out.at[row_index, "RL_reason"] = "invalid_origin_slot"
            continue
        origin_depth = depths.get(origin_point, np.nan)
        if not np.isfinite(origin_depth) or float(origin_depth) < 0:
            out.at[row_index, "RL_reason"] = "invalid_origin_depth"
            continue

        if not free_by_point:
            out.at[row_index, "RL_reason"] = "no_available_rental_slot"
            continue
        available_points = pd.DataFrame(
            [
                (point_id, depths.get(point_id, np.nan))
                for point_id, units in free_by_point.items()
                if units and point_id != origin_point
            ],
            columns=["exposure_point_id", "depth"],
        )
        if not available_points.empty:
            available_points = available_points.loc[
                np.isfinite(available_points["depth"]) & available_points["depth"].ge(0)
            ]
        if float(origin_depth) == 0.0:
            available_points = available_points.loc[available_points["depth"].eq(0.0)]
            no_destination_reason = "no_available_dry_point"
        else:
            available_points = available_points.loc[available_points["depth"].lt(float(origin_depth))]
            no_destination_reason = "no_available_shallower_point"
        if available_points.empty:
            out.at[row_index, "RL_reason"] = no_destination_reason
            continue

        # Rank unique points by current-event depth.  Capacity does not give a
        # point extra lottery weight; a unit is selected only after the point.
        point_choices = (
            available_points
            .assign(_sort=lambda frame: frame["exposure_point_id"].map(_stable_key))
            .sort_values(["depth", "_sort"], kind="mergesort")
            .head(int(k_best))
        )
        choice_rng = _rng_for(destination_seed, year, household_id)
        chosen_point = point_choices.iloc[int(choice_rng.integers(len(point_choices)))]["exposure_point_id"]
        unit_choices = sorted(free_by_point[chosen_point], key=_stable_key)
        chosen_unit = unit_choices[int(choice_rng.integers(len(unit_choices)))]

        destination = pts.loc[chosen_point]
        for column in _POINT_COLUMNS:
            st_by_i.at[household_id, column] = destination[column]
        st_by_i.at[household_id, "unit_id"] = chosen_unit
        st_by_i.at[household_id, "exposure_point_id"] = chosen_point
        st_by_i.at[household_id, "position_status"] = "assigned_building"
        if "donor_site_id" in st_by_i.columns:
            st_by_i.at[household_id, "donor_site_id"] = pd.NA
        free_by_point[chosen_point].remove(chosen_unit)
        if not free_by_point[chosen_point]:
            del free_by_point[chosen_point]
        if is_real_origin:
            del occupied[origin_unit]
            free_by_point.setdefault(origin_point, set()).add(origin_unit)
        occupied[chosen_unit] = household_id

        out.at[row_index, "RL_realized"] = True
        out.at[row_index, "RL_reason"] = "realized"
        out.at[row_index, "destination_unit_id"] = chosen_unit
        out.at[row_index, "destination_exposure_point_id"] = chosen_point
        out.at[row_index, "destination_site_id"] = destination["site_id"]
        changes["moved_rl"] += 1

    st = st_by_i.reset_index(drop=True)

    # Buyout takes effect only in state_next, after this event and its decision.
    if apply_bp:
        bp_ids = set(
            out.loc[
                out["group"].astype(str).str.lower().eq("owner") & out["action"].eq("BP"),
                "i",
            ].tolist()
        )
        present = set(st["i"].tolist())
        removed = bp_ids & present
        if removed:
            st = st.loc[~st["i"].isin(removed)].reset_index(drop=True)
        changes["removed_bp"] = len(removed)

    out["action_realized"] = out["action"]
    rejected_rl = out["action"].eq("RL") & ~out["RL_realized"]
    disabled_bp = out["action"].eq("BP") & (not apply_bp)
    out.loc[rejected_rl | disabled_bp, "action_realized"] = "DN"
    return out, st, changes
