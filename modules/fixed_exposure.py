"""Validated fixed-point household exposure inputs.

The loader deliberately keeps household state, point facts, and annual hazard
values separate.  This prevents a later relocation from accidentally retaining
the origin point's coordinates or SFHA flag and makes missing raster values an
explicit error for active households.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


_DEPTH_STATUSES = {
    "valid",
    "outside_extent",
    "raster_nodata",
    "invalid_raster_value",
}
_NONVALID_STATUSES = _DEPTH_STATUSES - {"valid"}
_POINT_COLUMNS = [
    "tract_geoid",
    "group",
    "longitude",
    "latitude",
    "inside_SFHA",
    "site_id",
    "location_source",
]
_COVERAGE_KEYS = [
    "tract_geoid",
    "group",
    "inside_SFHA",
    "position_status",
    "depth_coverage",
]


@dataclass(frozen=True)
class FixedExposure:
    """Canonical fixed-location exposure data for a set of source years."""

    state: pd.DataFrame
    points: pd.DataFrame
    depths: dict[int, pd.Series]
    rental_slots: pd.DataFrame
    coverage: pd.DataFrame

    def event_depths(self, state: pd.DataFrame, source_year: int) -> pd.DataFrame:
        """Return one event depth per household, failing on invalid active rows."""

        try:
            year = int(source_year)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid source year: {source_year!r}") from exc
        if year not in self.depths or year != source_year:
            raise ValueError(f"source year {source_year!r} was not loaded")
        required = {"i", "exposure_point_id"}
        missing = required - set(state.columns)
        if missing:
            raise ValueError(f"event state missing columns: {sorted(missing)}")

        ids = _integer_series(state["i"], "i", positive=True)
        if ids.duplicated().any():
            raise ValueError("event state contains duplicate i")
        point_ids = _clean_strings(state["exposure_point_id"])
        if "active" in state:
            active = _boolean_series(state["active"], "active")
        elif "is_active" in state:
            active = _boolean_series(state["is_active"], "is_active")
        else:
            active = pd.Series(True, index=state.index)

        known = point_ids.isin(self.points.index)
        bad_points = active & (~known | point_ids.isna())
        if bad_points.any():
            sample = point_ids[bad_points].head(5).tolist()
            raise ValueError(f"active households reference invalid exposure points: {sample}")

        event = point_ids.map(self.depths[year])
        bad_depth = active & (event.isna() | ~np.isfinite(event) | (event < 0))
        if bad_depth.any():
            sample = pd.DataFrame(
                {"i": ids[bad_depth], "exposure_point_id": point_ids[bad_depth]}
            ).head(5)
            raise ValueError(
                f"active households lack a valid depth for {year}: "
                f"{sample.to_dict('records')}"
            )
        # Inactive records are deliberately not exposed to hazard, even if their
        # former point remains present in the lookup.
        event = event.where(active)
        return (
            pd.DataFrame({"i": ids, "event_depth_m": event.astype(float)})
            .sort_values("i", kind="stable")
            .reset_index(drop=True)
        )


def load_fixed_exposure(
    path: Path,
    source_years: Iterable[int],
    *,
    coverage_mode: str = "strict",
    rental_slots_path: Path | None = None,
    rental_destination_points_path: Path | None = None,
) -> FixedExposure:
    """Load and validate a fixed-location household exposure CSV.

    ``strict`` requires every requested point-year for every household.
    ``complete_cohort`` retains only households whose point has a valid depth in
    every requested year; the coverage table accounts for both retained and
    excluded rows.
    """

    input_path = Path(path)
    if coverage_mode not in {"strict", "complete_cohort"}:
        raise ValueError("coverage_mode must be 'strict' or 'complete_cohort'")
    years = _normalise_years(source_years)
    raw = pd.read_csv(input_path, dtype={"tract_geoid": "string"})
    if raw.empty:
        raise ValueError("fixed exposure input is empty")

    depth_columns = [f"depth_m_{year}" for year in years]
    status_columns = [f"depth_status_{year}" for year in years]
    required = {
        "i",
        "group",
        "tract_geoid",
        "rcv_kUSD",
        "contents_kUSD",
        "eh_done",
        "has_FI",
        "inside_SFHA",
        "exposure_point_id",
        "position_status",
        "location_source",
        "site_id",
        "unit_id",
        "donor_site_id",
        "longitude",
        "latitude",
        "depth_coverage",
        *depth_columns,
        *status_columns,
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"fixed exposure input missing columns: {sorted(missing)}")

    raw = raw.copy()
    raw["i"] = _integer_series(raw["i"], "i", positive=True)
    if raw["i"].duplicated().any():
        raise ValueError("i must be unique")
    raw["group"] = _clean_strings(raw["group"])
    if raw["group"].isna().any() or not raw["group"].isin({"owner", "renter"}).all():
        raise ValueError("group must contain only owner or renter")
    raw["tract_geoid"] = _clean_strings(raw["tract_geoid"])
    if raw["tract_geoid"].isna().any() or not raw["tract_geoid"].str.fullmatch(r"\d{11}").all():
        raise ValueError("tract_geoid must be an 11-digit identifier")

    for column in ("rcv_kUSD", "contents_kUSD"):
        values = pd.to_numeric(raw[column], errors="coerce")
        if values.isna().any() or (~np.isfinite(values)).any() or (values < 0).any():
            raise ValueError(f"{column} must contain finite nonnegative values")
        raw[column] = values.astype(float)
    for column in ("eh_done", "has_FI", "inside_SFHA"):
        raw[column] = _boolean_series(raw[column], column)
    # The on-disk contract uses 0/1 for SFHA and insurance while eh_done is a
    # boolean.  Normalising all three makes downstream comparisons unambiguous.
    raw["inside_SFHA"] = raw["inside_SFHA"].astype("int8")
    raw["has_FI"] = raw["has_FI"].astype("int8")

    raw["exposure_point_id"] = _clean_strings(raw["exposure_point_id"])
    if raw["exposure_point_id"].isna().any():
        raise ValueError("exposure_point_id must be present")
    for column in ("position_status", "location_source", "site_id", "unit_id", "donor_site_id"):
        raw[column] = _clean_strings(raw[column])
    raw["longitude"] = pd.to_numeric(raw["longitude"], errors="coerce")
    raw["latitude"] = pd.to_numeric(raw["latitude"], errors="coerce")
    if (
        raw[["longitude", "latitude"]].isna().any().any()
        or (~np.isfinite(raw[["longitude", "latitude"]])).any().any()
        or not raw["longitude"].between(-180, 180).all()
        or not raw["latitude"].between(-90, 90).all()
    ):
        raise ValueError("longitude/latitude must be finite geographic coordinates")

    _validate_position_contract(raw)
    _validate_point_facts(raw)
    complete_points, depth_lookup = _validate_depth_payload(raw, years)
    included = raw["exposure_point_id"].isin(complete_points)
    if coverage_mode == "strict" and not included.all():
        bad = raw.loc[~included, ["i", "exposure_point_id"]].head(5)
        raise ValueError(
            "strict coverage requires valid depths for every requested year: "
            f"{bad.to_dict('records')}"
        )

    if not included.any():
        raise ValueError("No households have valid depths for every requested source year")
    coverage = _coverage_table(raw, included)
    kept = raw.loc[included].copy() if coverage_mode == "complete_cohort" else raw.copy()
    kept = kept.sort_values("i", kind="stable").reset_index(drop=True)

    point_source = _canonical_point_rows(raw)
    points = point_source.set_index("exposure_point_id")[_POINT_COLUMNS].sort_index()
    points.index.name = "exposure_point_id"
    depths = {
        year: depth_lookup[year].reindex(points.index).astype(float).rename(f"depth_m_{year}")
        for year in years
    }

    destination_ids = pd.Index([])
    if rental_destination_points_path is not None:
        destinations = _load_rental_destination_points(rental_destination_points_path, years, points)
        destination_ids = destinations.index
        points = pd.concat([points, destinations[_POINT_COLUMNS]]).sort_index()
        depths = {
            year: pd.concat([depth, destinations[depth.name]]).reindex(points.index)
            for year, depth in depths.items()
        }

    wide_columns = [
        column
        for column in kept.columns
        if column.startswith("depth_m_") or column.startswith("depth_status_")
    ]
    initial_location_details = [
        "unit_capacity_source", "occupancy_agreement", "donor_occupancy_agreement",
        "proxy_draw", "proxy_donor_pool_site_count", "valid_depth_years", "depth_coverage",
        "missing_depth_years",
    ]
    state = kept.drop(columns=wide_columns + initial_location_details, errors="ignore")
    rental_slots = _rental_slots(raw, kept, points, years, depths, rental_slots_path, destination_ids)
    return FixedExposure(
        state=state,
        points=points,
        depths=depths,
        rental_slots=rental_slots,
        coverage=coverage,
    )


def _normalise_years(source_years: Iterable[int]) -> tuple[int, ...]:
    try:
        raw_years = list(source_years)
    except TypeError as exc:
        raise ValueError("source_years must be a non-empty iterable of integers") from exc
    years: list[int] = []
    for value in raw_years:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("source_years must contain integers")
        try:
            year = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("source_years must contain integers") from exc
        if year != value:
            raise ValueError("source_years must contain integers")
        years.append(year)
    if not years:
        raise ValueError("source_years must not be empty")
    if len(set(years)) != len(years):
        raise ValueError("source_years must be unique")
    return tuple(sorted(years))


def _clean_strings(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    return values.mask(values.eq(""))


def _integer_series(series: pd.Series, name: str, *, positive: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    invalid = values.isna() | ~np.isfinite(values) | (values % 1 != 0)
    if positive:
        invalid |= values <= 0
    if invalid.any():
        raise ValueError(f"{name} must contain unique positive integers" if positive else f"{name} must contain integers")
    return values.astype("int64")


def _boolean_series(series: pd.Series, name: str) -> pd.Series:
    def parse(value: object) -> object:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer, float, np.floating)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1"}:
                return True
            if lowered in {"false", "0"}:
                return False
        return pd.NA

    parsed = series.map(parse)
    if parsed.isna().any():
        raise ValueError(f"{name} must contain only boolean or 0/1 values")
    return parsed.astype(bool)


def _validate_position_contract(raw: pd.DataFrame) -> None:
    allowed = {"assigned_building", "proxy_exposure"}
    if raw["position_status"].isna().any() or not raw["position_status"].isin(allowed).all():
        raise ValueError(f"position_status must be one of {sorted(allowed)}")
    actual = raw["position_status"].eq("assigned_building")
    proxy = ~actual
    if raw.loc[actual, ["site_id", "unit_id", "location_source"]].isna().any().any():
        raise ValueError("assigned buildings require site_id, unit_id, and location_source")
    if not raw.loc[actual, "site_id"].eq(raw.loc[actual, "exposure_point_id"]).all():
        raise ValueError("assigned building exposure_point_id must equal site_id")
    unit_sites = raw.loc[actual, "unit_id"].str.rsplit("/", n=1).str[0]
    if not unit_sites.eq(raw.loc[actual, "site_id"]).all():
        raise ValueError("assigned unit_id must belong to its site_id")
    if raw.loc[actual, "unit_id"].duplicated().any():
        raise ValueError("occupied assigned unit_id values must be unique")
    if raw.loc[proxy, ["site_id", "unit_id"]].notna().any().any():
        raise ValueError("proxy rows cannot claim an occupied site or unit")
    if raw.loc[proxy, "donor_site_id"].isna().any():
        raise ValueError("proxy rows require donor_site_id")
    if not raw.loc[proxy, "donor_site_id"].eq(raw.loc[proxy, "exposure_point_id"]).all():
        raise ValueError("proxy donor_site_id must equal exposure_point_id")


def _validate_point_facts(raw: pd.DataFrame) -> None:
    facts = ["tract_geoid", "group", "longitude", "latitude", "inside_SFHA"]
    counts = raw.groupby("exposure_point_id", dropna=False)[facts].nunique(dropna=False)
    if counts.gt(1).any(axis=None):
        bad = counts.index[counts.gt(1).any(axis=1)].tolist()[:5]
        raise ValueError(f"inconsistent point facts for exposure points: {bad}")
    actual = raw[raw["position_status"].eq("assigned_building")]
    actual_counts = actual.groupby("exposure_point_id")[["site_id", "location_source"]].nunique(dropna=False)
    if not actual_counts.empty and actual_counts.gt(1).any(axis=None):
        bad = actual_counts.index[actual_counts.gt(1).any(axis=1)].tolist()[:5]
        raise ValueError(f"inconsistent mapped site facts for exposure points: {bad}")


def _validate_depth_payload(
    raw: pd.DataFrame, years: tuple[int, ...]
) -> tuple[pd.Index, dict[int, pd.Series]]:
    point_complete = pd.Series(True, index=pd.Index(raw["exposure_point_id"].unique()))
    lookup: dict[int, pd.Series] = {}
    for year in years:
        depth_col = f"depth_m_{year}"
        status_col = f"depth_status_{year}"
        depth = pd.to_numeric(raw[depth_col], errors="coerce")
        status = _clean_strings(raw[status_col])
        if status.isna().any() or not status.isin(_DEPTH_STATUSES).all():
            raise ValueError(f"{status_col} contains an unsupported status")
        valid = status.eq("valid")
        if (valid & (depth.isna() | ~np.isfinite(depth) | (depth < 0))).any():
            raise ValueError(f"{depth_col} must be finite and nonnegative when status is valid")
        if ((~valid) & depth.notna()).any():
            raise ValueError(f"{depth_col} must be blank when status is not valid")
        raw[depth_col] = depth.astype(float)
        raw[status_col] = status

        payload = pd.DataFrame(
            {"point": raw["exposure_point_id"], "depth": depth, "status": status}
        )
        # Count blanks as a distinct value so a valid depth and a blank conflict.
        conflicts = (
            payload.groupby("point")[["depth", "status"]]
            .nunique(dropna=False)
            .gt(1)
            .any(axis=1)
        )
        if conflicts.any():
            bad = conflicts.index[conflicts].tolist()[:5]
            raise ValueError(f"inconsistent point-year payload for {year}: {bad}")
        first = payload.drop_duplicates("point").set_index("point")
        lookup[year] = first["depth"]
        point_complete &= first["status"].reindex(point_complete.index).eq("valid")
    return point_complete.index[point_complete], lookup


def _canonical_point_rows(raw: pd.DataFrame) -> pd.DataFrame:
    ranked = raw.assign(
        _mapped_rank=raw["position_status"].eq("assigned_building").astype(int)
    ).sort_values(["exposure_point_id", "_mapped_rank", "i"], ascending=[True, False, True])
    canonical = ranked.drop_duplicates("exposure_point_id").copy()
    # A proxy-only point still identifies its donor residential site.  When an
    # occupied mapped record exists, sorting above selects its authoritative
    # site_id and location_source instead of proxy metadata.
    canonical["site_id"] = canonical["site_id"].fillna(canonical["donor_site_id"])
    return canonical


def _coverage_table(raw: pd.DataFrame, included: pd.Series) -> pd.DataFrame:
    labelled = raw[_COVERAGE_KEYS].copy()
    labelled["full"] = 1
    labelled["included"] = included.astype(int)
    labelled["excluded"] = (~included).astype(int)
    return (
        labelled.groupby(_COVERAGE_KEYS, dropna=False, sort=True)[["full", "included", "excluded"]]
        .sum()
        .reset_index()
    )


def _load_rental_destination_points(
    path: Path, years: tuple[int, ...], points: pd.DataFrame,
) -> pd.DataFrame:
    depth_cols = [f"depth_m_{year}" for year in years]
    text_cols = ["exposure_point_id", "site_id", "tract_geoid", "location_source"]
    coord_cols = ["longitude", "latitude"]
    required = text_cols + coord_cols + ["inside_SFHA"] + depth_cols
    raw = pd.read_csv(path, dtype="string")
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"rental destination points missing columns: {missing}")
    out = raw[required].copy()
    for col in text_cols:
        out[col] = _clean_strings(out[col])
        if out[col].isna().any():
            raise ValueError(f"rental destination points require {col}")
    ids = out["exposure_point_id"]
    if ids.duplicated().any() or ids.isin(points.index).any():
        raise ValueError("rental destination exposure_point_id values must be unique and new")
    if not out["site_id"].eq(ids).all():
        raise ValueError("rental destination site_id must equal exposure_point_id")
    if not out["tract_geoid"].isin(points["tract_geoid"]).all():
        raise ValueError("rental destination tract_geoid is outside the study tracts")
    for col in coord_cols + depth_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        if not np.isfinite(out[col]).all():
            raise ValueError(f"rental destination {col} must be finite")
    if not out["longitude"].between(-180, 180).all() or not out["latitude"].between(-90, 90).all():
        raise ValueError("rental destination longitude/latitude must be geographic coordinates")
    if out[depth_cols].lt(0).any(axis=None):
        raise ValueError("rental destination depths must be nonnegative")
    out["inside_SFHA"] = _boolean_series(out["inside_SFHA"], "rental destination inside_SFHA").astype("int8")
    existing = pd.MultiIndex.from_frame(points[coord_cols])
    coordinates = pd.MultiIndex.from_frame(out[coord_cols])
    if coordinates.has_duplicates or coordinates.isin(existing).any():
        raise ValueError("rental destination coordinates repeat a point; use one point ID per building")
    out["group"] = "renter"
    return out.set_index("exposure_point_id")[_POINT_COLUMNS + depth_cols]


def _rental_slots(
    raw: pd.DataFrame,
    kept: pd.DataFrame,
    points: pd.DataFrame,
    years: tuple[int, ...],
    depths: dict[int, pd.Series],
    rental_slots_path: Path | None,
    destination_ids: pd.Index,
) -> pd.DataFrame:
    occupied_all = set(raw.loc[raw["unit_id"].notna(), "unit_id"])
    occupied = kept[
        kept["group"].eq("renter")
        & kept["position_status"].eq("assigned_building")
        & kept["unit_id"].notna()
    ][["unit_id", "exposure_point_id"]]
    frames = [occupied]
    if rental_slots_path is not None:
        explicit = pd.read_csv(Path(rental_slots_path), dtype="string")
        if list(explicit.columns) != ["unit_id", "exposure_point_id"]:
            raise ValueError("rental slots CSV must have exactly unit_id, exposure_point_id columns")
        explicit = explicit.copy()
        explicit["unit_id"] = _clean_strings(explicit["unit_id"])
        explicit["exposure_point_id"] = _clean_strings(explicit["exposure_point_id"])
        if explicit.isna().any().any() or explicit["unit_id"].duplicated().any():
            raise ValueError("explicit rental slot identifiers must be present and unique")
        if explicit["unit_id"].isin(occupied_all).any():
            raise ValueError("explicit rental slot IDs cannot duplicate occupied units")
        mapped_points = pd.Index(
            raw.loc[raw["position_status"].eq("assigned_building"), "exposure_point_id"]
        ).union(destination_ids)
        if not explicit["exposure_point_id"].isin(mapped_points).all():
            raise ValueError("explicit rental slots must reference exposure points with a mapped building")
        if not explicit["exposure_point_id"].map(points["group"]).eq("renter").all():
            raise ValueError("explicit rental slots must reference renter points")
        # Units at the same point share a depth record for every source year.
        complete_points = points.index
        for year in years:
            complete_points = complete_points.intersection(
                depths[year].dropna().index, sort=False,
            )
        if not explicit["exposure_point_id"].isin(complete_points).all():
            raise ValueError("explicit rental slots require all requested source years")
        frames.append(explicit)
    slots = pd.concat(frames, ignore_index=True)
    if slots["unit_id"].duplicated().any():
        raise ValueError("rental slot unit_id values must be unique")
    return slots.sort_values("unit_id", kind="stable").reset_index(drop=True)
