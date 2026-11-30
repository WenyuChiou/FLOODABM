from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from modules.fixed_exposure import load_fixed_exposure


def _row(i: int, *, group: str = "owner", point: str | None = None, unit: bool = True):
    point = point or f"NSI26:{i}"
    actual = unit
    return {
        "i": i,
        "group": group,
        "tract_geoid": "34013021300",
        "rcv_kUSD": 100.0,
        "contents_kUSD": 60.0,
        "elev_ft_total": 0.0,
        "eh_done": False,
        "has_FI": 0,
        "inside_SFHA": 1,
        "exposure_point_id": point,
        "position_status": "assigned_building" if actual else "proxy_exposure",
        "location_source": "NSI_2026" if actual else "NSI_same_tract_tenure_proxy",
        "site_id": point if actual else None,
        "unit_id": f"{point}/1" if actual else None,
        "donor_site_id": None if actual else point,
        "longitude": -75.0 + i / 1000,
        "latitude": 40.0,
        "depth_coverage": "all_2_years",
        "depth_m_2011": 0.0,
        "depth_status_2011": "valid",
        "depth_m_2012": 1.5,
        "depth_status_2012": "valid",
        "TP_init": 0.4,
    }


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "exposure.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _destination():
    return {
        "exposure_point_id": "mapped-vacant",
        "site_id": "mapped-vacant",
        "tract_geoid": "34013021300",
        "longitude": -75.1,
        "latitude": 40,
        "inside_SFHA": 0,
        "location_source": "NSI_2026",
        "depth_m_2011": 0.0,
        "depth_m_2012": 0.5,
    }


def test_destination_points_register_hazard_without_creating_households_or_units(tmp_path):
    path = _write(tmp_path, [_row(1, group="renter")])
    destinations = tmp_path / "destinations.csv"
    pd.DataFrame([_destination()]).to_csv(destinations, index=False)
    original = load_fixed_exposure(path, [2011, 2012])
    expanded = load_fixed_exposure(path, [2011, 2012], rental_destination_points_path=destinations)
    pd.testing.assert_frame_equal(original.state, expanded.state)
    pd.testing.assert_frame_equal(original.coverage, expanded.coverage)
    pd.testing.assert_frame_equal(original.rental_slots, expanded.rental_slots)
    assert expanded.points.loc["mapped-vacant", "group"] == "renter"
    assert expanded.depths[2012].loc["mapped-vacant"] == 0.5


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"exposure_point_id": "NSI26:1", "site_id": "NSI26:1"}, "unique and new"),
        ({"longitude": -74.999}, "coordinates repeat"),
        ({"site_id": "another-building"}, "site_id must equal"),
        ({"inside_SFHA": 2}, "inside_SFHA"),
        ({"tract_geoid": "34013021400"}, "outside the study tracts"),
        ({"depth_m_2012": float("inf")}, "depth_m_2012 must be finite"),
        ({"depth_m_2012": -1}, "depths must be nonnegative"),
    ],
)
def test_invalid_destination_geography_or_hazard_is_rejected(tmp_path, changes, error):
    path = _write(tmp_path, [_row(1, group="renter")])
    destinations = tmp_path / "destinations.csv"
    pd.DataFrame([{**_destination(), **changes}]).to_csv(destinations, index=False)
    with pytest.raises(ValueError, match=error):
        load_fixed_exposure(path, [2011, 2012], rental_destination_points_path=destinations)


def test_destination_must_include_every_requested_depth_year(tmp_path):
    path = _write(tmp_path, [_row(1)])
    destinations = tmp_path / "destinations.csv"
    row = _destination()
    del row["depth_m_2012"]
    pd.DataFrame([row]).to_csv(destinations, index=False)
    with pytest.raises(ValueError, match="missing columns.*depth_m_2012"):
        load_fixed_exposure(path, [2011, 2012], rental_destination_points_path=destinations)


def test_loads_stable_state_points_depths_and_renter_slots(tmp_path):
    rows = [_row(2, group="renter"), _row(1)]
    exposure = load_fixed_exposure(_write(tmp_path, rows), [2012, 2011])

    assert exposure.state["i"].tolist() == [1, 2]
    assert "TP_init" in exposure.state
    assert not any(c.startswith(("depth_m_", "depth_status_")) for c in exposure.state)
    assert exposure.points.index.tolist() == ["NSI26:1", "NSI26:2"]
    assert exposure.depths[2011].loc["NSI26:1"] == 0.0
    assert exposure.rental_slots.to_dict("records") == [
        {"unit_id": "NSI26:2/1", "exposure_point_id": "NSI26:2"}
    ]
    assert exposure.coverage["full"].sum() == 2
    assert exposure.coverage["included"].sum() == 2


def test_complete_cohort_excludes_missing_but_strict_rejects(tmp_path):
    rows = [_row(1), _row(2)]
    rows[1]["depth_m_2012"] = None
    rows[1]["depth_status_2012"] = "outside_extent"
    path = _write(tmp_path, rows)

    with pytest.raises(ValueError, match="strict coverage"):
        load_fixed_exposure(path, [2011, 2012])
    exposure = load_fixed_exposure(path, [2011, 2012], coverage_mode="complete_cohort")
    assert exposure.state["i"].tolist() == [1]
    assert exposure.coverage[["full", "included", "excluded"]].sum().to_dict() == {
        "full": 2,
        "included": 1,
        "excluded": 1,
    }
    assert pd.isna(exposure.depths[2012].loc["NSI26:2"])


def test_event_depths_rejects_active_missing_and_allows_inactive(tmp_path):
    rows = [_row(1), _row(2)]
    rows[1]["depth_m_2012"] = None
    rows[1]["depth_status_2012"] = "raster_nodata"
    exposure = load_fixed_exposure(
        _write(tmp_path, rows), [2011, 2012], coverage_mode="complete_cohort"
    )
    state = pd.DataFrame(
        {"i": [2, 1], "exposure_point_id": ["NSI26:2", "NSI26:1"], "active": [False, True]}
    )
    event = exposure.event_depths(state, 2012)
    assert event["i"].tolist() == [1, 2]
    assert event.loc[event["i"].eq(1), "event_depth_m"].item() == 1.5
    assert pd.isna(event.loc[event["i"].eq(2), "event_depth_m"].item())
    state.loc[state["i"].eq(2), "active"] = True
    with pytest.raises(ValueError, match="lack a valid depth"):
        exposure.event_depths(state, 2012)


def test_canonical_point_prefers_true_mapped_record_over_proxy(tmp_path):
    mapped = _row(1, group="renter", point="NSI26:shared")
    proxy = _row(2, group="renter", point="NSI26:shared", unit=False)
    proxy["longitude"] = mapped["longitude"]
    proxy["latitude"] = mapped["latitude"]
    exposure = load_fixed_exposure(_write(tmp_path, [proxy, mapped]), [2011, 2012])
    point = exposure.points.loc["NSI26:shared"]
    assert point["site_id"] == "NSI26:shared"
    assert point["location_source"] == "NSI_2026"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda r: r.update(i=1.5), "positive integers"),
        (lambda r: r.update(rcv_kUSD=-1), "nonnegative"),
        (lambda r: r.update(has_FI=2), "0/1"),
        (lambda r: r.update(group="commercial"), "owner or renter"),
        (lambda r: r.update(depth_m_2011=None), "status is valid"),
        (lambda r: r.update(depth_status_2011="bogus"), "unsupported status"),
        (lambda r: r.update(depth_status_2011="outside_extent"), "must be blank"),
    ],
)
def test_rejects_invalid_core_payload(tmp_path, mutation, message):
    row = _row(1)
    mutation(row)
    with pytest.raises(ValueError, match=message):
        load_fixed_exposure(_write(tmp_path, [row]), [2011, 2012])


@pytest.mark.parametrize(
    ("depth_a", "status_a", "depth_b", "status_b"),
    [
        (0.0, "valid", 2.0, "valid"),
        (0.0, "valid", None, "raster_nodata"),
        (None, "outside_extent", None, "raster_nodata"),
    ],
)
def test_rejects_inconsistent_shared_point_payload(tmp_path, depth_a, status_a, depth_b, status_b):
    rows = [_row(1, point="NSI26:shared"), _row(2, point="NSI26:shared")]
    rows[1]["unit_id"] = "NSI26:shared/2"
    rows[1]["longitude"] = rows[0]["longitude"]
    rows[0].update(depth_m_2012=depth_a, depth_status_2012=status_a)
    rows[1].update(depth_m_2012=depth_b, depth_status_2012=status_b)
    with pytest.raises(ValueError, match="inconsistent point-year payload"):
        load_fixed_exposure(_write(tmp_path, rows), [2011, 2012])


def test_explicit_rental_slots_are_validated_and_appended(tmp_path):
    rows = [_row(1, group="renter")]
    path = _write(tmp_path, rows)
    slots = tmp_path / "slots.csv"
    pd.DataFrame(
        [{"unit_id": "MODEL-SLOT-1", "exposure_point_id": "NSI26:1"}]
    ).to_csv(slots, index=False)
    exposure = load_fixed_exposure(path, [2011, 2012], rental_slots_path=slots)
    assert exposure.rental_slots["unit_id"].tolist() == ["MODEL-SLOT-1", "NSI26:1/1"]

    pd.DataFrame(
        [{"unit_id": "NSI26:1/1", "exposure_point_id": "NSI26:1"}]
    ).to_csv(slots, index=False)
    with pytest.raises(ValueError, match="occupied"):
        load_fixed_exposure(path, [2011, 2012], rental_slots_path=slots)


def test_complete_cohort_rejects_no_exposed_households(tmp_path):
    row = _row(1)
    row.update(depth_m_2012=None, depth_status_2012="raster_nodata")
    with pytest.raises(ValueError, match="No households"):
        load_fixed_exposure(_write(tmp_path, [row]), [2011, 2012], coverage_mode="complete_cohort")


def test_explicit_rental_slot_requires_inventory_provenance(tmp_path):
    row = _row(1, group="renter")
    row.update(position_status="proxy_exposure", site_id=None, unit_id=None,
               donor_site_id=row["exposure_point_id"], location_source="NSI_same_tract_tenure_proxy")
    slots = tmp_path / "slots.csv"
    pd.DataFrame({"unit_id": ["slot"], "exposure_point_id": [row["exposure_point_id"]]}).to_csv(
        slots, index=False
    )
    with pytest.raises(ValueError, match="mapped building"):
        load_fixed_exposure(_write(tmp_path, [row]), [2011, 2012], rental_slots_path=slots)
