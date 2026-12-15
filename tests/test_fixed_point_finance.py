import numpy as np
import pandas as pd
import pytest

from modules.actions.tp import household_event_loss_ratios
from modules.finance import run_finance_for_year


def test_household_tp_uses_tenure_specific_assets_and_requires_valid_amounts():
    finance = pd.DataFrame(
        {
            "i": [3, 1, 2],
            "identity": ["renter", "owner", "renter"],
            "rcv_kUSD": [200.0, 200.0, 0.0],
            "contents_kUSD": [50.0, 50.0, 0.0],
            "gross_total_kUSD": [25.0, 25.0, 0.0],
        }
    )
    assert household_event_loss_ratios(finance).to_dict() == {3: 0.5, 1: 0.1, 2: 0.0}
    finance.loc[2, "gross_total_kUSD"] = 1.0
    with pytest.raises(ValueError, match="zero exposed assets"):
        household_event_loss_ratios(finance)


def test_vectorized_depth_damage_matches_original_leaf_interpolator():
    from modules.vulnerability.vulnerability import DamageLossEstimator, Vulnerability

    class ScalarCurve(DamageLossEstimator):
        pass  # A caller-supplied estimator still uses its scalar methods.

    depths = np.array([0, 0.01, 0.2, 0.5, 1.0, 2.0, 5.0, 9.0, np.nan])
    for ffe in (0.0, 1.0, 5.0):
        for name in ("structure_damage", "contents_damage"):
            bulk = getattr(Vulnerability(), name)(200.0, depths, ffe)
            scalar = getattr(Vulnerability(estimator=ScalarCurve()), name)(200.0, depths, ffe)
            np.testing.assert_array_equal(bulk, scalar)


@pytest.mark.parametrize("include_tract_geoid", [False, True])
def test_tenure_aggregation_uses_requested_tract_key(include_tract_geoid):
    owner_tract, renter_tract, other_tract = "09001000100", "09001000200", "09001000300"
    state = pd.DataFrame(
        {
            "i": [7, 8, 9],
            "group": ["Owner", "renter", "other"],
            "CensusTract": [owner_tract, renter_tract, other_tract],
            "event_depth_m": [1.0, 1.0, 1.0],
            "has_FI": [1, 1, 0],
            "rcv_kUSD": [200.0, 0.0, 0.0],
            "contents_kUSD": [60.0, 30.0, 5.0],
            "gross_structure_loss_kUSD": [35.0, 0.0, 0.0],
            "gross_contents_loss_kUSD": [10.0, 6.0, 2.0],
        },
        index=[40, 30, 20],
    )
    if include_tract_geoid:
        state["tract_geoid"] = "34013021601"  # An unrelated grouping column.
    before = state.copy()
    households, tracts = run_finance_for_year(
        year=2011,
        state_event=state,
        policy={
            "limit_structure_kUSD": 250.0,
            "limit_contents_kUSD": 100.0,
            "deductible_structure_kUSD": 1.0,
            "deductible_contents_kUSD": 1.0,
        },
        tract_col="CensusTract",
        owner_insures_both=True,
    )
    pd.testing.assert_frame_equal(state, before)
    result = tracts.set_index("CensusTract")
    assert result.index.tolist() == [owner_tract, renter_tract, other_tract]
    assert result["payout_total_usd"].tolist() == pytest.approx([43000, 5000, 0])
    assert result.loc[owner_tract, "owner_payout_total_usd"] == pytest.approx(43000)
    assert result.loc[owner_tract, "renter_payout_total_usd"] == 0.0
    assert result.loc[renter_tract, "owner_payout_total_usd"] == 0.0
    assert result.loc[renter_tract, "renter_payout_total_usd"] == pytest.approx(5000)
    assert result.loc[other_tract, ["owner_payout_total_usd", "renter_payout_total_usd"]].isna().all()
    assert households["i"].tolist() == [7, 8, 9]


@pytest.mark.parametrize("groups", [[], ["owner"], ["renter"], ["other"]])
def test_finance_export_preserves_single_tenure_and_empty_schema(tmp_path, groups):
    tract = "09001000100"
    state = pd.DataFrame(
        {
            "i": [1],
            "group": [groups[0] if groups else "owner"],
            "tract_geoid": [tract],
            "event_depth_m": [1.0],
            "has_FI": [1],
            "rcv_kUSD": [200.0],
            "contents_kUSD": [60.0],
            "gross_structure_loss_kUSD": [10.0],
            "gross_contents_loss_kUSD": [5.0],
        }
    ).iloc[: len(groups)]
    common = dict(
        year=2011,
        state_event=state,
        policy={
            "limit_structure_kUSD": 250.0,
            "limit_contents_kUSD": 100.0,
            "deductible_structure_kUSD": 1.0,
            "deductible_contents_kUSD": 1.0,
        },
        owner_insures_both=True,
    )
    detail_hh, detail_tract = run_finance_for_year(**common)
    minimal_hh, minimal_tract = run_finance_for_year(**common, include_household_usd=False)
    assert not any(column.endswith("_usd") for column in minimal_hh.columns)
    pd.testing.assert_frame_equal(minimal_hh, detail_hh[list(minimal_hh.columns)], check_exact=True)
    pd.testing.assert_frame_equal(minimal_tract, detail_tract, check_exact=True)
    # Premiums are emitted even when no premium schedule is supplied.
    assert {"premium_structure_kUSD", "premium_contents_kUSD", "payout_total_kUSD", "oop_total_kUSD"} <= set(
        detail_hh
    )
    assert "payout_total_usd" in detail_hh
    tenure_payouts = ["owner_payout_total_usd", "renter_payout_total_usd"]
    results = detail_tract[tenure_payouts]
    if groups == ["owner"]:
        assert results.iloc[0].tolist() == [13000, 0]
    elif groups == ["renter"]:
        assert results.iloc[0].tolist() == [0, 4000]
    elif groups == ["other"]:
        assert results.iloc[0].isna().all()
    else:
        assert results.empty and "uncompensated_loss_usd" in detail_tract
