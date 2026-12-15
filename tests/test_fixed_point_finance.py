import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import main
from modules.actions import pipeline
from modules.actions.tp import household_event_loss_ratios
from modules.actions.vuln_for_tp import compute_fixed_point_losses
from modules.finance import run_finance_for_year
from scripts.utilities.archive_fixed_point_run import create_archive, verify_archive

ROOT = Path(__file__).resolve().parents[1]


def _fixture_config(tmp_path):
    geoid = "09001000100"
    rows = []
    for i, group, point, depth, sfha, insured in (
        (4, "renter", "renter-dry", 0.0, 0, 1),
        (1, "owner", "owner-west", 1.5, 1, 1),
        (3, "renter", "renter-wet", 1.5, 1, 1),
        (2, "owner", "owner-east", 1.5, 1, 0),
    ):
        row = dict(
            i=i, i_orig=i, hh_idx_within_group=i, group=group, tract_geoid=geoid,
            rcv_kUSD=200.0 if group == "owner" else 0.0, contents_kUSD=50.0,
            elev_ft_total=0.0, eh_done=False, policy_name="", has_FI=insured,
            inside_SFHA=sfha, exposure_point_id=point, site_id=point, unit_id=f"{point}/1",
            position_status="assigned_building", location_source="NSI", donor_site_id="",
            longitude=-74.1 - i / 100.0, latitude=40.9, depth_coverage="all_13_years",
            **{f"{name}_init": 0.5 for name in ("TP", "CP", "SP", "SC", "PA")},
        )
        for year in (2011, 2012, 2013):
            row[f"depth_m_{year}"] = depth
            row[f"depth_status_{year}"] = "valid"
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "initial.csv", index=False)
    pd.DataFrame({"unit_id": ["renter-dry/2"], "exposure_point_id": ["renter-dry"]}).to_csv(
        tmp_path / "slots.csv", index=False
    )
    config = yaml.safe_load((ROOT / "config/abm_params.yaml").read_text(encoding="utf-8"))
    config["files"] = {"households": "initial.csv", "rental_slots": "slots.csv"}
    config["hazard"] = {"depths_mode": "fixed_point", "coverage_mode": "strict"}
    config["years"]["end"] = 2013
    path = tmp_path / "point.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_fixed_point_defaults_to_aggregate_output(tmp_path, monkeypatch):
    config = _fixture_config(tmp_path)
    settings = yaml.safe_load(config.read_text(encoding="utf8"))
    settings.pop("output", None)
    config.write_text(yaml.safe_dump(settings), encoding="utf8")
    monkeypatch.delenv("FLOODABM_OUTPUT_MODE", raising=False)
    out = tmp_path / "default"
    main.main(["--config", str(config), "--scenario", "baseline", "--out-root", str(out)])
    run = out / "baseline" / "baseline"
    assert json.loads((run / "output_summary.json").read_text())["mode"] == "minimal"
    assert sorted(path.name for path in (run / "finance").glob("*.csv")) == ["finance_tract_all_years.csv"]
    assert not (run / "states").exists()
    assert not (run / "visualization").exists()


def test_household_tp_uses_each_event_loss_before_insurance(tmp_path, monkeypatch):
    config = _fixture_config(tmp_path)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings["tp_config"]["loss_ratio_source"] = "household"
    settings["flood"].update(ratio_threshold_owner=0.01, ratio_threshold_renter=0.01)
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    seen = []

    def decisions(state, *args, **kwargs):
        seen.append(state.set_index("i")[["TP", "t_clock"]])
        return pd.DataFrame({"action": "DN", "ELEV_FT": 0.0, "POLICY_NAME": ""}, index=state.index)

    finance = main.run_finance_for_year

    def reversed_finance(**kwargs):
        household, tract = finance(**kwargs)
        return household.iloc[::-1], tract

    monkeypatch.setattr(main, "run_finance_for_year", reversed_finance)
    monkeypatch.setattr(pipeline, "sequential_decision_fast", decisions)
    main.main(["--config", str(config), "--scenario", "baseline", "--no-plots",
               "--out-root", str(tmp_path / "result"), "--years", "1"])
    [first] = seen
    assert first.loc[[1, 2, 3], "t_clock"].eq(0).all()
    assert first.loc[4, "t_clock"] == 1
    assert first.loc[3, "TP"] > first.loc[4, "TP"]
    assert first.loc[1, "TP"] == pytest.approx(first.loc[2, "TP"])


def test_nsi_height_enters_household_tp_before_financial_adjustments(tmp_path, monkeypatch):
    from modules.nsi_study import NSIStudy

    path = _fixture_config(tmp_path)
    settings = yaml.safe_load(path.read_bytes())
    settings["tp_config"]["loss_ratio_source"] = "household"
    settings["flood"].update(FFE_ft=1, ratio_threshold_owner=0.01, ratio_threshold_renter=0.01)
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    initial = pd.read_csv(tmp_path / "initial.csv", dtype={"tract_geoid": str})
    initial["location_source"] = "NSI_2026"
    initial.to_csv(tmp_path / "initial.csv", index=False)
    heights = initial[["exposure_point_id"]].assign(always=False, ft=np.where(initial.i.eq(2), 6., 1.))
    study = NSIStudy(heights, "base", 1)
    seen = []

    def decisions(state, *args, **kwargs):
        seen.append(state.set_index("i").TP)
        return pd.DataFrame({"action": "DN", "ELEV_FT": 0.0, "POLICY_NAME": ""}, index=state.index)

    monkeypatch.setattr(pipeline, "sequential_decision_fast", decisions)
    main.run_single_scenario(["--config", str(path), "--scenario", "baseline", "--no-plots",
                              "--out-root", str(tmp_path / "result"), "--years", "1"], nsi_study=study)
    assert seen[0].loc[1] > seen[0].loc[2]
    assert study.finance[0].gul.sum() < study.finance[0].baseline_gul.sum()
    assert study.decisions[0].n.sum() == 4


def test_household_tp_uses_tenure_specific_assets_and_requires_valid_amounts():
    finance = pd.DataFrame({"i": [3, 1, 2], "identity": ["renter", "owner", "renter"],
                            "rcv_kUSD": [200.0, 200.0, 0.0], "contents_kUSD": [50.0, 50.0, 0.0],
                            "gross_total_kUSD": [25.0, 25.0, 0.0]})
    assert household_event_loss_ratios(finance).to_dict() == {3: 0.5, 1: 0.1, 2: 0.0}
    finance.loc[2, "gross_total_kUSD"] = 1.0
    with pytest.raises(ValueError, match="zero exposed assets"):
        household_event_loss_ratios(finance)


@pytest.mark.parametrize("source, message", [
    ("unknown", "Unknown tp_config.loss_ratio_source"),
    ("household", "requires hazard.depths_mode: fixed_point"),
])
def test_cli_rejects_incompatible_tp_loss_source_before_creating_outputs(tmp_path, source, message, capsys):
    config = tmp_path / "invalid.yaml"
    config.write_text(yaml.safe_dump({"tp_config": {"loss_ratio_source": source}}), encoding="utf-8")
    out = tmp_path / "result"
    with pytest.raises(SystemExit) as exit_info:
        main.main(["--config", str(config), "--out-root", str(out)])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_fixed_point_cli_uses_event_location_and_policy_until_year_end(tmp_path, monkeypatch):
    config = _fixture_config(tmp_path)
    invoked = 0

    def decisions(state, *args, **kwargs):
        nonlocal invoked
        invoked += 1
        actions = {1: "BP", 2: "EH", 3: "RL", 4: "DN"} if invoked == 1 else {}
        return pd.DataFrame({
            "action": state["i"].map(actions).fillna("DN"),
            "ELEV_FT": 0.0,
            "POLICY_NAME": "",
        }).reset_index(drop=True)

    def no_legacy(*args, **kwargs):
        raise AssertionError("fixed-point execution used legacy sampled hazard or relocated SFHA")

    monkeypatch.setattr(main, "sample_event_depths", no_legacy)
    monkeypatch.setattr(main, "_refresh_sfha_after_relocation", no_legacy)
    monkeypatch.setattr(main, "ratio_by_tract_from_vuln", no_legacy)
    monkeypatch.setattr(pipeline, "sequential_decision_fast", decisions)

    output = tmp_path / "output"
    for scenario in ("baseline", "worst"):
        main.main([
            "--config", str(config), "--scenario", scenario, "--no-plots", "--output-mode", "full",
            "--out-root", str(output),
        ])
    assert invoked == 3
    worst_dec = output / "baseline" / "worst" / "decisions"
    counts = pd.read_csv(worst_dec / "action_share_owner_renter_tract_all_years.csv")
    assert counts["year"].tolist() == [2011, 2012, 2013]
    assert counts["owner_n_DN"].tolist() == [2, 2, 2]
    assert counts["renter_n_DN"].tolist() == [2, 2, 2]
    assert counts["owner_N_total"].tolist() == [2, 2, 2]
    assert counts["renter_N_total"].tolist() == [2, 2, 2]
    baseline = output / "baseline" / "baseline"
    worst = output / "baseline" / "worst"

    def finance(scenario_dir, year):
        return pd.read_csv(scenario_dir / "finance" / f"finance_households_{year}.csv").set_index("i")

    origin = finance(baseline, 2011)
    next_year = finance(baseline, 2012)
    assert list(origin.index) == [1, 2, 3, 4]
    assert list(next_year.index) == [2, 3, 4]
    assert origin.loc[1, "payout_total_kUSD"] > 0
    assert origin.loc[2, "oop_total_kUSD"] == 0
    assert origin.loc[2, "uncompensated_loss_kUSD"] == pytest.approx(origin.loc[2, "gross_total_kUSD"])
    assert origin.loc[3, "event_depth_m"] == 1.5 and origin.loc[3, "has_FI"] == 1
    assert origin.loc[3, "gross_structure_loss_kUSD"] == 0
    assert next_year.loc[3, "event_depth_m"] == 0 and next_year.loc[3, "inside_SFHA"] == 0
    assert next_year.loc[3, "has_FI"] == 0 and next_year.loc[4, "has_FI"] == 0
    assert next_year.loc[2, "event_depth_m"] == 1.5
    assert next_year.loc[2, "elev_ft_total"] == 5.0
    assert next_year.loc[2, "gross_total_kUSD"] < origin.loc[2, "gross_total_kUSD"]
    assert list(finance(worst, 2013).index) == [1, 2, 3, 4]
    assert finance(worst, 2013).loc[4, "premium_total_kUSD"] > 0
    tract = pd.read_csv(baseline / "finance" / "finance_tract_2011.csv").iloc[0]
    assert tract["uncompensated_loss_kUSD"] == pytest.approx(origin["uncompensated_loss_kUSD"].sum())
    assert tract["gross_total_kUSD"] == pytest.approx(tract["payout_total_kUSD"] + tract["uncompensated_loss_kUSD"])


def test_missing_point_depth_never_falls_through_to_tract(tmp_path):
    state = pd.DataFrame({
        "i": [4], "group": ["owner"], "tract_geoid": ["34031000100"],
        "elev_ft_total": [0.0], "rcv_kUSD": [100.0], "contents_kUSD": [40.0],
    })
    with pytest.raises(ValueError, match="finite"):
        compute_fixed_point_losses(
            state, pd.DataFrame({"i": [4], "event_depth_m": [np.nan]}),
            modules_root=ROOT / "modules", ffe_ft=1.0, owner_contents_ratio=0.57,
        )
    with pytest.raises(ValueError, match="recorded event depths"):
        run_finance_for_year(
            year=2011, state_event=state, depth_map={"34031000100": 1.0}, ratio_by_tract={},
            decisions=None, policy={}, gate_by_decisions=False, fixed_point=True, save_csv=False,
        )


def test_fixed_point_cli_moves_renter_to_new_mapped_building(tmp_path, monkeypatch):
    config = _fixture_config(tmp_path)
    destination_tract = "09001000200"
    initial = tmp_path / "initial.csv"
    households = pd.read_csv(initial, dtype={"tract_geoid": str})
    households.loc[households["i"].eq(1), "tract_geoid"] = destination_tract
    households.to_csv(initial, index=False)

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings["files"]["rental_destination_points"] = "destinations.csv"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    destination = tmp_path / "destinations.csv"
    pd.DataFrame([{
        "exposure_point_id": "new-building", "site_id": "new-building",
        "tract_geoid": destination_tract, "longitude": -74.33, "latitude": 40.85,
        "inside_SFHA": 0, "location_source": "NSI",
        "depth_m_2011": 0.0, "depth_m_2012": 0.7, "depth_m_2013": 0.2,
    }]).to_csv(destination, index=False)
    pd.DataFrame([
        {"unit_id": "new-building/1", "exposure_point_id": "new-building"},
    ]).to_csv(tmp_path / "slots.csv", index=False)

    def decisions(state, *args, **kwargs):
        origin = state["i"].eq(3) & state["exposure_point_id"].eq("renter-wet")
        return pd.DataFrame({
            "action": np.where(origin, "RL", "DN"), "ELEV_FT": 0.0, "POLICY_NAME": "",
        })

    monkeypatch.setattr(pipeline, "sequential_decision_fast", decisions)
    out = tmp_path / "result"
    main.main([
        "--config", str(config), "--scenario", "baseline", "--out-root", str(out),
        "--no-plots", "--output-mode", "full",
    ])
    run = out / "baseline" / "baseline"

    def event(year):
        path = run / "finance" / f"finance_households_{year}.csv"
        return pd.read_csv(path, dtype={"event_tract_geoid": str}).set_index("i")

    origin, after = event(2011), event(2012)
    assert list(origin.index) == list(after.index) == [1, 2, 3, 4]
    assert origin.loc[3, "event_depth_m"] == 1.5
    assert origin.loc[3, "payout_total_kUSD"] > 0
    assert after.loc[3, "event_tract_geoid"] == destination_tract
    assert after.loc[3, "inside_SFHA"] == 0
    assert after.loc[3, "event_depth_m"] == pytest.approx(0.7)
    assert event(2013).loc[3, "event_depth_m"] == pytest.approx(0.2)
    state = pd.read_csv(run / "states" / "state_next_2012.csv").set_index("i").loc[3]
    assert state["exposure_point_id"] == "new-building"
    assert state["unit_id"] == "new-building/1"
    assert state["longitude"] == pytest.approx(-74.33)
    assert state["latitude"] == pytest.approx(40.85)
    assert state["contents_kUSD"] == 50.0
    manifest = json.loads((run / "exposure_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    assert manifest["rental_destination_points_sha256"] == digest
    assert manifest["initial_households"] == 4
    archive = tmp_path / "archived.zip"
    report = create_archive(run, archive)
    assert verify_archive(archive) == report
    assert report["run"]["rental_destination_points_sha256"] == digest


def test_total_buyout_writes_header_complete_empty_year_and_keeps_realized_actions(tmp_path, monkeypatch):
    config = _fixture_config(tmp_path)
    input_file = tmp_path / "initial.csv"
    state = pd.read_csv(input_file, dtype={"tract_geoid": str})
    state.loc[state["group"].eq("owner")].to_csv(input_file, index=False)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["files"].pop("rental_slots")
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(
        pipeline,
        "sequential_decision_fast",
        lambda state, *args, **kwargs: pd.DataFrame(
            {"action": "BP", "ELEV_FT": 0.0, "POLICY_NAME": ""}, index=range(len(state)),
        ),
    )
    out = tmp_path / "result"
    main.main([
        "--config", str(config), "--scenario", "baseline", "--output-mode", "summary",
        "--no-plots", "--out-root", str(out),
    ])
    run = out / "baseline" / "baseline"
    annual = pd.read_csv(run / "finance" / "finance_tract_2012.csv")
    assert annual.empty
    assert {"households", "gross_total_kUSD", "uncompensated_loss_kUSD"} <= set(annual.columns)
    shares = pd.read_csv(run / "decisions" / "action_share_owner_renter_tract_2012.csv")
    assert shares.empty
    assert {"tract_geoid", "owner_n_BP", "renter_n_RL_attempted", "renter_n_RL"} <= set(shares.columns)


@pytest.mark.parametrize("scenario", ["baseline", "worst"])
def test_compact_run_keeps_tract_finance_and_drops_household_files(tmp_path, scenario):
    config = _fixture_config(tmp_path)
    for mode in ("summary", "minimal", "full"):
        root = tmp_path / mode
        main.main([
            "--config", str(config), "--scenario", scenario, "--decision-seed", "923",
            "--no-plots", "--output-mode", mode, "--out-root", str(root),
        ])
    summary = tmp_path / "summary" / "baseline" / scenario
    minimal = tmp_path / "minimal" / "baseline" / scenario
    full = tmp_path / "full" / "baseline" / scenario
    assert not list((summary / "states").glob("*.csv"))
    assert not list((summary / "finance").glob("finance_households_*.csv"))
    assert not list((summary / "decisions").glob("decisions_mgmix_*.csv"))
    assert (summary / "decisions" / "action_panel_counts.csv").is_file()
    assert (summary / "decisions" / "action_share_owner_renter_tract_all_years.csv").is_file()
    assert (summary / "vulnerability" / "flood_damage" / "flood_damage_tract_ALL_years.csv").is_file()
    for relative in (
        "finance/finance_tract_all_years.csv",
        "decisions/action_share_owner_renter_tract_all_years.csv",
        "vulnerability/flood_damage/flood_damage_tract_ALL_years.csv",
    ):
        expected = pd.read_csv(summary / relative, dtype={"tract_geoid": str})
        actual = pd.read_csv(minimal / relative, dtype={"tract_geoid": str})
        assert expected["tract_geoid"].unique().tolist() == ["09001000100"]
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-9)

    assert {p.relative_to(minimal).as_posix() for p in minimal.rglob("*.csv")} == {
        "finance/finance_tract_all_years.csv",
        "decisions/action_share_owner_renter_tract_all_years.csv",
        "vulnerability/flood_damage/flood_damage_tract_ALL_years.csv",
        "decisions/action_panel_counts.csv",
        "tp_traj.csv",
        "flood_years_by_tract.csv",
        "exposure_coverage.csv",
    }
    assert list((full / "finance").glob("finance_households_*.csv"))
    damage_dir = Path("vulnerability/flood_damage")
    assert (summary / damage_dir / "flood_damage_tract_owner_2011.csv").is_file()
    assert not list((summary / damage_dir).glob("*_breakdown_*.csv"))
    assert (full / damage_dir / "flood_damage_tract_owner_breakdown_2011.csv").is_file()
    for path in (summary / "finance").glob("finance_tract_*.csv"):
        assert path.read_bytes() == (full / "finance" / path.name).read_bytes()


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


@pytest.mark.parametrize("fixed_point", [False, True])
@pytest.mark.parametrize("include_tract_geoid", [False, True])
def test_tenure_aggregation_uses_requested_tract_key(fixed_point, include_tract_geoid):
    owner_tract, renter_tract, other_tract = "09001000100", "09001000200", "09001000300"
    state = pd.DataFrame({
        "i": [7, 8, 9],
        "group": ["Owner", "renter", "other"],
        "CensusTract": [owner_tract, renter_tract, other_tract],
        "event_depth_m": [1.0, 1.0, 1.0],
        "has_FI": [1, 1, 0],
        "rcv_kUSD": [200.0, 0.0, 0.0],
        "contents_kUSD": [60.0, 30.0, 5.0],
        "gross_structure_loss_kUSD": [35.0, 0.0, 0.0],
        "gross_contents_loss_kUSD": [10.0, 6.0, 2.0],
    }, index=[40, 30, 20])
    if include_tract_geoid:
        state["tract_geoid"] = "34013021601"  # An unrelated legacy grouping column.
    before = state.copy()
    households, tracts = run_finance_for_year(
        year=2011, state_event=state, depth_map={}, ratio_by_tract={},
        decisions=None, policy={
            "limit_structure_kUSD": 250.0,
            "limit_contents_kUSD": 100.0,
            "deductible_structure_kUSD": 1.0,
            "deductible_contents_kUSD": 1.0,
        }, gate_by_decisions=False, tract_col="CensusTract",
        fixed_point=fixed_point, save_csv=False, owner_insures_both=True,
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
    state = pd.DataFrame({
        "i": [1],
        "group": [groups[0] if groups else "owner"],
        "tract_geoid": [tract],
        "event_depth_m": [1.0],
        "has_FI": [1],
        "rcv_kUSD": [200.0],
        "contents_kUSD": [60.0],
        "gross_structure_loss_kUSD": [10.0],
        "gross_contents_loss_kUSD": [5.0],
    }).iloc[:len(groups)]
    common = dict(
        year=2011, state_event=state, depth_map={}, ratio_by_tract={}, decisions=None,
        policy={
            "limit_structure_kUSD": 250.0,
            "limit_contents_kUSD": 100.0,
            "deductible_structure_kUSD": 1.0,
            "deductible_contents_kUSD": 1.0,
        }, gate_by_decisions=False, fixed_point=True, owner_insures_both=True,
    )
    detail_hh, detail_tract = run_finance_for_year(**common, output_dir=tmp_path / "detail")
    compact_hh, compact_tract = run_finance_for_year(
        **common, output_dir=tmp_path / "compact", compact_output=True,
    )
    pd.testing.assert_frame_equal(detail_hh, compact_hh, check_exact=True)
    pd.testing.assert_frame_equal(detail_tract, compact_tract, check_exact=True)
    minimal_hh, minimal_tract = run_finance_for_year(**common, save_csv=False, include_household_usd=False)
    assert not any(column.endswith("_usd") for column in minimal_hh.columns)
    pd.testing.assert_frame_equal(minimal_hh, detail_hh[list(minimal_hh.columns)], check_exact=True)
    pd.testing.assert_frame_equal(minimal_tract, detail_tract, check_exact=True)
    # Premiums are emitted even when no premium schedule is supplied.
    assert {"premium_structure_kUSD", "premium_contents_kUSD", "payout_total_kUSD", "oop_total_kUSD"} <= set(compact_hh)
    assert "payout_total_usd" in compact_hh
    saved = pd.read_csv(tmp_path / "compact" / "finance_households_2011.csv")
    assert "payout_total_usd" not in saved and "event_depth_m" in saved
    tenure_payouts = ["owner_payout_total_usd", "renter_payout_total_usd"]
    results = compact_tract[tenure_payouts]
    if groups == ["owner"]:
        assert results.iloc[0].tolist() == [13000, 0]
    elif groups == ["renter"]:
        assert results.iloc[0].tolist() == [0, 4000]
    elif groups == ["other"]:
        assert results.iloc[0].isna().all()
    else:
        assert results.empty and "uncompensated_loss_usd" in compact_tract
