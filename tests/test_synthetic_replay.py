import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from modules.simulation import run_single_scenario
from modules.nsi_study import NSIStudy
from modules.actions import pipeline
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
            i=i,
            i_orig=i,
            hh_idx_within_group=i,
            group=group,
            tract_geoid=geoid,
            rcv_kUSD=200.0 if group == "owner" else 0.0,
            contents_kUSD=50.0,
            elev_ft_total=0.0,
            eh_done=False,
            policy_name="",
            has_FI=insured,
            inside_SFHA=sfha,
            exposure_point_id=point,
            site_id=point,
            unit_id=f"{point}/1",
            position_status="assigned_building",
            location_source="NSI_2026",
            donor_site_id="",
            longitude=-74.1 - i / 100.0,
            latitude=40.9,
            depth_coverage="all_13_years",
            **{f"{name}_init": 0.5 for name in ("TP", "CP", "SP", "SC", "PA")},
        )
        for year in range(2011, 2024):
            row[f"depth_m_{year}"] = depth
            row[f"depth_status_{year}"] = "valid"
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "initial.csv", index=False)
    pd.DataFrame({"unit_id": ["renter-dry/2"], "exposure_point_id": ["renter-dry"]}).to_csv(
        tmp_path / "slots.csv", index=False
    )
    cfg = yaml.safe_load((ROOT / "config/wrr_household_tp_35_45.yaml").read_text(encoding="utf-8"))
    cfg["files"] = dict(households=str(tmp_path / "initial.csv"), rental_slots=str(tmp_path / "slots.csv"))
    lookup = pd.DataFrame(
        dict(
            exposure_point_id=[r["exposure_point_id"] for r in rows],
            ft=[1.0, 1.0, 2.0, 5.0],
            always=[False, True, True, True],
        )
    )
    return cfg, lookup


def test_public_replay(tmp_path, monkeypatch):
    """Exercise physical losses and decisions with a known, feasible 2021 move."""
    cfg, lookup = _fixture_config(tmp_path)
    actual = pipeline.sequential_decision_fast
    captured = {}

    def choose(state, probabilities, rng, **kwargs):
        # Evaluate all five fitted models before fixing the small test cohort's choices.
        row = actual(state, probabilities, rng, **kwargs)
        year = 2011 + len(captured)
        captured[year] = state.set_index("i").copy()
        row["action"] = "DN"
        if year == 2011:
            row.loc[state.i.eq(1), "action"] = "EH"
            row.loc[state.i.eq(2), "action"] = "FI"
        if year == 2021:
            row.loc[state.i.eq(3), "action"] = "RL"
        return row

    monkeypatch.setattr(pipeline, "sequential_decision_fast", choose)
    cases = {}
    for arm in ("base", "stay", "none"):
        captured.clear()
        study = NSIStudy(lookup, arm, int(arm != "none"))
        run = run_single_scenario(cfg, study, tmp_path / arm, seed=90001, posterior=0)
        cases[arm] = dict(study.tables())
        manifest = json.loads((run / "exposure_manifest.json").read_bytes())
        assert manifest["nsi_study"]["model_sha256"] == study.settings["model_sha256"]
        assert not list(run.rglob("finance_households*"))
        archive = tmp_path / f"{arm}.zip"
        report = create_archive(run, archive)
        assert verify_archive(archive) == report
        assert study.direct_counts == [4] * 13
        finance = cases[arm]["finance"]
        assert len(finance) == 26
        assert finance.policyholders.iloc[:2].sum() == 3
        if arm == "none":
            assert not captured and set(cases[arm]) == {"finance"}
            assert finance.groupby("year").policyholders.sum().eq(3).all()
            continue
        assert captured[2012].has_FI.to_dict() == {1: 0, 2: 1, 3: 0, 4: 0}
        assert captured[2012].loc[1, "elev_ft_total"] == 5
        assert captured[2011].loc[1, "TP"] > captured[2011].loc[2, "TP"]
        assert captured[2022].loc[3, "inside_SFHA"] == int(arm == "stay")
        assert captured[2022].loc[3, "exposure_point_id"] == ("renter-wet" if arm == "stay" else "renter-dry")
        if arm == "base":
            tokens = study.tokens
        else:
            assert study.tokens == tokens
    a, b = (cases[arm]["finance"].query("year == 2022 and group == 'renter'") for arm in ("base", "stay"))
    assert a.gul.sum() == 0 < b.gul.sum()


def test_required_household_loss_source(tmp_path):
    cfg, lookup = _fixture_config(tmp_path)
    cfg["tp_config"]["loss_ratio_source"] = "invalid"
    with pytest.raises(ValueError, match="household loss"):
        run_single_scenario(cfg, NSIStudy(lookup, "base", 1), tmp_path / "bad", 90001, 0)
    assert not (tmp_path / "bad").exists()
