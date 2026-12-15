"""Synthetic checks for the WRR NSI profile. No location or study files required."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.actions import vuln_for_tp
from modules.nsi_study import NSIStudy, PRICE, finance_by_tract
from scripts.utilities import run_wrr_nsi, verify_wrr_nsi


def _case(arm="base"):
    lookup = pd.DataFrame(dict(exposure_point_id=["a", "b"], ft=[2.5, np.nan], always=[False, True]))
    return NSIStudy(lookup, arm, 1)


def test_height_follows_assignment_and_fails_on_missing_direct_building():
    study = _case()
    state = pd.DataFrame(dict(i=[4, 2, 7], exposure_point_id=["a", "a", "b"],
                              location_source=["NSI_2026", "NSI_2026", "FEMA"],
                              position_status=["assigned_building", "proxy", "assigned_building"]))
    assert study.foundation_heights(state, 1).to_dict() == {4: 2.5, 2: 1, 7: 1}
    state.loc[0, "position_status"] = "proxy"
    assert study.foundation_heights(state, 1).loc[4] == 1
    state.loc[2, "location_source"] = "NSI_2026"
    with pytest.raises(ValueError, match="direct NSI"):
        study.foundation_heights(state, 1)


def test_adjustment_keyed_by_id_and_no_new_floor_cutoff(monkeypatch):
    state = pd.DataFrame(dict(i=[3, 8], elev_ft_total=[5., 0.], rcv_kUSD=[100., 100.],
                              contents_kUSD=20., tract_geoid="01", group=["owner", "renter"],
                              foundation_ft=999.))
    depths = pd.DataFrame(dict(i=[8, 3], event_depth_m=[0., 0.1]))
    seen = []

    def quick(cat, root, ffe):
        seen.append(cat.ffe_ft_adjust.tolist())
        return pd.DataFrame(dict(gross_structure_loss=[3., 0.], gross_contents_loss=[1., 1.]))

    monkeypatch.setattr(vuln_for_tp, "compute_losses_quick", quick)
    kwargs = dict(modules_root=Path("."), ffe_ft=1., owner_contents_ratio=0.57)
    vuln_for_tp.compute_fixed_point_losses(state, depths, foundation_ft=pd.Series({8: 1., 3: 1.}), **kwargs)
    event, _ = vuln_for_tp.compute_fixed_point_losses(
        state, depths, foundation_ft=pd.Series({8: 1., 3: 2.5}), **kwargs)
    assert seen == [[6., 1.], [7.5, 1.]]
    assert event.gross_total_kUSD.tolist() == [4., 0.]
    with pytest.raises(ValueError, match="Foundation"):
        vuln_for_tp.compute_fixed_point_losses(state, depths, foundation_ft=pd.Series({8: 2.}), **kwargs)


def test_reporting_indexes_structure_before_policy_terms_and_leaves_tp_ledger_intact():
    f = pd.DataFrame(dict(identity=["owner", "renter", "owner"], has_FI=[1, 1, 0],
                          gross_structure_loss_kUSD=[10., 0., 10.], limit_structure_kUSD=6.,
                          deductible_structure_kUSD=1., gross_contents_loss_kUSD=3.,
                          payout_contents_kUSD=[2., 2., 0.], payout_total_kUSD=[8., 2., 0.],
                          premium_total_kUSD=[0.1, 0.2, 0.], gross_total_kUSD=[13., 3., 13.],
                          oop_total_kUSD=[5., 1., 0.], tract_geoid="01"))
    original = f.copy()
    flags = np.array([False, True, True])
    rows = finance_by_tract(2011, f, flags, flags).set_index("group")
    loss = 10 * 0.53575358
    assert rows.loc["owner", "payout"] == pytest.approx((loss - 1 + 2) * 800)
    assert rows.loc["owner", "gul"] == pytest.approx((loss + 3) * 2000)
    assert rows.loc["owner", "oop"] == pytest.approx((loss + 3) * 1000 - (loss + 1) * 800)
    assert rows.loc["owner", "grandfathered_paid"] == 1
    assert rows.loc["renter", "payout"] == 1600
    assert rows.loc["renter", "gul"] == 3000
    assert finance_by_tract(2022, f, flags, flags).payout.sum() == 8000
    pd.testing.assert_frame_equal(f, original)


def test_stay_suppresses_only_cohort_retry_then_releases_it():
    study = _case("stay")
    state = pd.DataFrame(dict(i=[1, 2], group="renter", inside_SFHA=[1, 0], TP=[0.2, 0.3],
                              exposure_point_id=["a", "b"], has_FI=0))
    study.event = pd.DataFrame(dict(wet=[True, False], event_depth_m=[2., 0.],
                                    effective_ffe_ft=[2.5, 1.]), index=[1, 2])
    study.initial = state.set_index("i").inside_SFHA
    study.fi20 = pd.Series({1: False, 2: True})

    def step(d, state, apply_rl=True):
        realized = d.action if apply_rl else d.action.replace({"RL": "DN"})
        return d.assign(action_realized=realized, RL_realized=realized.eq("RL")), state, {}

    decisions = pd.DataFrame(dict(i=[1, 2], action=["RL", "FI"]))
    assert not study.transition(step, 2021, decisions, state)[0].RL_realized.any()
    decisions["action"] = "RL"
    assert study.transition(step, 2022, decisions, state)[0].action.tolist() == ["DN", "RL"]
    assert study.transition(step, 2023, decisions, state)[0].RL_realized.all()
    assert len(study.moves) == 9
    assert study.tokens.keys() == {"pair", "movers"}


def test_rejects_mismatched_study_inputs_before_simulation(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_text("wrong")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_wrr_nsi.inputs(path, path, path)


def test_rates_distinguish_current_and_initial_zones_and_conditional_denominators():
    rows = []
    for group, choices in (("renter", {"FI": 4, "RL": 2, "DN": 4}),
                           ("owner", {"FI": 2, "BP": 1, "EH": 1, "DN": 6})):
        for action, count in choices.items():
            rows.append(dict(draw=1, year=2021, inside_SFHA=0, initial_sfha=1,
                             group=group, action=action, n=count))
    rates = verify_wrr_nsi.action_rates(pd.DataFrame(rows)).set_index(["group", "action"])
    assert rates.loc[("renter", "insurance"), "rate"] == 40
    assert rates.loc[("renter", "insurance"), "inside_SFHA"] == 0
    assert rates.loc[("renter", "relocation"), "inside_SFHA"] == 1
    assert rates.loc[("renter", "relocation"), "rate"] == pytest.approx(100 / 3)
    assert rates.loc[("owner", "first_elevation"), "rate"] == 12.5


def test_verifier_rehashes_files_even_with_completion_record(tmp_path):
    case = tmp_path / "none" / "00"
    case.mkdir(parents=True)
    info = dict(arm="none", draw=0, price=PRICE, payment_share=0.8, fallback_ft=1,
                include_buyers=False, inputs_sha256=run_wrr_nsi.HASHES, model_sha256=verify_wrr_nsi.MODEL_SHA256,
                files={"finance_00.csv": "obsolete"})
    (case / "complete.json").write_text(json.dumps(info))
    (case / "finance_00.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed output"):
        verify_wrr_nsi.verify(tmp_path, [1, 2, 50])


def test_reference_digest_detects_changed_seed_or_cohort_with_identical_csvs(tmp_path, monkeypatch):
    draws = [1, 2, 50]
    records = []
    for arm, labels in (("none", ["finance"]), ("base", ["finance", "decisions", "above", "movers"]),
                        ("stay", ["finance", "movers"])):
        for draw in ([0] if arm == "none" else draws):
            case = tmp_path / arm / f"{draw:02}"
            case.mkdir(parents=True)
            files = {}
            for label in labels:
                path = case / f"{label}_{draw:02}.csv"
                path.write_bytes(b"fixture")
                files[path.name] = sha256(b"fixture").hexdigest()
            tokens = {"pair": str(draw)} if draw else {}
            info = dict(arm=arm, draw=draw, price=PRICE, payment_share=0.8, fallback_ft=1,
                        include_buyers=False, inputs_sha256=run_wrr_nsi.HASHES, model_sha256=verify_wrr_nsi.MODEL_SHA256,
                        decision_seed=123, posterior=0, tokens=tokens, files=files)
            (case / "complete.json").write_text(json.dumps(info))
            records.append([arm, draw, 123, 0, tokens, files])
    digest = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    monkeypatch.setitem(verify_wrr_nsi.REFERENCE, (3, False), digest)
    assert verify_wrr_nsi.verify(tmp_path, draws) == digest
    record = tmp_path / "stay/01/complete.json"
    original = json.loads(record.read_bytes())
    for change in ({"decision_seed": 124}, {"tokens": {"pair": "other"}}):
        record.write_text(json.dumps({**original, **change}))
        with pytest.raises(ValueError, match="archive mismatch"):
            verify_wrr_nsi.verify(tmp_path, draws)
