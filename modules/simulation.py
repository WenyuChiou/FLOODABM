"""Run the NSI household experiment and retain native event-year diagnostics."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modules.actions.bayes_fast_predictors import MODEL_SHA256, build_fast_predictors
from modules.actions.fixed_point import apply_fixed_point_actions
from modules.actions.pipeline import run_household_decisions_for_year
from modules.actions.tp import TPConfig, TPGroupParams, household_event_loss_ratios
from modules.actions.vuln_for_tp import compute_fixed_point_losses
from modules.finance import run_finance_for_year
from modules.fixed_exposure import load_fixed_exposure
from modules.nsi_study import NSIStudy
from utils.finalize import save_tract_year_tables
from utils.fixed_point_outputs import file_sha256, source_revision
from utils.main_helpers import action_shares, build_flood_bookkeeping_rows, fixed_action_panel_row

ROOT = Path(__file__).resolve().parents[1]


def _tp_parameters(cfg):
    """Use the selected household thresholds and tenure-specific decay coefficients."""
    tp = cfg["tp_config"]
    if tp["loss_ratio_source"] != "household":
        raise ValueError("NSI requires household loss ratios")
    settings = TPConfig(**{k: tp[k] for k in (
        "shock_scale_owner", "shock_scale_renter", "clip_lo", "clip_hi", "shock_timing"
    )})
    settings.shock_mode = tp["shock_mode"]
    settings.skip_decay_on_shock = tp["skip_decay_on_shock"]
    settings.thr_owner = cfg["flood"]["ratio_threshold_owner"]
    settings.thr_renter = cfg["flood"]["ratio_threshold_renter"]
    return settings


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_single_scenario(cfg, study: NSIStudy, output: Path, seed: int, posterior: int):
    """Simulate from prepared residential points, settling losses before each transition."""
    years = range(cfg["years"]["start"], cfg["years"]["end"] + 1)
    hazard, dyn = cfg["hazard"], cfg["action_dynamics"]
    if hazard["depths_mode"] != "fixed_point" or not cfg["sfha_initialization"]["enabled"]:
        raise ValueError("NSI requires point depths and SFHA assignments")
    if (dyn["rl_backfill"] or dyn["bp_backfill"] or not dyn["eh_one_time"]
            or dyn["eh_once_min_ft"] != dyn["eh_once_max_ft"] or dyn["eh_once_min_ft"] <= 0):
        raise ValueError("NSI requires no backfill and a single positive elevation increment")
    tp = _tp_parameters(cfg)
    bounds = dict(cfg["draw_bounds"], FI_inside_SFHA=cfg["sfha_initialization"]["fi_draw_bounds_inside"])
    params = {group: TPGroupParams(**cfg["tp_decay_params"][group]) for group in ("owner", "renter")}
    owner, renter = build_fast_predictors(posterior)
    study.settings["model_sha256"] = MODEL_SHA256
    households = Path(cfg["files"]["households"])
    slots = Path(cfg["files"]["rental_slots"])
    exposure = load_fixed_exposure(households, years, coverage_mode=hazard["coverage_mode"],
                                   rental_slots_path=slots)
    state = exposure.state.copy()
    state["TP"] = state["TP_init"].astype(float)
    state["t_clock"] = 0.0
    state["has_FI"] = state["has_FI"].astype(int)
    tracts = sorted(set(state.tract_geoid.astype(str)) | set(exposure.points.tract_geoid.astype(str)))
    controls = study.arm == "none"
    scenario = "worst" if controls else "baseline"
    run = output / "baseline" / scenario
    (run / "decisions").mkdir(parents=True, exist_ok=False)
    exposure.coverage.to_csv(run / "exposure_coverage.csv", index=False)
    _write_json(run / "exposure_manifest.json", dict(
        schema_version=1, hazard_mode="fixed_point", coverage_mode=hazard["coverage_mode"],
        depth_units="m", scenario=scenario, model="household_posterior",
        source_year_by_year={str(y): y for y in years}, initial_households=len(state),
        decision_seed=seed, depth_seed=cfg["seed"], decision_seed_mode="year_offset",
        posterior_index=posterior, households_sha256=file_sha256(households),
        rental_slots_sha256=file_sha256(slots), output_mode="minimal",
        source_revision=source_revision(ROOT), config=cfg, nsi_study=study.settings,
    ))
    finance = cfg["finance"]
    terms = finance["owner_insurance_contents"]
    share = terms["owner_contents_ratio"]
    premium = dict(finance["default_premium"], contents_share_owner=share,
                   owner_insures_both=terms["owner_insures_both"])
    floor = cfg["flood"]["FFE_ft"]
    finances, damage, actions, panel, flood, trajectory = [], [], [], [], [], []

    for year in years:
        state = state.sort_values("i").reset_index(drop=True)
        event, ratios = compute_fixed_point_losses(
            state, exposure.event_depths(state, year), modules_root=ROOT / "modules",
            ffe_ft=floor, owner_contents_ratio=share,
            foundation_ft=study.foundation_heights(state, floor),
        )
        ledger, totals = run_finance_for_year(
            year=year, state_event=event, policy=cfg["policy"], premium=premium,
            owner_contents_ratio=share, owner_insures_both=terms["owner_insures_both"],
            include_household_usd=False,
        )
        # Only individual pre-insurance loss enters TP. Tract ratios are diagnostics.
        household_ratios = None if controls else household_event_loss_ratios(ledger)
        study.record_finance(year, ledger, event)
        depths = event.groupby("tract_geoid")["event_depth_m"].mean().to_dict()
        del ledger, event
        filtered = {str(k): r if r >= min(tp.thr_owner, tp.thr_renter) else 0.0 for k, r in ratios.items()}
        flood.extend(build_flood_bookkeeping_rows(year, tracts, ratios, filtered, depths,
                                                 tp.thr_owner, tp.thr_renter, None))
        totals.insert(1, "year", year)
        finances.append(totals)
        losses = totals[["year", "tract_geoid", "owner_gross_total_usd", "renter_gross_total_usd"]].rename(
            columns={"owner_gross_total_usd": "owner_usd", "renter_gross_total_usd": "renter_usd"})
        damage.append(losses.assign(both_usd=losses.owner_usd + losses.renter_usd))

        if controls:
            # Carry the input policies and positions through every event without new choices.
            actions.append(action_shares(state.assign(year=year, action="DN"), state))
            panel.append(fixed_action_panel_row(year, None, state, active=state))
            continue
        transition = partial(
            apply_fixed_point_actions, points=exposure.points, point_depths=exposure.depths[year],
            rental_slots=exposure.rental_slots, destination_seed=seed, year=year,
            elevation_ft=dyn["eh_once_min_ft"], apply_rl=dyn["apply_RL"], apply_bp=dyn["apply_BP"],
        )
        choices, following, _ = run_household_decisions_for_year(
            year=year, state=state, predictor_owner=owner, predictor_renter=renter,
            params_owner=params["owner"], params_renter=params["renter"], tp_cfg=tp,
            ratio_by_household=household_ratios, transition=partial(study.transition, transition, year),
            overlay_policy_names={"owner": "owner_standard", "renter": "renter_contents"},
            rng=np.random.RandomState(seed + year), years_step=cfg["years_step"],
            decision_threshold=cfg["decision_threshold"], draw_bounds=bounds,
        )
        panel.append(fixed_action_panel_row(year, choices, following, active=state))
        actions.append(action_shares(choices, following))
        # Policies chosen after the event apply next year. Buyouts can remove IDs.
        insured = choices.set_index("i", verify_integrity=True).action_realized.eq("FI")
        following["has_FI"] = following.i.map(insured).astype(int)
        state = following
        averages = state.groupby(["tract_geoid", "group"]).TP.mean()
        for tract in tracts:
            trajectory.append(dict(year=year, tract_geoid=tract, TP_owner=averages.get((tract, "owner"), np.nan),
                                   TP_renter=averages.get((tract, "renter"), np.nan), phase="after"))

    pd.DataFrame(panel).to_csv(run / "decisions/action_panel_counts.csv", index=False)
    tp_rows = pd.DataFrame(trajectory, columns=["year", "tract_geoid", "TP_owner", "TP_renter", "phase"])
    tp_rows.to_csv(run / "tp_traj.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(flood).to_csv(run / "flood_years_by_tract.csv", index=False, encoding="utf-8-sig")
    save_tract_year_tables(run, finances, damage, actions)
    sizes = [p.stat().st_size for p in run.rglob("*") if p.is_file()]
    _write_json(run / "output_summary.json", dict(mode="minimal", household_diagnostics=False,
                                                file_count_excluding_report=len(sizes),
                                                bytes_excluding_report=sum(sizes)))
    return run
