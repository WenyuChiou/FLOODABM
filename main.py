# -*- coding: utf-8 -*-
"""
FLOODABM Main Simulation Runner
===============================

This is the primary entry point for running FLOODABM simulations.

QUICK START
-----------
    # Run with adaptation using the shipped models
    python main.py --scenario baseline --no-plots --output-mode full

    # Run without adaptation for comparison
    python main.py --scenario worst --no-plots --output-mode full

CLI ARGUMENTS
-------------
    --model-dir     : Model registry key (default: baseline; see --list-models)
    
    --scenario      : Simulation scenario (default: 'baseline')
                      'baseline' = Normal simulation with agent decisions
                      'worst'    = No-action scenario (all agents do nothing)
    
    --output-mode   : Output storage mode
                      'full'    = All files (~250MB)
                      'summary' = Tract-level only (~60MB)
                      'minimal' = Essential only (~10MB)
    
    --out-root      : Custom output directory (default: outputs/)
    --thr-owner     : Override the owner flood ratio threshold from YAML
    --thr-renter    : Override the renter flood ratio threshold from YAML
    --no-plots      : Skip all visualization generation
    --deterministic : Use fixed RNG each year for reproducibility

KEY PARAMETERS (config/abm_params.yaml)
---------------------------------------
tp_config:
    shock_timing    : 'end' or 'start'
                      'end'   = Decay TP first, then apply flood shock (recommended)
                      'start' = Apply shock first, then decay
    
    skip_decay_on_shock : true/false
                      true  = Tracts hit by flood skip decay that year (shock preserved)
                      false = All tracts decay every year regardless of flood
    
    shock_mode      : 'additive' or 'toward_one'
                      'additive'   = TP += flood_ratio
                      'toward_one' = TP moves toward 1.0 asymptotically

initial FI:
    The SFHA-aware benchmark reads preassigned has_FI values from the
    household file: homeowners 30%/3% and renters 8%/2% inside/outside SFHA.
    Legacy YAML initialization is available only when SFHA mode is disabled.

sfha_initialization:
    inside_SFHA       : seeded draw from the SFHA area share of each tract
    homeowner FI draw: U(0.00,0.10) inside SFHA; U(0.35,0.55) outside
    renter FI draw    : U(0.70,0.90)

depth_distribution_by_tract_year.csv:
    Household event depths are sampled in meters from the PRB raster-cell
    distribution for the current tract and year. The tract mean remains the
    calibrated input for tract-level TP shock and flood-prone classification.

flood:
    ratio_threshold_owner  : Flood ratio trigger for owner group (0.10 in the benchmark)
    ratio_threshold_renter : Flood ratio trigger for renter group (0.10 in the benchmark)

ARCHITECTURE
------------
    1. Configuration: Load YAML config, parse CLI arguments
    2. Data Loading: Households, flood depths, tract psychology
    3. Annual Loop: For each year, compute vulnerability, make decisions, update TP
    4. Finalization: Aggregate outputs, generate visualization plots

KEY OUTPUTS
-----------
    decisions/     : Action decisions per household per year
    finance/       : Insurance payouts, premiums, OOP costs
    vulnerability/ : Flood damage by tract
    visualization/ : Generated plots
    states/        : Household state snapshots
    tp_traj.csv    : Threat Perception trajectory by tract/year

See config/abm_params.yaml for all configurable parameters.
"""
from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
import argparse
from functools import partial
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd

# Ensure local imports work when running as a script
THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils._helpers import (
    load_yaml_cfg, resolve_path, years_from_cfg,
    load_households_csv, load_depths_legacy, depths_for_year,
    grp_params_from_yaml,
    load_insurance_policy, read_finance_from_yaml,
    finalize_has_fi,
)
from utils.main_helpers import (
    build_flood_bookkeeping_rows,
    save_decisions_and_update_prev,
    action_shares,
    save_action_shares,
    fixed_action_panel_row,
    append_tp_trajectory,
    advance_state_for_next_year,
    save_next_year_state,
    handle_no_action_year,
)
from modules.actions.vuln_for_tp import (
    ratio_by_tract_from_vuln,
    compute_fixed_point_losses,
    _attach_hh_flood_damage,
    _export_tract_flood_damage,
)
from modules.actions.tp import TPConfig, TPGroupParams, household_event_loss_ratios
from modules.actions.decision import (
    load_predictors, _init_fi_flags_from_yaml,
)
from modules.finance import run_finance_for_year
from modules.fixed_exposure import load_fixed_exposure
from modules.actions.fixed_point import apply_fixed_point_actions
from modules.wrr_flood_sequence import (
    EVENT_ORDERS, YEARS as WRR_YEARS, depth_sampling_seed, relabel_depth_inputs,
)
from modules.wrr_action_intervals import CASES as WRR_ACTION_CASES, apply_wrr_action_interval
from utils.sa_output_manager import SAOutputManager


# =============================================================================
# POST-SIMULATION: Aggregation & Visualization
# =============================================================================

from utils.finalize import finalize_and_plot, save_tract_year_tables
from utils.fixed_point_outputs import source_revision

if TYPE_CHECKING:
    from modules.nsi_study import NSIStudy


def load_depth_distributions(path: Path) -> dict[tuple[int, str], np.ndarray]:
    """Load tract-year grid-cell depth distributions in meters."""
    frame = pd.read_csv(path, dtype={"tract_geoid": str})
    required = {"year", "tract_geoid", "depth_values_m"}
    missing = sorted(required - set(frame.columns))
    if missing or frame[["year", "tract_geoid"]].duplicated().any():
        raise ValueError(f"Invalid depth-distribution table: missing={missing}")
    out: dict[tuple[int, str], np.ndarray] = {}
    for row in frame.itertuples(index=False):
        values = np.asarray(json.loads(row.depth_values_m), dtype=float)
        if len(values) == 0 or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid depth distribution for {row.tract_geoid}-{row.year}")
        out[(int(row.year), str(row.tract_geoid))] = values
    return out


def validate_depth_distribution_alignment(
    depths_long: pd.DataFrame,
    distributions: dict[tuple[int, str], np.ndarray],
    *,
    mean_tolerance_m: float = 0.05,
) -> None:
    """Require the tract means and grid-cell distributions to describe one hazard."""
    expected = {
        (int(row.year), str(row.tract_geoid)): float(row.depth_m)
        for row in depths_long.itertuples(index=False)
    }
    if set(distributions) != set(expected):
        missing = sorted(set(expected) - set(distributions))[:5]
        extra = sorted(set(distributions) - set(expected))[:5]
        raise ValueError(
            "files.depths_overall and files.depth_distributions must have matching "
            f"tract-year coverage; missing={missing}, extra={extra}"
        )
    mismatched = [
        (year, tract, expected[(year, tract)], float(values.mean()))
        for (year, tract), values in distributions.items()
        if abs(float(values.mean()) - expected[(year, tract)]) > mean_tolerance_m
    ]
    if mismatched:
        raise ValueError(
            "files.depths_overall and files.depth_distributions describe different "
            f"hazards; mean-depth mismatch exceeds {mean_tolerance_m} m: {mismatched[:5]}"
        )


def sample_event_depths(
    state: pd.DataFrame,
    year: int,
    distributions: dict[tuple[int, str], np.ndarray],
    rng: np.random.RandomState,
) -> pd.DataFrame:
    """Draw one PRB cell depth for each household in its current tract."""
    result = state[["i", "tract_geoid"]].copy()
    result["tract_geoid"] = result["tract_geoid"].astype(str)
    result["event_depth_m"] = np.nan
    for tract, index in result.groupby("tract_geoid", sort=True).groups.items():
        values = distributions.get((int(year), str(tract)))
        if values is None:
            raise KeyError(f"No PRB depth distribution for {year}-{tract}")
        result.loc[index, "event_depth_m"] = rng.choice(values, size=len(index), replace=True)
    if result["event_depth_m"].isna().any():
        raise ValueError(f"Incomplete household depth sample in {year}")
    return result[["i", "event_depth_m"]]


def _prepare_initial_fi(
    state: pd.DataFrame,
    ins_cfg: dict,
    *,
    sfha_enabled: bool,
    seed: int,
) -> pd.DataFrame:
    """Load validated preassigned FI status or use the legacy non-SFHA fallback."""
    if "has_FI" in state.columns:
        values = pd.to_numeric(state["has_FI"], errors="raise")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError("has_FI must contain only 0/1 values")
        out = state.copy()
        out["has_FI"] = values.astype("int8")
        return out

    if sfha_enabled:
        raise ValueError(
            "SFHA-aware configuration requires preassigned has_FI values "
            "in the household file"
        )

    supported_rate_keys = (
        "take_rate_by_tract_group",
        "take_rate_by_state",
        "take_rate_by_group",
    )
    has_grouped_rates = any(
        isinstance(ins_cfg.get(key), dict) and bool(ins_cfg[key])
        for key in supported_rate_keys
    )
    has_overall_rate = (
        "take_rate_overall" in ins_cfg and ins_cfg["take_rate_overall"] is not None
    )
    if not has_grouped_rates and not has_overall_rate:
        raise ValueError(
            "Legacy non-SFHA initialization requires a supported insurance_init "
            "rate; refusing to create an all-zero has_FI column"
        )

    return _init_fi_flags_from_yaml(
        state,
        ins_cfg,
        group_col="identity",
        tract_col="tract_geoid",
        seed=ins_cfg.get("seed", seed),
        overwrite=True,
    )


def _resolve_simulation_seeds(
    config_seed: int, decision_seed_override: int | None
) -> tuple[int, int]:
    """Return independent depth-sampling and decision RNG seeds."""
    depth_seed = int(config_seed)
    decision_seed = (
        depth_seed if decision_seed_override is None else int(decision_seed_override)
    )
    return depth_seed, decision_seed


def _refresh_sfha_after_relocation(
    state_before: pd.DataFrame,
    state_next: pd.DataFrame,
    sfha_share_map: dict[str, float],
    *,
    seed: int,
    year: int,
) -> pd.DataFrame:
    """Update inside_SFHA only for relocated or newly created households.

    Existing households retain their assigned attribute when they stay in the
    same tract. A destination tract share is used for RL destinations and for
    backfilled households; this keeps the attribute location-based without
    remapping every household each year.
    """
    out = state_next.copy()
    if "inside_SFHA" not in out.columns:
        out["inside_SFHA"] = 0
    old_tract = state_before.set_index("i")["tract_geoid"].astype(str)
    old_tract = old_tract[~old_tract.index.duplicated(keep="last")]
    old_for_next = out["i"].map(old_tract)
    new_location = old_for_next.isna() | (old_for_next.astype(str) != out["tract_geoid"].astype(str))
    if not new_location.any():
        return out
    for (tract, group), idx in out.loc[new_location].groupby(
        [
            out.loc[new_location, "tract_geoid"].astype(str),
            out.loc[new_location, "group"].astype(str).str.lower(),
        ]
    ).groups.items():
        share = float(sfha_share_map[str(tract)])
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"Invalid destination SFHA area share for {tract}: {share}")
        stream_seed = int(seed) + int(year) * 1009 + int(str(tract)[-6:]) * 17 + (1 if group == "renter" else 0)
        rng = np.random.default_rng(stream_seed)
        out.loc[idx, "inside_SFHA"] = (rng.random(len(idx)) < share).astype("int8")
    out["inside_SFHA"] = pd.to_numeric(out["inside_SFHA"], errors="raise").astype("int8")
    return out


def run_single_scenario(
    argv: list[str] | None = None,
    scenario_override: str | None = None,
    skip_comparison_plots: bool = False,
    *,
    nsi_study: NSIStudy | None = None,
) -> tuple[Path, "argparse.Namespace"]:
    """Run one scenario and return its output paths, arguments, and configuration.

    Each year settles flood losses at the current point and with the current
    insurance before applying adaptation to the following event. The legacy
    grid-depth path supports the submitted WRR benchmark.

    argv supplies CLI arguments and scenario_override selects baseline or worst.
    skip_comparison_plots disables the cross-scenario comparison plots.
    nsi_study supplies point heights and records the matched WRR study ledgers.
    Return (output_dir, out_root, visualization_dir, args, config).
    """
    
    # =========================================================================
    # SECTION 1: PATH CONFIGURATION
    # =========================================================================
    MODULES_ROOT = ROOT / "modules"
    ACTIONS_DIR = MODULES_ROOT / "actions"
    CONFIG_DIR = ROOT / "config"

    # Auto-detect available model directories using ModelRegistry
    from utils.model_registry import ModelRegistry
    registry = ModelRegistry(ROOT)  # Models are at project root level
    available_models = registry.list_models()
    if not available_models:
        available_models = ["models"]  # fallback

    # ---------- CLI args (override YAML) ----------
    ap = argparse.ArgumentParser(description="FLOODABM main runner")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "abm_params.yaml",
                    help="Simulation YAML; fixed-point input paths are relative to this file")
    ap.add_argument("--thr-owner", type=float, help="Override flood.ratio_threshold_owner")
    ap.add_argument("--thr-renter", type=float, help="Override flood.ratio_threshold_renter")
    ap.add_argument("--shock-owner", type=float, help="Override tp_config.shock_scale_owner")
    ap.add_argument("--shock-renter", type=float, help="Override tp_config.shock_scale_renter")
    ap.add_argument(
        "--scenario", choices=["baseline", "worst"],
        help="baseline = normal decisions/TP/actions; worst = no action (decisions off, TP off, finance not gated).",
    )
    ap.add_argument("--out-root", type=str,
                    help="Custom output root (default <repo>/outputs). The scenario name will be appended as a subfolder.")
    ap.add_argument("--compare-flood-or", action="store_true",
                    help="Plot grouped bars comparing Baseline vs Worst for Owner & Renter (two panels).")
    ap.add_argument("--compare-mode", choices=["total", "avg"], default="total",
                    help="Use 'total' USD or 'avg' USD per household.")
    ap.add_argument("--compare-severe-years", type=str, default="",
                    help="Comma-separated severe years to shade, e.g. '2011,2014,2021'.")
    plots_group = ap.add_mutually_exclusive_group()
    plots_group.add_argument("--no-plots", action="store_true", help="Skip plotting regardless of YAML settings.")
    plots_group.add_argument("--plots", action="store_true", help="Enable plotting regardless of YAML settings.")
    ap.add_argument(
        "--wrr-flood-order", choices=tuple(EVENT_ORDERS),
        help="Replay one saved revised WRR event order with --no-plots and a fresh output path.",
    )
    ap.add_argument(
        "--wrr-s4-case", choices=tuple(WRR_ACTION_CASES),
        help="Replay one saved WRR Figure S4 interval variation with --no-plots and a fresh output path.",
    )
    ap.add_argument("--deterministic", action="store_true", help="Use fixed RNG each year (no SEED+year offset) for reproducibility.")
    ap.add_argument(
        "--decision-seed",
        type=int,
        help="Override action-decision RNG only; depth-sampling seed remains fixed.",
    )
    ap.add_argument("--output-mode", choices=["full", "summary", "minimal"], default=None,
                    help="Output storage mode: full, summary, or minimal (fixed-point default).")
    ap.add_argument("--model-dir", choices=available_models, default="baseline",
                    help=f"Model directory (auto-detected): {', '.join(available_models)}")
    ap.add_argument("--list-models", action="store_true",
                    help="List all available models and exit")
    ap.add_argument("--run-all", action="store_true",
                    help="Run ALL detected models sequentially")
    ap.add_argument("--years", type=int, default=None,
                    help="Limit simulation to first N years (for testing)")
    ap.add_argument("--decision-threshold", type=float, default=None,
                    help="Override the YAML decision threshold (0.0 in the WRR benchmark).")
    ap.add_argument(
        "--fi-renter-bounds", type=float, nargs=2, metavar=("LOW", "HIGH"),
        help="Override draw_bounds.FI_renter without changing homeowner FI bounds.",
    )
    args = ap.parse_args(argv)
    CFG = load_yaml_cfg(args.config)
    hazard = CFG.get("hazard") or {}
    depths_mode = hazard.get("depths_mode", "grid_hist")
    if depths_mode not in {"grid_hist", "fixed_point"}:
        ap.error(f"Unknown hazard.depths_mode: {depths_mode}")
    fixed_point = depths_mode == "fixed_point"
    if nsi_study is not None and not fixed_point:
        ap.error("The NSI study requires fixed-point exposure")
    tp_loss_ratio_source = (CFG.get("tp_config") or {}).get("loss_ratio_source", "tract")
    if tp_loss_ratio_source not in ("tract", "household"):
        ap.error(f"Unknown tp_config.loss_ratio_source: {tp_loss_ratio_source}")
    if tp_loss_ratio_source == "household" and not fixed_point:
        ap.error("tp_config.loss_ratio_source: household requires hazard.depths_mode: fixed_point")
    if fixed_point and (not args.out_root or args.wrr_s4_case is not None):
        ap.error("fixed_point requires --out-root and does not replay archived --wrr-s4-case settings")
    if fixed_point and args.years is not None and args.years <= 0:
        ap.error("--years must be positive in fixed_point mode")
    saved_replay = args.wrr_flood_order is not None or args.wrr_s4_case is not None
    if args.wrr_flood_order is not None:
        if not args.no_plots:
            ap.error("--wrr-flood-order requires --no-plots; plotting uses the observed event years")
        if not args.out_root:
            ap.error("--wrr-flood-order requires an explicit --out-root")
    if args.wrr_s4_case is not None:
        if not args.no_plots or not args.out_root:
            ap.error("--wrr-s4-case requires --no-plots and an explicit --out-root")
        if args.model_dir != "baseline" or (scenario_override or args.scenario) not in {None, "baseline"}:
            ap.error("--wrr-s4-case uses only the baseline model and adaptation scenario")
        if args.deterministic or any(value is not None for value in (
            args.wrr_flood_order, args.thr_owner, args.thr_renter, args.shock_owner, args.shock_renter,
            args.fi_renter_bounds, args.decision_threshold, args.years,
        )):
            ap.error("--wrr-s4-case cannot be combined with other scientific overrides")
        try:
            apply_wrr_action_interval(CFG, args.wrr_s4_case)
        except ValueError as exc:
            ap.error(str(exc))
    
    # Override scenario if specified (for batch run)
    if scenario_override:
        args.scenario = scenario_override
    
    # If running in batch mode, skip comparison plots in individual runs
    if skip_comparison_plots:
        args.compare_flood_or = False

    if args.thr_owner is not None:
        CFG.setdefault("flood", {})["ratio_threshold_owner"] = float(args.thr_owner)
    if args.thr_renter is not None:
        CFG.setdefault("flood", {})["ratio_threshold_renter"] = float(args.thr_renter)
    if args.decision_threshold is not None:
        CFG["decision_threshold"] = float(args.decision_threshold)
    if args.fi_renter_bounds is not None:
        low, high = map(float, args.fi_renter_bounds)
        if not 0.0 <= low < high <= 1.0:
            ap.error("--fi-renter-bounds must be ordered within [0, 1]")
        CFG.setdefault("draw_bounds", {})["FI_renter"] = [low, high]
    # Shock scale overrides for TP configuration
    if args.shock_owner is not None:
        CFG.setdefault("tp_config", {})["shock_scale_owner"] = float(args.shock_owner)
    if args.shock_renter is not None:
        CFG.setdefault("tp_config", {})["shock_scale_renter"] = float(args.shock_renter)

    yaml_scen = str(CFG.get("scenario", "baseline")).strip().lower()
    SCEN = (args.scenario or yaml_scen or "baseline").lower()
    if args.wrr_flood_order is not None and SCEN not in {"baseline", "worst"}:
        ap.error("--wrr-flood-order requires a baseline or worst scenario")
    if args.wrr_s4_case is not None and SCEN != "baseline":
        ap.error("--wrr-s4-case requires the baseline adaptation scenario")
    NO_ACTION = (SCEN == "worst")

    # =========================================================================
    # SECTION 2: OUTPUT DIRECTORY SETUP
    # =========================================================================
    # Priority: CLI arg > environment variable > default (repo/outputs)
    env_out = os.environ.get("FLOODABM_OUTPUT_ROOT", None)
    OUT_ROOT = Path(args.out_root or env_out or (ROOT / "outputs")).resolve()
    # Always include model name in output path for consistent structure
    model_output = OUT_ROOT / args.model_dir
    OUTPUT_DIR = model_output / SCEN
    if not (saved_replay or fixed_point):
        OUTPUT_DIR = OUTPUT_DIR.resolve()
    else:
        if (
            model_output.parent != OUT_ROOT
            or model_output.is_symlink()
            or model_output.resolve() != model_output
        ):
            option = "fixed_point" if fixed_point else (
                "--wrr-flood-order" if args.wrr_s4_case is None else "--wrr-s4-case"
            )
            ap.error(f"{option} requires a model directory inside the explicit output root")
        # Do not resolve a possibly dangling scenario link into a new destination.
        OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    VIS_DIR = OUTPUT_DIR / "visualization"
    STATES_DIR = OUTPUT_DIR / "states"
    FIN_DIR = OUTPUT_DIR / "finance"
    DEC_DIR = OUTPUT_DIR / "decisions"
    for p in (OUTPUT_DIR, FIN_DIR, DEC_DIR):
        p.mkdir(parents=True, exist_ok=True)
    print(f"[scenario] {SCEN} | OUTPUT_DIR={OUTPUT_DIR}")

    # Initialize output manager (CLI flag > environment variable > default 'full')
    output_mode = args.output_mode or os.environ.get(
        "FLOODABM_OUTPUT_MODE", "minimal" if fixed_point else "full"
    )
    save_fixed_detail = not fixed_point or output_mode == "full"
    compact_fixed = fixed_point and output_mode == "minimal"
    output_mgr = SAOutputManager(mode=output_mode, output_dir=OUTPUT_DIR)
    if output_mode != "full":
        print(f"[info] Output mode: {output_mode} (storage optimization enabled)")
        if not fixed_point:
            est_size = output_mgr.get_estimated_size()
            print(f"[info] Estimated storage: ~{est_size.get('total', 250):.0f} MB")

    # =========================================================================
    # SECTION 3: DATA FILE PATH RESOLUTION
    # =========================================================================
    # Resolve paths relative to actions directory or absolute from YAML
    FILES = CFG.get("files", {}) or {}
    PATH_DEPTHS = resolve_path(ACTIONS_DIR, FILES.get("depths_overall"), MODULES_ROOT)
    PATH_DEPTH_DISTRIBUTIONS = resolve_path(
        ACTIONS_DIR, FILES.get("depth_distributions"), MODULES_ROOT
    )
    PATH_EVENTS = resolve_path(ACTIONS_DIR, FILES.get("flood_events"), MODULES_ROOT)
    PATH_RENTAL_SLOTS = None
    PATH_RENTAL_DESTINATION_POINTS = None
    if fixed_point:
        if not FILES.get("households"):
            raise ValueError("Fixed-point mode requires files.households")
        PATH_HOUSEHOLDS = (args.config.resolve().parent / FILES["households"]).resolve()
        if FILES.get("rental_slots"):
            PATH_RENTAL_SLOTS = (args.config.resolve().parent / FILES["rental_slots"]).resolve()
        if FILES.get("rental_destination_points"):
            PATH_RENTAL_DESTINATION_POINTS = (
                args.config.resolve().parent / FILES["rental_destination_points"]
            ).resolve()
    else:
        PATH_HOUSEHOLDS = resolve_path(ACTIONS_DIR, FILES.get("households"), MODULES_ROOT)
        if not PATH_DEPTHS or not PATH_DEPTHS.exists():
            raise FileNotFoundError("Depths file is required. Set files.depths_overall in YAML (JSON/CSV supported).")
        if not PATH_DEPTH_DISTRIBUTIONS or not PATH_DEPTH_DISTRIBUTIONS.exists():
            raise FileNotFoundError(
                "Grid-cell depth distributions are required. Set files.depth_distributions "
                "in YAML to the matching tract-year CSV."
            )
        print(f"[info] Using depths file:   {PATH_DEPTHS}")
    if not PATH_HOUSEHOLDS or not PATH_HOUSEHOLDS.is_file():
        raise FileNotFoundError("Households exposure DB is required. Set files.households (CSV) in YAML.")
    print(f"[info] Using households CSV: {PATH_HOUSEHOLDS}")

    # =========================================================================
    # SECTION 4: CORE PARAMETER EXTRACTION
    # =========================================================================
    # Threat Perception (TP) configuration
    TP_CFG_JSON = CFG.get("tp_config", {}) or {}
    FLOOD_JSON = CFG.get("flood", {}) or {}
    SEED, DECISION_SEED = _resolve_simulation_seeds(
        int(CFG.get("seed", 12345)), args.decision_seed
    )
    print(f"[cfg] depth_seed={SEED} | decision_seed={DECISION_SEED}")
    posterior_idx = os.environ.get("FLOODABM_POSTERIOR_IDX")
    if posterior_idx is not None:
        print(f"[cfg] Bayesian posterior draw index={posterior_idx}")
    YEARS_STEP = float(CFG.get("years_step", 1.0))
    DYN = CFG.get("action_dynamics") or {}
    INS_JSON = CFG.get("insurance_init", {}) or {}

    # ---------------------------------------------------------------------------
    # Flood Thresholds: Control when TP shock is triggered
    # - ratio_threshold: Minimum damage/value ratio to trigger TP shock
    # - depth_threshold_m: Optional depth-based trigger (meters)
    # ---------------------------------------------------------------------------
    FLOOD_RATIO_THRESHOLD = float(FLOOD_JSON.get("ratio_threshold", 0.5))  # legacy default
    DEPTH_THRESHOLD_M = FLOOD_JSON.get("depth_threshold_m", None)
    FFE_FT = float(FLOOD_JSON.get("FFE_ft", 0.5))
    SHOCK_TIMING = TP_CFG_JSON.get("shock_timing", "start")
    SHOCK_MODE = TP_CFG_JSON.get("shock_mode", "additive")
    # Owner/Renter specific thresholds for TP shock triggering
    _THR_OWNER = float(FLOOD_JSON.get("ratio_threshold_owner", FLOOD_RATIO_THRESHOLD))
    _THR_RENTER = float(FLOOD_JSON.get("ratio_threshold_renter", FLOOD_RATIO_THRESHOLD))

    # ---------------------------------------------------------------------------
    # Action Dynamics: Control how household actions are applied
    # - EH (Elevation): One-time or cumulative, with min/max/cap limits
    # - RL (Relocation): Whether to apply and backfill destination tracts
    # - BP (Buyout Program): Sampling method for protection levels
    # ---------------------------------------------------------------------------
    EH_ONE_TIME = bool(DYN.get("eh_one_time", False))
    EH_ONCE_MIN_FT = float(DYN.get("eh_once_min_ft", 3.0))
    EH_ONCE_MAX_FT = float(DYN.get("eh_once_max_ft", 5.0))
    EH_STEP_FT = float(DYN.get("eh_step_ft", 1.0))
    EH_CAP_FT = float(DYN.get("eh_cap_ft", 8.0))
    APPLY_RL = bool(DYN.get("apply_RL", True))
    RL_BACKFILL = bool(DYN.get("rl_backfill", True))
    APPLY_BP = bool(DYN.get("apply_BP", True))
    BP_BACKFILL = bool(DYN.get("bp_backfill", False))
    BP_SAMPLER = str(DYN.get("bp_sampler", "lognorm_from_totals"))

    CV_NJ = {"rcv": 0.694, "contents": 1.8}
    if fixed_point and (RL_BACKFILL or BP_BACKFILL or not EH_ONE_TIME
                        or EH_ONCE_MIN_FT != EH_ONCE_MAX_FT
                        or not np.isfinite(EH_ONCE_MIN_FT) or EH_ONCE_MIN_FT <= 0):
        raise ValueError("Fixed-point actions require no backfill and one fixed positive elevation increment")

    # ---------------------------------------------------------------------------
    # Decision threshold: minimum adoption probability before the random draw.
    # ---------------------------------------------------------------------------
    DECISION_THRESHOLD = float(CFG.get("decision_threshold", 0.5))

    print(
        f"[cfg] ratio_threshold_owner={_THR_OWNER} | ratio_threshold_renter={_THR_RENTER} | "
        f"depth_threshold_m={DEPTH_THRESHOLD_M} | FFE_ft={FFE_FT} | shock_timing={SHOCK_TIMING} | "
        f"decision_threshold={DECISION_THRESHOLD}"
    )

    # ---------------------------------------------------------------------------
    # Finance Configuration: Insurance premiums and coverage
    # ---------------------------------------------------------------------------
    PREMIUM_CFG_BY_STATE, DEFAULT_PREMIUM, OWNER_INS = read_finance_from_yaml(CFG)
    def _premium_for_state_df(df_state: pd.DataFrame) -> dict:
        return dict(DEFAULT_PREMIUM)
    OWNER_CONTENTS_RATIO = float(OWNER_INS.get("owner_contents_ratio", 0.57))
    OWNER_INSURES_BOTH = bool(OWNER_INS.get("owner_insures_both", True))

    policy_dict = load_insurance_policy(CFG)

    # =========================================================================
    # SECTION 5: DATA LOADING
    # =========================================================================
    source_by_target = {}
    exposure = None
    if fixed_point:
        # Supported point-depth inputs are keyed by simulation/source year.
        YEARS = years_from_cfg(CFG, WRR_YEARS, PATH_EVENTS)
        if args.wrr_flood_order is not None:
            if tuple(YEARS) != WRR_YEARS or args.years is not None:
                ap.error("Fixed-point WRR flood-order replay requires all 2011–2023 target years")
            source_by_target = dict(zip(WRR_YEARS, EVENT_ORDERS[args.wrr_flood_order], strict=True))
        if args.years is not None:
            YEARS = YEARS[:args.years]
        if not YEARS:
            raise ValueError("Fixed-point configuration selects no flood years")
        source_years = {source_by_target.get(year, year) for year in YEARS}
        coverage_mode = hazard.get("coverage_mode", "strict")
        exposure = load_fixed_exposure(
            PATH_HOUSEHOLDS, source_years, coverage_mode=coverage_mode,
            rental_slots_path=PATH_RENTAL_SLOTS,
            rental_destination_points_path=PATH_RENTAL_DESTINATION_POINTS,
        )
        STATE = exposure.state
        exposure.coverage.to_csv(OUTPUT_DIR / "exposure_coverage.csv", index=False)
        with PATH_HOUSEHOLDS.open("rb") as source:
            household_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        rental_slots_sha256 = None
        if PATH_RENTAL_SLOTS is not None:
            with PATH_RENTAL_SLOTS.open("rb") as source:
                rental_slots_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        manifest = {
            "schema_version": 1,
            "hazard_mode": depths_mode, "coverage_mode": coverage_mode, "depth_units": "m",
            "scenario": SCEN, "model": args.model_dir,
            "source_year_by_year": {year: source_by_target.get(year, year) for year in YEARS},
            "initial_households": len(STATE), "decision_seed": DECISION_SEED,
            "depth_seed": SEED, "decision_seed_mode": "fixed" if args.deterministic else "year_offset",
            "posterior_index": posterior_idx, "households_sha256": household_sha256,
            "rental_slots_sha256": rental_slots_sha256, "output_mode": output_mode,
            "source_revision": source_revision(ROOT), "config": CFG,
        }
        if PATH_RENTAL_DESTINATION_POINTS is not None:
            with PATH_RENTAL_DESTINATION_POINTS.open("rb") as source:
                manifest["rental_destination_points_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
        if nsi_study is not None:
            manifest["nsi_study"] = nsi_study.settings
        (OUTPUT_DIR / "exposure_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        DEPTHS_LONG = load_depths_legacy(PATH_DEPTHS)
        DEPTH_DISTRIBUTIONS = load_depth_distributions(PATH_DEPTH_DISTRIBUTIONS)
        if args.wrr_flood_order is not None:
            DEPTHS_LONG, DEPTH_DISTRIBUTIONS, source_by_target = relabel_depth_inputs(
                args.wrr_flood_order, DEPTHS_LONG, DEPTH_DISTRIBUTIONS
            )
            print(f"[info] WRR flood order {args.wrr_flood_order}, source years: {list(source_by_target.values())}")
        validate_depth_distribution_alignment(DEPTHS_LONG, DEPTH_DISTRIBUTIONS)
        print(f"[info] Using depth distributions: {len(DEPTH_DISTRIBUTIONS)} tract-years")
        YEARS = years_from_cfg(CFG, DEPTHS_LONG["year"].unique(), PATH_EVENTS)
        if args.years:
            YEARS = sorted(YEARS)[:args.years]
        STATE = load_households_csv(PATH_HOUSEHOLDS)
    print(f"[info] YEARS: {YEARS}")
    print(f"[info] Loaded households: {len(STATE):,} rows")
    SFHA_CFG = CFG.get("sfha_initialization", {}) or {}
    SFHA_SHARE_MAP: dict[str, float] = {}
    if bool(SFHA_CFG.get("enabled", False)) and not fixed_point:
        if "inside_SFHA" not in STATE.columns:
            raise ValueError("SFHA-aware configuration requires inside_SFHA in households CSV")
        STATE["inside_SFHA"] = pd.to_numeric(STATE["inside_SFHA"], errors="raise").astype("int8")
        if not STATE["inside_SFHA"].isin([0, 1]).all():
            raise ValueError("inside_SFHA must contain only 0/1 values")
        share_path = resolve_path(ACTIONS_DIR, SFHA_CFG.get("shares_file"), MODULES_ROOT)
        if share_path is None or not share_path.exists():
            raise FileNotFoundError("SFHA-aware configuration requires shares_file")
        share_df = pd.read_csv(share_path, dtype={"tract_geoid": "string"})
        required_share_cols = {"tract_geoid", "sfha_share", "share_status"}
        if not required_share_cols.issubset(share_df.columns):
            raise ValueError(f"SFHA shares file missing columns: {sorted(required_share_cols - set(share_df.columns))}")
        if share_df.duplicated(["tract_geoid"]).any():
            raise ValueError("SFHA shares file contains duplicate tract rows")
        if not share_df["share_status"].eq("SFHA_area_fraction").all():
            raise ValueError("Revised benchmark requires tract SFHA area shares")
        share_df["tract_geoid"] = share_df["tract_geoid"].astype(str)
        share_df["sfha_share"] = pd.to_numeric(share_df["sfha_share"], errors="raise")
        if not share_df["sfha_share"].between(0.0, 1.0).all():
            raise ValueError("SFHA shares must be in [0, 1]")
        SFHA_SHARE_MAP = {
            str(tract): float(share)
            for tract, share in share_df[["tract_geoid", "sfha_share"]].itertuples(index=False, name=None)
        }
        expected_share_keys = set(STATE["tract_geoid"].astype(str).unique())
        missing_share_keys = sorted(expected_share_keys - set(SFHA_SHARE_MAP))
        if missing_share_keys:
            raise ValueError(f"SFHA shares are missing tracts: {missing_share_keys}")
        print(f"[info] inside_SFHA households: {int(STATE['inside_SFHA'].sum()):,}")
    had_preassigned_fi = "has_FI" in STATE.columns
    STATE = _prepare_initial_fi(
        STATE,
        INS_JSON,
        sfha_enabled=bool(SFHA_CFG.get("enabled", False)),
        seed=int(CFG.get("seed", 42)),
    )
    source_label = "household file" if had_preassigned_fi else "legacy YAML fallback"
    print(f"[info] Initial has_FI from {source_label}: {STATE['has_FI'].sum():,} households")

    # =========================================================================
    # SECTION 6: PSYCHOLOGY INITIALIZATION
    # =========================================================================
    # Initialize tract-level psychological factors (TP, CP, SP, SC, PA)
    # for both owner (homeowner) and renter groups
    TRACTS = set(STATE["tract_geoid"].astype(str))
    if exposure is None:
        TRACTS.update(DEPTHS_LONG["tract_geoid"].astype(str))
    else:
        TRACTS.update(exposure.points["tract_geoid"].astype(str))
    TRACTS = sorted(TRACTS)
    PARAMS_OWNER = grp_params_from_yaml(CFG, "owner", TPGroupParams)
    PARAMS_RENTER = grp_params_from_yaml(CFG, "renter", TPGroupParams)
    TP_CFG = TPConfig(
        shock_scale_owner=float(TP_CFG_JSON.get("shock_scale_owner", 1.0)),
        shock_scale_renter=float(TP_CFG_JSON.get("shock_scale_renter", 1.0)),
        shock_timing=SHOCK_TIMING,
    )
    setattr(TP_CFG, "shock_mode", SHOCK_MODE)
    setattr(TP_CFG, "thr_owner", _THR_OWNER)
    setattr(TP_CFG, "thr_renter", _THR_RENTER)
    setattr(TP_CFG, "flood_ratio_threshold", FLOOD_RATIO_THRESHOLD)
    setattr(TP_CFG, "clip_lo", float(TP_CFG_JSON.get("clip_lo", 0.0)))
    setattr(TP_CFG, "clip_hi", float(TP_CFG_JSON.get("clip_hi", 1.0)))
    setattr(TP_CFG, "skip_decay_on_shock", bool(TP_CFG_JSON.get("skip_decay_on_shock", False)))

    # --- Household-level psychology initialization ---
    # Each household has its own TP/CP/SP/SC/PA drawn from Beta distributions
    # (generated by generate_household_psych.py, stored in CSV)
    psych_init_cols = ["TP_init", "CP_init", "SP_init", "SC_init", "PA_init"]
    missing_psych = [c for c in psych_init_cols if c not in STATE.columns]
    if missing_psych:
        raise ValueError(
            f"Household CSV is missing psych columns: {missing_psych}. "
            "Use the shipped household CSV for the benchmark. For a custom inventory, "
            "see docs/PARAMETERS.md for generating the columns in a new CSV."
        )
    STATE["TP"] = STATE["TP_init"].astype(float)
    STATE["t_clock"] = 0.0

    MODEL_PATH = registry.get_path(args.model_dir)
    if MODEL_PATH is None:
        MODEL_PATH = ROOT / "models" / args.model_dir  # fallback
    predictor_owner, predictor_renter = load_predictors(MODEL_PATH)

    # =========================================================================
    # SECTION 7: ANNUAL SIMULATION LOOP
    # =========================================================================
    # Each year: vulnerability → finance → decisions → TP update → state advance
    tp_rows: list[dict] = []  # Collect TP trajectory data
    action_panel_rows: list[dict[str, int]] = []
    flood_rows: list[dict] = []
    finance_tables: list[pd.DataFrame] = []
    damage_tables: list[pd.DataFrame] = []
    action_tables: list[pd.DataFrame] = []
    INIT_FI_COL = "has_FI"
    dec_prev = STATE[["i"]].copy() if "i" in STATE.columns else STATE.reset_index()[["index"]].rename(columns={"index": "i"})
    dec_prev["has_FI"] = (
        pd.to_numeric(STATE[INIT_FI_COL], errors="coerce").fillna(0).astype(int)
        if INIT_FI_COL in STATE.columns else 0
    )

    for y in YEARS:
        # -----------------------------------------------------------------------
        # STEP 7.1: Prepare state snapshot for this year
        # Disaster happens first, then households may relocate
        # -----------------------------------------------------------------------
        STATE_V = STATE.copy()
        STATE_V = finalize_has_fi(STATE_V, dec_prev=dec_prev, sticky=False)
        STATE_V["tract_geoid"] = STATE_V["tract_geoid"].astype(str)
        STATE_V.insert(1, "year", y)
        if save_fixed_detail and output_mgr.should_save('state_csvs'):
            STATES_DIR.mkdir(parents=True, exist_ok=True)
            STATE_V.to_csv(STATES_DIR / f"state_for_vuln_{y}.csv", index=False, encoding="utf-8-sig")

        # -----------------------------------------------------------------------
        # STEP 7.2: Load flood depth data for current year
        source_year = source_by_target.get(y, y)
        if exposure is not None:
            STATE_V = STATE_V.sort_values("i").reset_index(drop=True)
            STATE_V_WITH_DMG, ratio_raw = compute_fixed_point_losses(
                STATE_V, exposure.event_depths(STATE_V, source_year),
                modules_root=MODULES_ROOT, ffe_ft=FFE_FT,
                owner_contents_ratio=OWNER_CONTENTS_RATIO,
                foundation_ft=(nsi_study.foundation_heights(STATE_V, FFE_FT)
                               if nsi_study is not None else None),
            )
            STATE_V_WITH_DMG["event_source_year"] = source_year
            dmap = STATE_V_WITH_DMG.groupby("tract_geoid")["event_depth_m"].mean().to_dict()
        else:
            depths_y = depths_for_year(DEPTHS_LONG, y)
            dmap = dict(zip(depths_y["tract_geoid"].astype(str), depths_y["depth_m"].astype(float)))
            sampled_depths = sample_event_depths(
                STATE_V, y, DEPTH_DISTRIBUTIONS,
                np.random.RandomState(depth_sampling_seed(SEED, int(y), source_by_target)),
            )
            STATE_V_WITH_DMG = _attach_hh_flood_damage(
                state_df=STATE_V.copy(), year=y, depths_long=DEPTHS_LONG,
                modules_root=MODULES_ROOT, ffe_ft=FFE_FT, event_depth_m=sampled_depths,
            )
            ratio_raw = ratio_by_tract_from_vuln(
                state=STATE_V, depths_long=DEPTHS_LONG, year=y,
                modules_root=MODULES_ROOT, FFE_ft=FFE_FT,
                owner_contents_ratio=OWNER_CONTENTS_RATIO,
            )
        if not compact_fixed:
            _export_tract_flood_damage(
                state_with_damage=STATE_V_WITH_DMG, year=y, out_root=OUTPUT_DIR,
                save_breakdown=save_fixed_detail,
            )

        # Filter by minimum of owner/renter thresholds; actual group-specific filtering in TP update
        _min_thr = min(_THR_OWNER, _THR_RENTER)
        ratio_used = {str(t): (float(r) if float(r) >= _min_thr else 0.0) for t, r in ratio_raw.items()}
        print(f"ratio_used: {sum(v>0.0 for v in ratio_used.values()):,} tracts with ratio >= {_min_thr}")

        # -----------------------------------------------------------------------
        # STEP 7.5: Apply insurance financials
        # Computes payouts, premiums, and OOP costs based on decisions
        # -----------------------------------------------------------------------
        FIN_HH2, FIN_TRACT = run_finance_for_year(
            year=y,
            state_event=STATE_V_WITH_DMG,
            depth_map=dmap,
            ratio_by_tract=ratio_used,
            decisions=dec_prev if exposure is None else None,
            policy=policy_dict,
            idxer=None,
            gate_by_decisions=not NO_ACTION and exposure is None,
            renters_have_structure=False,
            tract_col="tract_geoid",
            modules_root=ROOT / "modules",
            output_dir=FIN_DIR,
            save_csv=save_fixed_detail and output_mgr.should_save('finance_households'),
            compact_output=(output_mode != 'full'),
            premium={**_premium_for_state_df(STATE_V),
                     "contents_share_owner": OWNER_CONTENTS_RATIO,
                     "owner_insures_both": OWNER_INSURES_BOTH},
            owner_contents_ratio=OWNER_CONTENTS_RATIO,
            owner_insures_both=OWNER_INSURES_BOTH,
            ffe_ft=FFE_FT,
            fixed_point=exposure is not None,
            save_tract_csv=False,
            include_household_usd=save_fixed_detail,
        )
        household_ratios = (
            household_event_loss_ratios(FIN_HH2)
            if not NO_ACTION and tp_loss_ratio_source == "household" else None
        )
        finance_households = len(FIN_HH2)
        if nsi_study is not None:
            nsi_study.record_finance(y, FIN_HH2, STATE_V_WITH_DMG)
        del FIN_HH2, STATE_V_WITH_DMG

        # Maintain ordering
        STATE = STATE.sort_values(["i"]).reset_index(drop=True)
        STATE["tract_geoid"] = STATE["tract_geoid"].astype(str)

        # Flood bookkeeping
        flood_rows.extend(build_flood_bookkeeping_rows(
            y, TRACTS, ratio_raw, ratio_used, dmap, _THR_OWNER, _THR_RENTER, DEPTH_THRESHOLD_M
        ))

        if not compact_fixed:
            FIN_TRACT.to_csv(FIN_DIR / f"finance_tract_{y}.csv", index=False, encoding="utf-8-sig")
        if fixed_point:
            FIN_TRACT.insert(1, "year", y)
            finance_tables.append(FIN_TRACT)
            damage = FIN_TRACT[["year", "tract_geoid", "owner_gross_total_usd", "renter_gross_total_usd"]].rename(
                columns={"owner_gross_total_usd": "owner_usd", "renter_gross_total_usd": "renter_usd"},
            )
            damage["both_usd"] = damage["owner_usd"] + damage["renter_usd"]
            damage_tables.append(damage)

        if not NO_ACTION:
            # -------------------------------------------------------------------
            # STEP 7.6: Run agent decision model (BASELINE MODE ONLY)
            # Uses Bayesian predictors to determine actions, updates TP
            # -------------------------------------------------------------------
            from modules.actions.pipeline import run_household_decisions_for_year
            # Decision RNG only; flood-depth sampling uses the fixed depth seed above.
            _year_seed = (
                DECISION_SEED
                if getattr(args, "deterministic", False)
                else (DECISION_SEED + y)
            )
            transition = None
            if exposure is not None:
                transition = partial(
                    apply_fixed_point_actions, points=exposure.points,
                    point_depths=exposure.depths[source_year], rental_slots=exposure.rental_slots,
                    destination_seed=DECISION_SEED, year=y, elevation_ft=EH_ONCE_MIN_FT,
                    apply_rl=APPLY_RL, apply_bp=APPLY_BP,
                )
                if nsi_study is not None:
                    transition = partial(nsi_study.transition, transition, y)
            transition_args = {} if transition is None else {"transition": transition}
            dec, STATE_NEXT_NO_EH, CHG = run_household_decisions_for_year(
                year=y, state=STATE if exposure is None else STATE_V.drop(columns="year"),
                predictor_owner=predictor_owner, predictor_renter=predictor_renter,
                params_owner=PARAMS_OWNER, params_renter=PARAMS_RENTER, tp_cfg=TP_CFG,
                ratio_by_tract=ratio_used,
                ratio_by_household=household_ratios,
                overlay_policy_names={"owner": "owner_standard", "renter": "renter_contents"},
                rng=np.random.RandomState(_year_seed), years_step=YEARS_STEP,
                reset_clock_on_flood=True,
                action_dyn={
                    "eh_one_time": EH_ONE_TIME,
                    "eh_once_min_ft": EH_ONCE_MIN_FT,
                    "eh_once_max_ft": EH_ONCE_MAX_FT,
                    "eh_step_ft": EH_STEP_FT,
                    "eh_cap_ft": EH_CAP_FT,
                    "apply_RL": APPLY_RL,
                    "rl_backfill": RL_BACKFILL,
                    "apply_BP": APPLY_BP,
                    "bp_backfill": BP_BACKFILL,
                    "bp_sampler": BP_SAMPLER,
                    "cv_nj": CV_NJ,
                },
                depth_m_by_tract=dmap if exposure is None else None, rl_dest_k_best=50,
                decision_threshold=DECISION_THRESHOLD,
                draw_bounds=({**(CFG.get("draw_bounds", {}) or {}),
                              "FI_inside_SFHA": SFHA_CFG.get("fi_draw_bounds_inside")}
                             if bool(SFHA_CFG.get("enabled", False)) else CFG.get("draw_bounds", None)),
                **transition_args,
            )

            print(
                f"[year {y}] Households: {len(STATE):,} | Flooded tracts: {sum(v>0.0 for v in ratio_used.values()):,} | "
                f"Decisions: {len(dec):,} | Finance (hh): {finance_households:,} | Finance (tract): {len(FIN_TRACT):,}"
            )
            if fixed_point:
                action_panel_rows.append(fixed_action_panel_row(y, dec, STATE_NEXT_NO_EH, active=STATE))

            # Update next-year insurance even when household files are omitted.
            dec_prev = save_decisions_and_update_prev(dec, STATE, y, DEC_DIR, save_detail=save_fixed_detail)

            # Per-tract action shares & EH coverage
            shares = action_shares(dec, STATE_NEXT_NO_EH)
            if fixed_point:
                action_tables.append(shares)
            if not compact_fixed:
                save_action_shares(shares, y, DEC_DIR)

            # TP trajectory (aggregate from household-level to tract-level for output)
            _tp_agg = STATE_NEXT_NO_EH[["tract_geoid","group","TP"]].copy()
            _tp_agg["tract_geoid"] = _tp_agg["tract_geoid"].astype(str)
            _tp_own = _tp_agg[_tp_agg["group"]=="owner"].groupby("tract_geoid")["TP"].mean()
            _tp_ren = _tp_agg[_tp_agg["group"]=="renter"].groupby("tract_geoid")["TP"].mean()
            for tg in TRACTS:
                tp_rows.append({
                    "year": y, "tract_geoid": tg,
                    "TP_owner": float(_tp_own.get(tg, np.nan)),
                    "TP_renter": float(_tp_ren.get(tg, np.nan)),
                    "phase": "after",
                })

            # Advance to next-year state
            if bool(SFHA_CFG.get("enabled", False)) and exposure is None:
                STATE_NEXT_NO_EH = _refresh_sfha_after_relocation(
                    STATE, STATE_NEXT_NO_EH, SFHA_SHARE_MAP,
                    seed=int(SFHA_CFG.get("assignment_seed", SEED)), year=y,
                )
            STATE = advance_state_for_next_year(STATE, STATE_NEXT_NO_EH, y)

            # Save next-year state snapshot
            if save_fixed_detail and output_mgr.should_save('state_next_csvs'):
                STATES_DIR.mkdir(parents=True, exist_ok=True)
                save_next_year_state(STATE, y, dec_prev, STATES_DIR)
        else:
            # NO_ACTION mode
            print(f"[year {y}] NO_ACTION mode — decisions/TP skipped, finance gating off")
            dec_prev = handle_no_action_year(
                STATE, y, DEC_DIR, tp_rows, None,
                save_detail=save_fixed_detail, include_annual_counts=fixed_point,
                action_tables=action_tables if fixed_point else None,
                save_annual_shares=not compact_fixed,
            )
            if fixed_point:
                action_panel_rows.append(fixed_action_panel_row(y, None, STATE, active=STATE))

            if save_fixed_detail and output_mgr.should_save('state_next_csvs'):
                STATE_OUT = STATE.copy()
                STATE_OUT["tract_geoid"] = STATE_OUT["tract_geoid"].astype(str)
                STATE_OUT.insert(1, "year", y + 1)
                STATE_OUT = finalize_has_fi(STATE_OUT, dec_prev=dec_prev, sticky=False)
                STATES_DIR.mkdir(parents=True, exist_ok=True)
                STATE_OUT.to_csv(STATES_DIR / f"state_next_{y+1}.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # SECTION 8: POST-SIMULATION FINALIZATION
    # =========================================================================
    # Always save TP trajectory and flood trigger data (needed for SA)
    tp_columns = ["year", "tract_geoid", "TP_owner", "TP_renter", "phase"]
    tp_traj = pd.DataFrame(tp_rows, columns=tp_columns if fixed_point else None)
    if fixed_point and action_panel_rows:
        pd.DataFrame(action_panel_rows).to_csv(DEC_DIR / "action_panel_counts.csv", index=False)
    if fixed_point or output_mgr.should_save('tp_trajectory'):
        tp_traj.to_csv(OUTPUT_DIR / "tp_traj.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(flood_rows).to_csv(OUTPUT_DIR / "flood_years_by_tract.csv", index=False, encoding="utf-8-sig")

    # Aggregate results across years and generate visualization plots
    ENABLE_PLOTS_CFG = bool(CFG.get("output", {}).get("enable_plots", not fixed_point))
    render_plots = (args.plots or ENABLE_PLOTS_CFG) and not args.no_plots
    if fixed_point:
        save_tract_year_tables(OUTPUT_DIR, finance_tables, damage_tables, action_tables)
    if (fixed_point and not compact_fixed) or render_plots:
        finalize_and_plot(
            YEARS, OUTPUT_DIR, FIN_DIR, DEC_DIR, VIS_DIR, CFG, OUT_ROOT, args, tp_rows, flood_rows,
            output_mgr, render_plots=render_plots, export_excel=save_fixed_detail, save_tp=not fixed_point,
            aggregate_yearly=not fixed_point, fixed_point=fixed_point, diagnostic_only=compact_fixed,
        )
    elif not compact_fixed:
        print("[info] plotting skipped (enable_plots YAML=", ENABLE_PLOTS_CFG, ", --no-plots=", getattr(args, 'no_plots', False), ")")
    
    if fixed_point:
        output_files = {str(path.relative_to(OUTPUT_DIR)): path.stat().st_size
                        for path in OUTPUT_DIR.rglob("*") if path.is_file()}
        total_bytes = sum(output_files.values())
        report = {
            "mode": output_mode, "household_diagnostics": save_fixed_detail,
            "file_count_excluding_report": len(output_files),
            "bytes_excluding_report": total_bytes,
        }
        (OUTPUT_DIR / "output_summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8",
        )
        print(f"[output] {len(output_files):,} files, {total_bytes:,} bytes before summary")
    else:
        output_mgr.create_summary_report(OUTPUT_DIR / "output_summary.json")
    
    return OUTPUT_DIR, OUT_ROOT, VIS_DIR, args, CFG


def main(argv: list[str] | None = None) -> None:
    """
    Main simulation entry point.
    
    Orchestrates the full FLOODABM simulation flow:
    1. Parse configuration (YAML + CLI)
    2. Load household and flood depth data
    3. Initialize tract-level psychology
    4. Run yearly simulation loop
    5. Aggregate outputs and generate plots
    
    If --compare-flood-or is specified, automatically runs BOTH baseline and worst
    scenarios, then generates comparison plots.
    
    Args:
        argv: Optional command line arguments (for testing)
    """
    # Pre-parse to check if --compare-flood-or is specified
    ap_check = argparse.ArgumentParser(add_help=False)
    ap_check.add_argument("--compare-flood-or", action="store_true")
    ap_check.add_argument("--compare-all-models", action="store_true", 
                          help="Run baseline vs worst comparison for ALL registered models")
    ap_check.add_argument("--compare-severe-years", type=str, default="")
    ap_check.add_argument("--list-models", action="store_true")
    ap_check.add_argument("--run-all", action="store_true")
    ap_check.add_argument("--model-dir", type=str, default=None)
    ap_check.add_argument("--wrr-flood-order", choices=tuple(EVENT_ORDERS))
    ap_check.add_argument("--wrr-s4-case", choices=tuple(WRR_ACTION_CASES))
    known_args, remaining_argv = ap_check.parse_known_args(argv)
    if known_args.wrr_flood_order is not None and (
        known_args.compare_flood_or or known_args.compare_all_models or known_args.run_all
    ):
        ap_check.error("--wrr-flood-order runs one scenario at a time; comparison and batch flags are not supported")
    if known_args.wrr_s4_case is not None and (
        known_args.compare_flood_or or known_args.compare_all_models or known_args.run_all
        or known_args.list_models
    ):
        ap_check.error("--wrr-s4-case runs one adaptation scenario at a time; comparison and batch flags are not supported")
    
    # Handle --list-models: show available models and exit
    if known_args.list_models:
        from utils.model_registry import ModelRegistry
        PROJECT_ROOT = Path(__file__).resolve().parent
        registry = ModelRegistry(PROJECT_ROOT)  # Models at project root
        registry.print_summary()
        return
    
    # Handle --compare-all-models: run baseline vs worst for ALL models
    if known_args.compare_all_models:
        from utils.model_registry import ModelRegistry
        PROJECT_ROOT = Path(__file__).resolve().parent
        registry = ModelRegistry(PROJECT_ROOT)
        models = registry.list_models()
        
        print("=" * 70)
        print(f"[compare-all-models] Running Baseline vs Worst for ALL {len(models)} models...")
        print("=" * 70)
        
        for i, model_name in enumerate(models, 1):
            model_info = registry.get_model(model_name)
            print(f"\n{'='*70}")
            print(f"[{i}/{len(models)}] Model: {model_name} ({model_info['name']})")
            print("=" * 70)
            
            # Build new argv with --model-dir and --compare-flood-or
            # CRITICAL: Filter out recursive and multi-scenario flags to avoid argparse errors
            recursive_flags = {"--compare-all-models", "--run-all", "--compare-flood-or"}
            raw_argv = argv if argv is not None else sys.argv[1:]
            new_argv = [a for a in raw_argv if a not in recursive_flags]
            # Also filter out arguments that take values if they are related to comparison
            # (though currently compare-mode has a default, so it's safer to leave as is unless it causes issues)
            new_argv.extend(["--model-dir", model_name, "--compare-flood-or"])
            
            # Call main recursively with the new arguments
            main(argv=new_argv)
        
        print("\n" + "=" * 70)
        print("[compare-all-models] COMPLETE! All models processed.")
        print("=" * 70)
        return
    
    if known_args.run_all:
        from utils.model_registry import ModelRegistry
        PROJECT_ROOT = Path(__file__).resolve().parent
        registry = ModelRegistry(PROJECT_ROOT)  # Models at project root
        models = registry.list_models()
        
        print("=" * 70)
        print(f"[run-all] Running simulation for ALL {len(models)} models...")
        print("=" * 70)
        
        for i, model_name in enumerate(models, 1):
            model_info = registry.get_model(model_name)
            print(f"\n{'='*70}")
            print(f"[{i}/{len(models)}] Model: {model_name} ({model_info['name']})")
            print("=" * 70)
            
            # Build new argv with --model-dir set
            # CRITICAL: Filter out recursive flags
            recursive_flags = {"--compare-all-models", "--run-all", "--compare-flood-or"}
            raw_argv = argv if argv is not None else sys.argv[1:]
            new_argv = [a for a in raw_argv if a not in recursive_flags]
            new_argv.extend(["--model-dir", model_name])
            run_single_scenario(argv=new_argv, skip_comparison_plots=True)
        
        print("\n" + "=" * 70)
        print("[run-all] COMPLETE! All models processed.")
        print("=" * 70)
        return
    
    if known_args.compare_flood_or:
        # =====================================================================
        # BATCH MODE: Run both baseline and worst, then compare
        # =====================================================================
        print("=" * 70)
        print("[compare-flood-or] Running BOTH baseline and worst scenarios...")
        print("=" * 70)
        
        # Run baseline first (skip comparison plots in individual run)
        # CRITICAL: Filter out --compare-flood-or from argv to avoid recursion loop in argparse
        # We must ALSO filter out dependent args like --compare-mode or --compare-severe-years
        # if they are present in the raw argv to prevent the sub-run from seeing "invalid" flags
        recursive_flags = {"--compare-flood-or", "--compare-all-models", "--run-all"}
        raw_argv = argv if argv is not None else sys.argv[1:]
        sub_argv = []
        skip_next = False
        for i, a in enumerate(raw_argv):
            if skip_next:
                skip_next = False
                continue
            if a in recursive_flags:
                continue
            # Some flags take values - we should probably filter those too if they are comparison-specific
            if a in ("--compare-mode", "--compare-severe-years"):
                skip_next = True
                continue
            sub_argv.append(a)
        
        print("\n" + "=" * 70)
        print("[1/2] Running BASELINE scenario...")
        print("=" * 70)
        baseline_output_dir, out_root, vis_dir, args, cfg = run_single_scenario(
            argv=sub_argv, 
            scenario_override="baseline", 
            skip_comparison_plots=True
        )
        
        # Run worst scenario
        print("\n" + "=" * 70)
        print("[2/2] Running WORST scenario...")
        print("=" * 70)
        worst_output_dir, _, _, _, _ = run_single_scenario(
            argv=sub_argv, 
            scenario_override="worst", 
            skip_comparison_plots=True
        )
        
        # Generate comparison plots with both scenarios completed
        print("\n" + "=" * 70)
        print("[compare-flood-or] Generating Baseline vs Worst comparison plots...")
        print("=" * 70)
        
        from utils.plots_comparision_scenario import (
            plot_cum_payoutrate_and_damage_by_group,
            export_spatial_inputs_cumrate_perhh,
        )
        
        sev = None
        if known_args.compare_severe_years.strip():
            sev = [int(s) for s in known_args.compare_severe_years.split(",") if s.strip().isdigit()]
        
        try:
            # out_root should be at model_dir level (e.g., outputs/baseline/)
            model_level_root = baseline_output_dir.parent
            plot_cum_payoutrate_and_damage_by_group(
                out_root=model_level_root, vis_dir=vis_dir,
                severe_years=sev or [2011, 2014, 2021],
                save_name="cum_payoutrate_and_damage_by_group",
            )
            print("[OK] Comparison plot saved to:", vis_dir / "compare" / "cum_payoutrate_and_damage_by_group.png")
        except Exception as e:
            print("[warn] cum payout-rate + damage figure failed:", e)
        
        try:
            # out_root should be at model_dir level (e.g., outputs/baseline/)
            model_level_root = baseline_output_dir.parent
            export_spatial_inputs_cumrate_perhh(
                out_root=model_level_root,
                out_csv=vis_dir / "spatial_inputs_cumrate_perhh_early_late.csv",
                early=(2011, 2016), late=(2017, 2023), cfg=cfg, late_is_cumulative=False,
            )
            print("[OK] Spatial export saved to:", vis_dir / "spatial_inputs_cumrate_perhh_early_late.csv")
        except Exception as e:
            print("[warn] spatial export failed:", e)
        
        print("\n" + "=" * 70)
        print("[compare-flood-or] COMPLETE!")
        print(f"  Baseline output: {baseline_output_dir}")
        print(f"  Worst output:    {worst_output_dir}")
        print(f"  Comparison plots: {vis_dir}")
        print("=" * 70)
    else:
        # Single scenario mode (original behavior)
        run_single_scenario(argv=argv)


if __name__ == "__main__":
    main()
