"""Current event, household perception and post-event decisions."""
from __future__ import annotations

from typing import Callable
import pandas as pd
import numpy as np

from .decision import predict_by_group, sequential_decision_fast
from .tp import update_household_tp


def run_household_decisions_for_year(
    *,
    year: int,
    state: pd.DataFrame,
    predictor_owner,
    predictor_renter,
    params_owner,
    params_renter,
    tp_cfg,
    ratio_by_household: pd.Series,
    transition: Callable,
    overlay_policy_names: dict[str, str],
    rng: np.random.RandomState,
    years_step: float = 1.0,
    reset_clock_on_flood: bool = True,
    decision_threshold: float = 0.5,
    draw_bounds: dict[str, tuple[float, float]] | None = None,
):
    """Update TP, evaluate behavior, and return decisions, next state, and counts.

    The incoming state and loss ratios refer to the current event. The
    fixed-point caller supplies a transition that applies actions to the
    next state, including movement, elevation and buyout.
    """
    # 0) Update household-level TP (decay + shock)
    state = update_household_tp(
        state=state,
        params_owner=params_owner,
        params_renter=params_renter,
        cfg=tp_cfg,
        ratio_by_household=ratio_by_household,
        shock_if_ratio_gt0=True,
        years_step=years_step,
        reset_clock_on_flood=reset_clock_on_flood,
        flood_ratio_threshold=0.0,
    )

    # 1) Predict per-group (no mixing)
    probs = predict_by_group(state, predictor_owner, predictor_renter)

    # 2) Hierarchical decision (owner: FI->EH->BP; renter: FI->RL)
    dec = sequential_decision_fast(
        state,
        probs,
        rng,
        overlay_policy_names=overlay_policy_names,
        decision_threshold=decision_threshold,
        draw_bounds=draw_bounds,
    ).reset_index(drop=True)

    # 3) Assemble output decision table
    base = state[["i","group","tract_geoid"]].reset_index(drop=True)
    dec  = base.join(dec)
    dec.insert(3, "year", year)

    return transition(dec, state)
