"""Tenure-specific sequential decisions at the active residential point."""
from __future__ import annotations

import numpy as np
import pandas as pd


def predict_by_group(
    state: pd.DataFrame,
    predictor_owner,
    predictor_renter,
) -> dict[str, np.ndarray]:
    """Run group-specific predictors — no mixing.

    Each household uses its own group's predictor exclusively.
    Owner households get owner predictor outputs; renter households
    get renter predictor outputs.

    Args:
        state: Household DataFrame with TP, CP_init, SP_init, group columns
        predictor_owner: Owner predictor function(TP=, CP=, SP=)
        predictor_renter: Renter predictor function(TP=, CP=, SP=)

    Returns:
        Dict mapping action names (FI, EH, BP, RL) to probability arrays (N,)
    """
    N = len(state)
    is_owner = state["group"].astype(str).str.lower().eq("owner").to_numpy()

    tp = state["TP"].to_numpy(dtype=float)
    cp = state["CP_init"].to_numpy(dtype=float)
    sp = state["SP_init"].to_numpy(dtype=float)

    own_idx = np.where(is_owner)[0]
    ren_idx = np.where(~is_owner)[0]

    # Run each predictor only on its group's rows
    p_own = predictor_owner(TP=tp[own_idx], CP=cp[own_idx], SP=sp[own_idx])
    p_ren = predictor_renter(TP=tp[ren_idx], CP=cp[ren_idx], SP=sp[ren_idx])

    # Combine into full-length arrays
    all_acts = set(p_own) | set(p_ren)
    probs = {}
    for act in all_acts:
        combined = np.zeros(N, dtype=float)
        if act in p_own:
            combined[own_idx] = p_own[act]
        if act in p_ren:
            combined[ren_idx] = p_ren[act]
        probs[act] = combined

    return probs


def sequential_decision_fast(
    state: pd.DataFrame,
    probs: dict[str, np.ndarray],
    rng: np.random.RandomState,
    overlay_policy_names: dict = None,
    decision_threshold: float = 0.0,
    draw_bounds: dict[str, tuple[float, float]] = None,
) -> pd.DataFrame:
    """Make sequential decisions for all households in vectorized fashion.

    Decision trees:
        - Owner:  FI → EH → BP → DN (if not already done EH)
        - Renter: FI → RL → DN

    Each step uses Monte Carlo sampling from the Bayesian posterior:
    a household adopts action *a* if a uniform draw u < p_a (Bernoulli trial).
    This naturally captures unobserved individual heterogeneity — even
    households with identical psychological profiles may make different
    choices due to unmodeled factors.

    Args:
        state: Household state DataFrame with 'group' column
        probs: Dict mapping action names (FI, EH, BP, RL) to probability arrays
        rng: NumPy RandomState for Monte Carlo sampling
        overlay_policy_names: Policy name overrides for FI decisions
        decision_threshold: Minimum probability floor (default 0.0).
            An action can only be adopted if p_a > this floor.
        draw_bounds: Action-specific bounds for the uniform draw.
            ``FI`` applies to homeowners outside the SFHA,
            ``FI_inside_SFHA`` applies to homeowners inside the SFHA, and
            ``FI_renter`` applies to all renters. ``FI_renter`` defaults to
            ``FI`` for backward compatibility. Other actions use their named
            bounds, and missing bounds default to (0, 1).

    Returns:
        DataFrame with columns: action, ELEV_FT, POLICY_NAME
    """
    if overlay_policy_names is None:
        overlay_policy_names = {"owner": "owner_standard", "renter": "renter_contents"}

    N = len(state)
    group = state["group"].astype(str).to_numpy()
    is_owner = (group == "owner")
    is_renter = ~is_owner

    # Initialize outputs
    out_action = np.full(N, "DN", dtype=object)
    out_elev = np.zeros(N, dtype=float)
    out_pol = np.full(N, "", dtype=object)

    # Extract probability arrays
    pFI = probs["FI"]
    pEH = probs.get("EH", np.zeros(N))
    pBP = probs.get("BP", np.zeros(N))
    pRL = probs.get("RL", np.zeros(N))

    # Handle EH one-time constraint (owners who already elevated cannot do it again)
    if "eh_done" not in state.columns:
        state = state.copy()
        state["eh_done"] = False

    eh_done = state["eh_done"].astype(bool).to_numpy()
    mask_no_eh = is_owner & eh_done
    if mask_no_eh.any():
        pEH = pEH.copy()
        pEH[mask_no_eh] = 0.0

    # Monte Carlo draws for each decision step (action-specific bounded ranges)
    if draw_bounds is None:
        draw_bounds = {}
    fi_lo, fi_hi = map(float, draw_bounds.get("FI", (0.0, 1.0)))
    fi_renter_lo, fi_renter_hi = map(
        float, draw_bounds.get("FI_renter", (fi_lo, fi_hi))
    )
    eh_lo, eh_hi = draw_bounds.get("EH", (0.0, 1.0))
    bp_lo, bp_hi = draw_bounds.get("BP", (0.0, 1.0))
    rl_lo, rl_hi = draw_bounds.get("RL", (0.0, 1.0))
    for label, low, high in (
        ("FI", fi_lo, fi_hi),
        ("FI_renter", fi_renter_lo, fi_renter_hi),
    ):
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(f"{label} bounds must be ordered within [0, 1]")

    # Tenure-specific FI bounds preserve the owner-only SFHA rule while
    # allowing renter adoption to be calibrated independently.
    fi_lo_arr = np.where(is_renter, fi_renter_lo, fi_lo)
    fi_hi_arr = np.where(is_renter, fi_renter_hi, fi_hi)
    fi_inside = draw_bounds.get("FI_inside_SFHA")
    if fi_inside is not None:
        if "inside_SFHA" not in state:
            raise ValueError("Missing inside_SFHA for insurance decisions")
        inside = pd.to_numeric(state["inside_SFHA"], errors="raise").to_numpy(dtype=float)
        if not np.isin(inside, [0, 1]).all():
            raise ValueError("inside_SFHA must contain only 0/1 values")
        fi_in_lo, fi_in_hi = map(float, fi_inside)
        if not 0.0 <= fi_in_lo < fi_in_hi <= 1.0:
            raise ValueError("FI_inside_SFHA bounds must be ordered within [0, 1]")
        use_sfha_owner_bounds = (inside == 1) & is_owner
        fi_lo_arr = np.where(use_sfha_owner_bounds, fi_in_lo, fi_lo_arr)
        fi_hi_arr = np.where(use_sfha_owner_bounds, fi_in_hi, fi_hi_arr)
    u_fi = rng.uniform(fi_lo_arr, fi_hi_arr)
    u_eh = rng.uniform(eh_lo, eh_hi, size=N)
    u_bp = rng.uniform(bp_lo, bp_hi, size=N)
    u_rl = rng.uniform(rl_lo, rl_hi, size=N)

    # ==================== Owner Decision Tree ====================
    # Step 1: FI decision (Bernoulli trial: adopt if u < p)
    take_FI = (u_fi < pFI) & (pFI > decision_threshold) & is_owner
    out_action[take_FI] = "FI"
    out_pol[take_FI] = overlay_policy_names.get("owner", "owner_standard")

    # Step 2: EH decision (only if didn't take FI)
    rem_owner = is_owner & ~take_FI
    take_EH = (u_eh < pEH) & (pEH > decision_threshold) & rem_owner
    out_action[take_EH] = "EH"
    out_elev[take_EH] = 5.0  # Record elevation decision (+5 ft)

    # Step 3: BP decision (only if didn't take FI or EH)
    rem_owner2 = rem_owner & ~take_EH
    take_BP = (u_bp < pBP) & (pBP > decision_threshold) & rem_owner2
    out_action[take_BP] = "BP"

    # ==================== Renter Decision Tree ====================
    # Step 1: FI decision (Bernoulli trial: adopt if u < p)
    take_FI_r = (u_fi < pFI) & (pFI > decision_threshold) & is_renter
    out_action[take_FI_r] = "FI"
    out_pol[take_FI_r] = overlay_policy_names.get("renter", "renter_contents")

    # Step 2: RL decision (only if didn't take FI)
    rem_renter = is_renter & ~take_FI_r
    take_RL = (u_rl < pRL) & (pRL > decision_threshold) & rem_renter
    out_action[take_RL] = "RL"

    return pd.DataFrame({
        "action": out_action,
        "ELEV_FT": out_elev,
        "POLICY_NAME": out_pol,
    })
