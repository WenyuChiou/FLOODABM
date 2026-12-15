"""Household threat perception from event losses and exposed assets."""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


class TPConfig:
    """Global Threat Perception configuration.

    Controls how flood shocks affect TP and value clipping.

    Attributes:
        shock_scale_owner: Shock multiplier for homeowners (default: 0.7)
        shock_scale_renter: Shock multiplier for renters (default: 0.7)
        clip_lo: Minimum TP value (default: 0.0)
        clip_hi: Maximum TP value (default: 1.0)
        shock_timing: "start" (shock before decay) or "end" (decay before shock)
    """

    def __init__(
        self,
        shock_scale_owner: float = 0.7,
        shock_scale_renter: float = 0.7,
        clip_lo: float = 0.0,
        clip_hi: float = 1.0,
        shock_timing: str = "start",
    ):
        self.shock_scale_owner = float(shock_scale_owner)
        self.shock_scale_renter = float(shock_scale_renter)
        self.clip_lo = float(clip_lo)
        self.clip_hi = float(clip_hi)
        self.shock_timing = str(shock_timing).lower()


class TPGroupParams:
    """TP decay parameters for a tenure group (owner or renter).

    The decay model uses a time-varying characteristic time τ(t):
        τ(t) = τ_inf - (τ_inf - τ0) * e^(-k*t)

    Where:
        τ0: Initial characteristic time (fast decay)
        τ_inf: Asymptotic characteristic time (slow decay)
        k: Rate of transition from τ0 to τ_inf

    Attributes:
        alpha: Weight for place attachment (PA) in the decay rate
        beta: Weight for Social Capital (SC) in decay rate
        tau0: Initial characteristic time (years)
        tau_inf: Asymptotic characteristic time (years)
        k: Transition rate parameter
    """

    def __init__(
        self,
        alpha: float,
        beta: float,
        tau0: float,
        tau_inf: float,
        k: float,
    ):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tau0 = float(tau0)
        self.tau_inf = float(tau_inf)
        self.k = float(k)


def _eff_closed_form(t, tau0: float, tau_inf: float, k: float) -> np.ndarray:
    """Compute effective decay integral using closed-form solution.

    Computes: Eff(t) = ∫₀ᵗ 1/τ(u) du

    Where τ(u) = τ_inf - (τ_inf - τ0) * e^(-k*u)

    Closed form: Eff(t) = t/τ_inf + (1/(k*τ_inf)) * ln((τ(t))/τ0)
    """
    t = np.asarray(t, dtype=float)
    num = tau_inf - (tau_inf - tau0) * np.exp(-k * np.clip(t, 0.0, None))
    num = np.maximum(num, 1e-12)
    tau0s = max(tau0, 1e-12)
    return (t / tau_inf) + (1.0 / (k * tau_inf)) * np.log(num / tau0s)


def _eff_interval(t0: float, t1: float, tau0: float, tau_inf: float, k: float) -> float:
    """Compute effective decay over time interval [t0, t1]."""
    return _eff_closed_form(t1, tau0, tau_inf, k) - _eff_closed_form(t0, tau0, tau_inf, k)


def _decay_step(
    TP: np.ndarray,
    PA: np.ndarray,
    SC: np.ndarray,
    t0: float,
    t1: float,
    params: TPGroupParams,
    clip_lo: float = 0.0,
    clip_hi: float = 1.0,
) -> np.ndarray:
    """Apply one decay step to TP values.

    Decay formula: TP' = TP * exp(-ln(2) * w * Eff)
    Where: w = α*(1-PA) + β*SC
    With a positive alpha, higher place attachment reduces the decay weight.

    Args:
        TP: Current TP values
        PA: Place attachment values
        SC: Social Capital values
        t0: Start time
        t1: End time
        params: Decay parameters for this group
        clip_lo: Minimum value after decay
        clip_hi: Maximum value after decay

    Returns:
        Updated TP values
    """
    # Higher PA means slower decay: (1-PA) term
    w = params.alpha * (1.0 - np.asarray(PA, float)) + params.beta * np.asarray(SC, float)
    Eff = _eff_interval(t0, t1, params.tau0, params.tau_inf, params.k)
    TPn = np.asarray(TP, float) * np.exp(-LN2 * w * Eff)
    return np.clip(TPn, clip_lo, clip_hi)


def _apply_shock(
    TP: np.ndarray,
    ratio: np.ndarray,
    scale: float,
    clip_lo: float,
    clip_hi: float,
    mode: str = "additive",
) -> np.ndarray:
    """Apply flood shock to TP values.

    Flood events increase TP by making government policy salient.

    Modes:
        "additive": TP' = min(1, TP + scale * ratio)
        "toward_one": TP' = TP + (1-TP) * [1 - (1-ratio)^scale]

    Args:
        TP: Current TP values
        ratio: Flood damage ratio per tract (0-1)
        scale: Shock strength multiplier
        clip_lo: Minimum after shock
        clip_hi: Maximum after shock
        mode: Shock application mode

    Returns:
        Updated TP values
    """
    r = np.clip(ratio, 0.0, 1.0).astype(float)
    if mode == "additive":
        eff = np.clip(scale * r, 0.0, 1.0)
        TP_new = TP + eff
    else:  # "toward_one"
        s = max(float(scale), 1e-6)
        f = 1.0 - np.power(1.0 - r, s)
        TP_new = TP + (1.0 - TP) * f
    return np.clip(TP_new, clip_lo, clip_hi)


def household_event_loss_ratios(finance: pd.DataFrame) -> pd.Series:
    """Return the event's gross loss divided by exposed assets, indexed by i.

    Owner exposure is building replacement value plus contents. Renter
    exposure is contents only. Both are in kUSD, so the result is unitless.
    The numerator precedes insurance. Zero exposure with zero loss yields
    zero, and the ratio used for TP is bounded to [0, 1].
    """
    event = finance.set_index("i", verify_integrity=True)
    if event.index.hasnans or not event["identity"].isin(["owner", "renter"]).all():
        raise ValueError("Household TP requires a household ID and recognized tenure")
    exposed = event["rcv_kUSD"].where(event["identity"].eq("owner"), 0.0) + event["contents_kUSD"]
    gross = event["gross_total_kUSD"]
    values = np.column_stack([exposed.to_numpy(dtype=float, na_value=np.nan),
                              gross.to_numpy(dtype=float, na_value=np.nan)])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Household TP requires finite nonnegative exposed assets and gross losses")
    if (exposed.eq(0) & gross.gt(1e-9)).any():
        raise ValueError("Household TP cannot assign positive gross losses to zero exposed assets")
    return gross.div(exposed.where(exposed.gt(0))).fillna(0.0).clip(0.0, 1.0)


def update_household_tp(
    state: pd.DataFrame,
    params_owner: TPGroupParams,
    params_renter: TPGroupParams,
    cfg: TPConfig,
    *,
    ratio_by_household: pd.Series,
    shock_if_ratio_gt0: bool = True,
    years_step: float = 1.0,
    reset_clock_on_flood: bool = False,
    flood_ratio_threshold: float = 0.0,
) -> pd.DataFrame:
    """Update threat perception and the flood clock for each household.

    Align event ratios to active IDs before applying household shocks and decay.

    Args:
        state: Household DataFrame with columns TP, PA_init, SC_init, t_clock, group, tract_geoid
        params_owner: Decay parameters for owner group
        params_renter: Decay parameters for renter group
        cfg: TPConfig with shock scales, thresholds, timing, etc.
        ratio_by_household: Event loss ratios indexed by active household ID
        shock_if_ratio_gt0: Whether to apply shock when ratio > 0
        years_step: Time step (years)
        reset_clock_on_flood: Reset t_clock on flood event
        flood_ratio_threshold: Minimum ratio to trigger flood

    Returns:
        Updated state DataFrame (TP and t_clock modified in-place on copy)
    """
    df = state.copy()

    thr_owner = float(getattr(cfg, "thr_owner", flood_ratio_threshold))
    thr_renter = float(getattr(cfg, "thr_renter", flood_ratio_threshold))
    shock_mode = getattr(cfg, "shock_mode", "additive")
    timing = getattr(cfg, "shock_timing", "start")
    skip_decay_on_shock = bool(getattr(cfg, "skip_decay_on_shock", False))
    shock_scale_own = float(getattr(cfg, "shock_scale_owner", 1.0))
    shock_scale_ren = float(getattr(cfg, "shock_scale_renter", 1.0))
    clip_lo = float(getattr(cfg, "clip_lo", 0.0))
    clip_hi = float(getattr(cfg, "clip_hi", 1.0))

    ids = pd.Index(df["i"])
    if (ids.hasnans or not ids.is_unique or not ratio_by_household.index.is_unique
            or len(ids) != len(ratio_by_household)):
        raise ValueError("Household TP ratios must match the active household IDs one-to-one")
    ratio_arr = ratio_by_household.reindex(ids).to_numpy(dtype=float, na_value=np.nan)
    if not ((ratio_arr >= 0.0) & (ratio_arr <= 1.0)).all():
        raise ValueError("Household TP requires one loss ratio in [0, 1] for each active household")

    is_owner = df["group"].astype(str).str.lower().eq("owner").to_numpy()
    is_renter = ~is_owner

    tp = df["TP"].to_numpy(dtype=float).copy()
    pa = df["PA_init"].to_numpy(dtype=float)
    sc = df["SC_init"].to_numpy(dtype=float)
    t_clock = df["t_clock"].to_numpy(dtype=float).copy()

    # --- Flood masks based on the selected loss ratio ---
    if shock_if_ratio_gt0:
        flood_own = is_owner & (ratio_arr >= thr_owner)
        flood_ren = is_renter & (ratio_arr >= thr_renter)
    else:
        flood_own = np.zeros(len(df), dtype=bool)
        flood_ren = np.zeros(len(df), dtype=bool)

    # --- Helpers ---
    def _do_decay_hh(mask, params, skip_mask):
        """Decay TP for households in `mask`, skipping `skip_mask`."""
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        decayed = _decay_step(
            tp[idx], pa[idx], sc[idx],
            t_clock[idx], t_clock[idx] + years_step,
            params, clip_lo=clip_lo, clip_hi=clip_hi,
        )
        apply = ~skip_mask[idx]
        tp[idx[apply]] = decayed[apply]

    def _do_shock_hh(flood_mask, scale):
        """Shock TP for households where flood_mask is True."""
        idx = np.where(flood_mask)[0]
        if len(idx) == 0:
            return
        shocked = _apply_shock(
            tp[idx], ratio_arr[idx], scale,
            clip_lo, clip_hi, mode=shock_mode,
        )
        tp[idx] = shocked

    # --- Apply based on timing ---
    skip_own = flood_own & skip_decay_on_shock
    skip_ren = flood_ren & skip_decay_on_shock

    if timing == "start":
        _do_shock_hh(flood_own, shock_scale_own)
        _do_shock_hh(flood_ren, shock_scale_ren)
        _do_decay_hh(is_owner, params_owner, skip_own)
        _do_decay_hh(is_renter, params_renter, skip_ren)
    else:
        _do_decay_hh(is_owner, params_owner, skip_own)
        _do_decay_hh(is_renter, params_renter, skip_ren)
        _do_shock_hh(flood_own, shock_scale_own)
        _do_shock_hh(flood_ren, shock_scale_ren)

    # --- Update clocks ---
    t_clock += years_step
    if reset_clock_on_flood:
        t_clock[flood_own | flood_ren] = 0.0

    df["TP"] = tp
    df["t_clock"] = t_clock

    return df
