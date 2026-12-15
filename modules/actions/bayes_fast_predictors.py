"""Pinned household adoption posteriors and their fitted probability calibrators."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "household_posterior.npz"
MODEL_SHA256 = "be75f3ce9a698a8848d0be4739ef052de7cc1e1daf137eea2484f4b2e43ac5a2"
ACTIONS = ("FI", "EH", "BP", "RL")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    z = np.asarray(z, dtype=np.float32)
    out = np.empty_like(z)
    pos_mask = z >= 0
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
    neg_mask = ~pos_mask
    exp_z = np.exp(z[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return out


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Logit function with numerical stability."""
    p = np.clip(np.asarray(p, dtype=np.float32), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def _identity_calibrator(p: np.ndarray) -> np.ndarray:
    """No calibration - returns input unchanged."""
    return p


def _make_platt_calibrator(A: float, B: float) -> Callable:
    """Create Platt scaling calibrator: sigmoid(A * logit(p) + B)."""
    A, B = float(A), float(B)
    return lambda p: _sigmoid(A * _logit(p) + B)


def _make_beta_calibrator(a: float, b: float, c: float) -> Callable:
    """Create beta calibrator (Kull et al., 2017).

    Formula: p_cal = sigmoid(a * log(p) + b * log(1-p) + c)

    Parameters a, b, c are fitted by minimizing log-loss during calibration.
    """
    a, b, c = float(a), float(b), float(c)
    _EPS = 1e-6  # Must be >= float32 epsilon (~1.2e-7) to prevent log(0)
    def _cal(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(np.asarray(p, dtype=np.float32), _EPS, 1.0 - _EPS)
        lp = np.log(p_clip)
        lq = np.log(1.0 - p_clip)
        return _sigmoid(a * lp + b * lq + c)
    return _cal


def _make_temp_calibrator(tau: float) -> Callable:
    """Create temperature scaling calibrator: sigmoid(logit(p) / tau)."""
    tau = float(tau)
    if tau <= 0:
        raise ValueError("Invalid calibration temperature")
    return lambda p: _sigmoid(_logit(p) / tau)


def _calibrator(data, name):
    """Read the fitted transformation for this tenure and action from the same archive."""
    prefix = name + "_calibrator_"
    method = str(data[prefix + "method"])

    def value(key):
        return float(data[prefix + "param_" + key])

    if method == "beta":
        return _make_beta_calibrator(value("a"), value("b"), value("c"))
    if method == "platt":
        return _make_platt_calibrator(value("coef"), value("intercept"))
    if method == "temp":
        return _make_temp_calibrator(value("tau"))
    raise ValueError(f"Unknown calibration for {name}")


def _predictor(data, tenure, available, posterior):
    """Keep the action order and float32 arithmetic used in the matched runs."""
    weights = np.zeros((4, 3), dtype=np.float32)
    bias = np.zeros(4, dtype=np.float32)
    transforms = [_identity_calibrator] * 4
    for action in available:
        name = f"{tenure}_{action}"
        row = ACTIONS.index(action)
        coefficients = data[name][posterior]
        bias[row] = coefficients[0]
        weights[row] = coefficients[1:]
        transforms[row] = _calibrator(data, name)

    def predict(*, TP, CP, SP):
        features = np.stack([TP, CP, SP], axis=1).astype(np.float32)
        probabilities = _sigmoid(features @ weights.T + bias)
        for j, transform in enumerate(transforms):
            probabilities[:, j] = transform(probabilities[:, j])
        return {action: probabilities[:, j] for j, action in enumerate(ACTIONS)}

    return predict


def build_fast_predictors(posterior: int) -> tuple[Callable, Callable]:
    """Use a single verified parameter set. Never discover models from the filesystem."""
    if not isinstance(posterior, int) or not 0 <= posterior < 4800:
        raise ValueError("Invalid posterior index")
    raw = MODEL.read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("Household posterior checksum mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        return (_predictor(data, "owner", ("FI", "EH", "BP"), posterior),
                _predictor(data, "renter", ("FI", "RL"), posterior))
