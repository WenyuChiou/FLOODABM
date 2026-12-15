"""Public checks for the active NSI entry point and the decision model it loads."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("full,count", [(False, 7), (True, 101)])
def test_study_batch_uses_one_control_and_matched_draws(full, count):
    from scripts.utilities.reproduce_wrr_nsi import cases

    selected = list(cases(full))
    assert len(selected) == len(set(selected)) == count
    assert selected[0] == ("none", 0)
    for arm in ("base", "stay"):
        assert [n for label, n in selected if label == arm] == (list(range(1, 51)) if full else [1, 2, 50])


def test_inference_archive_contains_only_required_arrays():
    from modules.actions.bayes_fast_predictors import MODEL

    with np.load(MODEL, allow_pickle=False) as params:
        expected = set()
        for fit in ("owner_FI", "owner_EH", "owner_BP", "renter_FI", "renter_RL"):
            assert params[fit].shape == (4800, 4) and np.isfinite(params[fit]).all()
            method = fit + "_calibrator_method"
            fields = {"platt": ("coef", "intercept"), "temp": ("tau",), "beta": ("a", "b", "c")}
            expected.update({fit, method})
            expected.update(fit + "_calibrator_param_" + key for key in fields[str(params[method])])
        assert set(params.files) == expected


def test_main_uses_the_household_study():
    result = subprocess.run([sys.executable, "main.py", "--help"], cwd=ROOT, text=True,
                            check=True, capture_output=True, timeout=45)
    for arg in ("--lookup", "--households", "--rental-slots", "--arm", "--draw"):
        assert arg in result.stdout
    assert "--model-dir" not in result.stdout


def test_only_verified_parameters_are_loaded(tmp_path, monkeypatch):
    from modules.actions import bayes_fast_predictors as bayes

    bad = tmp_path / "edited.npz"
    bad.write_bytes(bayes.MODEL.read_bytes() + b"changed")
    monkeypatch.setattr(bayes, "MODEL", bad)
    with pytest.raises(ValueError, match="checksum"):
        bayes.build_fast_predictors(0)
    bad.unlink()
    with pytest.raises(FileNotFoundError):
        bayes.build_fast_predictors(0)


def test_draw_is_explicit_and_bounded(monkeypatch):
    from modules.actions.bayes_fast_predictors import build_fast_predictors

    x = dict(TP=np.array([0.1, 0.9]), CP=np.array([0.7, 0.6]), SP=np.array([0.4, 0.2]))
    initial = build_fast_predictors(0)[0](**x)["FI"]
    monkeypatch.setenv("FLOODABM_POSTERIOR_IDX", "1234")
    np.testing.assert_array_equal(initial, build_fast_predictors(0)[0](**x)["FI"])
    assert not np.array_equal(initial, build_fast_predictors(96)[0](**x)["FI"])
    for invalid in (-1, 4800):
        with pytest.raises(ValueError, match="posterior"):
            build_fast_predictors(invalid)
