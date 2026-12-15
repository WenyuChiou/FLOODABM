"""Study-level plotting and reporting checks on generated data."""

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from scripts.figures import adoption
from scripts.utilities.render_wrr_nsi import ranked_losses


def test_pixel_check_rejects_changed_image(tmp_path):
    from PIL import Image
    from scripts.utilities.render_wrr_nsi import check_pixels

    Image.new("RGB", (2, 2)).save(tmp_path / "Figure_06.png")
    with pytest.raises(ValueError, match="Figure_06.png"):
        check_pixels(tmp_path, include_map=False)


def test_rank_years_within_draw_before_averaging():
    annual = pd.DataFrame(
        [
            dict(
                scenario="baseline",
                group="owner",
                year=year,
                paired_draw=d,
                gul=amount,
                actual_loss=amount / 2,
                households=2,
            )
            for d in (1, 2)
            for year, amount in enumerate(range(12) if d == 1 else reversed(range(12)), 2012)
        ]
    )
    dollars, shares = ranked_losses(annual)
    peaks = dollars.query("aep==0").set_index("metric")
    assert peaks.loc["GUL", "loss_per_household_usd"] == 5.5
    assert peaks.loc["Actual loss", "loss_per_household_usd"] == 2.75
    np.testing.assert_allclose(
        shares.loss_pct_of_median_income, dollars.loss_per_household_usd * 100 / 148097
    )
    with pytest.raises(ValueError, match="twelve"):
        ranked_losses(annual.iloc[1:])


def test_adoption_plot_keeps_map_legend_borders(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    index = pd.MultiIndex.from_tuples(
        [
            (group, action, year, zone)
            for _, action, groups, _, _ in adoption.PANELS
            for group in groups
            for year in range(2012, 2024)
            for zone in (0, 1)
        ],
        names=["group", "action", "year", "inside_SFHA"],
    )
    stats = pd.DataFrame(dict(median=1.0, q25=0.5, q75=1.5), index=index)
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    with mpl.rc_context({"axes.spines.right": True, "axes.spines.top": True}):
        adoption.draw(stats, tmp_path / "actions.png", "test", ensemble_size=50)
        assert mpl.rcParams["axes.spines.right"] and mpl.rcParams["axes.spines.top"]


def test_no_invented_tenure_split_for_incomplete_ledger(tmp_path):
    from utils.plots import plot_baseline_vs_worst_comparison

    for arm in ("baseline", "worst"):
        folder = tmp_path / arm / "finance"
        folder.mkdir(parents=True)
        pd.DataFrame(dict(year=[2011, 2021], payout_total_usd=10.0, gross_total_usd=100.0)).to_csv(
            folder / "finance_tract_all_years.csv", index=False
        )
    with pytest.raises(ValueError, match="tenure"):
        plot_baseline_vs_worst_comparison(tmp_path / "baseline", tmp_path / "worst", tmp_path / "fig")
