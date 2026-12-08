from __future__ import annotations

import gc
from pathlib import Path
import weakref

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg", force=True)

from utils import plots


def test_next_plot_releases_the_closed_canvas():
    from matplotlib import pyplot as plt

    automatic_collection = gc.isenabled()
    gc.disable()
    try:
        with matplotlib.rc_context():
            figure = plt.figure(figsize=(1, 1), dpi=20)
            canvas = weakref.ref(figure.canvas)
            figure.canvas.draw()
            plt.close(figure)
            del figure
            plots._set_style()
            assert canvas() is None
    finally:
        if automatic_collection:
            gc.enable()


COLUMNS = [
    "year",
    "owner_n", "owner_both", "owner_eh", "owner_fi", "owner_bp", "owner_dn",
    "renter_n", "renter_fi", "renter_rl", "renter_dn",
]


def _counts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [2011, 5, 1, 1, 1, 1, 1, 4, 1, 1, 2],
            [2012, 4, 1, 1, 0, 1, 1, 4, 2, 1, 1],
        ],
        columns=COLUMNS,
    )


def test_compact_action_counts_render_with_drop_years(tmp_path: Path) -> None:
    decisions = tmp_path / "decisions"
    figures = tmp_path / "figures"
    decisions.mkdir()
    _counts().to_csv(decisions / "action_panel_counts.csv", index=False)

    plots.plot_action_panels_share_and_counts(
        decisions, figures, drop_years=(2012,), dpi=40, show_counts=True
    )

    output = figures / "decisions" / "action_panels_share_and_counts.png"
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    debug = pd.read_csv(
        figures / "decisions" / "_debug_action_shares_owners_cumulative.csv"
    )
    assert debug.to_dict("records") == [
        {"year": 2011, "Both (EH+FI)": 1, "EH": 1, "FI": 1, "BP": 1, "DN": 1}
    ]


@pytest.mark.parametrize("case", ["schema", "duplicate", "fractional", "inconsistent"])
def test_compact_action_counts_reject_corrupt_rows(tmp_path: Path, case: str) -> None:
    decisions = tmp_path / "decisions"
    decisions.mkdir()
    data = _counts()
    if case == "schema":
        data = data.drop(columns="renter_dn")
    elif case == "duplicate":
        data.loc[1, "year"] = 2011
    elif case == "fractional":
        data = data.astype(float)
        data.loc[0, "owner_fi"] = 1.5
    else:
        data.loc[0, "owner_n"] = 99
    data.to_csv(decisions / "action_panel_counts.csv", index=False)

    with pytest.raises(ValueError):
        plots.plot_action_panels_share_and_counts(decisions, tmp_path / "figures", dpi=20)


def test_legacy_household_action_reader_remains_fallback(tmp_path: Path) -> None:
    decisions = tmp_path / "decisions"
    decisions.mkdir()
    pd.DataFrame(
        [
            {"i": 1, "group": "owner", "action": "EH", "POLICY_NAME": ""},
            {"i": 2, "group": "owner", "action": "DN", "POLICY_NAME": ""},
            {"i": 3, "group": "renter", "action": "RL", "POLICY_NAME": ""},
        ]
    ).to_csv(decisions / "decisions_mgmix_2011.csv", index=False)

    plots.plot_action_panels_share_and_counts(decisions, tmp_path / "figures", dpi=30)
    output = tmp_path / "figures" / "decisions" / "action_panels_share_and_counts_share_only.png"
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_all_outputs_probes_finance_headers_only(tmp_path: Path, monkeypatch) -> None:
    fin_dir = tmp_path / "finance"
    fin_dir.mkdir()
    (fin_dir / "finance_households_2011.csv").write_text("year,i\n2011,1\n", encoding="utf-8")

    real_read_csv = plots.pd.read_csv
    calls = []

    def tracked_read_csv(*args, **kwargs):
        calls.append(kwargs.get("nrows"))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(plots.pd, "read_csv", tracked_read_csv)
    monkeypatch.setattr(plots, "_load_finance_household_years", lambda *_: pytest.fail("full probe"))
    monkeypatch.setattr(plots, "_load_finance_tract_years", lambda *_: pytest.fail("full probe"))
    for name in (
        "plot_tp_outputs", "plot_household_premium_histograms", "plot_fin_cost_owner_renter",
        "plot_payout_owner_renter", "plot_loss_attribution_stacked_percent",
        "plot_flood_damage_by_year_box_from_all", "plot_flood_damage_per_household",
    ):
        monkeypatch.setattr(plots, name, lambda *args, **kwargs: None)

    plots.plot_all_outputs(pd.DataFrame(), fin_dir, tmp_path / "figures")
    assert calls == [0]


def test_finance_plots_use_household_weights_from_tract_output(tmp_path):
    from utils.plots import (
        _finance_metric_rows, _oop_total_usd, _payout_total_usd, _premium_total_usd,
        plot_fin_cost_owner_renter, plot_payout_owner_renter,
    )

    finance = tmp_path / "finance"
    finance.mkdir()
    pd.DataFrame({
        "tract_geoid": ["34031000100", "34031000200"],
        "owner_households": [8, 4], "renter_households": [10, 5],
        "owner_payout_total_usd": [800.0, 0.0], "renter_payout_total_usd": [200.0, 0.0],
        "owner_premium_total_usd": [300.0, 60.0], "renter_premium_total_usd": [120.0, 30.0],
        "owner_oop_total_usd": [400.0, 0.0], "renter_oop_total_usd": [100.0, 0.0],
    }).to_csv(finance / "finance_tract_2011.csv", index=False)
    metric = _finance_metric_rows(
        finance, (), {"premium": _premium_total_usd, "oop": _oop_total_usd, "payout": _payout_total_usd},
    )
    owner = metric.loc[metric["identity"].eq("owner")]
    assert owner["n_households"].sum() == 12
    assert owner["payout_usd"].sum() == 800
    root = tmp_path / "visualization"
    rng_before = np.random.get_state()
    plot_fin_cost_owner_renter(finance, root)
    plot_payout_owner_renter(finance, root)
    np.testing.assert_equal(np.random.get_state(), rng_before)
    assert list(root.rglob("stacked_financial_cost_premium_plus_oop_owner_renter.png"))
    assert list(root.rglob("payout_owner_renter.png"))



def test_redirected_finance_plots_keep_flood_damage_rate_lines(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from utils.fixed_point_outputs import render_fixed_point_plots

    run = tmp_path / "run"
    finance = run / "finance"
    damage = run / "vulnerability" / "flood_damage"
    finance.mkdir(parents=True)
    damage.mkdir(parents=True)
    tract = "34031000100"
    pd.DataFrame({
        "year": [2011], "tract_geoid": [tract],
        "owner_households": [8], "renter_households": [10],
        "owner_premium_total_usd": [300], "renter_premium_total_usd": [120],
        "owner_oop_total_usd": [400], "renter_oop_total_usd": [100],
        "owner_payout_total_usd": [800], "renter_payout_total_usd": [200],
    }).to_csv(finance / "finance_tract_all_years.csv", index=False)
    pd.DataFrame({
        "year": [2011, 2011], "tract_geoid": [tract, tract],
        "identity": ["owner", "renter"], "damage_usd": [2000, 1250],
    }).to_csv(damage / "flood_damage_tract_ALL_years.csv", index=False)
    (run / "exposure_manifest.json").write_text('{"source_year_by_year":{"2011":2011}}', encoding="utf-8")
    (run / "tp_traj.csv").write_text("year,tract_geoid,TP_owner,TP_renter\n", encoding="utf-8")

    rate_lines = {"OOP rate (OOP / flood damage)": [], "Payout rate": []}
    plot = Axes.plot

    def capture_rate(ax, *args, **kwargs):
        label = kwargs.get("label")
        if label in rate_lines:
            rate_lines[label].append(list(args[1]))
        return plot(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_rate)
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    render_fixed_point_plots(run, tmp_path / "figures", all_plots=True)

    assert rate_lines == {"OOP rate (OOP / flood damage)": [[0.2], [0.08]], "Payout rate": [[0.4], [0.16]]}

@pytest.mark.parametrize("combined", [False, True])
def test_annual_finance_plots_keep_years_after_all_buyouts(tmp_path, combined):
    from utils.plots import (
        _load_finance_tract_years, plot_annual_flood_damage_from_tract,
        plot_cumulative_payout_from_tract, plot_flood_damage_by_group_from_tract,
    )
    finance = tmp_path / "finance"
    finance.mkdir()
    values = pd.DataFrame({
        "tract_geoid": ["09001000100"], "payout_total_usd": [1000],
        "gross_total_usd": [1500], "owner_gross_total_usd": [1500], "renter_gross_total_usd": [0],
    })
    if combined:
        values.assign(year=2011).to_csv(finance / "finance_tract_all_years.csv", index=False)
        (tmp_path / "exposure_manifest.json").write_text(
            '{"source_year_by_year": {"2011": 2011, "2012": 2012}}', encoding="utf-8",
        )
    else:
        values.to_csv(finance / "finance_tract_2011.csv", index=False)
        values.iloc[:0].to_csv(finance / "finance_tract_2012.csv", index=False)
    frames = _load_finance_tract_years(finance)
    assert [frame.attrs["year"] for frame in frames] == [2011, 2012]
    assert frames[1].empty
    root = tmp_path / "visualization"
    for plotter in (plot_annual_flood_damage_from_tract, plot_cumulative_payout_from_tract,
                    plot_flood_damage_by_group_from_tract):
        plotter(finance, root)
    assert len(list(root.rglob("*.png"))) == 3


def test_baseline_worst_comparison_reads_combined_finance(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    baseline = [1_000_000, 2_000_000, 3_000_000, 4_000_000]
    worst = [2_000_000, 5_000_000, 6_000_000, 12_000_000]
    for scenario, (owner_payout, renter_payout, owner_gross, renter_gross) in [
        ("baseline", baseline), ("worst", worst),
    ]:
        finance = tmp_path / scenario / "finance"
        finance.mkdir(parents=True)
        pd.DataFrame({
            "year": [2011, 2021],
            "payout_total_usd": owner_payout + renter_payout,
            "owner_payout_total_usd": owner_payout, "renter_payout_total_usd": renter_payout,
            "gross_total_usd": owner_gross + renter_gross,
            "owner_gross_total_usd": owner_gross, "renter_gross_total_usd": renter_gross,
        }).to_csv(finance / "finance_tract_all_years.csv", index=False)

    bar = Axes.bar
    heights = []

    def track_heights(ax, x, height, *args, **kwargs):
        heights.append(list(height))
        return bar(ax, x, height, *args, **kwargs)

    monkeypatch.setattr(Axes, "bar", track_heights)
    plots.plot_baseline_vs_worst_comparison(
        tmp_path / "baseline", tmp_path / "worst", tmp_path / "figures",
    )
    assert heights == [[1, 3], [1, 3], [2, 3], [2, 3]]
    figure = tmp_path / "figures" / "baseline_vs_worst_comparison.png"
    assert figure.read_bytes().startswith(b"\x89PNG")


def test_tp_plots_render_with_remapped_flood_years(tmp_path):
    tp = pd.DataFrame({
        "year": [2011, 2012], "tract_geoid": ["09001000100"] * 2,
        "TP_owner": [0.3, 0.4], "TP_renter": [0.5, 0.55],
    })
    plots.plot_tp_outputs(tp, tmp_path, severe_years=(2012,))
    assert (tmp_path / "action/tp_tract_heatmap.png").is_file()
    assert (tmp_path / "action/tp_boxplot_by_year.png").is_file()
