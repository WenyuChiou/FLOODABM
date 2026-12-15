"""Native pre-adjustment plots from the current aggregate ledgers."""

from __future__ import annotations
import gc
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

# Lazy loading for matplotlib to improve startup time
# import matplotlib.pyplot as plt
STANDARD_FIGSIZE = (12, 6)  # Single panel
STANDARD_FIGSIZE_2PANEL = (16, 12)  # Increased width (+4) and height

# Two standard sizes requested by user
FIGSIZE_PAPER = (15, 12)
FIGSIZE_POSTER = (16, 10)


def _set_style():
    """Prepare the next paper figure and reclaim closed high-resolution canvases."""
    import matplotlib.pyplot as plt

    # Closing a figure unregisters it, but the figure and its Agg canvas form a cycle.
    # Collect before allocating another 600 dpi canvas in a batch.
    gc.collect()
    plt.rcParams.update(
        {
            "figure.dpi": 600,  # High resolution for publications
            "savefig.dpi": 600,
            "font.size": 20,  # Increased from 18 (+2pt)
            "axes.titlesize": 22,  # Increased from 20 (+2pt)
            "axes.labelsize": 20,  # Increased from 18 (+2pt)
            "axes.titleweight": "bold",
            "xtick.labelsize": 18,  # Increased from 16 (+2pt)
            "ytick.labelsize": 18,  # Increased from 16 (+2pt)
            "legend.fontsize": 18,  # Increased from 16 (+2pt)
            "axes.linewidth": 1.0,  # Slightly thicker for print
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.grid": True,
            "grid.alpha": 0.25,  # Slightly more visible grid
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Can switch to serif (Times); will auto fallback if font not found
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "CMU Serif"],
        }
    )


def _panel_label(ax, label="(a)", x=-0.10, y=1.02):
    """Label subplots with (a) (b) ... at top-left corner"""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight="bold", ha="left", va="bottom")


SEV_SHADE = "#93c5fd"  # severe-year shade color

# Legend behavior toggles
LEGEND_AUTO_INSIDE = True  # place legends inside axes with best automatic location
LEGEND_FONTSIZE = 14  # Unified legend font size


# Palette
COLOR_OWNER = "#cff720"  # blue-600
COLOR_RENTER = "#7ef7aa"  # green-600
COLOR_MEDIAN = "#7c3aed"  # violet-600
COLOR_BAND = "#a78bfa"  # violet-300
COLOR_MEAN = "#0ea5e9"  # sky-500

# ------------------------- directory helpers -------------------------


def _ensure_fig_dirs(fig_root: Path) -> Dict[str, Path]:
    sub = {
        "action": fig_root / "action",
        "finance": fig_root / "finance",
        "vulnerability": fig_root / "vulnerability",
        "decisions": fig_root / "decisions",  # NEW: for behavioral analysis plots
    }
    sub["finance_premium"] = sub["finance"] / "premium_hist"

    for p in sub.values():
        p.mkdir(parents=True, exist_ok=True)
    return sub


# ------------------------- TP (Action module) -------------------------


def _plot_median_iqr(tp_traj: pd.DataFrame, col: str, title: str, out_path: Path) -> None:
    if tp_traj is None or tp_traj.empty or col not in tp_traj.columns:
        return
    _set_style()
    years = sorted(tp_traj["year"].unique())
    med, q1, q3 = [], [], []
    for y in years:
        v = tp_traj.loc[tp_traj["year"] == y, col].to_numpy(float)
        if v.size == 0:
            med.append(np.nan)
            q1.append(np.nan)
            q3.append(np.nan)
        else:
            med.append(np.nanmedian(v))
            q1.append(np.nanpercentile(v, 25))
            q3.append(np.nanpercentile(v, 75))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(years, med, color=COLOR_MEDIAN, linewidth=2.5, marker="o", label="median ")
    ax.fill_between(years, q1, q3, color=COLOR_BAND, alpha=0.35, label="IQR (25–75%)")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_ylabel(col)
    ax.set_title(title)
    ax.legend(frameon=True, ncol=2, loc="best", fontsize=LEGEND_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_area_change(
    tp_traj: pd.DataFrame, col: str, title: str, out_path: Path, q_low: int = 10, q_high: int = 90
) -> None:
    if tp_traj is None or tp_traj.empty or col not in tp_traj.columns:
        return
    _set_style()
    years = sorted(tp_traj["year"].unique())
    wide = tp_traj.pivot_table(index="tract_geoid", columns="year", values=col, aggfunc="first").sort_index(
        axis=1
    )
    dwide = wide.diff(axis=1)

    ylist = [y for y in years if y in dwide.columns and not dwide[y].isna().all()]
    if not ylist:
        return

    mean = [dwide[y].mean(skipna=True) for y in ylist]
    qlo = [dwide[y].quantile(q_low / 100.0) for y in ylist]
    qhi = [dwide[y].quantile(q_high / 100.0) for y in ylist]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.fill_between(ylist, qlo, qhi, color=COLOR_BAND, alpha=0.35, label=f"Central {q_high - q_low}% band")
    ax.plot(ylist, mean, color=COLOR_MEAN, linewidth=2.5, marker="o", label="mean ΔTP")
    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1)
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_ylabel(f"Δ{col} (YoY)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_tp_outputs(
    tp_traj: pd.DataFrame,
    fig_root: Path,
    *,
    severe_years: tuple[int, ...] = (2011, 2014, 2021),
) -> None:
    sub = _ensure_fig_dirs(fig_root)
    _plot_median_iqr(
        tp_traj,
        "TP_owner",
        "TP (Owner) — Median ± IQR (after-update)",
        sub["action"] / "owner_tp_median_iqr.png",
    )
    _plot_median_iqr(
        tp_traj,
        "TP_renter",
        "TP (Renter) — Median ± IQR (after-update)",
        sub["action"] / "renter_tp_median_iqr.png",
    )
    _plot_area_change(
        tp_traj,
        "TP_owner",
        "ΔTP (Owner) — Mean with central 80% band",
        sub["action"] / "owner_tp_change_area.png",
    )
    _plot_area_change(
        tp_traj,
        "TP_renter",
        "ΔTP (Renter) — Mean with central 80% band",
        sub["action"] / "renter_tp_change_area.png",
    )
    # New tract-level TP plots
    _plot_tp_heatmap(tp_traj, sub["action"] / "tp_tract_heatmap.png", severe_years)
    _plot_tp_boxplot_by_year(tp_traj, sub["action"] / "tp_boxplot_by_year.png", severe_years)


def _plot_tp_heatmap(tp_traj: pd.DataFrame, out_path: Path, severe_years: tuple[int, ...]) -> None:
    """Plot tract-level TP (Threat Perception) heatmap over time."""
    if tp_traj is None or tp_traj.empty:
        return
    _set_style()
    import matplotlib.pyplot as plt

    # Average owner and renter
    tp_traj = tp_traj.copy()
    tp_traj["TP_avg"] = (tp_traj["TP_owner"] + tp_traj["TP_renter"]) / 2
    pivot = tp_traj.pivot_table(index="tract_geoid", columns="year", values="TP_avg", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    # Labels
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(t)[-6:] for t in pivot.index], fontsize=8)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45)
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_ylabel("Tract", fontsize=12)
    ax.set_title("TP (Threat Perception) by Tract and Year", fontsize=14, fontweight="bold")

    # Mark severe years
    for sy in severe_years:
        if sy in pivot.columns:
            idx = list(pivot.columns).index(sy)
            ax.axvline(idx, color="green", linewidth=2, linestyle="--", alpha=0.7)

    fig.colorbar(im, ax=ax, label="TP (0-1)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path.name}")


def _plot_tp_boxplot_by_year(tp_traj: pd.DataFrame, out_path: Path, severe_years: tuple[int, ...]) -> None:
    """Plot TP (Threat Perception) distribution boxplot by year with owner/renter comparison."""
    if tp_traj is None or tp_traj.empty:
        return
    _set_style()
    import matplotlib.pyplot as plt

    years = sorted(tp_traj["year"].unique())
    tp_owner_data = [tp_traj[tp_traj["year"] == y]["TP_owner"].dropna().values for y in years]
    tp_renter_data = [tp_traj[tp_traj["year"] == y]["TP_renter"].dropna().values for y in years]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("TP Distribution by Year (Tract-level)", fontsize=14, fontweight="bold")

    # Owner
    ax = axes[0]
    bp1 = ax.boxplot(tp_owner_data, tick_labels=years, patch_artist=True)
    for patch in bp1["boxes"]:
        patch.set_facecolor("#3b82f6")
        patch.set_alpha(0.7)
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_ylabel("TP_owner")
    ax.set_title("Owner (Homeowner)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)

    # Mark severe years
    severe_idx = [years.index(y) + 1 for y in severe_years if y in years]
    for idx in severe_idx:
        ax.axvline(idx, color="red", alpha=0.2, linewidth=8)

    # Renter
    ax = axes[1]
    bp2 = ax.boxplot(tp_renter_data, tick_labels=years, patch_artist=True)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#22c55e")
        patch.set_alpha(0.7)
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_ylabel("TP_renter")
    ax.set_title("Renter")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
    for idx in severe_idx:
        ax.axvline(idx, color="red", alpha=0.2, linewidth=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path.name}")


# Placed near other utility functions at the top of the file (e.g. after _set_style)
# (Patch imported at top of file)


def _shade_year_bars(ax, years, severe_years, *, half_width=0.48, color="#93c5fd", alpha=0.25):
    """Mark severe years with light blue on categorical x-axis (one bar per year).
    years: list[int] consistent with x-axis bars order
    severe_years: can provide years (e.g. 2021) or two-digit years (e.g. 21)
    """
    severe = set(int(y) for y in severe_years)
    # Support two-digit indication (e.g. 14, 21, 22, 23)
    severe_mod = {y % 100 for y in severe}
    for i, y in enumerate(years):
        if (int(y) in severe) or (int(y) % 100 in severe_mod):
            ax.axvspan(i - half_width, i + half_width, color=color, alpha=alpha, zorder=0)


def _read_damage_all_tables(fig_root, *, run_dir=None):
    """Return tenure-specific damage used by the rate overlays."""
    from utils.fixed_point_outputs import DAMAGE

    path = (run_dir or fig_root.parent) / DAMAGE
    if not path.exists() and run_dir is None:
        return [pd.DataFrame(columns=["year", "tract_geoid", "damage_usd"]) for _ in range(3)]
    frame = pd.read_csv(path, dtype={"tract_geoid": str})
    return [
        frame[["year", "tract_geoid", col]].rename(columns={col: "damage_usd"})
        for col in ("owner_usd", "renter_usd", "both_usd")
    ]


def _ensure_fin_ts_dir(fig_root: Path) -> Path:
    out = fig_root / "finance" / "timeseries"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_finance_tract_years(fin_dir: Path) -> list[pd.DataFrame]:
    """Read the single native USD ledger, preserving empty years after buyout."""
    combined = fin_dir / "finance_tract_all_years.csv"
    out = []
    table = pd.read_csv(combined, dtype={"tract_geoid": str})
    annual = {int(year): part.copy() for year, part in table.groupby("year")}
    manifest = fin_dir.parent / "exposure_manifest.json"
    years = set(annual)
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        years.update(map(int, metadata["source_year_by_year"]))
    for year in sorted(years):
        df = annual.get(year, table.iloc[:0].copy())
        df["__year"] = year
        df.attrs["year"] = year
        out.append(df)
    return out


def _finance_metric_rows(
    fin_dir: Path,
    drop_years: tuple[int, ...],
    fields: tuple[str, ...],
) -> pd.DataFrame:
    """Return plotting sums and household weights from tract totals."""
    tables = _load_finance_tract_years(fin_dir)
    rows = []
    for frame in tables:
        if frame.empty or "__year" not in frame:
            continue
        year = int(frame["__year"].iloc[0])
        if year in drop_years:
            continue
        for group in ("owner", "renter"):
            count = f"{group}_households"
            sums = {f"{name}_usd": f"{group}_{name}_total_usd" for name in fields}
            if not {count, "tract_geoid", *sums.values()}.issubset(frame.columns):
                raise ValueError(f"Missing {group} finance fields")
            use = frame.loc[frame[count] > 0]
            rows.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "identity": group,
                        "tract": use["tract_geoid"],
                        "n_households": use[count],
                        **{field: use[col] for field, col in sums.items()},
                    }
                )
            )
    if not rows:
        return pd.DataFrame()
    values = pd.concat(rows, ignore_index=True)
    return values.loc[values["identity"].isin(["owner", "renter"])]


def plot_fin_cost_owner_renter(
    fin_dir: Path,
    fig_root: Path,
    drop_years=(),
    severe_years=(2011, 2014, 2021),
    poster: bool = False,
    *,
    run_dir: Path | None = None,
) -> None:
    """
    (a) Homeowner / (b) Renter
    左軸：堆疊柱 Premium + OOP（每戶平均 USD）
    右軸：OOP rate 折線（同群體：ΣOOP / Σflood damage）
          Homeowner 0–25%，Renter 0–10%
    """
    hh = _finance_metric_rows(
        fin_dir,
        drop_years,
        ("premium", "oop"),
    )
    if hh.empty:
        return

    tot = hh.groupby(["year", "identity"], as_index=False)[["premium_usd", "oop_usd"]].sum()

    cnt = hh.groupby(["year", "identity"])["n_households"].sum().reset_index()
    grp = tot.merge(cnt, on=["year", "identity"], how="left")
    for c in ["premium_usd", "oop_usd"]:
        grp[c] = np.where(grp["n_households"] > 0, grp[c] / grp["n_households"], 0.0)

    years = sorted(grp["year"].unique())
    if not years:
        return
    x = np.arange(len(years))
    w = 0.72

    def _series_mean(iden: str):
        s = grp[grp["identity"].eq(iden)].set_index("year")
        prem = np.array([float(s["premium_usd"].get(y, 0.0)) for y in years])
        oop = np.array([float(s["oop_usd"].get(y, 0.0)) for y in years])
        return prem, oop

    def _series_tot_oop(iden: str):
        s = tot[tot["identity"].eq(iden)].set_index("year")
        return np.array([float(s["oop_usd"].get(y, 0.0)) for y in years])

    prem_O, oop_O = _series_mean("owner")
    prem_R, oop_R = _series_mean("renter")
    oop_tot_O = _series_tot_oop("owner")
    oop_tot_R = _series_tot_oop("renter")

    owner_all, renter_all, _both_all = _read_damage_all_tables(fig_root, run_dir=run_dir)
    dmg_O = owner_all.groupby("year")["damage_usd"].sum() if not owner_all.empty else pd.Series(dtype=float)
    dmg_R = renter_all.groupby("year")["damage_usd"].sum() if not renter_all.empty else pd.Series(dtype=float)

    rate_O = np.array(
        [
            (oop_tot_O[i] / float(dmg_O.get(y))) if float(dmg_O.get(y, 0.0)) > 0 else np.nan
            for i, y in enumerate(years)
        ],
        dtype=float,
    )
    rate_R = np.array(
        [
            (oop_tot_R[i] / float(dmg_R.get(y))) if float(dmg_R.get(y, 0.0)) > 0 else np.nan
            for i, y in enumerate(years)
        ],
        dtype=float,
    )

    _set_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import matplotlib.ticker as mtick
    from matplotlib.patches import Patch

    C_PREM, C_OOP = "#4C78A8", "#54A24B"

    # Font size overrides for readability
    TITLE_FONTSIZE = 24
    LABEL_FONTSIZE = 22
    TICK_FONTSIZE = 20

    figsize = FIGSIZE_POSTER if poster else FIGSIZE_PAPER
    fig, axes = plt.subplots(2, 1, figsize=figsize, constrained_layout=True, sharex=True)

    def _shade(ax):
        sev = set(int(v) for v in severe_years)
        for i, y in enumerate(years):
            if int(y) in sev:
                ax.axvspan(i - 0.45, i + 0.45, color="#93c5fd", alpha=0.20, zorder=0)

    # Custom formatter for y-axis: values ≥1000 as "$Xk"
    def _k_formatter(x, pos):
        if x >= 1000:
            return f"${x / 1000:.0f}k"
        else:
            return f"${x:.0f}"

    def _draw(ax, prem, oop, rate, title, label, y2_hi, show_legend=True):
        _shade(ax)
        bars1 = ax.bar(x, prem, width=w, color=C_PREM, alpha=0.95, label="Premium")
        bars2 = ax.bar(x, oop, width=w, bottom=prem, color=C_OOP, alpha=0.90, label="OOP")
        ax.bar(x, prem + oop, width=w, fill=False, edgecolor="#111827", linewidth=1.2)

        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
        ax.set_ylabel("Average per HH (USD)", fontsize=LABEL_FONTSIZE, labelpad=12)
        ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
        ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)
        # Only show even years
        even_years = [y for y in years if y % 2 == 0]
        even_indices = [i for i, y in enumerate(years) if y % 2 == 0]
        ax.set_xticks(even_indices)
        ax.set_xticklabels([str(y) for y in even_years], fontsize=TICK_FONTSIZE)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        _panel_label(ax, label)

        ax2 = ax.twinx()
        (line,) = ax2.plot(
            x,
            rate,
            linestyle="--",
            marker="o",
            linewidth=2.5,
            markersize=8,
            color="#111827",
            label="OOP rate (OOP / flood damage)",
        )
        ax2.set_ylim(0.0, y2_hi)  # ★ 依面板固定上限
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
        ax2.set_ylabel("OOP rate", fontsize=LABEL_FONTSIZE, labelpad=12)
        ax2.tick_params(axis="y", labelsize=TICK_FONTSIZE)

        # Legend only on first panel
        if show_legend:
            sev_patch = Patch(facecolor="#93c5fd", alpha=0.20, edgecolor="none", label="Severe flood")
            handles = [bars1, bars2, line, sev_patch]
            ax.legend(
                handles=handles,
                loc="upper left",
                frameon=True,
                facecolor="white",
                edgecolor="black",
                framealpha=1.0,
                fontsize=LEGEND_FONTSIZE,
            )

        return bars1, bars2, line

    b1, b2, l1 = _draw(
        axes[0], prem_O, prem_O * 0 + oop_O, rate_O, "Homeowner", "(a)", y2_hi=0.25, show_legend=True
    )
    b3, b4, l2 = _draw(
        axes[1], prem_R, prem_R * 0 + oop_R, rate_R, "Renter", "(b)", y2_hi=0.10, show_legend=False
    )
    axes[1].set_xlabel("Simulation Year", fontsize=LABEL_FONTSIZE, fontweight="bold", labelpad=12)

    out = _ensure_fin_ts_dir(fig_root)
    fig.savefig(out / "stacked_financial_cost_premium_plus_oop_owner_renter.png", bbox_inches="tight")
    plt.close(fig)


def plot_payout_owner_renter(
    fin_dir: Path,
    fig_root: Path,
    drop_years=(),
    severe_years=(2011, 2014, 2021),
    *,
    show_rate: bool = False,  # ← 開關：是否加右軸 payout rate 折線
    rate_ylim: Optional[Tuple[float, float]] = (0, 0.4),  # 例如 (0,1.0)
    poster: bool = False,
    run_dir: Path | None = None,
) -> None:
    """
    (a) Homeowner / (b) Renter
    柱：每戶平均 payout（USD）
    若 show_rate=True：右軸折線＝總 payout / 總 flood damage（同身份）。
    """
    hh = _finance_metric_rows(fin_dir, drop_years, ("payout",))
    if hh.empty:
        return

    tot = hh.groupby(["year", "identity"], as_index=False)[["payout_usd"]].sum()
    cnt = hh.groupby(["year", "identity"])["n_households"].sum().reset_index()
    grp = tot.merge(cnt, on=["year", "identity"], how="left")
    grp["payout_avg"] = np.where(grp["n_households"] > 0, grp["payout_usd"] / grp["n_households"], 0.0)

    years = sorted(grp["year"].unique())
    x = np.arange(len(years))
    w = 0.72
    if not years:
        return

    def _avg_series(iden: str) -> np.ndarray:
        s = grp[grp["identity"].eq(iden)].set_index("year")
        return np.array([float(s["payout_avg"].get(y, 0.0)) for y in years])

    def _sum_series(iden: str) -> np.ndarray:
        s = grp[grp["identity"].eq(iden)].set_index("year")
        return np.array([float(s["payout_usd"].get(y, 0.0)) for y in years])

    avg_O, avg_R = _avg_series("owner"), _avg_series("renter")
    sum_O, sum_R = _sum_series("owner"), _sum_series("renter")

    own_dmg, ren_dmg = None, None
    own_dmg, ren_dmg = None, None
    if show_rate:
        owner_all, renter_all, _ = _read_damage_all_tables(fig_root, run_dir=run_dir)
        own_dmg = (
            owner_all.groupby("year")["damage_usd"].sum() if not owner_all.empty else pd.Series(dtype=float)
        )
        ren_dmg = (
            renter_all.groupby("year")["damage_usd"].sum() if not renter_all.empty else pd.Series(dtype=float)
        )

        def _rate(sum_vec, dmg_series):
            vals = []
            for i, y in enumerate(years):
                den = float(dmg_series.get(y, np.nan)) if dmg_series is not None else np.nan
                num = float(sum_vec[i])
                if (not np.isfinite(den)) or den <= 0:
                    vals.append(np.nan)
                else:
                    vals.append(num / den)
            return np.array(vals, dtype=float)

        rate_O = _rate(sum_O, own_dmg)
        rate_R = _rate(sum_R, ren_dmg)

    _set_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    C_BAR = "#F58518"  # payout 橘

    # Font size overrides for readability
    TITLE_FONTSIZE = 24
    LABEL_FONTSIZE = 22
    TICK_FONTSIZE = 20

    figsize = FIGSIZE_POSTER if poster else FIGSIZE_PAPER
    fig, axes = plt.subplots(2, 1, figsize=figsize, constrained_layout=True, sharex=True)

    def _shade(ax):
        sev = set(int(v) for v in severe_years)
        for i, y in enumerate(years):
            if int(y) in sev:
                ax.axvspan(i - 0.45, i + 0.45, color="#93c5fd", alpha=0.20, zorder=0)

    def _k_formatter(x, pos):
        if x >= 1000:
            return f"${x / 1000:.0f}k"
        return f"${x:.0f}"

    def _draw(ax, avg_vec, title, label, rate_vec=None, show_legend=True):
        _shade(ax)
        ax.bar(x, avg_vec, width=w, color=C_BAR, alpha=0.92, label="Payout")
        ax.bar(x, avg_vec, width=w, fill=False, edgecolor="#111827", linewidth=0.8)

        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
        ax.set_ylabel("Average per HH (USD)", fontsize=LABEL_FONTSIZE)
        ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
        ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)

        current_max = np.nanmax(avg_vec) if len(avg_vec) > 0 else 1
        ax.set_ylim(0, current_max * 1.35)

        even_indices = [i for i, y in enumerate(years) if y % 2 == 0]
        ax.set_xticks(even_indices)
        ax.set_xticklabels([str(y) for y in years if y % 2 == 0], fontsize=TICK_FONTSIZE)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        _panel_label(ax, label)

        if show_rate and (rate_vec is not None):
            ax2 = ax.twinx()
            m = np.isfinite(rate_vec)
            ax2.plot(
                x[m],
                rate_vec[m],
                color="black",
                linewidth=2.5,
                linestyle="-",
                marker="o",
                markersize=6.0,
                label="Payout rate",
            )[0]
            ax2.set_ylabel("Payout rate", labelpad=12, color="black", fontsize=LABEL_FONTSIZE)
            ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax2.tick_params(axis="y", labelcolor="black", labelsize=TICK_FONTSIZE)
            ax2.set_ylim(0, 1.0)
            ax2.grid(False)

            if show_legend:
                payout_patch = Patch(facecolor=C_BAR, alpha=0.92, edgecolor="#111827", label="Payout")
                rate_line = Line2D([0], [0], color="black", linewidth=2.5, marker="o", label="Payout rate")
                sev_patch = Patch(facecolor="#93c5fd", alpha=0.20, label="Severe flood")
                ax.legend(
                    handles=[payout_patch, rate_line, sev_patch],
                    loc="upper left",
                    frameon=True,
                    facecolor="white",
                    edgecolor="black",
                    fontsize=LEGEND_FONTSIZE,
                )

    _draw(axes[0], avg_O, "Homeowner", "(a)", rate_O if show_rate else None, show_legend=True)
    _draw(axes[1], avg_R, "Renter", "(b)", rate_R if show_rate else None, show_legend=False)
    axes[1].set_xlabel("Simulation Year", fontsize=LABEL_FONTSIZE, fontweight="bold", labelpad=12)

    out = _ensure_fin_ts_dir(fig_root)
    fname = "payout_owner_renter_with_rate.png" if show_rate else "payout_owner_renter.png"
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")


def plot_action_panels_share_and_counts(
    decisions_dir: Path,
    fig_root: Path,
    *,
    drop_years: tuple[int, ...] = (),
    owner_actions: tuple[str, ...] = ("Both (EH+FI)", "EH", "FI", "BP", "DN"),
    renter_actions: tuple[str, ...] = ("FI", "RL", "DN"),
    dpi: int = 300,
    show_counts: bool = False,
    severe_years=(2011, 2014, 2021),
    analysis_dir: Path | None = None,
) -> None:
    """
    Plots action shares with cumulative status tracking for Owners.
    Source is decisions/action_panel_counts.csv.

    Logic:
      - Tracks unique Owner IDs to maintain 'Ever Elevated' status (set_EH) and 'Cumulative Buyouts' (BP).
      - Denominator: Fixed to 2011 Owner Population (N_2011) for stable 100% stack.
      - Categories (Priority Mutually Exclusive):
        1. BP (Cumulative): Agents who took BP in 2011..Y
        2. Both (EH+FI): In set_EH AND has FI
        3. EH (Only): In set_EH AND no FI
        4. FI (Only): Not in set_EH AND has FI
        5. DN: Remainder to 100%
    """
    _set_style()
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    from matplotlib.patches import Patch

    compact_path = Path(decisions_dir) / "action_panel_counts.csv"
    compact_columns = [
        "year",
        "owner_n",
        "owner_both",
        "owner_eh",
        "owner_fi",
        "owner_bp",
        "owner_dn",
        "renter_n",
        "renter_fi",
        "renter_rl",
        "renter_dn",
    ]
    compact = pd.read_csv(compact_path)
    if list(compact.columns) != compact_columns:
        raise ValueError(
            "action_panel_counts.csv must have exactly these columns: " + ", ".join(compact_columns)
        )
    if compact.empty:
        raise ValueError("action_panel_counts.csv must contain at least one row")
    numeric = compact.apply(pd.to_numeric, errors="coerce")
    invalid = numeric.isna() | ~np.isfinite(numeric) | (numeric < 0) | (numeric % 1 != 0)
    if invalid.any(axis=None):
        bad = invalid.index[invalid.any(axis=1)].tolist()[:5]
        raise ValueError(f"action_panel_counts.csv has invalid count rows: {bad}")
    compact = numeric.astype("int64")
    if compact["year"].duplicated().any():
        raise ValueError("action_panel_counts.csv must contain one row per year")
    owner_stage = compact[["owner_both", "owner_eh", "owner_fi", "owner_bp", "owner_dn"]].sum(axis=1)
    renter_stage = compact[["renter_fi", "renter_rl", "renter_dn"]].sum(axis=1)
    inconsistent = owner_stage.ne(compact["owner_n"]) | renter_stage.ne(compact["renter_n"])
    if inconsistent.any():
        bad_years = compact.loc[inconsistent, "year"].tolist()[:5]
        raise ValueError(
            f"action_panel_counts.csv stage counts do not match group totals for years: {bad_years}"
        )
    compact = compact.loc[~compact["year"].isin(set(int(y) for y in drop_years))]
    compact = compact.sort_values("year", kind="stable").reset_index(drop=True)
    if compact.empty:
        print("[panels] No years left after dropping", drop_years)
        return
    years = compact["year"].tolist()
    df_own = compact.rename(
        columns={
            "owner_both": "Both (EH+FI)",
            "owner_eh": "EH",
            "owner_fi": "FI",
            "owner_bp": "BP",
            "owner_dn": "DN",
        }
    )[["year", "Both (EH+FI)", "EH", "FI", "BP", "DN"]]
    df_rent = compact.rename(
        columns={
            "renter_fi": "FI",
            "renter_rl": "RL",
            "renter_dn": "DN",
            "renter_n": "N",
        }
    )[["year", "FI", "RL", "DN", "N"]]

    debug_dir = analysis_dir or fig_root / "decisions"
    debug_dir.mkdir(parents=True, exist_ok=True)
    df_own.to_csv(debug_dir / "_debug_action_shares_owners_cumulative.csv", index=False)

    # ---- Plotting ----
    C = {
        "Both (EH+FI)": "#4f46e5",
        "EH": "#059669",
        "FI": "#60a5fa",
        "BP": "#f59e0b",
        "DN": "#9ca3af",
        "RL": "#dc2626",
    }

    if show_counts:
        fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True, sharex=True)
        ax11, ax12 = axes[0]
        ax21, ax22 = axes[1]
        out_suffix = ""
    else:
        fig, (ax11, ax12) = plt.subplots(2, 1, figsize=(11, 10), constrained_layout=True, sharex=True)
        ax21 = ax22 = None
        out_suffix = "_share_only"

    def _panel_label(ax, text):
        ax.text(
            -0.08, 1.05, text, transform=ax.transAxes, fontsize=16, fontweight="bold", ha="left", va="bottom"
        )

    def _shade_year_bars(ax, years, severe_years, half_width=0.48, color="#93c5fd", alpha=0.15):
        sev = set(int(v) for v in severe_years)
        for i, y in enumerate(years):
            if int(y) in sev:
                ax.axvspan(i - half_width, i + half_width, color=color, alpha=alpha, zorder=0)

    x = list(range(len(years)))

    # Helper to stack bars
    def _draw_stacked(ax, stats_df, acts, is_share=False, total_n=None):
        bottom = np.zeros(len(stats_df))

        # Calculate totals for share normalization
        if is_share:
            if total_n is None:
                totals = stats_df[list(acts)].sum(axis=1).values
            else:
                totals = np.full(len(stats_df), total_n)

        for a in acts:
            if a not in stats_df.columns:
                continue
            vals = stats_df[a].values

            if is_share:
                heights = np.divide(vals, totals, out=np.zeros_like(totals, dtype=float), where=totals != 0)
            else:
                heights = vals

            label = a
            color = C.get(a, "#9ca3af")

            ax.bar(
                x,
                heights,
                bottom=bottom,
                width=0.75,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                alpha=0.9,
                label=label,
            )
            bottom += heights

        if is_share:
            ax.set_ylabel("Cumulative Behavior Composition (%)", fontsize=14)
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
            ax.set_ylim(0, 1.0)
        else:
            ax.set_ylabel("Number of Households", fontsize=14)

        ax.set_xticks([i for i in x if years[i] % 2 == 0])
        ax.set_xticklabels([str(years[i]) for i in x if years[i] % 2 == 0], fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.2)

    _draw_stacked(ax11, df_own, owner_actions, is_share=True)
    ax11.set_title("Homeowner", fontsize=16, pad=12, fontweight="bold")
    _panel_label(ax11, "(a)")
    _shade_year_bars(ax11, years, severe_years)

    _draw_stacked(ax12, df_rent, renter_actions, is_share=True)
    ax12.set_title("Renter", fontsize=16, pad=12, fontweight="bold")
    _panel_label(ax12, "(b)")
    _shade_year_bars(ax12, years, severe_years)

    if show_counts:
        _draw_stacked(ax21, df_own, owner_actions, is_share=False)
        ax21.set_title("Homeowner Householders (Counts)", fontsize=15, pad=10)
        _panel_label(ax21, "(c)")
        _shade_year_bars(ax21, years, severe_years, alpha=0.25)

        _draw_stacked(ax22, df_rent, renter_actions, is_share=False)
        ax22.set_title("Renter Householders (Counts)", fontsize=15, pad=10)
        _panel_label(ax22, "(d)")
        _shade_year_bars(ax22, years, severe_years, alpha=0.25)
        ax21.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
        ax22.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    else:
        ax12.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)

    all_h, all_l = [], []
    seen = set()
    for ax in [ax11, ax12]:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in seen:
                seen.add(li)
                all_h.append(hi)
                all_l.append(li)

    sev_handle = Patch(facecolor="#93c5fd", edgecolor="none", alpha=0.3, label="Severe flood year")
    all_h.append(sev_handle)
    all_l.append("Severe flood year")

    ax12.legend(
        handles=all_h,
        labels=all_l,
        loc="upper center",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        ncol=3,
        fontsize=14,
    )

    out_dir = Path(fig_root) / "decisions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"action_panels_share_and_counts{out_suffix}.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def plot_cumulative_payout_from_tract(fin_dir: Path, fig_root: Path, severe_years=(2011, 2014, 2021)) -> None:
    """
    Plot cumulative payout using tract-level finance data.
    """
    tables = _load_finance_tract_years(fin_dir)
    if not tables:
        print("[info] No tract finance data available for cumulative payout plot")
        return

    rows = []
    for df in tables:
        if "__year" not in df.columns:
            continue
        y = df.attrs["year"]

        rows.append({"year": y, "total_payout_usd": df.payout_total_usd.sum()})

    payout_df = pd.DataFrame(rows).sort_values("year")
    years = payout_df["year"].tolist()
    payout = payout_df["total_payout_usd"].to_numpy()
    cum_payout = np.cumsum(payout)

    _set_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    x = np.arange(len(years))

    # Shade severe years
    sev = set(int(v) for v in severe_years)
    for i, y in enumerate(years):
        if int(y) in sev:
            ax.axvspan(i - 0.45, i + 0.45, color="#93c5fd", alpha=0.25, zorder=0)

    ax.bar(x, cum_payout / 1e6, width=0.7, color="#3b82f6", alpha=0.85, edgecolor="white")
    ax.set_ylabel("Cumulative Payout (Million USD)")
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_title("Cumulative Insurance Payout Over Time")

    even_years = [y for y in years if y % 2 == 0]
    even_indices = [i for i, y in enumerate(years) if y % 2 == 0]
    ax.set_xticks(even_indices)
    ax.set_xticklabels([str(y) for y in even_years])
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    # Legend
    sev_patch = Patch(facecolor="#93c5fd", alpha=0.25, edgecolor="none", label="Severe flood year")
    ax.legend(handles=[sev_patch], loc="upper left", frameon=True, fontsize=LEGEND_FONTSIZE)

    out_dir = fig_root / "finance"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "cumulative_payout.png", bbox_inches="tight")
    print("[ok] Saved cumulative_payout.png (from tract data)")
    plt.close(fig)


def plot_flood_damage_by_group_from_tract(
    fin_dir: Path, fig_root: Path, severe_years=(2011, 2014, 2021)
) -> None:
    """
    Plot annual flood damage by owner/renter group using tract data.
    """
    tables = _load_finance_tract_years(fin_dir)
    if not tables:
        print("[info] No tract finance data for flood damage by group plot")
        return

    rows = []
    for df in tables:
        if "__year" not in df.columns:
            continue
        y = df.attrs["year"]

        rows.append(
            {
                "year": y,
                "owner_usd": df.owner_gross_total_usd.sum(),
                "renter_usd": df.renter_gross_total_usd.sum(),
            }
        )
    if not rows:
        return

    dmg_df = pd.DataFrame(rows).sort_values("year")
    years = dmg_df["year"].tolist()
    owner = dmg_df["owner_usd"].to_numpy()
    renter = dmg_df["renter_usd"].to_numpy()

    _set_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(16, 8), constrained_layout=True)
    x = np.arange(len(years))
    w = 0.35

    # Shade severe years
    sev = set(int(v) for v in severe_years)
    for i, y in enumerate(years):
        if int(y) in sev:
            ax.axvspan(i - 0.5, i + 0.5, color="#93c5fd", alpha=0.25, zorder=0)

    ax.bar(x - w / 2, owner / 1e6, width=w, color=COLOR_OWNER, alpha=0.85, edgecolor="white", label="Owner")
    ax.bar(
        x + w / 2, renter / 1e6, width=w, color=COLOR_RENTER, alpha=0.85, edgecolor="white", label="Renter"
    )

    ax.set_ylabel("Flood Damage (Million USD)")
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_title("Annual Flood Damage by Group")

    even_years = [y for y in years if y % 2 == 0]
    even_indices = [i for i, y in enumerate(years) if y % 2 == 0]
    ax.set_xticks(even_indices)
    ax.set_xticklabels([str(y) for y in even_years])
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    sev_patch = Patch(facecolor="#93c5fd", alpha=0.25, edgecolor="none", label="Severe flood year")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(sev_patch)
    labels.append("Severe flood year")
    ax.legend(handles=handles, labels=labels, loc="upper left", frameon=True, fontsize=LEGEND_FONTSIZE)

    out_dir = fig_root / "flood"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "flood_damage_by_group.png", bbox_inches="tight")
    print("[ok] Saved flood_damage_by_group.png (from tract data)")
    plt.close(fig)


def plot_annual_flood_damage_from_tract(
    fin_dir: Path, fig_root: Path, severe_years=(2011, 2014, 2021)
) -> None:
    """
    Plot total annual flood damage using tract data.
    """
    tables = _load_finance_tract_years(fin_dir)
    if not tables:
        print("[info] No tract finance data for annual flood damage plot")
        return

    rows = []
    for df in tables:
        if "__year" not in df.columns:
            continue
        y = df.attrs["year"]

        rows.append({"year": y, "total_damage_usd": df.gross_total_usd.sum()})
    if not rows:
        return

    dmg_df = pd.DataFrame(rows).sort_values("year")
    years = dmg_df["year"].tolist()
    damage = dmg_df["total_damage_usd"].to_numpy()

    _set_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(16, 16), constrained_layout=True)
    x = np.arange(len(years))

    # Shade severe years
    sev = set(int(v) for v in severe_years)
    for i, y in enumerate(years):
        if int(y) in sev:
            ax.axvspan(i - 0.45, i + 0.45, color="#93c5fd", alpha=0.25, zorder=0)

    ax.bar(x, damage / 1e6, width=0.7, color="#ef4444", alpha=0.85, edgecolor="white")
    ax.set_ylabel("Total Flood Damage (Million USD)")
    ax.set_xlabel("Simulation Year", fontsize=15, fontweight="bold", labelpad=12)
    ax.set_title("Annual Total Flood Damage")

    even_years = [y for y in years if y % 2 == 0]
    even_indices = [i for i, y in enumerate(years) if y % 2 == 0]
    ax.set_xticks(even_indices)
    ax.set_xticklabels([str(y) for y in even_years])
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    sev_patch = Patch(facecolor="#93c5fd", alpha=0.25, edgecolor="none", label="Severe flood year")
    ax.legend(handles=[sev_patch], loc="upper left", frameon=True, fontsize=LEGEND_FONTSIZE)

    out_dir = fig_root / "flood"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "annual_flood_damage.png", bbox_inches="tight")
    print("[ok] Saved annual_flood_damage.png (from tract data)")
    plt.close(fig)


# ------------------------- Combined entry -------------------------

# ======================= Behavioral Analysis Plots =======================


def plot_all_outputs(tp_traj, fin_dir, fig_root, *, run_dir, analysis_dir, severe_years):
    """Plot only the native diagnostics supported by a completed NSI run."""
    if not tp_traj.empty:
        plot_tp_outputs(tp_traj, fig_root, severe_years=severe_years)
    plot_fin_cost_owner_renter(fin_dir, fig_root, severe_years=severe_years, run_dir=run_dir)
    plot_payout_owner_renter(fin_dir, fig_root, severe_years=severe_years, run_dir=run_dir, show_rate=True)
    plot_cumulative_payout_from_tract(fin_dir, fig_root, severe_years)
    plot_flood_damage_by_group_from_tract(fin_dir, fig_root, severe_years)
    plot_annual_flood_damage_from_tract(fin_dir, fig_root, severe_years)
    if (run_dir / "decisions").exists():
        plot_action_panels_share_and_counts(
            run_dir / "decisions", fig_root, severe_years=severe_years, analysis_dir=analysis_dir
        )


def plot_baseline_vs_worst_comparison(baseline_dir: Path, worst_dir: Path, output_dir: Path):
    """Compare native ledgers using recorded USD amounts for each tenure."""
    import matplotlib.pyplot as plt
    from utils.fixed_point_outputs import FINANCE

    def totals(root):
        data = pd.read_csv(root / FINANCE)
        cols = [
            f"{group}_{field}_total_usd" for field in ("payout", "gross") for group in ("owner", "renter")
        ]
        if not set(cols) <= set(data) or not np.isfinite(data[cols].to_numpy()).all():
            raise ValueError("Expected complete tenure amounts for both scenarios")
        return data.groupby(data.year.ge(2017))[cols].sum().reindex([False, True]).to_numpy()

    base, control = totals(baseline_dir), totals(worst_dir)
    if not np.isfinite([base, control]).all() or (base[:, 2:] <= 0).any():
        raise ValueError("Need two periods with positive gross losses for each tenure")
    values = ((control[:, :2] - base[:, :2]) / 1e6, control[:, 2:] / base[:, 2:])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, rows, label in zip(
        axes, values, ("Payout difference (million USD)", "Gross loss ratio"), strict=True
    ):
        for offset, amounts, period in zip((-0.18, 0.18), rows, ("2011–2016", "2017–2023"), strict=True):
            ax.bar(np.arange(2) + offset, amounts, 0.36, label=period)
        ax.set_xticks([0, 1], labels=["Homeowners", "Renters"])
        ax.set_ylabel(label)
        ax.legend()
    axes[0].set_title("No adaptation minus adaptation")
    axes[1].set_title("No adaptation divided by adaptation")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "baseline_vs_worst_comparison.png")
    plt.close(fig)
