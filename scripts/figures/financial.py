"""Rebuild the accepted six-panel SQ1 PNG from aggregate simulation series."""

from io import BytesIO
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

YEARS = tuple(range(2012, 2024))
X = np.arange(len(YEARS))
RED, BLUE = "#146554", "#6B4A85"
STYLE = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.12,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "pdf.fonttype": 3,
}
FINANCE_STYLE = {
    **STYLE,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.spines.right": False,
}
# Fixed point coordinates from the accepted 3×2 layout. The AEP panels were
# moved to Figure 7; keeping these extents avoids redrawing them just for layout.
FINANCE_SIZE = (851.938125, 889.028716)
FINANCE_LEFT = (74, 490)
FINANCE_BOTTOM = (633.2075, 337.51625)
FINANCE_PANEL = (285, 223.8695588235)


def dollars(value, _):
    if abs(value) >= 1e6:
        return f"${value / 1e6:.1f}M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:.0f}K"
    return f"${value:.0f}"


def panel_letter(ax, text, size):
    ax.text(
        -0.10, 1.04, text, transform=ax.transAxes, fontsize=size, fontweight="bold", ha="left", va="bottom"
    )


def value_band(rows):
    """Read one complete annual series as mean, lower and upper quartiles."""
    rows = rows.sort_values("year")
    if tuple(rows.year) != YEARS:
        raise ValueError("Expected one value for every year 2012–2023 in each Figure 6 series")
    values = rows[["mean", "q25", "q75"]].to_numpy(dtype=float).T
    if not np.isfinite(values).all():
        raise ValueError("Figure 6 plotting values must be finite")
    return values


def money_ticks(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))


def cumulative_figure(data):
    fig = plt.figure(figsize=(10.5, 4.8))
    grid = fig.add_gridspec(1, 2, wspace=0.28, width_ratios=[1, 1])
    for col, (group, title) in enumerate((("owner", "Homeowner"), ("renter", "Renter"))):
        ax = fig.add_subplot(grid[0, col])
        major_floods(ax)
        subset = data.loc[data.group.eq(group)]
        lines, means = {}, {}
        for scenario in ("adaptation", "no_adaptation"):
            active = scenario == "adaptation"
            for metric, marker, color, metric_label in (
                ("gul", "o", RED, "GUL"),
                ("actual", "s", BLUE, "Actual loss"),
            ):
                mean, lo, hi = value_band(subset.loc[subset.scenario.eq(scenario) & subset.metric.eq(metric)])
                means[scenario, metric] = mean
                if active:
                    whiskers(ax, mean, lo, hi, caps=5, thickness=1.5, zorder=8)
                (line,) = ax.plot(
                    X,
                    mean,
                    marker=marker,
                    ms=5,
                    color=color,
                    lw=2.2 if active else 1.8,
                    ls="-" if active else "--",
                    markerfacecolor=color if active else "white",
                    markeredgewidth=1.0 if active else 1.5,
                    label=f"{'Adaptation' if active else 'No-adaptation'} — {metric_label}",
                    zorder=4 if active else 3,
                )
                lines[scenario, metric] = line

        for metric, color in (("gul", RED), ("actual", BLUE)):
            ax.fill_between(
                X,
                means["adaptation", metric],
                means["no_adaptation", metric],
                alpha=0.08,
                color=color,
                zorder=1,
            )
        # The final wording is placed after layout so the panel extents are retained.
        ax.set_ylabel("Cumulative loss per initial HH ($)", fontsize=13)
        money_ticks(ax)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=8)
        annual_ticks(ax)
        ax.set_xlabel("Year", fontsize=13)
        ax.spines["right"].set_visible(False)
        panel_letter(ax, f"({chr(97 + col)})", 13)
        ax.legend(
            handles=[lines[s, m] for m in ("gul", "actual") for s in ("adaptation", "no_adaptation")],
            loc="upper left",
            fontsize=10.5,
            framealpha=0.95,
            edgecolor="#cccccc",
            handlelength=2.5,
            labelspacing=0.3,
            borderpad=0.4,
            handletextpad=0.4,
        )
        endpoints = sorted(
            (means[s, m][-1], color)
            for m, color in (("gul", RED), ("actual", BLUE))
            for s in ("no_adaptation", "adaptation")
        )
        y = [value for value, _ in endpoints]
        min_gap = np.ptp(ax.get_ylim()) * 0.05
        for i in range(1, len(y)):
            y[i] = max(y[i], y[i - 1] + min_gap)
        for i in range(len(y) - 2, -1, -1):
            y[i] = min(y[i], y[i + 1] - min_gap)
        for (value, color), pos in zip(endpoints, y, strict=True):
            ax.text(
                X[-1] + 0.3,
                pos,
                f"${value / 1e3:.0f}K",
                fontsize=11,
                fontweight="bold",
                color=color,
                ha="left",
                va="center",
                clip_on=False,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            )
    return fig


def finance_figure(data, whiskers):
    width, height = FINANCE_SIZE
    panel_width, panel_height = FINANCE_PANEL
    fig = plt.figure(figsize=(width / 72, height / 72), layout="none")
    groups = ("homeowner", "renter")
    rates = {}
    by_group = {}
    for group in groups:
        by_group[group] = data.loc[data.group.eq(group)]
        for metric in ("OOP rate", "Payout rate"):
            rates[group, metric] = value_band(by_group[group].loc[by_group[group].metric.eq(metric)]) * 100
    oop_limit = max(20, 1.35 * max(rates[group, "OOP rate"][0].max() for group in groups))
    colors = (("#1a6faf", "#9ecae1", "#08519c"), ("#1f7a3c", "#a1d99b", "#006d2c"))
    primary = {}
    for row, bottom in enumerate(FINANCE_BOTTOM):
        for col, left in enumerate(FINANCE_LEFT):
            primary[row, col] = fig.add_axes(
                (left / width, bottom / height, panel_width / width, panel_height / height)
            )
    for row in range(2):
        for col, group in enumerate(groups):
            ax = primary[row, col]
            series = by_group[group]

            def band(metric):
                return value_band(series.loc[series.metric.eq(metric)])

            c_prem, c_oop, c_pay = colors[col]
            major_floods(ax)
            if row == 0:
                prem, _, _ = band("Premium per household")
                oop, _, _ = band("OOP cost per household")
                top = prem + oop
                _, lo, hi = band("Premium plus OOP per household")
                ax.bar(X, prem, 0.65, label="Premium", color=c_prem, alpha=0.85, zorder=3)
                ax.bar(X, oop, 0.65, bottom=prem, label="OOP cost", color=c_oop, alpha=0.85, zorder=3)
                ax.set_ylabel("Average per HH ($)", fontsize=14)
                rate_name, marker, rate_limit, ticks = "OOP rate", "o", oop_limit, 4
            else:
                top, lo, hi = band("Payout per household")
                ax.bar(X, top, 0.65, label="Payout", color=c_pay, alpha=0.85, zorder=3)
                ax.set_ylabel("Average payout per HH ($)", fontsize=14)
                ax.set_xlabel("Year", fontsize=14)
                rate_name, marker, rate_limit, ticks = "Payout rate", "s", 102, 5
            whiskers(ax, top, lo, hi, caps=4, thickness=1.2, zorder=6)
            money_ticks(ax)
            ax.set_title(group.capitalize(), fontsize=16, fontweight="bold", pad=8)
            annual_ticks(ax)
            ax.set_xlim(X[0] - 0.6, X[-1] + 0.6)
            panel_letter(ax, f"({chr(97 + 2 * row + col)})", 18)
            twin = ax.twinx()
            rate, low_rate, high_rate = rates[group, rate_name]
            twin.fill_between(X, low_rate, high_rate, color="#777777", alpha=0.25, zorder=4, linewidth=0)
            twin.plot(
                X,
                rate,
                color="#444444",
                marker=marker,
                ms=4,
                lw=1.6,
                linestyle="--",
                label=rate_name,
                zorder=5,
            )
            twin.set_ylabel("Share of GUL (%)", fontsize=18, color="#444444")
            twin.tick_params(axis="y", labelsize=15, colors="#444444")
            twin.spines["top"].set_visible(False)
            twin.yaxis.set_major_locator(MaxNLocator(nbins=ticks, prune="both"))
            twin.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
            twin.set_ylim(0, rate_limit)
            if row == 0 and col == 1:
                ax.set_ylim(top=float((top + (hi - top)).max()) * 1.35)
            handles, labels = ax.get_legend_handles_labels()
            rate_handles, rate_labels = twin.get_legend_handles_labels()
            ax.legend(
                handles + rate_handles,
                labels + rate_labels,
                loc="upper right" if row == 0 and col == 1 else "upper left",
                fontsize=11,
                framealpha=0.92,
                edgecolor="#cccccc",
                handlelength=1.8,
                labelspacing=0.3,
                borderpad=0.4,
            )
    return fig


def in_memory_vector(pdf, fig, **save_options):
    with BytesIO() as surface:
        try:
            fig.savefig(surface, format="pdf", **save_options)
            return pdf.open(stream=surface.getvalue(), filetype="pdf")
        finally:
            plt.close(fig)


def retitle(pdf, page, fonts, replacements, legend_terms=()):
    """Apply the accepted label edits without moving axes or plotting marks."""
    selected = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                name = span["text"]
                if name in replacements or name in legend_terms:
                    selected.append((line, span, replacements.get(name, name)))
                    page.add_redact_annot(pdf.Rect(span["bbox"]), fill=False)
    for name in replacements:
        if not any(span["text"] == name for _, span, _ in selected):
            raise ValueError(f"Expected Figure 6 label: {name}")
    page.apply_redactions(images=0, graphics=0, text=0)
    for alias, content in zip(("WRRRegular", "WRRBold"), fonts, strict=True):
        page.insert_font(fontname=alias, fontbuffer=content)
    for line, span, text in selected:
        vertical = abs(line["dir"][1]) > 0.5
        size = 12 if span["text"] in legend_terms else span["size"]
        page.insert_text(
            span["origin"],
            text,
            fontsize=size,
            rotate=90 if vertical else 0,
            fontname="WRRBold" if "Bold" in span["font"] else "WRRRegular",
        )


CUT = 589.5


def spans(page):
    return [
        span
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]


def render_sq1(pdf, cumulative, finance, bold: bytes) -> bytes:
    """Combine the cumulative panel pair with the four financial panels."""
    with pdf.open() as annual, pdf.open() as result:
        width = finance[0].rect.width
        page = annual.new_page(width=width, height=CUT)
        page.show_pdf_page(page.rect, finance, 0, clip=pdf.Rect(0, 0, width, CUT))
        original = spans(page)
        labels = []
        for old, new in zip(("(a)", "(b)", "(c)", "(d)"), ("(c)", "(d)", "(e)", "(f)")):
            match = [s for s in original if s["text"] == old and s["bbox"][1] < CUT]
            if len(match) != 1:
                raise ValueError(f"Expected one annual panel label {old}, found {len(match)}")
            s = match[0]
            page.add_redact_annot(pdf.Rect(s["bbox"]) + (-1, -1, 4, 1), fill=(1, 1, 1))
            labels.append((s["origin"], s["size"], new))
        page.apply_redactions(images=0, graphics=0, text=0)
        page.insert_font(fontname="WCTimesBoldSQ1", fontbuffer=bold)
        for origin, size, text in labels:
            page.insert_text(origin, text, fontsize=size, fontname="WCTimesBoldSQ1")

        top, gap, bottom = 6, 14, 8
        height = cumulative[0].rect.height * (width / cumulative[0].rect.width)
        financial_y = top + height + gap
        page = result.new_page(width=width, height=financial_y + CUT + bottom)
        page.show_pdf_page(pdf.Rect(0, top, width, top + height), cumulative, 0)
        page.show_pdf_page(pdf.Rect(0, financial_y, width, financial_y + CUT), annual, 0)
        return page.get_pixmap(dpi=300, alpha=False).tobytes("png")


def major_floods(ax):
    index = YEARS.index(2021)
    ax.axvspan(index - 0.45, index + 0.45, color="#e0e0e0", alpha=0.55, zorder=0)


def annual_ticks(ax):
    ticks = (2012, 2014, 2016, 2018, 2021, 2023)
    ax.set_xticks([YEARS.index(year) for year in ticks], labels=ticks)
    ax.set_xlim(-0.7, len(YEARS) + 0.2)


def whiskers(ax, center, low, high, *, caps, thickness, zorder):
    ax.vlines(X, low, high, color="black", linewidth=thickness, zorder=zorder)
    for quartile in (low, high):
        ax.plot(
            X,
            quartile,
            color="black",
            ls="none",
            marker="_",
            markersize=2 * caps,
            markeredgewidth=thickness,
            zorder=zorder,
        )


COHORT = {"owner": 27318, "renter": 5811}


def summarize(long, keys):
    """Average the 50 within-draw estimates and preserve their quartiles."""
    stats = long.groupby(keys)["value"]
    if not stats.count().eq(50).all():
        raise ValueError("Expected all 50 draws in every group")
    return stats.agg(
        mean="mean", q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75)
    ).reset_index()


def financial_series(ledger):
    """Use annual counts for annual costs and the initial cohort for cumulative losses."""
    initial_counts = COHORT
    base = ledger.loc[ledger["scenario"] == "baseline"].copy()
    denominator = base["households"]
    annual_columns = {
        "Premium per household": base["premium"] / denominator,
        "OOP cost per household": base["oop"] / denominator,
        "Payout per household": base["payout"] / denominator,
        "OOP rate": base["oop"].div(base["gul"].where(base["gul"] > 0)).fillna(0),
        "Payout rate": base["payout"].div(base["gul"].where(base["gul"] > 0)).fillna(0),
        "Premium plus OOP per household": (base["premium"] + base["oop"]) / denominator,
    }
    annual = base[["run_id", "group", "year"]].assign(**annual_columns)
    annual["group"] = annual["group"].replace({"owner": "homeowner"})
    annual_long = annual.melt(id_vars=["run_id", "group", "year"], var_name="metric")

    cum = ledger.sort_values(["run_id", "scenario", "group", "year"]).copy()
    cum["actual"] = cum["gul"] - cum["payout"]
    cum[["gul", "actual"]] = (
        cum.groupby(["run_id", "scenario", "group"])[["gul", "actual"]]
        .cumsum()
        .div(
            cum["group"].map(initial_counts),
            axis=0,
        )
    )
    cum["scenario"] = cum["scenario"].map({"baseline": "adaptation", "worst": "no_adaptation"})
    cum_long = cum.melt(
        id_vars=["scenario", "group", "year", "run_id"], value_vars=["gul", "actual"], var_name="metric"
    )

    return (
        summarize(cum_long, ["scenario", "group", "metric", "year"]),
        summarize(annual_long, ["group", "metric", "year"]),
    )


def render(ledger, output):
    """Render the six-panel household loss, premium and payout figure."""
    import pymupdf as pdf
    from matplotlib.ticker import MultipleLocator

    cumulative, annual = financial_series(ledger)
    fonts_dir = Path(os.environ["WINDIR"]) / "Fonts"
    fonts = tuple((fonts_dir / name).read_bytes() for name in ("times.ttf", "timesbd.ttf"))
    with mpl.rc_context(STYLE):
        top_figure = cumulative_figure(cumulative)
        for ax, group in zip(top_figure.axes, COHORT, strict=True):
            endpoint = cumulative.loc[cumulative.group.eq(group) & cumulative.year.eq(YEARS[-1])]
            labels = sorted(
                (t for t in ax.texts if t.get_text().startswith("$")), key=lambda t: t.get_position()[1]
            )
            limit = float(endpoint[["q75", "mean"]].max().max()) * 1.20
            ax.set_ylim(0, limit)
            ax.set_xlim(-0.7, len(YEARS) + 1.0)
            ax.yaxis.set_major_locator(MultipleLocator(1000) if group == "renter" else MaxNLocator(nbins=5))
            last = 0
            for label, y in zip(labels, sorted(endpoint["mean"]), strict=True):
                last = max(y, last + limit * 0.052)
                label.set_text(f"${y / 1000:.1f}K")
                label.set_position((label.get_position()[0], last))

    def dollars(value, _):
        if value >= 1000:
            label = f"{value / 1000:.1f}".rstrip("0").rstrip(".")
            return f"${label}K"
        return f"${value:,.0f}"

    def finance_whiskers(ax, center, low, high, **style):
        if ax.get_ylabel() == "Average per HH ($)":
            group = ("homeowner", "renter")[ax.figure.axes.index(ax)]
            total = annual.loc[annual.group.eq(group) & annual.metric.eq("Premium plus OOP per household")]
            # Bars stack component means. Whiskers summarize the paired total.
            center = total.sort_values("year")["mean"].to_numpy()
        whiskers(ax, center, low, high, **style)

    with mpl.rc_context(FINANCE_STYLE):
        bottom_figure = finance_figure(annual, finance_whiskers)
        for j, group in enumerate(("homeowner", "renter")):
            for row, metric in enumerate(("Premium plus OOP per household", "Payout per household")):
                ax = bottom_figure.axes[row * 2 + j]
                block = annual.loc[annual.group.eq(group)]
                hi = block.loc[block.metric.eq(metric), ["q75", "mean"]].max().max()
                if row == 0:
                    stack = block.loc[block.metric.isin(("Premium per household", "OOP cost per household"))]
                    hi = max(hi, stack.groupby("year")["mean"].sum().max())
                ax.set_ylim(0, hi * 1.18)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                ax.yaxis.set_major_formatter(FuncFormatter(dollars))

    with in_memory_vector(pdf, top_figure, bbox_inches="tight") as top:
        retitle(
            pdf, top[0], fonts, {"Cumulative loss per initial HH ($)": "Cumulative loss per household ($)"}
        )
        with in_memory_vector(pdf, bottom_figure) as bottom:
            retitle(
                pdf,
                bottom[0],
                fonts,
                {
                    "Average per HH ($)": "Average per household ($)",
                    "Average payout per HH ($)": "Average payout per household ($)",
                },
                {"Premium", "OOP cost", "OOP rate", "Payout", "Payout rate"},
            )
            (output / "Figure_06.png").write_bytes(render_sq1(pdf, top, bottom, fonts[1]))

    cumulative.to_csv(output / "Figure_06_Cumulative_Mean_IQR.csv", index=False)
    annual.to_csv(output / "Figure_06_Annual_Mean_IQR.csv", index=False)
