"""Dollar and income-normalized annual exceedance curves."""

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
from matplotlib.lines import Line2D

YEARS = range(2012, 2024)
DRAWS = range(1, 51)
STYLE = {
    "GUL": ("#146554", "-", "GUL"),
    "Actual loss": ("#6B4A85", (0, (4, 2.2)), "Actual loss"),
}

GROUPS = {"owner": "Homeowners", "renter": "Renters"}


def render_dollars(panel, path):
    """Plot mean ranked losses and interquartile bands in dollars."""
    options = {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
    with mpl.rc_context(options):
        fig = Figure(figsize=(7, 3.25), facecolor="white")
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=0.104, right=0.974, bottom=0.211, top=0.87, wspace=0.28)
        for letter, ax, (group, name) in zip("ab", fig.subplots(1, 2), GROUPS.items(), strict=True):
            subset = panel.loc[panel.group.eq(group)]
            endpoints = {}
            for metric, (color, linestyle, legend_label) in STYLE.items():
                row = subset.loc[subset.metric.eq(metric)]
                values = row.loss_per_household_usd / 1000
                ax.plot(row.aep, values, color=color, linestyle=linestyle, lw=1.8, label=legend_label)
                if "q25" in row:
                    ax.fill_between(
                        row.aep, row.q25 / 1000, row.q75 / 1000, color=color, alpha=0.17, linewidth=0
                    )
                value = values.iloc[-1]
                endpoints[metric] = value
                label = f"${value:.2f}K"
                ax.plot(0, value, color=color, marker="o", ms=3)
                ax.annotate(
                    label,
                    (0, value),
                    (10, 0),
                    textcoords="offset points",
                    color=color,
                    va="center",
                    fontsize=8.5,
                )
            gross, actual = endpoints["GUL"], endpoints["Actual loss"]
            difference = gross - actual
            low, high = actual, gross
            ax.vlines(-0.024, low, high, lw=0.8, color="#4B5258")
            ax.hlines([low, high], -0.035, -0.013, lw=0.8, color="#4B5258")
            ax.annotate(
                f"Protection margin  {difference / gross:.2%}\nDifference  ${difference:.2f}K per household",
                xy=(-0.024, (low + high) / 2),
                xytext=(0.053, 0.71),
                textcoords="axes fraction",
                ha="left",
                va="center",
                fontsize=8.5,
                color="#292E32",
                linespacing=1.45,
                bbox={
                    "boxstyle": "square,pad=.38",
                    "facecolor": "white",
                    "edgecolor": "#747B80",
                    "linewidth": 0.7,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "relpos": (1, 0.5),
                    "color": "#747B80",
                    "linewidth": 0.65,
                    "shrinkA": 2,
                    "shrinkB": 0,
                },
            )
            ax.legend(
                ncol=2,
                loc="upper left",
                bbox_to_anchor=(0.028, 0.97),
                frameon=False,
                fontsize=8.5,
                handlelength=2,
                columnspacing=1.0,
                borderaxespad=0.25,
            )
            maximum = max(gross, subset.q75.max() / 1000) if "q75" in subset else gross
            ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, maximum * 1.08)
            ax.set(xlim=(1.02, -0.23), ylim=(0, ticks[-1]), yticks=ticks, xticks=[1, 0.8, 0.6, 0.4, 0.2, 0])
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.grid(axis="y", color="#DDE1E4", lw=0.55)
            ax.tick_params(length=3, width=0.6)
            ax.set_title(f"({letter}) {name}", loc="left", fontweight="bold", fontsize=11, pad=7)
        fig.supylabel("Annual loss per household (KUSD)", x=0.018, fontsize=10)
        fig.supxlabel(
            (
                "Empirical annual exceedance probability"
                if "q25" in panel
                else "Aggregate exceedance probability"
            ),
            x=0.539,
            y=0.071,
            fontsize=10,
        )
        fig.savefig(path, dpi=600)


TENURE = {"owner": ("Homeowners", "-"), "renter": ("Renters", (0, (4, 2.2)))}


def render_income(data, path):
    """Normalize ranked losses by tenure-specific median income."""
    options = {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
    with mpl.rc_context(options):
        fig = Figure(figsize=(7, 4.1), facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.subplots_adjust(left=0.152, right=0.965, bottom=0.155, top=0.946)
        endpoints = {}
        for group, (_, linestyle) in TENURE.items():
            endpoints[group] = {}
            for metric, (color, _, _) in STYLE.items():
                selected = data.loc[data.group.eq(group) & data.metric.eq(metric)].sort_values(
                    "aep", ascending=False
                )
                loss = selected.loss_pct_of_median_income
                sample_count = len(YEARS) if "q25" in selected else len(DRAWS) * len(YEARS)
                assert len(loss) == sample_count and loss.is_monotonic_increasing
                ax.plot(selected.aep, loss, color=color, linestyle=linestyle, lw=1.9)
                if "q25" in selected:
                    ax.fill_between(
                        selected.aep, selected.q25, selected.q75, color=color, alpha=0.17, linewidth=0
                    )
                ax.plot(0, loss.iloc[-1], color=color, marker="o", ms=2.6, zorder=4)
                endpoints[group][metric] = loss.iloc[-1]

        bracket_x = -0.021
        for group, pos in (("owner", (0.49, 0.76)), ("renter", (0.43, 0.30))):
            name = TENURE[group][0]
            gross, actual = endpoints[group]["GUL"], endpoints[group]["Actual loss"]
            ax.vlines(bracket_x, actual, gross, lw=0.8, color="#4B5258")
            ax.hlines([actual, gross], bracket_x - 0.011, bracket_x + 0.011, lw=0.8, color="#4B5258")
            ax.annotate(
                f"{name}\nGUL {gross:.2f}%    Actual loss {actual:.2f}%\nProtection margin {gross - actual:.2f} pp",
                xy=(bracket_x, (gross + actual) / 2),
                xytext=pos,
                textcoords="axes fraction",
                ha="left",
                va="center",
                fontsize=8.5,
                color="#292E32",
                linespacing=1.32,
                bbox={
                    "boxstyle": "square,pad=.39",
                    "facecolor": "white",
                    "edgecolor": "#747B80",
                    "linewidth": 0.7,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "relpos": (1, 0.5),
                    "color": "#747B80",
                    "linewidth": 0.65,
                    "shrinkA": 2,
                    "shrinkB": 0,
                },
            )

        maximum = data.loss_pct_of_median_income.max()
        if "q75" in data:
            maximum = max(maximum, data.q75.max())
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, maximum * 1.1)
        ax.set(
            xlim=(1.015, -0.052),
            ylim=(0, ticks[-1]),
            yticks=ticks,
            xticks=[1, 0.8, 0.6, 0.4, 0.2, 0],
            xlabel=(
                "Empirical annual exceedance probability"
                if "q25" in data
                else "Aggregate exceedance probability"
            ),
            ylabel="Annual loss (% of median household income)",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=None))
        ax.grid(axis="y", color="#DDE1E4", lw=0.55)
        ax.tick_params(length=3, width=0.6)
        handles = [
            Line2D([], [], color=color, lw=1.8, label=metric) for metric, (color, _, _) in STYLE.items()
        ]
        handles += [
            Line2D([], [], color="#303030", lw=1.8, linestyle=style, label=name)
            for name, style in TENURE.values()
        ]
        ax.legend(
            handles=handles,
            ncol=2,
            loc="upper left",
            bbox_to_anchor=(0.022, 0.98),
            frameon=False,
            fontsize=9,
            borderaxespad=0.25,
            handlelength=2.5,
        )
        fig.savefig(path, dpi=600)
