"""Median adoption rates and their interquartile ranges by flood zone."""

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

YEARS = list(range(2012, 2024))

DRAWS = range(1, 51)

IDA = 2021

COLORS = {1: "#0072B2", 0: "#B54B24"}

LINESTYLES = {1: "-", 0: (0, (3.4, 1.9))}

MARKERS = {1: "o", 0: "s"}

IDA_COLOR = "#E8EBED"

PANELS = (
    ("(a) Homeowner FI take-up", "insurance", ("owner",), (0, 10, 20, 30, 40, 50), 55),
    ("(b) Renter FI take-up", "insurance", ("renter",), (0, 5, 10, 15, 20), 20),
    ("(c) First-time elevation", "first_elevation", ("owner",), (0, 1, 2, 3, 4), 4),
    ("(d) Homeowner buyouts", "buyout", ("owner",), (0, 1, 2, 3), 3),
    ("(e) Relocation", "relocation", ("renter",), (0, 4, 8, 12, 16), 17),
)


@plt.rc_context()
def draw(stats, destination, source_hash, relocation_hash=None, *, center="median", ensemble_size=None):
    """Keep panel styles local so later maps retain all legend borders."""
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#555F68",
            "text.color": "#242B31",
            "axes.labelcolor": "#242B31",
            "xtick.color": "#343C44",
            "ytick.color": "#343C44",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )
    fig = plt.figure(figsize=(7.22, 4.11), facecolor="white")
    rows = fig.add_gridspec(2, 1, left=0.10, right=0.982, top=0.929, bottom=0.141, hspace=0.34)
    top = rows[0].subgridspec(1, 2, wspace=0.14)
    bottom = rows[1].subgridspec(1, 3, wspace=0.32)
    axes = [fig.add_subplot(top[0, i]) for i in range(2)]
    for ax in axes:
        pos = ax.get_position()
        ax.set_position([pos.x0 + 0.035 * pos.width, pos.y0, 0.93 * pos.width, pos.height])
    axes.extend(fig.add_subplot(bottom[0, i]) for i in range(3))
    final_cells = 0
    for i, (ax, (title, action, tenures, ticks, max_rate)) in enumerate(zip(axes, PANELS, strict=True)):
        if center == "mean" or ensemble_size == 50:
            panel = stats.xs(action, level="action")
            if action == "insurance":
                panel = panel.loc[[tenures[0]]]
            step = ticks[1] - ticks[0]
            peak = panel[[center, "q75"]].max().max()
            if peak >= max_rate:
                max_rate = step * int(np.ceil((peak + step * 0.075) / step))
                ticks = tuple(range(0, max_rate + 1, step))
        ax.set_title(
            title, loc="left", fontsize=11.1, fontweight="bold", pad=5.7
        )  # intentional-title: panel label only
        ax.set(xlim=(2011.67, 2023.34), ylim=(0, max_rate), yticks=ticks)
        ax.set_xticks(YEARS[::2] if i < 2 else (2012, 2016, 2020, 2023))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(length=2.8, width=0.6, pad=3.0)
        ax.yaxis.grid(True, color="#DBE0E3", linewidth=0.55)
        ax.axvspan(IDA - 0.32, IDA + 0.32, facecolor=IDA_COLOR, linewidth=0, zorder=0.5)
        for group in tenures:
            for zone, color in COLORS.items():
                years = stats.xs((group, action, zone), level=("group", "action", "inside_SFHA")).loc[YEARS]
                lower, line, upper = (years[key].to_numpy() for key in ("q25", center, "q75"))
                assert (lower <= upper).all() and lower.min() >= 0 and upper.max() <= max_rate
                assert line.min() >= 0 and line.max() <= max_rate
                final_cells += len(line)
                ax.fill_between(YEARS, lower, upper, color=color, alpha=0.12, linewidth=0, zorder=1.8)
                ax.plot(
                    YEARS,
                    line,
                    color=color,
                    linestyle=LINESTYLES[zone],
                    linewidth=1.55,
                    marker=MARKERS[zone],
                    markersize=3.1,
                    markeredgewidth=0.25,
                    markeredgecolor="white",
                    zorder=3,
                )
    assert final_cells == len(stats) == 120
    fig.supylabel("Annual rate", x=0.017, y=0.540, fontsize=10.6)
    fig.supxlabel("Year", x=0.545, y=0.043, fontsize=10.6)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[1],
            linestyle=LINESTYLES[1],
            marker=MARKERS[1],
            markersize=3.5,
            linewidth=1.6,
            label="Inside SFHA",
        ),
        Line2D(
            [],
            [],
            color=COLORS[0],
            linestyle=LINESTYLES[0],
            marker=MARKERS[0],
            markersize=3.5,
            linewidth=1.6,
            label="Outside SFHA",
        ),
    ]
    legend = axes[1].legend(
        handles=handles,
        loc="upper left",
        frameon=False,  # intentional-legend: author requested inside panel (b)
        ncol=2,
        fontsize=9.1,
        handlelength=1.85,
        handletextpad=0.42,
        borderaxespad=0.45,
        columnspacing=0.90,
    )
    fig.canvas.draw()
    legend_bottom = axes[1].transData.inverted().transform(legend.get_window_extent().p0)[1]
    renter_max = stats.xs(("renter", "insurance"), level=("group", "action"))[[center, "q75"]].max().max()
    assert legend_bottom > renter_max, (legend_bottom, renter_max)
    print(f"Legend checked against panel (b) IQR: {legend_bottom:.2f}% above {renter_max:.2f}%.")
    source = (
        "Reference behavior rules; no additional elevation eligibility checks; 50 runs. "
        "Lines show arithmetic means."
        if center == "mean"
        else (
            f"{ensemble_size} matched reference runs. Lines show annual medians."
            if ensemble_size
            else f"Draws {DRAWS}. Lines show draw medians."
        )
    )
    extra = f"Relocation audit input SHA-256 {relocation_hash}." if relocation_hash else ""
    fig.savefig(
        destination,
        dpi=600,
        metadata={
            "Title": "Annual household adaptation by SFHA",
            "Description": f"{source} 2012–2023; input SHA-256 {source_hash}. "
            "Colored bands span the 25th to 75th percentiles across draws. "
            "Panels (a)–(d) use current pre-decision SFHA. Panel (e) uses SFHA at the initial residence. "
            "Panels (a)–(b) divide FI selections by all active households. "
            "Panels (c)–(e) divide action counts by active households that did not select FI that year. "
            f"{extra}",
        },
    )
    plt.close(fig)
    print(f"Rendered {final_cells} annual {center} values and matching interquartile bands.")
