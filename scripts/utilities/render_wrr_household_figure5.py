"""Render the primary 12-tract household-point Figure 5 from the annual NFIP table."""
import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


ANNUAL = Path(__file__).resolve().parents[2] / "data/figures/household_point/nfip_annual.csv"
YEARS = range(2011, 2024)
PANELS = (
    ("payout_total_usd", "(a) Total payout", "Million USD", 1e6, 190, 50),
    ("claims", "(b) Paid claims", "Count", 1, 4000, 1000),
    ("policyholders", "(c) Policies in force", "Count", 1, 4750, 1000),
)
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.linewidth": .72, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "grid.color": "#D3D9DD", "grid.linewidth": .62,
    "savefig.facecolor": "white",
}


def render(annual: Path, output: Path) -> None:
    """Draw the six annual series in the primary domain using the manuscript scales."""
    table = pd.read_csv(annual).set_index(["tracts", "year"], verify_integrity=True)
    panel = table.loc[12].sort_index()
    if list(panel.index) != list(YEARS):
        raise ValueError("Figure 5 requires the 12-tract series for every year from 2011 to 2023")
    with mpl.rc_context():
        # Other simulation plots set global fonts and tick styles in the same process.
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        fig = Figure(figsize=(12, 5.3))
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(2, 2, width_ratios=[1.42, 1], hspace=.38, wspace=.28,
                               left=.086, right=.978, bottom=.125, top=.851)
        axes = [fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
        for i, ((metric, title, unit, divisor, cap, step), ax) in enumerate(zip(PANELS, axes, strict=True)):
            modeled = panel["modeled_" + metric] / divisor
            observed = panel["observed_" + metric] / divisor
            for values in (modeled, observed):
                if not values.between(0, cap, inclusive="left").all():
                    raise ValueError(f"Missing or out-of-range values on the {metric} axis")
            ax.plot(YEARS, modeled, "-", color="#0072B2", marker="o", ms=4.5, lw=1.65,
                    label="Simulated", zorder=3)
            ax.plot(YEARS, observed, "--", color="#0072B2", marker="s", ms=4.3, lw=1.4,
                    mfc="white", mew=1.08, label="OpenFEMA", zorder=4, clip_on=False)
            ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=9)
            ax.set_ylabel(unit, labelpad=6)
            ax.set_xlim(2010.6, 2023.45)
            ax.set_ylim(0, cap)
            ax.set_yticks(np.arange(0, cap + 1, step))
            ax.set_xticks(YEARS[::2])
            if i == 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Year", labelpad=5)
            ax.grid(True, axis="y", linestyle="--")
            ax.tick_params(length=3.1, width=.65, color="#545D63", pad=3.3)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="upper center",
                   bbox_to_anchor=(.52, .985), frameon=False, fontsize=11, handlelength=2.25)
        fig.canvas.draw()
        with output.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual", type=Path, default=ANNUAL,
                        help="Annual table from the matched reviewer replay (default: bundled aggregate)")
    parser.add_argument("--output", type=Path, required=True, help="New PNG in an existing directory")
    args = parser.parse_args()
    render(args.annual, args.output)
