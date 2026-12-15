"""Local FI buyers by their own 2020 decision. Display sites use the original count screen."""

import json

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from utils.fixed_point_outputs import file_sha256

TYPEFACE = "Times New Roman"

W = 7.22 * 72

H = 4.24 * 72

INK = "#242B31"

TEXT = "#343C44"

RUST = "#B54B24"

PANEL = 11.1

LABEL = 10.6

KEY = 9.1

DPI = 600
YEARS = range(2020, 2024)
COORDS = ["longitude", "latitude"]
FLOOD = "#a6d6e8"
RIVER = "#407f9d"


@plt.rc_context()
def draw_sites(root, out, stem, tracts, river, contrast, locs, allchecks):
    """Map annual 1-km purchase counts, split by 2020 insurance decisions."""
    from shapely.geometry import box

    cells = contrast.rename(columns={"shown": "high", "total": "mean_households"}).copy()
    metadata = json.loads(
        (root / "03_flood_depth/coverage_map_20261129/coverage_map_provenance.json").read_text()
    )
    xmin, ymin, xmax, ymax = tracts.total_bounds
    bounds = (xmin - 550, ymin - 450, xmax + 550, ymax + 500)
    frame = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=tracts.crs)
    mainstem = gpd.clip(river, frame)

    plt.rcParams.update(
        {
            "font.family": TYPEFACE,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(W / 72, H / 72))
    fig.subplots_adjust(left=0.054, right=0.991, top=0.922, bottom=0.171, wspace=0.02, hspace=0.079)
    # Filter on total counts just as in the earlier map. Only the color split changes.
    data = contrast.copy()
    keys = ["year", "group", "east", "north"]
    pair = data.set_index(keys, verify_integrity=True).reindex(pd.MultiIndex.from_frame(cells[keys]))
    assert len(pair) == len(data) == len(cells)
    assert pair.shown.to_list() == cells.high.to_list()
    np.testing.assert_allclose(pair.bought_2020 + pair.did_not_buy_2020, cells.mean_households, atol=1e-8)
    assert pair.loc[2020].did_not_buy_2020.eq(0).all()
    assert (pair[["bought_2020", "did_not_buy_2020"]] >= 0).all().all()
    cells["blue_share"] = (pair.bought_2020 / pair.total).to_numpy()
    original, added = "#124E78", "#D55C19"
    from matplotlib.patches import Wedge, Circle
    from matplotlib import patheffects

    symbol_area = 9.0
    mark_count = 0
    n_shown = 0
    sizes_by_group = {"owner": symbol_area, "renter": 10.6}

    # Draw one split circle per area. Area, not radius, is proportional to mean purchases.
    def draw_buyers(ax, high, group, year):
        nonlocal mark_count, n_shown
        ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[1], bounds[3]), aspect="equal")
        ax.apply_aspect()
        pixels = ax.transData.transform([[0.0, 0.0], [1000.0, 0.0]])
        m_per_pt = 1000.0 * fig.dpi / 72 / (pixels[1, 0] - pixels[0, 0])
        radii = (
            0.5
            * np.sqrt(sizes_by_group[group] * high.mean_households.to_numpy() / high.threshold.to_numpy())
            * m_per_pt
        )
        coords = high[["x", "y"]].to_numpy()
        distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        assert (distances > radii[:, None] + radii[None, :]).all(), (group, year)
        for c in high.sort_values("mean_households", ascending=False).itertuples():
            x, y = c.x, c.y
            radius_pt = 0.5 * np.sqrt(sizes_by_group[group] * c.mean_households / c.threshold)
            r = m_per_pt * radius_pt
            frac = c.blue_share
            assert -1e-9 <= frac <= 1.000000001
            ax.add_patch(Circle((x, y), r, fc=original if frac >= 1 - 1e-10 else added, ec="none", zorder=4))
            if 1e-10 < frac < 1 - 1e-10:
                ax.add_patch(Wedge((x, y), r, 90, 90 + 360.0 * frac, fc=original, ec="none", zorder=4))
            ax.add_patch(Circle((x, y), r, fill=False, ec="white", lw=0.27, zorder=4))
            n_shown += 1
            if group == "renter" and year == 2021 and c.east == 561 and c.north == 4526:
                label = ax.annotate(
                    "A",
                    xy=(x, y),
                    xytext=(-13, -12),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=10.3,
                    fontweight="bold",
                    color="#1B303E",
                    arrowprops=dict(
                        arrowstyle="-", lw=0.78, shrinkA=0.9, shrinkB=radius_pt + 0.4, color="#1B303E"
                    ),
                    zorder=6,
                )
                label.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground="white")])
                mark_count += 1

    for j, year in enumerate(YEARS):
        wet = annual_flood(root, frame, locs, year, metadata, allchecks)
        assert not wet.empty
        annual = cells[cells.year.eq(year)]
        squares = gpd.GeoSeries(
            [box(x - 500, y - 500, x + 500, y + 500) for x, y in zip(annual.x, annual.y)],
            crs=tracts.crs,
            index=annual.index,
        )
        cells.loc[annual.index, "intersects_above_ffe"] = squares.intersects(wet.geometry.union_all())
        for i, (group, label) in enumerate([("owner", "Homeowners"), ("renter", "Renters")]):
            ax = axes[i, j]
            ax.set_axis_off()
            wet.plot(ax=ax, color=FLOOD, edgecolor="none", antialiased=False, zorder=1)
            tracts.boundary.plot(ax=ax, color="#929FA7", linewidth=0.33, zorder=2)
            mainstem.plot(ax=ax, color=RIVER, linewidth=0.88, zorder=3)
            high = annual[annual.group.eq(group) & annual.high]
            draw_buyers(ax, high, group, year)
            if i == 0:
                ax.set_title(str(year), fontsize=PANEL, weight="bold", pad=3)
            if j == 0:
                ax.text(
                    -0.092,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    size=LABEL,
                    weight="bold",
                )
            ax.text(
                -0.031,
                1.02,
                "(" + chr(97 + 4 * i + j) + ")",
                transform=ax.transAxes,
                ha="left",
                va="top",
                size=PANEL,
                weight="bold",
            )
    assert mark_count == int(
        any(
            (cells.group == "renter")
            & (cells.year == 2021)
            & (cells.east == 561)
            & (cells.north == 4526)
            & cells.high
        )
    ) and n_shown == int(cells.high.sum())
    # One shared key, with a single orientation symbol and a map-calibrated scale.
    fig.canvas.draw()
    assert tracts.crs.axis_info[0].unit_name == "metre"
    bar_lengths = []
    for ax in axes.flat:
        start, end = ax.transData.transform([(xmin, ymin), (xmin + 6000, ymin)])
        bar_lengths.append((end[0] - start[0]) * 72 / fig.dpi)
    np.testing.assert_allclose(bar_lengths, bar_lengths[0], atol=1e-6)
    key_width, key_height = 495, 41
    key = fig.add_axes([(W - key_width) / (2 * W), 3.4 / H, key_width / W, key_height / H])
    key.set(xlim=(0, key_width), ylim=(0, key_height), xticks=[], yticks=[])
    key.set_facecolor("white")
    for spine in key.spines.values():
        spine.set_color("#586571")
        spine.set_linewidth(0.62)
    key.vlines([235, 403], 5, 36, color="#9aa8b2", lw=0.50)

    def label(x, y, s, bold=False, align="left", size=KEY):
        key.text(x, y, s, fontsize=size, ha=align, va="center", weight="bold" if bold else "normal")

    upper, lower = 29.4, 11.6
    label(8, 33.2, "FI buyers this year", True)
    for y, color, title in [(20.6, original, "2020 FI buyers"), (8.1, added, "New FI buyers since 2020")]:
        key.scatter(11, y, s=24, c=color, lw=0)
        label(18, y, title)
    key.add_patch(Rectangle((126, upper - 3.2), 11, 6.4, facecolor=FLOOD, edgecolor="none"))
    label(142, upper, "Depth > initial FFE")
    key.plot([126, 137], [lower, lower], color=RIVER, lw=1.55)
    label(142, lower, "Mainstream")
    scales = [
        ("owner", "Homeowners", upper, [(301, 50), (332, 100), (367, 150)]),
        ("renter", "Renters", lower, [(301, 3), (332, 9)]),
    ]
    for group, name, y, marks in scales:
        label(243, y, name, bold=True)
        threshold = cells.loc[cells.group.eq(group), "threshold"].iloc[0]
        for x, value in marks:
            key.scatter(x, y, s=sizes_by_group[group] * value / threshold, fc="white", ec=TEXT, lw=0.55)
            label(x + 6.6, y, str(value))
    # Project geographic north at the center of the study area.
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    lon, lat = Transformer.from_crs(tracts.crs, 4326, always_xy=True).transform(cx, cy)
    nx, ny = Transformer.from_crs(4326, tracts.crs, always_xy=True).transform(lon, lat + 0.01)
    n = np.array([nx - cx, ny - cy])
    n /= np.linalg.norm(n)
    across = np.array([n[1], -n[0]])
    center = np.array([419.0, 16.5])
    tip, notch = center + 10.9 * n, center - 5.2 * n
    for sign, fill in [(-1, INK), (1, "white")]:
        foot = center - 10.3 * n + sign * 5.65 * across
        key.fill(*np.array([tip, foot, notch]).T, fc=fill, ec=INK, lw=0.75, joinstyle="miter")
    label(center[0], 33.1, "N", True, "center", 9.7)
    x0, y0 = 434, 12.4
    step = bar_lengths[0] / 3
    assert step > 8 and x0 + step * 3 + 15 < key_width
    for i in range(3):
        key.add_patch(
            Rectangle((x0 + step * i, y0), step, 4.1, fc=INK if i % 2 == 0 else "white", ec=INK, lw=0.65)
        )
    for i in range(4):
        label(x0 + step * i, 23.4, str(i * 2), align="center", size=8.6)
    label(x0 + 3 * step + 4.2, 23.4, "km", size=8.6)
    print("Map scale in points for 6 km:", bar_lengths, "north unit vector", n)
    fig.canvas.draw()
    assert all(key.bbox.contains(*t.get_window_extent().get_points()[i]) for t in key.texts for i in (0, 1))
    assert key.get_position().y1 < min(ax.get_position().y0 for ax in axes[1, :])
    fig.savefig(out / (stem + ".png"), dpi=DPI, facecolor="white")
    plt.close(fig)
    high = cells[cells.high]
    print(
        "High-count cells intersecting water above the baseline FFE:",
        high.groupby(["year", "group"]).intersects_above_ffe.sum().to_dict(),
    )


def annual_flood(root, tracts, locs, year, metadata, allchecks):
    """Validate the grid against sampled depths and delineate occupied cells above initial FFE."""
    archive = next(item for item in metadata["annual_grids"] if item["year"] == year)
    path = root / "03_flood_depth" / "prb_grids" / archive["file"]
    if file_sha256(path) != archive["sha256"]:
        raise ValueError(f"Unexpected grid for {year}")
    with rasterio.open(path) as src:
        crs = src.crs or metadata["grid_crs_as_archived"]
        depth = src.read(1, masked=True)
        valid = ~np.ma.getmaskarray(depth) & np.isfinite(depth.data)
        if valid.sum() != archive["valid_cells"]:
            raise ValueError(f"Unexpected valid grid cells in {year}")
        xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = xy.transform(locs.longitude.to_numpy(), locs.latitude.to_numpy())
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        if not valid[rows, cols].all():
            raise ValueError(f"Missing depth at an occupied cell in {year}")
        dgrid = depth.data[rows, cols].astype(float)
        value = locs[f"depth_m_{year}"].to_numpy()
        np.testing.assert_allclose(value, dgrid, atol=1e-7, rtol=1e-7)
        hit = value > locs.floor_m.to_numpy()
        mask = np.zeros(valid.shape, dtype=np.uint8)
        mask[rows[hit], cols[hit]] = 1
        bounds = [shape(g) for g, v in shapes(mask, mask=mask.astype(bool), transform=src.transform)]
        allchecks[year] = {
            "raster": archive["sha256"],
            "checked": len(value),
            "above_initial_floor": int(hit.sum()),
            "wet_occupied_cells": int(mask.sum()),
            "cells_occupied": np.unique(rows * src.width + cols).size,
            "cell_resolution": list(src.res),
        }
        print(year, allchecks[year])
    return gpd.GeoDataFrame(geometry=gpd.GeoSeries(bounds, crs=crs).make_valid()).to_crs(tracts.crs)
