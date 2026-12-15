"""Rebuild study figures from the verified full ensemble in a new local directory."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.utilities.verify_wrr_nsi import reporting_tables, verify
from scripts.utilities.run_wrr_nsi import ROOT, inputs
from utils.fixed_point_outputs import file_sha256

INCOME = {"owner": 148097, "renter": 63699}
DRAWS = list(range(1, 51))
# Decoded RGB bytes of the archived study images, independent of PNG metadata.
REFERENCE_RGB = {
    "Figure_06.png": "ac91081c7959f1dc0485ad7d460e19d119bcde0a6d1b53e50cbecbcac81db743",
    "Figure_07.png": "49cc74a72b6ed454fbdb6a23a4bc8cdaeadab9d27bd58fc72d4c02ed02872df8",
    "Figure_08.png": "db1281c4b9b37ced9e1c202d98aff5c156d14106a345f7b5e45339a1b5cc7a19",
    "Figure_09.png": "f179976a7b11e1b6bd541720ca77c3e0498daa9a44828ff9e8c5a543b7718409",
    "Figure_10.png": "b89aa82bec24a1d83ba04fd672ede5fb819f11101b09d4916fe710a9c236babc",
}
GEOGRAPHY = {
    "01_location_and_occupancy/study_tracts_svi.gpkg": "07ac664f8c171459e8625fd12a0b065c3f7aad6ecf4ad907c2f5d2d9e808d3b1",
    "03_flood_depth/coverage_map_20261129/major_rivers_nhd.geojson": "584495e6ef3da5b5a3812caa14b335782565ac8d103f7345a301b5dd6fc4a555",
    "03_flood_depth/coverage_map_20261129/coverage_map_provenance.json": "7ea4467e330b929b07bd37bf78e9f8d99a22360a45db55530afa3047d5148921",
}
COMPARISON = "81e6515cfec694344ab83be20f4523dc78668781e7b3c3092064f07e91525aa4"


def ranked_losses(annual):
    """Rank 12 annual amounts within each draw before averaging equal ranks."""
    base = annual.loc[annual.scenario.eq("baseline")].set_index(["group", "paired_draw", "year"])
    dollars = "loss_per_household_usd"
    share = "loss_pct_of_median_income"
    per_household = base[["gul", "actual_loss"]].div(base.households, axis=0)
    per_household.columns = ["GUL", "Actual loss"]
    frame = per_household.reset_index().melt(
        id_vars=["group", "paired_draw", "year"], var_name="metric", value_name=dollars
    )
    frame = frame.sort_values(["group", "metric", "paired_draw", dollars, "year"], kind="stable")
    ranked = frame.groupby(["group", "metric", "paired_draw"])
    if not ranked.size().eq(12).all() or not np.isfinite(frame[dollars]).all():
        raise ValueError("Expected twelve finite annual losses per draw and group")
    frame["aep"] = (11 - ranked.cumcount()) / 12
    groups = frame.groupby(["group", "metric", "aep"])[dollars]
    stats = (
        groups.agg(
            loss_per_household_usd="mean", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)
        )
        .reset_index()
        .sort_values(["group", "metric", "aep"], ascending=[True, True, False])
    )
    income = stats.rename(columns={dollars: share})
    income["median_income_usd"] = income.group.map(INCOME)
    for col in (share, "q25", "q75"):
        income[col] *= 100 / income.median_income_usd
    return stats, income


def comparison(annual, reference, out):
    """Compare total adjusted expected payouts with the two external reference lines."""
    import matplotlib.pyplot as plt

    if file_sha256(reference) != COMPARISON:
        raise ValueError("Unexpected payout comparison source")
    frame = pd.read_csv(reference).set_index("year")
    current = annual.loc[annual.scenario.eq("baseline")]
    frame["adjusted_usd"] = current.groupby(["year", "paired_draw"]).payout.sum().groupby("year").mean()
    frame.to_csv(out / "payout_comparison_usd.csv")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for field, label, color, symbol in zip(
        frame,
        ("Model (unadjusted)", "OpenFEMA", "Model (adjusted)"),
        ("#91989d", "#25384b", "#00786a"),
        ("s", "o", "^"),
        strict=True,
    ):
        ax.plot(frame.index, frame[field] / 1e6, label=label, color=color, marker=symbol)
    ax.set(xticks=frame.index, ylabel="Annual payouts (million USD)", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out / "payout_comparison.png", dpi=300)
    plt.close(fig)


def buyer_cells(sites, locations):
    """Average purchase counts over 50 draws, including zero counts in absent draws."""
    from pyproj import Transformer

    lookup = locations[["exposure_point_id", "longitude", "latitude"]].drop_duplicates().copy()
    x, y = Transformer.from_crs(4326, 32618, always_xy=True).transform(
        lookup.longitude.to_numpy(), lookup.latitude.to_numpy()
    )
    lookup["east"] = np.floor(x / 1000).astype(int)
    lookup["north"] = np.floor(y / 1000).astype(int)
    points = sites.merge(lookup, on="exposure_point_id", how="left", validate="many_to_one")
    if points.east.isna().any():
        raise ValueError("Buyer has no verified residential location")
    keys = ["year", "group", "east", "north"]
    frame = points.groupby(keys + ["fi20"]).n.sum().unstack("fi20", fill_value=0).rename(
        columns={1: "bought_2020", 0: "did_not_buy_2020"}
    ) / len(DRAWS)
    frame["total"] = frame.bought_2020 + frame.did_not_buy_2020
    frame = frame.reset_index()
    ref = frame.loc[frame.year.eq(2020) & frame.total.gt(0)].groupby("group").total.quantile(0.90)
    frame["threshold"] = frame.group.map(ref)
    frame["shown"] = frame.total.ge(frame.threshold)
    frame["x"] = (frame.east + 0.5) * 1000
    frame["y"] = (frame.north + 0.5) * 1000
    return frame


def render_map(args, out):
    """Use initial floor heights for the static reference map, including proxy points."""
    import geopandas as gpd
    from scripts.figures.spatial import draw_sites

    exposure = args.exposure
    for name, digest in GEOGRAPHY.items():
        if file_sha256(exposure / name) != digest:
            raise ValueError(f"Unexpected map source {name}")
    households = exposure / "01_location_and_occupancy/agent_initial_state_fixed_locations_with_fi_52141.csv"
    _, lookup = inputs(households, args.rental_slots, args.lookup)
    cols = [
        "exposure_point_id",
        "location_source",
        "position_status",
        "valid_depth_years",
        "latitude",
        "longitude",
        "elev_ft_total",
    ]
    locations = pd.read_csv(households, usecols=cols + [f"depth_m_{y}" for y in range(2020, 2024)])
    sites = pd.concat([pd.read_csv(args.out_root / "base" / f"{i:02}" / f"buyers_{i:02}.csv") for i in DRAWS])
    cells = buyer_cells(sites, locations)
    cells.to_csv(out / "Figure_09_Buyers.csv", index=False)
    locs = locations.loc[locations.valid_depth_years.eq(13)].copy()
    direct = locs.location_source.eq("NSI_2026") & locs.position_status.eq("assigned_building")
    locs["floor_m"] = (
        locs.exposure_point_id.map(lookup.set_index("exposure_point_id", verify_integrity=True).ft).where(
            direct, 1.0
        )
        + locs.elev_ft_total
    ) * 0.3048
    if len(locs) != 33129 or direct.sum() != 27930 or not np.isfinite(locs.floor_m).all():
        raise ValueError("Unexpected floor-height cohort")
    tract_path, river_path, _ = GEOGRAPHY
    tracts = gpd.read_file(exposure / tract_path)
    field = next(c for c in ("Tract", "tract_geoid", "GEOID", "GEOID10", "GEOID20") if c in tracts)
    tracts = tracts[[field, "geometry"]].rename(columns={field: "tract_geoid"})
    tracts["tract_geoid"] = (
        tracts.tract_geoid.astype("string").str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(11)
    )
    tracts = tracts.to_crs(32618).dissolve(by="tract_geoid", as_index=False)
    rivers = gpd.read_file(exposure / river_path, columns=["gnis_name"]).to_crs(32618)
    checks = {}
    draw_sites(
        exposure,
        out,
        "Figure_09",
        tracts,
        rivers.loc[rivers.gnis_name.eq("Passaic River")],
        cells,
        locs,
        checks,
    )
    (out / "Figure_09_Grid_Check.json").write_text(json.dumps(checks, indent=2), encoding="utf8")


def check_pixels(output, *, include_map):
    """Compare every requested research image with its original RGB checksum."""
    from PIL import Image

    for name, expected in REFERENCE_RGB.items():
        if name == "Figure_09.png" and not include_map:
            continue
        with Image.open(output / name) as image:
            if sha256(image.convert("RGB").tobytes()).hexdigest() != expected:
                raise ValueError(f"Image differs from reference: {name}. Check fonts and rendering versions.")


def main(argv=None):
    """Validate every case before plotting. Write provenance only on success."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--include-buyers", action="store_true")
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--check-pixels", action="store_true", help="Require exact reference RGB values")
    for name in ("exposure", "rental-slots", "lookup"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args(argv)
    mapping = (args.exposure, args.rental_slots, args.lookup)
    if any(mapping) and not (all(mapping) and args.include_buyers):
        parser.error("Mapping requires --include-buyers, --exposure, --rental-slots and --lookup")
    out = args.figures.resolve()
    if out.is_relative_to(ROOT) or out.is_relative_to(args.out_root.resolve()):
        parser.error("Use a new figure directory outside the checkout and the runs")
    digest = verify(args.out_root, DRAWS, args.include_buyers)
    tables = reporting_tables(args.out_root, DRAWS)
    out.mkdir(parents=True, exist_ok=False)
    from scripts.figures import adoption, exceedance, financial

    annual = tables["annual"]
    financial.render(annual.assign(run_id=annual.paired_draw), out)
    dollars, income = ranked_losses(annual)
    dollars.to_csv(out / "Figure_07_AEP.csv", index=False)
    income.to_csv(out / "Figure_10_Income_AEP.csv", index=False)
    exceedance.render_dollars(dollars, out / "Figure_07.png")
    exceedance.render_income(income, out / "Figure_10.png")
    rates = tables["actions"]
    rates.to_csv(out / "Figure_08_By_Draw.csv", index=False)
    g = rates.groupby(["group", "action", "year", "inside_SFHA"]).rate
    stats = g.agg(median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75))
    stats.assign(n_runs=50).to_csv(out / "Figure_08_Annual_Median_IQR.csv")
    adoption.draw(stats, out / "Figure_08.png", file_sha256(out / "Figure_08_By_Draw.csv"), ensemble_size=50)
    if args.comparison:
        comparison(annual, args.comparison, out)
    if args.exposure:
        render_map(args, out)
    if args.check_pixels:
        check_pixels(out, include_map=bool(args.exposure))
    metadata = dict(
        ensemble=digest,
        checked_pixels=args.check_pixels,
        map_sources=GEOGRAPHY if args.exposure else {},
        comparison=COMPARISON if args.comparison else None,
        files={f.name: file_sha256(f) for f in sorted(out.iterdir())},
    )
    (out / "figures.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Rendered {len(metadata['files'])} files in {out}")


if __name__ == "__main__":
    main()
