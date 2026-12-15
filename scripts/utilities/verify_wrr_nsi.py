"""Check archived WRR NSI outputs and optionally rebuild the principal plot tables."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from modules.nsi_study import PAYMENT_SHARE, PRICE
from modules.actions.bayes_fast_predictors import MODEL_SHA256
from scripts.utilities.run_wrr_nsi import HASHES, ROOT
from utils.fixed_point_outputs import file_sha256


# Frozen from the independent NSI MC50 archive, including both 2021 cohort tokens.
# The two variants permit verification without creating any point-level exports.
REFERENCE = {
    (3, False): "b0cd4c473c115ba09c4315a7dcc5a2d26d2bba80cdf926e4b155c526cb1c10da",
    (3, True): "fe066493fbc731dfc544d1043b52c402d4770a2c2d5cede1886879aa2a82dc00",
    (50, False): "26ee633d59af079f7688f4b251a4668ec89733c10a0b29cc81bfd61cf93c427a",
    (50, True): "6b7d06965db5c7d2e6b77b22334feef446a13296d62f9de6c32ad3944c52383b",
}


def verify(root, draws, buyers=False):
    """Rehash each CSV on disk before comparing the complete ensemble fingerprint."""
    records = []
    for arm in ("none", "base", "stay"):
        labels = {"none": ["finance"], "base": ["finance", "movers", "decisions", "above"],
                  "stay": ["finance", "movers"]}[arm]
        if arm == "base" and buyers:
            labels.append("buyers")
        for draw in ([0] if arm == "none" else draws):
            case = root / arm / f"{draw:02}"
            info = json.loads((case / "complete.json").read_bytes())
            expected = dict(arm=arm, draw=draw, inputs_sha256=HASHES, model_sha256=MODEL_SHA256, payment_share=PAYMENT_SHARE,
                            fallback_ft=1, price={str(k): v for k, v in PRICE.items()},
                            include_buyers=(arm == "base" and buyers))
            for key, value in expected.items():
                if info[key] != value:
                    raise ValueError(f"Unexpected {key} in {case}")
            paths = [case / f"{name}_{draw:02}.csv" for name in labels]
            files = {path.name: file_sha256(path) for path in paths}
            if files != info["files"]:
                raise ValueError(f"Changed output files in {case}")
            records.append([arm, draw, info["decision_seed"], info["posterior"], info["tokens"], files])
    digest = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if digest != REFERENCE[len(draws), buyers]:
        raise ValueError(f"NSI archive mismatch for {len(records)} cases ({digest})")
    return digest


def action_rates(decisions):
    """Use current SFHA for FI, EH and BP, and the starting SFHA for relocation."""
    pieces = []
    for group, code, name in (("owner", "FI", "insurance"), ("renter", "FI", "insurance"),
                              ("owner", "EH", "first_elevation"), ("owner", "BP", "buyout"),
                              ("renter", "RL", "relocation")):
        zone = "initial_sfha" if code == "RL" else "inside_SFHA"
        active = decisions.loc[decisions.group.eq(group) & decisions.year.gt(2011)]
        events = active.groupby(["year", "draw", zone, "action"]).n.sum().unstack(fill_value=0)
        denominator = events.sum(axis=1)
        if code != "FI":
            denominator -= events.FI
        if denominator.le(0).any():
            raise ValueError("Empty action denominator")
        rates = pd.DataFrame(dict(actions=events[code], denominator=denominator,
                                  rate=100 * events[code] / denominator)).reset_index()
        pieces.append(rates.rename(columns={zone: "inside_SFHA"}).assign(group=group, action=name))
    return pd.concat(pieces, ignore_index=True)


def reporting_tables(root, draws):
    """Build paired dollar, FI and relocation tables for the 2012–2023 reporting window."""
    def read(arm, name, draw):
        return pd.read_csv(root / arm / f"{draw:02}" / f"{name}_{draw:02}.csv",
                           dtype={"tract_geoid": str})

    def totals(arm, draw):
        frame = read(arm, "finance", draw)
        fields = ["gul", "payout", "oop", "premium", "households", "policyholders",
                  "baseline_gul", "baseline_payout", "baseline_oop", "construction_claims"]
        totals = frame.loc[frame.year.gt(2011)].groupby(["group", "year"], as_index=False)[fields].sum()
        return totals.assign(actual_loss=totals.gul - totals.payout,
                             expected_paid_count=totals.construction_claims * PAYMENT_SHARE)

    control = totals("none", 0)
    annual, actions, paired = [], [], []
    for draw in draws:
        annual.append(totals("base", draw).assign(scenario="baseline", paired_draw=draw))
        annual.append(control.assign(scenario="worst", paired_draw=draw))
        actions.append(read("base", "decisions", draw))
        base, stay = (read(arm, "movers", draw) for arm in ("base", "stay"))
        pair = base.merge(stay, on=["draw", "year", "cohort", "n"], validate="one_to_one",
                          suffixes=("_move", "_stay"))
        if len(pair) != 9 or pair.n.le(0).any():
            raise ValueError(f"Incomplete mover pairs in draw {draw}")
        pair["move_pct"] = 100 * pair.insured_move / pair.n
        pair["stay_pct"] = 100 * pair.insured_stay / pair.n
        pair["stay_minus_move_pp"] = pair.stay_pct - pair.move_pct
        paired.append(pair)
    return {"annual": pd.concat(annual), "actions": action_rates(pd.concat(actions)),
            "paired": pd.concat(paired)}


def main(argv=None):
    """Validate the whole selection before writing any derived table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--sample", action="store_true", help="Only verify 01, 02, 50 and the common control")
    parser.add_argument("--include-buyers", action="store_true")
    parser.add_argument("--tables", type=Path, help="New directory for derived CSVs outside the checkout")
    args = parser.parse_args(argv)
    draws = [1, 2, 50] if args.sample else list(range(1, 51))
    digest = verify(args.out_root, draws, args.include_buyers)
    if args.tables:
        if args.tables.resolve().is_relative_to(ROOT):
            parser.error("Keep study tables outside the checkout")
        tables = reporting_tables(args.out_root, draws)
        args.tables.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            table.to_csv(args.tables / f"{name}.csv", index=False)
    print(f"Matched {len(draws)} paired draws and the common control ({digest})")


if __name__ == "__main__":
    main()
