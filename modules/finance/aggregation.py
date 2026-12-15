"""Tract totals in both kUSD and USD."""
import pandas as pd


def aggregate_by_tract(
    hh: pd.DataFrame, tract_col: str = "tract_geoid",
) -> pd.DataFrame:
    """Keep all tenure and monetary fields even after a complete buyout."""
    # Keep only the columns used by the reduction. Household output may
    # also carry depth, policy details, and copies of the amounts in USD.
    amounts = (
        "gross_structure_loss", "gross_contents_loss", "payout_structure", "payout_contents",
        "oop_structure", "oop_contents", "premium_structure", "premium_contents",
    )
    columns = [tract_col, "identity", "has_FI", "has_claim",
               "payout_total_kUSD", "oop_total_kUSD", "uncompensated_loss_kUSD"]
    columns.extend(f"{amount}_kUSD" for amount in amounts)
    df = hh[columns].copy()
    df[tract_col] = df[tract_col].astype(str)
    # Identity flags
    ident = df.get("identity", "").astype(str).str.lower()
    df["_is_owner"] = (ident == "owner").astype(int)
    df["_is_renter"] = (ident == "renter").astype(int)

    # Per-row totals
    df["gross_total_row_kUSD"] = df["gross_structure_loss_kUSD"] + df["gross_contents_loss_kUSD"]
    df["owner_total_row_kUSD"] = df["gross_total_row_kUSD"] * df["_is_owner"]
    df["renter_total_row_kUSD"] = df["gross_total_row_kUSD"] * df["_is_renter"]

    fields = {f"{column}_kUSD": f"{column}_kUSD" for column in amounts}
    fields.update({
        "gross_total_kUSD": "gross_total_row_kUSD",
        "owner_gross_total_kUSD": "owner_total_row_kUSD",
        "renter_gross_total_kUSD": "renter_total_row_kUSD",
        "owner_households": "_is_owner",
        "renter_households": "_is_renter",
        "policyholders": "has_FI",
        "claims": "has_claim",
    })
    tenure_fields = {}
    for tenure, measures in (
        ("owner", ("premium_structure", "premium_contents", "payout_total", "oop_total")),
        ("renter", ("premium_contents", "payout_total", "oop_total")),
    ):
        for measure in measures:
            target = f"{tenure}_{measure}_usd"
            # Preserve the historical order: scale each household before summing.
            df[target] = (df[f"{measure}_kUSD"] * 1000.0).where(ident.eq(tenure), 0.0)
            tenure_fields[target] = target
    fields.update(tenure_fields)
    fields["uncompensated_loss_kUSD"] = "uncompensated_loss_kUSD"

    grp = df.groupby(tract_col, dropna=False)[list(fields.values())].sum()
    grp.columns = list(fields)
    grp = grp.reset_index()
    tenure = grp[list(tenure_fields)]
    # Tracts with neither tenure historically had no tenure finance record.
    tenure = tenure.where((grp["owner_households"] + grp["renter_households"]).gt(0))
    uncompensated = grp.pop("uncompensated_loss_kUSD")
    grp = grp.drop(columns=list(tenure_fields))

    # Derive totals
    grp["payout_total_kUSD"] = grp["payout_structure_kUSD"] + grp["payout_contents_kUSD"]
    grp["oop_total_kUSD"] = grp["oop_structure_kUSD"] + grp["oop_contents_kUSD"]
    grp["premium_total_kUSD"] = grp["premium_structure_kUSD"] + grp["premium_contents_kUSD"]
    grp["gross_total_kUSD"] = grp["gross_structure_loss_kUSD"] + grp["gross_contents_loss_kUSD"]
    grp["households"] = grp["owner_households"].astype(int) + grp["renter_households"].astype(int)

    # Convert to USD
    for col in [c for c in grp.columns if c.endswith("_kUSD")]:
        grp[col.replace("_kUSD", "_usd")] = pd.to_numeric(grp[col], errors="coerce").fillna(0.0) * 1000.0

    # Ensure count columns are integers
    for c in ("owner_households", "renter_households", "households", "policyholders", "claims"):
        if c in grp.columns:
            grp[c] = pd.to_numeric(grp[c], errors="coerce").fillna(0).astype(int)

    grp = pd.concat([grp, tenure], axis=1)
    grp["owner_premium_total_usd"] = grp["owner_premium_structure_usd"] + grp["owner_premium_contents_usd"]
    grp["renter_premium_total_usd"] = grp["renter_premium_contents_usd"]
    grp["uncompensated_loss_kUSD"] = uncompensated
    grp["uncompensated_loss_usd"] = uncompensated * 1000.0

    return grp
