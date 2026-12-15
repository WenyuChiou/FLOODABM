"""Optional WRR NSI experiment. All monetary adjustments occur after the TP input is computed."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd

from modules.finance.core import _payout


# US Census single-family construction price index, US national series,
# divided by its 2022 value. Preserve the study's eight-decimal input precision.
PRICE = dict(enumerate((
    0.53575358, 0.54125413, 0.57645765, 0.61166117, 0.62706271,
    0.65896590, 0.69251925, 0.71727173, 0.73927393, 0.76897690,
    0.85808581, 1.00000000, 1.02475248,
), start=2011))
PAYMENT_SHARE = 0.80


def finance_by_tract(year: int, f: pd.DataFrame, wet, repeat) -> pd.DataFrame:
    """Aggregate reporting dollars by tenure without modifying the engine's kUSD ledger.

    Reprice structures before applying the original deductible and cap. Contents,
    coverage, premiums and behavioral loss ratios keep their native basis.
    """
    insured = f.has_FI.eq(1)
    structure = f.gross_structure_loss_kUSD * PRICE[year]
    covered = _payout(structure, f.limit_structure_kUSD, f.deductible_structure_kUSD)
    covered = covered.where(insured & f.identity.eq("owner"), 0)
    construction = covered + f.payout_contents_kUSD
    expected = construction * PAYMENT_SHARE
    gross = structure + f.gross_contents_loss_kUSD
    paid = construction.gt(0)
    if not gross.ge(expected - 1e-8).all() or (paid & ~insured).any():
        raise ValueError("Inconsistent NSI insurance ledger")
    if year == 2022 and not np.allclose(construction, f.payout_total_kUSD, rtol=1e-12, atol=1e-8):
        raise ValueError("Base-year contract payouts changed")
    return pd.DataFrame({
        "wet": wet, "insured_wet": wet & insured, "grandfathered_paid": paid & ~wet,
        "below_usd": expected * 1000 * ~wet, "repeat_claims": paid & repeat,
        "repeat_usd": expected * 1000 * repeat, "structure_usd": covered * (1000 * PAYMENT_SHARE),
        "content_usd": f.payout_contents_kUSD * (1000 * PAYMENT_SHARE),
        "tract_geoid": f.tract_geoid.astype(str), "group": f.identity, "households": 1,
        "policyholders": insured.astype(int), "construction_claims": paid.astype(int),
        "baseline_claims": f.payout_total_kUSD.gt(0).astype(int),
        "construction_usd": construction * 1000, "gul": gross * 1000,
        "payout": expected * 1000, "oop": (gross - expected).where(insured, 0) * 1000,
        "premium": f.premium_total_kUSD * 1000, "baseline_gul": f.gross_total_kUSD * 1000,
        "baseline_payout": f.payout_total_kUSD * 1000, "baseline_oop": f.oop_total_kUSD * 1000,
    }).groupby(["tract_geoid", "group"], as_index=False).sum().assign(year=year)


def _counts(rows, year, draw):
    """Count realized events while retaining the archived column order."""
    return (rows.groupby(list(rows.columns), observed=True).size().rename("n")
            .reset_index().assign(year=year, draw=draw))


def _token(rows):
    """Fingerprint paired agents without exporting household IDs."""
    hashed = pd.util.hash_pandas_object(rows.sort_index(), index=True)
    return sha256(hashed.values.tobytes()).hexdigest()


class NSIStudy:
    """One draw of adaptation, the matched stay comparison or the shared control."""

    def __init__(self, lookup, arm, draw, *, buyers=False):
        self.lookup = lookup.set_index("exposure_point_id", verify_integrity=True)
        if not pd.api.types.is_bool_dtype(self.lookup["always"]):
            raise ValueError("Expected complete boolean point diagnostics")
        self.arm, self.draw, self.buyers = arm, draw, buyers
        self.settings = dict(arm=arm, draw=draw, price=PRICE, payment_share=PAYMENT_SHARE,
                             fallback_ft=1, include_buyers=buyers)
        self.finance, self.decisions, self.links, self.above, self.moves = [], [], [], [], []
        self.tokens = {}
        self.direct_counts = []

    def foundation_heights(self, state, fallback_ft):
        """Use the current assigned building, never an NSI donor behind a proxy."""
        if fallback_ft != 1:
            raise ValueError("The WRR NSI fallback is one foot")
        direct = state.location_source.eq("NSI_2026") & state.position_status.eq("assigned_building")
        height = state.exposure_point_id.map(self.lookup.ft).where(direct, fallback_ft)
        if not np.isfinite(height).all() or height.le(0).any():
            raise ValueError("Missing or invalid direct NSI foundation height")
        self.direct_counts.append(int(direct.sum()))
        return height.set_axis(state.i)

    def record_finance(self, year, ledger, event):
        """Join by household before grouping. Depth above the floor is diagnostic only."""
        ids = ledger["i" if "i" in ledger else "household_id"]
        if not ids.is_unique or len(ids) != len(event):
            raise ValueError("Inconsistent household coverage")
        fields = ["i", "event_depth_m", "effective_ffe_ft", "exposure_point_id", "gross_total_kUSD"]
        self.event = event[fields].set_index("i", verify_integrity=True)
        self.event["wet"] = self.event.event_depth_m.gt(self.event.effective_ffe_ft * 0.3048)
        aligned = self.event.loc[ids]
        repeat = aligned.exposure_point_id.map(self.lookup["always"])
        if repeat.isna().any() or not np.allclose(aligned.gross_total_kUSD, ledger.gross_total_kUSD, atol=1e-8):
            raise ValueError("Unmatched exposure or loss in NSI ledger")
        self.finance.append(finance_by_tract(year, ledger, aligned.wet.to_numpy(), repeat.to_numpy()))

    def transition(self, step, year, decisions, state):
        """Intervene only on relocation, keeping the 2021 choice cohort observable."""
        hold = self.arm == "stay"
        if hold and year == 2022:
            decisions = decisions.copy()
            retry = decisions.i.isin(self.old.index) & decisions.action.eq("RL")
            decisions.loc[retry, "action"] = "DN"
        options = {"apply_rl": False} if hold and year == 2021 else {}
        result = step(decisions, state, **options)
        s = state.set_index("i", verify_integrity=True)
        e = result[0].set_index("i", verify_integrity=True).loc[s.index]
        if year == 2011:
            self.initial = s.inside_SFHA.copy()
        annual = pd.DataFrame(dict(group=s.group, inside_SFHA=s.inside_SFHA.astype(int),
                                   initial_sfha=self.initial.loc[s.index].astype(int),
                                   action=e.action_realized))
        if annual.isna().any().any() or not e.action_realized.eq("RL").eq(e.RL_realized).all():
            raise ValueError("Invalid realized actions")
        self.decisions.append(_counts(annual, year, self.draw))
        if year >= 2020:
            self._follow_renters(year, s, e)
        return result

    def _follow_renters(self, year, s, e):
        """Compare insurance decisions at event time before the next location takes effect."""
        fi = e.action_realized.eq("FI")
        event = self.event.loc[s.index]
        wet = event.wet
        if year == 2020:
            self.fi20 = fi.copy()
        if self.arm == "base":
            if self.buyers:
                buyers = s.loc[fi, ["group", "tract_geoid", "exposure_point_id"]].copy()
                buyers["fi20"] = self.fi20.loc[buyers.index].astype(int)
                self.links.append(_counts(buyers, year, self.draw))
            points = pd.DataFrame(dict(group=s.group, wet=wet, insured=fi))
            self.above.append(_counts(points, year, self.draw))
        if year == 2020:
            return
        if year == 2021:
            choose = s.group.eq("renter") & e.action.eq("RL")
            if self.arm == "stay" and e.RL_realized.any():
                raise ValueError("Relocation in stay arm")
            if self.arm == "base" and not choose.eq(e.RL_realized).all():
                raise ValueError("Unmatched 2021 mover cohort")
            self.old = s.loc[choose, "exposure_point_id"]
            self.wet21 = wet.loc[self.old.index]
            pair = pd.DataFrame(dict(point=s.exposure_point_id, depth=event.event_depth_m,
                                     ffe=event.effective_ffe_ft, move=choose, fi=fi,
                                     tp=s.TP, prior=s.has_FI, sfha=s.inside_SFHA))
            self.tokens = dict(pair=_token(pair), movers=_token(self.old))
        ix = self.old.index
        same = s.loc[ix, "exposure_point_id"].eq(self.old)
        if (self.arm == "stay" and not same.all()) or (
                self.arm == "base" and year == 2022 and same.any()):
            raise ValueError("Unexpected 2021 cohort locations")
        for label, subset in (("all", ix), ("above2021", ix[self.wet21]), ("below2021", ix[~self.wet21])):
            self.moves.append(dict(draw=self.draw, arm=self.arm, year=year, cohort=label,
                                   n=len(subset), insured=int(fi.loc[subset].sum()),
                                   above=int(wet.loc[subset].sum()), same=int(same.loc[subset].sum())))

    def tables(self):
        """Yield the archived table layout and reject incomplete experiments."""
        if [int(t.year.iloc[0]) for t in self.finance] != list(PRICE):
            raise ValueError("Incomplete NSI finance years")
        yield "finance", pd.concat(self.finance, ignore_index=True)
        if self.arm != "none":
            if len(self.decisions) != 13 or len(self.moves) != 9:
                raise ValueError("Incomplete NSI decisions")
            yield "movers", pd.DataFrame(self.moves)
        if self.arm == "base":
            yield "decisions", pd.concat(self.decisions, ignore_index=True)
            yield "above", pd.concat(self.above, ignore_index=True)
            if self.buyers:
                yield "buyers", pd.concat(self.links, ignore_index=True)
