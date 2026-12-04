import numpy as np
import pandas as pd

from modules.actions.fixed_point import apply_fixed_point_actions
from modules.actions.pipeline import run_one_year_mgmix_fast


def _points():
    return pd.DataFrame(
        [
            ("p1", "001", "renter", -74.1, 40.1, 1, "s1", "real"),
            ("p2", "002", "renter", -74.2, 40.2, 0, "s2", "real"),
            ("p3", "003", "renter", -74.3, 40.3, 0, "s3", "real"),
            ("p4", "004", "owner", -74.4, 40.4, 1, "s4", "real"),
        ],
        columns=["exposure_point_id", "tract_geoid", "group", "longitude", "latitude", "inside_SFHA", "site_id", "location_source"],
    ).set_index("exposure_point_id")


def _state():
    return pd.DataFrame(
        [
            {"i": 20, "group": "renter", "tract_geoid": "001", "unit_id": "u1", "exposure_point_id": "p1", "site_id": "s1", "donor_site_id": pd.NA, "longitude": -74.1, "latitude": 40.1, "inside_SFHA": 1, "location_source": "real", "position_status": "assigned_building", "contents_kUSD": 9.0},
            {"i": 30, "group": "renter", "tract_geoid": "003", "unit_id": "u3", "exposure_point_id": "p3", "site_id": "s3", "longitude": -74.3, "latitude": 40.3, "inside_SFHA": 0, "location_source": "real", "position_status": "assigned_building", "contents_kUSD": 8.0},
            {"i": 10, "group": "owner", "tract_geoid": "004", "unit_id": pd.NA, "exposure_point_id": "p4", "site_id": "s4", "longitude": -74.4, "latitude": 40.4, "inside_SFHA": 1, "location_source": "real", "position_status": "matched", "rcv_kUSD": 100.0},
            {"i": 11, "group": "owner", "tract_geoid": "004", "unit_id": pd.NA, "exposure_point_id": "p4", "site_id": "s4", "longitude": -74.4, "latitude": 40.4, "inside_SFHA": 1, "location_source": "real", "position_status": "matched", "rcv_kUSD": 110.0},
        ]
    )


def test_fixed_actions_realize_capacity_elevation_and_buyout_without_backfill():
    dec = pd.DataFrame(
        [(30, "renter", "003", "RL"), (20, "renter", "001", "RL"), (10, "owner", "004", "EH"), (11, "owner", "004", "BP")],
        columns=["i", "group", "tract_geoid", "action"],
    )
    slots = pd.DataFrame([("u1", "p1"), ("u2", "p2"), ("u3", "p3")], columns=["unit_id", "exposure_point_id"])
    out, state_next, changes = apply_fixed_point_actions(
        dec, _state(), points=_points(), point_depths=pd.Series({"p1": 2.0, "p2": 0.0, "p3": 0.0, "p4": 1.0}),
        rental_slots=slots, destination_seed=7, year=2030, elevation_ft=5.0,
    )

    # Stable i order moves 20 into the only free dry unit; renter 30 cannot use
    # a co-point unit and has no other dry capacity.
    by_i = out.set_index("i")
    assert bool(by_i.at[20, "RL_realized"])
    assert by_i.at[20, "origin_unit_id"] == "u1"
    assert by_i.at[20, "destination_unit_id"] == "u2"
    assert by_i.at[30, "RL_reason"] == "no_available_dry_point"
    moved = state_next.set_index("i").loc[20]
    assert (moved["unit_id"], moved["exposure_point_id"], moved["tract_geoid"], moved["site_id"]) == ("u2", "p2", "002", "s2")
    assert moved["location_source"] == "real"
    assert moved["position_status"] == "assigned_building"
    assert pd.isna(moved["donor_site_id"])
    assert state_next.set_index("i").at[10, "elev_ft_total"] == 5.0
    assert 11 not in set(state_next["i"])
    assert len(state_next) == len(_state()) - 1
    assert changes == {"moved_rl": 1, "backfilled_rl": 0, "removed_bp": 1, "backfilled_bp": 0, "elevated_eh": 1}


def test_rl_uses_a_slot_released_by_an_earlier_move():
    state = _state().loc[lambda frame: frame["group"].eq("renter")]
    dec = state[["i", "group", "tract_geoid"]].assign(action="RL").iloc[::-1]
    slots = pd.DataFrame([("u3", "p3"), ("u1", "p1"), ("u2", "p2")], columns=["unit_id", "exposure_point_id"])
    decisions, result, _ = apply_fixed_point_actions(
        dec, state, points=_points(), point_depths=pd.Series({"p1": 0.5, "p2": 0.0, "p3": 1.0}),
        rental_slots=slots, destination_seed=7, year=2030, elevation_ft=5.0, k_best=1,
    )
    assert decisions.set_index("i")["destination_unit_id"].to_dict() == {30: "u1", 20: "u2"}
    assert result.set_index("i")["unit_id"].to_dict() == {20: "u2", 30: "u1"}


def test_rl_depth_rules_invalid_origin_and_repeat_eh():
    state = _state().query("i in [20, 30, 10]").copy()
    state.loc[state["i"].eq(20), "exposure_point_id"] = "missing"
    state.loc[state["i"].eq(10), ["eh_done", "elev_ft_total"]] = [True, 5.0]
    dec = pd.DataFrame([(20, "renter", "001", "RL"), (30, "renter", "003", "RL"), (10, "owner", "004", "EH")], columns=["i", "group", "tract_geoid", "action"])
    # u4 is free but co-located with renter 30; a co-point slot is not a move.
    slots = pd.DataFrame([("u1", "p1"), ("u2", "p2"), ("u3", "p3"), ("u4", "p3")], columns=["unit_id", "exposure_point_id"])
    out, state_next, changes = apply_fixed_point_actions(
        dec, state, points=_points(), point_depths=pd.Series({"p1": 1.0, "p2": 0.5, "p3": 0.0, "p4": np.nan}),
        rental_slots=slots, destination_seed=7, year=2030, elevation_ft=5.0,
    )
    by_i = out.set_index("i")
    assert by_i.at[20, "RL_reason"] == "invalid_origin_point"
    assert by_i.at[30, "RL_reason"] == "no_available_dry_point"  # equal wet is never eligible; p2 is wet
    assert by_i.at[10, "action"] == "DN"
    assert by_i.at[10, "ELEV_FT"] == 0
    assert by_i.at[20, "action"] == "RL" and by_i.at[20, "action_realized"] == "DN"
    assert by_i.at[30, "action_realized"] == "DN"

    assert state_next.set_index("i").at[10, "elev_ft_total"] == 5.0
    assert changes["elevated_eh"] == 0


def test_nullable_depth_excludes_an_unavailable_destination():
    state = _state().query("i == 20")
    dec = state[["i", "group", "tract_geoid"]].assign(action="RL")
    slots = pd.DataFrame([("u1", "p1"), ("u2", "p2"), ("u3", "p3")], columns=["unit_id", "exposure_point_id"])
    depths = pd.Series({"p1": 1.0, "p2": pd.NA, "p3": 0.0}, dtype="Float64")
    decisions, _, _ = apply_fixed_point_actions(
        dec, state, points=_points(), point_depths=depths,
        rental_slots=slots, destination_seed=7, year=2030, elevation_ft=5.0,
    )
    assert decisions["destination_unit_id"].tolist() == ["u3"]


def test_transition_callback_bypasses_legacy_destination_and_dynamics():
    state = pd.DataFrame({"i": [1], "group": ["renter"], "tract_geoid": ["001"], "TP": [0.0]})

    class Predictor:
        def predict_proba(self, frame):
            return np.column_stack([np.ones(len(frame)), np.zeros(len(frame))])

    seen = {}
    def transition(dec, post_tp_state):
        seen["columns"] = list(dec.columns)
        return dec.assign(fixed=True), post_tp_state.assign(fixed=True), {"fixed": 1}

    # Patch only collaborators whose detailed behavior is outside this hook test.
    import modules.actions.pipeline as pipeline
    old_update, old_predict, old_decide, old_legacy = pipeline.update_household_tp, pipeline.predict_by_group, pipeline.sequential_decision_fast, pipeline._apply_action_dynamics
    try:
        pipeline.update_household_tp = lambda **kwargs: kwargs["state"]
        pipeline.predict_by_group = lambda *args: {}
        pipeline.sequential_decision_fast = lambda *args, **kwargs: pd.DataFrame({"action": ["DN"], "ELEV_FT": [0.0], "POLICY_NAME": [""]})
        pipeline._apply_action_dynamics = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy dynamics called"))
        dec, state_next, changes = run_one_year_mgmix_fast(
            year=2030, state=state, predictor_owner=Predictor(), predictor_renter=Predictor(), params_owner=None,
            params_renter=None, tp_cfg=None, ratio_by_tract={}, overlay_policy_names={}, rng=np.random.RandomState(1),
            depth_m_by_tract={"001": 2.0}, transition=transition,
        )
    finally:
        pipeline.update_household_tp, pipeline.predict_by_group, pipeline.sequential_decision_fast, pipeline._apply_action_dynamics = old_update, old_predict, old_decide, old_legacy
    assert seen["columns"][:4] == ["i", "group", "tract_geoid", "year"]
    assert bool(dec.at[0, "fixed"]) and bool(state_next.at[0, "fixed"])
    assert changes == {"fixed": 1}


def test_verified_proxy_renter_can_move_without_releasing_a_borrowed_unit():
    points = _points()
    state = pd.DataFrame([
        {"i": 1, "group": "renter", "tract_geoid": "001", "unit_id": pd.NA, "exposure_point_id": "p1", "site_id": pd.NA,
         "donor_site_id": "p1", "position_status": "proxy_exposure", "location_source": "proxy", "longitude": -74.1,
         "latitude": 40.1, "inside_SFHA": 1},
    ])
    dec = pd.DataFrame([(1, "renter", "001", "RL")], columns=["i", "group", "tract_geoid", "action"])
    slots = pd.DataFrame([("p2/0", "p2")], columns=["unit_id", "exposure_point_id"])
    out, state_next, changes = apply_fixed_point_actions(
        dec, state, points=points, point_depths=pd.Series({"p1": 2.0, "p2": 0.0, "p3": 0.0, "p4": 1.0}),
        rental_slots=slots, destination_seed=19, year=2031, elevation_ft=5.0,
    )
    moved = state_next.iloc[0]
    assert bool(out.at[0, "RL_realized"])
    assert pd.isna(out.at[0, "origin_unit_id"])
    assert moved["unit_id"] == "p2/0"
    assert moved["position_status"] == "assigned_building"
    assert pd.isna(moved["donor_site_id"])
    assert changes["moved_rl"] == 1
