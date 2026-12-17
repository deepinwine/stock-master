import numpy as np
import pandas as pd
import pytest

from fishbowl.v3 import plan


def test_six_routes_and_two_annual_paths():
    from fishbowl.v36 import baskets, routes

    days = pd.to_datetime(["2020-12-31", "2021-01-29", "2021-02-26"])
    state = pd.Series([2, 1, 0], index=days)
    choices = {
        "": {2020: "defense", 2021: "attack"},
        "_vol": {2020: "attack_vol", 2021: "defense_vol"},
    }
    route = routes(state, choices)
    assert len(route) == 8
    assert list(route["annual"].values()) == ["defense", "attack", "attack"]
    assert list(route["annual_vol"].values()) == ["attack", "defense", "defense"]
    assert route["switch_vol"] == route["switch"]
    ranks = {day: list("ABCDEFGHIJKLMNOP") for day in days}
    history = pd.DataFrame(
        np.random.default_rng(55).normal(0, 0.2, (120, 16)),
        index=pd.bdate_range(end=days[-1], periods=120),
        columns=ranks[days[0]],
    )
    sides = baskets(plan(ranks, 10, "E"), plan(ranks, 30, "F"), history)
    assert sides["_vol"]["attack"][days[0]].budget < 1
    assert sides[""]["defense"][days[0]].budget == 0.85
    with pytest.raises(ValueError, match="month"):
        routes(state.drop(days[1]), choices)


def test_vote_excludes_cross_tier_and_other_years():
    from fishbowl.v36 import elections

    table = pd.DataFrame(
        [
            dict(
                variant=key,
                year=y,
                trades=10,
                start=y - 3,
                end=y - 1,
                max_dd=-0.13,
                sharpe=1.0,
                cagr=rate,
            )
            for y in [2020, 2021]
            for key, rate in [
                ("attack", 0.19),
                ("defense", 0.12 if y == 2020 else 0.22),
                ("defense_vol", 0.21),
                ("attack_vol", 0.13),
            ]
        ]
    )
    names = elections(table)
    assert names[""] == {2020: "attack", 2021: "defense"}
    assert names["_vol"][2020] == "defense_vol"
    table.loc[0, "end"] = 2020
    with pytest.raises(ValueError, match="history"):
        elections(table)


def test_gates_exclude_dynamic_and_double_cost():
    from fishbowl.v36 import verdict

    grid = pd.DataFrame(
        [
            dict(variant=key, window=w, meets=w != "validation" or key.endswith("_vol"))
            for key in ["attack", "defense_vol"]
            for w in ["validation", "test", "all"]
        ]
    )
    results = pd.DataFrame(
        [
            dict(variant=k, double=d, meets=not d)
            for k in ["annual", "annual_vol", "switch", "switch_vol"]
            for d in [True, False]
        ]
    )
    actual = verdict(grid, results, {"": {2020: "attack"}, "_vol": {2020: "defense_vol"}})
    assert not actual["raw"]["accepted"] and actual["vol"]["accepted"]
    assert len(actual["raw"]["gates"]) == 4
