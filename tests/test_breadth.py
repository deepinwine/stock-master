import numpy as np
import pandas as pd
import pytest

from fishbowl.breadth import grid, ranking, signals


def cross(day):
    return pd.DataFrame(dict(date=day, code=np.arange(1800), rev=0.0, amount=1.0))


def test_coverage_half_calm_history_and_no_future():
    days = pd.bdate_range("2016-01-01", periods=122)
    price = pd.Series(10.0, index=days)
    x = cross(days[-2])
    x.loc[:719, "rev"] = 0.1
    x.loc[1440:1599, "rev"] = np.nan
    x.loc[1600:, "amount"] = 0
    s = signals(price, x)
    assert s.valid.item() == 1440 and s.rising.item() == 720
    assert s.breadth.item() == 0.5 and s.calm.item() and s.votes.item() == 1
    price.iloc[-1] = 1000
    pd.testing.assert_frame_equal(signals(price, x), s)
    with pytest.raises(ValueError, match="history"):
        signals(price.iloc[1:], x)
    x.loc[1439, "rev"] = np.inf
    with pytest.raises(ValueError, match="coverage"):
        signals(price, x)
    x.loc[0, "code"] = 1
    with pytest.raises(ValueError, match="universe"):
        signals(price, x)


def test_three_votes_and_two_votes_diverge_from_original():
    days = pd.bdate_range("2016-01-01", periods=121)
    price = pd.Series(10.0, index=days)
    price.iloc[-1] = 11
    x = cross(days[-1])
    x.loc[:899, "rev"] = 0.1
    s = signals(price, x).iloc[0]
    assert s.original_attack and not s.new_attack and not s.calm and s.votes == 2
    x.loc[900, "rev"] = 0.1
    assert signals(price, x).new_attack.item()


def test_grid_switches_and_keeps_eligible_ranks():
    dates = pd.to_datetime(["2020-01-31", "2020-02-28"])
    states = pd.DataFrame(
        dict(original_attack=[True, False], new_attack=[False, True]), index=dates
    )
    x = pd.DataFrame(dict(date=dates.repeat(4), code=list("DBCA") * 2, F=[3, np.nan, 1, 1] * 2))
    defense = ranking(x, "F")
    assert defense[dates[0]] == ("D", "A", "C")
    attack = dict.fromkeys(dates, tuple(range(25)))
    policies = grid(states, attack, defense)
    assert len(policies) == 16
    assert policies["switch"][dates[0]].codes == list(range(10))
    assert policies["breadth"][dates[0]].budget == 0.85
    assert policies["switch_hold"][dates[1]].min_days == 40
    b = policies["breadth_both"][dates[1]]
    assert b.min_days == 40 and b.buffer and b.sleeve == "attack"
    assert b.candidates == tuple(range(25))
    assert policies["defense_buffer"][dates[1]].min_days == 0
    with pytest.raises(ValueError, match="month"):
        grid(states, attack, {})
