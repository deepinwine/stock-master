import numpy as np
import pandas as pd
import pytest

from fishbowl.engine import Basket


def test_confirmation_uses_the_last_five_sessions_only():
    from fishbowl.asymmetric import confirm

    cal = pd.bdate_range("2016-01-01", periods=128)
    price = pd.Series(10.0, index=cal)
    price.iloc[-6:] = 11.0
    check = confirm(price, cal)
    assert not check.iloc[-3] and check.iloc[-2]
    with pytest.raises(ValueError, match="calendar"):
        confirm(price.drop(cal[-4]), cal)


def test_reset_and_no_extra_exit_filter():
    from fishbowl.asymmetric import advance

    assert advance("defense", True, False, False) == "defense"
    assert advance("defense", True, True, True) == "mix"
    assert advance("mix", True, False, True) == "attack"
    assert advance("attack", True, False, False) == "attack"
    for stage in ("mix", "attack"):
        assert advance(stage, False, True, True) == "defense"


def test_restart_in_defense_and_strict_breadth():
    from fishbowl.asymmetric import paths

    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    states = pd.DataFrame(
        dict(
            base=[True, True, True, False],
            trend=[True, False, False, False],
            breadth=[0.5, 0.51, 0.2, 0.7],
        ),
        index=dates,
    )
    rules = paths(states)
    assert len(rules) == 12
    assert list(rules["breadth_step"].values()) == ["defense", "mix", "attack", "defense"]
    assert list(rules["trend_vol"].values()) == ["attack", "attack", "attack", "defense"]
    assert list(paths(states.iloc[1:])["trend_vol"].values()) == ["defense"] * 3
    assert list(paths(states.iloc[1:])["switch_step"].values()) == ["mix", "attack", "defense"]


def test_scaling_after_combination_preserves_offsetting_positions():
    from fishbowl.asymmetric import add_mix

    dates = pd.bdate_range("2019-01-01", periods=60)
    d = dates[-1]
    returns = np.tile([0.03, -0.03], 30)
    history = pd.DataFrame({"A": returns, "B": -returns}, index=dates)
    sides = {
        "": {
            "attack": {d: Basket(["A"], 1, 1.0, False)},
            "defense": {d: Basket(["B"], 1, 0.85, False)},
        },
        "_vol": {},
    }
    add_mix(sides, history)
    assert sides["_vol"]["mix"][d].allocations() == {"A": 0.5, "B": 0.425}
