import numpy as np
import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import Basket, run
from fishbowl.selection import Config


@pytest.mark.parametrize("bad", [(0.8,), (0.1, 0), (np.nan, 0.2), (-0.1, 0.2), (0.5, 0.4)])
def test_explicit_weights_are_aligned_positive_and_unlevered(bad):
    with pytest.raises(ValueError, match="weights"):
        Basket(["a", "b"], 2, 0.8, False, weights=bad)


def test_single_account_merges_overlaps_keeps_cash_for_empty_slots():
    from fishbowl.allocation import mix

    p, d, c = sample()
    b = mix(Basket(c[:2], 10, 1, False), Basket(c[1:3], 30, 0.85, False))
    assert b.codes == c[:3] and b.limit == 40 and b.budget == 0.925
    assert b.weights == pytest.approx((0.05, 0.05 + 0.425 / 30, 0.425 / 30))
    result = run(p, Config(risk=False), baskets={d[0]: b})
    assert result.orders.quantity.tolist() == [5000, 6400, 1400]
    assert result.plans.target_cash.item() == pytest.approx(0.9 - 0.85 / 30)


def test_drawdown_applied_once_and_reset_for_new_account():
    p, d, c = sample()
    p.bars.loc[(d[1], c[0]), "close"] = 7.9
    b = Basket(c[:2], 2, 0.8, True, weights=(0.5, 0.3))
    cfg = Config(risk=False)
    signals = {d[0]: b, d[1]: b}
    result = run(p, cfg, baskets=signals)
    assert result.plans.target_cash.tolist() == pytest.approx([0.2, 0.6])
    assert run(p, cfg, start=d[1], baskets=signals).plans.target_cash.item() == pytest.approx(0.2)


def test_only_past_sixty_sessions_and_suspensions_have_zero_return():
    from fishbowl.allocation import volatility

    dates = pd.bdate_range("2016-11-01", periods=62)
    history = pd.DataFrame({"a": [np.nan] + [0.03, -0.03] * 30 + [99], "b": 0.0}, index=dates)
    b = Basket(["a", "b"], 2, 1, False, weights=(0.6, 0.4))
    expected = np.std([0.018, -0.018] * 30, ddof=1) * np.sqrt(252)
    assert volatility(history, dates[-2], b) == pytest.approx(expected)
    with pytest.raises(ValueError, match="history"):
        volatility(history, dates[58], b)
    history.iloc[55, 1] = np.nan
    with pytest.raises(ValueError, match="history"):
        volatility(history, dates[-2], b)


def test_prewarm_trading_returns():
    from fishbowl.universe import daily_returns

    x = pd.DataFrame(
        {
            "close": [10.0, 10.0, 9.0],
            "preclose": [8.0, np.nan, 10.0],
            "trading": [True, False, True],
        }
    )
    assert daily_returns(x).tolist() == pytest.approx([0.25, 0, -0.1])
    x.loc[0, "preclose"] = 0
    with pytest.raises(ValueError):
        daily_returns(x)


def test_scale_does_not_lever_and_scales_slots_and_weights():
    from fishbowl.allocation import scaled

    b = Basket(["a"], 2, 1, False)
    assert scaled(b, 0) == scaled(b, 0.05) == b
    assert scaled(b, 0.24).budget == 0.5
    mixed = Basket(["a", "b"], 2, 0.6, False, weights=(0.1, 0.4))
    adjusted = scaled(mixed, 0.24)
    assert adjusted.budget == 0.3 and adjusted.weights == (0.05, 0.2)
