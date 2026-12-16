from dataclasses import replace

import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import run
from fishbowl.report import audit, summarize
from fishbowl.selection import Config


def account():
    p, d, c = sample(1)
    p.frames[d[0]]["quality"] = 90
    p.frames[d[2]] = p.frames[d[0]]
    prices = pd.DataFrame(
        {"short": [100, 101, 102, 99, 101], "total": [100, 100, 101, 99, 100]}, index=d
    )
    return p, d, c, prices, Config(mode="quality", allocation="full10", reserve="short")


def test_reserve_is_not_double_spent_and_ledger_agrees():
    p, d, c, prices, cfg = account()
    a = run(p, cfg, indices=prices)
    b = run(p, cfg, indices=prices, hku=pytest.importorskip("hikyuu"))
    pd.testing.assert_frame_equal(a.daily, b.daily)
    audit(a)
    assert a.daily.reserve.iloc[0] == a.daily.reserve.iloc[2] == 0
    assert a.daily.reserve.iloc[1] > 800000 and a.daily.bond_pnl.iloc[1] < 0
    assert a.daily.bond_pnl.iloc[2] > 7000
    assert a.daily.nav.iloc[-1] == pytest.approx(
        a.daily.cash.iloc[-1] + a.daily.reserve.iloc[-1] + 100000
    )
    assert summarize(a)["avg_exposure"] < 0.1
    assert a.orders.iloc[0].quantity == 10000
    a.daily.loc[d[1], "reserve"] += 1
    with pytest.raises(ValueError):
        audit(a)


def test_year_switch_retains_positions_prior_return_and_high_water_mark():
    p, d, c, prices, cfg = account()
    dates = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06"])
    p.benchmark.index = prices.index = dates
    p.bars.index = p.bars.index.set_levels(dates, level=0)
    p.frames = {dates[0]: p.frames[d[0]], dates[3]: p.frames[d[2]]}
    p.limits = dict.fromkeys(dates, 10)
    prices.loc[dates[2] :, "short"] = 85
    y = {2020: cfg, 2021: replace(cfg, reserve="cash", guard=True)}
    r = run(p, cfg, indices=prices, yearly=y)
    assert r.daily.holdings.tolist() == [0, 1, 1, 1, 1]
    assert r.daily.bond_pnl.iloc[2] < -120000
    assert r.daily.reserve.iloc[2] == 0
    assert r.plans.target_cash.iloc[-1] == pytest.approx(0.975)
    assert r.orders.iloc[-1].reason == "reduce"
    assert r.orders.iloc[-1].date == dates[-1]
    assert r.daily.nav.iloc[-1] < 900000


def test_cannot_trade_reserve_without_index():
    p, d, c, prices, cfg = account()
    with pytest.raises(ValueError, match="index"):
        run(p, cfg)
    with pytest.raises(ValueError, match="index"):
        run(p, cfg, indices=prices.iloc[1:])


def test_initial_cash_is_denominator_even_when_first_date_not_rebalance():
    p, d, c, prices, cfg = account()
    p.frames.clear()
    result = run(p, cfg, indices=prices)
    assert result.daily.nav.iloc[0] == cfg.cash
    assert result.daily.bond_fees.iloc[1] == 190
    assert summarize(result)["return"] == pytest.approx(result.daily.nav.iloc[-1] / cfg.cash - 1)
