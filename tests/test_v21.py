import numpy as np
import pandas as pd
import pytest
from test_signals import bars

from fishbowl import signals
from fishbowl.selection import score


def test_trailing_risk_inputs_and_skipped_month():
    a = bars()
    a["close"] += np.sin(np.arange(len(a)))
    a["preclose"] = a.close.shift().fillna(a.close.iloc[0])
    r = a.close.pct_change(fill_method=None).tail(60)
    f = signals.features(a)
    assert f.iloc[-1].down60 == pytest.approx(np.sqrt(np.minimum(r, 0).pow(2).mean()))
    assert f.iloc[-1].sharpe60 == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert f.iloc[-1].relative == pytest.approx(a.close.iloc[-21] / a.close.iloc[-120] - 1)
    pd.testing.assert_frame_equal(signals.features(a.iloc[:-10]), f.iloc[:-10])


def test_risk_score_uses_same_day_and_neutral_missing_sharpe():
    a = bars()
    x = signals.features(a).tail(1).assign(member=True)
    g = pd.concat([x] * 3, ignore_index=True)
    g.index = pd.MultiIndex.from_product([[a.index[-1]], ["A", "B", "C"]], names=["date", "code"])
    g["sharpe60"] = [1, np.nan, 3]
    g["relative"] = [3, 2, 1]
    g["down60"] = [3, 2, 1]
    np.testing.assert_allclose(score(g).risk_score, [20, 50, 80])


def test_realized_budget_causal_and_capped():
    idx = pd.Series(np.arange(150.0) + 100)
    up = signals.budgets(idx)
    assert up.vol8.iloc[-1] == 1
    assert up.iloc[118].isna().all()
    assert signals.budgets(idx * 0 + 1).vol12.iloc[-1] == pytest.approx(0.3)
    idx.iloc[-1] *= 0.6
    crash = signals.budgets(idx)
    pd.testing.assert_frame_equal(up.iloc[:-1], crash.iloc[:-1])
    vol = idx.pct_change().tail(60).std() * np.sqrt(252)
    assert crash.vol8.iloc[-1] == pytest.approx(0.08 / vol)
    assert crash.vol12.iloc[-1] == pytest.approx(0.12 / vol)
    idx = pd.Series(np.arange(150.0) + 1000)
    idx.iloc[-1] = 1085
    assert signals.budgets(idx).vol12.iloc[-1] == pytest.approx(0.65)


def test_calendar_anchor_and_no_monthly_catchup():
    from fishbowl.engine import schedule

    d = pd.to_datetime(["2010-01-08", "2010-01-15", "2010-01-22", "2010-02-05", "2010-02-12"])
    assert schedule(d, "monthly") == {d[0], d[3]}
    assert schedule(d, "biweekly") == {d[0], d[2], d[3]}
    assert schedule(d[1:], "biweekly") == {d[2], d[3]}


def test_monthly_skips_buys_but_keeps_eligibility_and_risk_controls():
    from test_engine import sample

    from fishbowl.engine import run
    from fishbowl.selection import Config

    p, d, c = sample(3)
    p.frames[d[0]]["quality"] = 90
    p.frames[d[2]] = p.frames[d[0]].rename(index={c[0]: c[4]})
    p.bars.loc[(d[1], c[1]), "breakdown"] = True
    p.limits[d[0]] = 0
    cfg = Config(mode="quality", allocation="flat", cadence="monthly")
    r = run(p, cfg)
    assert list(r.orders.quantity) == [5000] * 5
    assert list(r.orders.reason.tail(2)) == ["breakdown", "eligibility"]
    assert list(r.daily.holdings) == [0, 3, 2, 1, 1]
    assert r.plans.target_cash.tolist() == [0.85]
    p.limits[d[0]] = None
    assert run(p, cfg).orders.empty


def test_budget_used_on_following_open_and_band_is_relative():
    from test_engine import sample

    from fishbowl.engine import run
    from fishbowl.selection import Config

    p, d, c = sample(1)
    p.frames[d[0]]["risk_score"] = 90
    p.frames[d[2]] = p.frames[d[0]]
    p.budgets = {d[0]: {"vol8": 0.5}, d[2]: {"vol8": 0.35}}
    cfg = Config(mode="risk", allocation="vol8", retention="wide", slip=0, commission=0, min_fee=0)
    r = run(p, cfg)
    assert list(r.orders.quantity) == [5000, 1500]
    assert list(r.orders.date) == [d[1], d[3]]
    p.budgets[d[2]]["vol8"] = 0.45
    assert len(run(p, cfg).orders) == 1
    p.budgets.clear()
    with pytest.raises(ValueError, match="budget"):
        run(p, cfg)


def test_invalid_policies():
    from fishbowl.selection import Config

    for kw in [
        dict(cadence="daily"),
        dict(allocation="vol20"),
        dict(cadence="monthly"),
        dict(allocation="flat"),
    ]:
        with pytest.raises(ValueError):
            Config(**kw)


def test_bailian_maps_on_first_tradable_day_of_new_shares():
    from fishbowl.data import build

    a = bars()
    idx = pd.DataFrame({"index": a.close, "benchmark": a.close}, index=a.index)
    p = build(idx, {"SH600631": a}, {d: {"SH600631"} for d in a.index})
    assert p.exchanges.get(pd.Timestamp("2011-08-31")) == [("SH600631", "SH600827", 0.861)]


@pytest.mark.parametrize("last,expected", [(2.68377601, 2.68377600), (2.68377603, 2.68377602)])
def test_half_tick_mean_rounds_to_even_on_both_paths(last, expected):
    h = pytest.importorskip("hikyuu")
    a = bars(20)
    a.loc[a.index[-20:-10], "close"] = last - 1e-8
    a.loc[a.index[-10:], "close"] = last
    a["preclose"] = a.close.shift().fillna(a.close.iloc[0])
    for backend in (h, None):
        assert signals.features(a, backend).ma20.iloc[-1] == expected
