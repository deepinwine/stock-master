import numpy as np
import pandas as pd
import pytest
from test_selection import pool
from test_signals import bars

from fishbowl.selection import Config, score, select
from fishbowl.signals import features


def test_skip_last_week_and_no_future():
    a = bars()
    x = features(a)
    assert x.skip.iloc[-1] == pytest.approx(a.close.iloc[-6] / a.close.iloc[-61] - 1)
    a.loc[a.index[-1], "close"] *= 1.15
    pd.testing.assert_series_equal(features(a).skip, x.skip)


def test_relative_quality_ranking():
    from fishbowl.data import build

    a = bars()
    idx = pd.DataFrame({"index": a.close, "benchmark": a.close}, index=a.index)
    b = build(idx, {"A": a}, {d: {"A"} for d in a.index}, scan_on=a.index[-1])
    f = b.frames[a.index[-1]]
    assert f.quality.iloc[0] == 50
    g = pd.concat([f] * 3, ignore_index=True)
    g.index = pd.MultiIndex.from_product([[a.index[-1]], ["A", "B", "C"]], names=["date", "code"])
    g["skip"] = [1, 2, 3]
    g["downside"] = g["drawdown"] = [3, 2, 1]
    np.testing.assert_allclose(score(g).quality, [0, 50, 100])


def test_ranking_switch_buffer_and_cap():
    a = pool()
    a["quality"] = a.score[::-1].to_numpy()
    assert list(select(a, [], 1, Config(mode="legacy"))) == ["S00"]
    assert list(select(a, [], 1, Config(mode="quality"))) == ["S20"]
    a["quality"] = a.score
    wide = Config(mode="quality", retention="wide")
    assert "S20" in select(a, ["S20"], 1, wide)
    assert "S20" not in select(a, ["S20"], 1, Config(mode="quality"))
    assert list(select(a, ["S20", "S01"], 1, wide)) == ["S01"]


def test_protection_not_stronger_than_risk_or_trend():
    a = pool()
    cfg = Config(mode="legacy", retention="protect")

    def pick(age, cap=1, blocked=()):
        return select(a, ["S20"], cap, cfg, blocked, ages={"S20": age})

    assert "S20" in pick(19)
    assert "S20" not in pick(20)
    assert not pick(3, 0)
    assert "S20" not in pick(3, blocked=["S20"])
    a.loc["S20", "trend"] = False
    assert "S20" not in pick(4)
    with pytest.raises(ValueError):
        Config(retention="protect")


def test_top_up_does_not_restart_protection():
    from fishbowl.engine import Panel, run

    cal = pd.bdate_range("2024-01-01", periods=23)
    f = pool()
    f.loc["S20", "score"] = 101
    frames = {cal[0]: f.copy()}
    f.loc["S20", "score"] = 50
    for i in (5, 10, 15, 19, 20):
        frames[cal[i]] = f
    q = pd.DataFrame(
        dict(
            open=10.0,
            preclose=10.0,
            close=10.0,
            trading=True,
            can_buy=True,
            can_sell=True,
            atr=1.0,
            breakdown=False,
        ),
        index=pd.MultiIndex.from_product([cal, f.index], names=["date", "code"]),
    )
    q.loc[(cal[6], "S20"), "open"] = 9.0
    p = Panel(q, frames, dict.fromkeys(cal, 1), pd.Series(100.0, index=cal))
    r = run(p, Config(mode="legacy", retention="protect"))
    assert (r.orders.reason == "retain").any()
    assert r.closed.iloc[0].days == 20
    assert r.closed.iloc[0].exit == cal[21]
