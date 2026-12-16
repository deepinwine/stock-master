import numpy as np
import pandas as pd
import pytest
from test_signals import bars

from fishbowl import signals
from fishbowl.selection import Config, score


def test_staircase_includes_edges():
    from fishbowl.capital import brake

    assert [brake(x, 100) for x in [95, 94, 90, 87, 75, 92, 100]] == [
        1,
        0.75,
        0.5,
        0.25,
        0.25,
        0.75,
        1,
    ]


def test_efficiency_and_ranking():
    a = bars()
    a["close"] += np.sin(np.arange(len(a)))
    a["preclose"] = a.close.shift().fillna(20)
    f = signals.features(a)
    pd.testing.assert_frame_equal(f.iloc[:-4], signals.features(a.iloc[:-4]))
    assert f.iloc[-1].efficiency == pytest.approx(
        (a.close.iloc[-1] - a.close.iloc[-61]) / a.close.diff().abs().tail(60).sum()
    )
    g = pd.concat([f.tail(1)] * 3, ignore_index=True).assign(member=True)
    g.index = pd.MultiIndex.from_product([[a.index[-1]], list("ABC")], names=["date", "code"])
    g["efficiency"] = g["relative"] = [1, 2, 3]
    g["distance"] = [3, 2, 1]
    np.testing.assert_allclose(score(g).efficient, [0, 50, 100])
    assert Config(mode="efficient", allocation="trend").rank_field == "efficient"
    assert signals.budgets(a.close).trend.iloc[-1] == 1


def test_index_requires_exact_coverage():
    from fishbowl.capital import aligned

    d = pd.date_range("2020-01-01", periods=3)
    a = pd.DataFrame(dict(tradeDate=d.strftime("%Y%m%d"), indexCode="H11001", close=[100, 101, 99]))
    assert list(aligned(a, d, "H11001")) == [100, 101, 99]
    for invalid in [a.iloc[1:], pd.concat([a, a]), a.assign(close=-1), a.assign(indexCode="bad")]:
        with pytest.raises(ValueError):
            aligned(invalid, d, "H11001")


def test_reserve_charges_both_sides_and_applies_return_only_after_buy():
    from fishbowl.capital import Reserve

    r = Reserve()
    buy = r.settle(100000, 100000, "total", 0.2, 1, False, 1)
    assert r.value == 94981 and buy == 5000 and r.fee == 19
    assert r.settle(5000, 100000, "total", -0.01, 3, False, 1) == 5000
    assert r.value == round(94981 * (1 - 0.01 - 0.003 * 3 / 365.25), 2)
    redeemed = r.settle(5000, 100000, "total", 0, 1, True, 1)
    assert redeemed == 99009.27 and r.value == 0 and r.fee > 18
    assert r.turnover > 93000
    assert r.settle(redeemed, redeemed, "cash", 0, 1, False, 1) == redeemed
    assert r.value == 0 and r.fee == 0
