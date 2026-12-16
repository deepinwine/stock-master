import numpy as np
import pandas as pd


def pool():
    a = pd.DataFrame(index=[f"S{i:02}" for i in range(21)])
    a["score"] = np.arange(95, 74, -1, dtype=float)
    a["trend"] = a["base"] = a["breakout"] = True
    a["pullback"] = False
    a["industry"] = "A"
    a["atr"] = 1.0
    return a


def test_limits_and_buffer():
    from fishbowl.selection import Config, select

    a = pool()
    assert len(select(a, [], 4, Config())) == 4
    assert len(select(a, [], 10, Config(industry_limit=3))) == 3
    assert len(select(a.head(7), [], 10, Config())) == 7
    assert not select(a, [], 0, Config())
    a.loc["S14", "breakout"] = False
    p = select(a, ["S14", "S15"], 10, Config())
    assert len(p) == 10 and "S14" in p and "S15" not in p
    assert not select(a, [], 10, Config(mode="pullback"))


def test_invalid_breadth_freezes():
    from fishbowl.selection import regime

    assert regime(3, 0.72) == 10
    assert regime(2, 0.38) == 4
    assert regime(0, 0.30) == 0
    assert regime(3, float("nan")) is None


def test_rank_ready_and_ties():
    from fishbowl.selection import score

    a = pool().iloc[:10].copy()
    a["member"] = a["ready"] = True
    a["liquidity"] = range(10)
    for key in (
        "slope spread strength ret20 ret60 momentum upvol obv downside drawdown volatility".split()
    ):
        a[key] = 1.0
    a.index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2024-02-02")], a.index], names=["date", "code"]
    )
    f = score(a)
    assert len(f) == 9 and f.index[0][1] == "S01"
    assert np.allclose(f.score, 53.0)
    assert f.score.between(0, 100).all()


def test_single_mode_attribution():
    from fishbowl.selection import Config, select

    a = pool()
    a.loc["S00", "pullback"] = True
    assert select(a, [], 10, Config())["S00"] == "pullback"
    assert select(a, [], 10, Config(mode="breakout"))["S00"] == "breakout"
