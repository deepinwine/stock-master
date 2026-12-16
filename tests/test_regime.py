import numpy as np
import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import Basket


def test_votes_need_history_and_no_future_or_equality():
    from fishbowl.regime import votes

    days = pd.bdate_range("2016-01-01", periods=123)
    price = pd.Series(10.0, index=days)
    price.iloc[-3:] = [11.0, 9.0, 10.0]
    score = votes(price, days[-4:])
    assert score.tolist() == [0, 2, 0, 0]
    price.iloc[-1] = 1000.0
    assert votes(price, days[-4:]).iloc[:-1].equals(score.iloc[:-1])
    with pytest.raises(ValueError, match="history"):
        votes(price, days[:1])
    price.iloc[-61] = 12.0
    price.iloc[-1] = 11.0
    assert votes(price, days[-1:]).item() == 1


def test_enhance_within_day_and_missing_neutral():
    from fishbowl.regime import blend

    x = pd.DataFrame(
        dict(
            date=pd.to_datetime(["2021-01-29"] * 3 + ["2021-02-26"]),
            raw=[3, 2, 1, 0],
            roe=[0, 2, np.nan, 10],
            growth=[0, 2, np.nan, 10],
            earnings_yield=[0, 2, np.nan, 10],
            cash_quality=[0, 2, np.nan, 10],
        )
    )
    score = blend(x)
    assert score.iloc[0] == pytest.approx(0.7 + 0.3 * 0.5)
    assert score.iloc[1] == pytest.approx(0.7 * 2 / 3 + 0.3)
    assert score.iloc[2] == pytest.approx(0.7 / 3 + 0.3 * 0.5)
    assert score.iloc[3] == pytest.approx(1.0)


def test_routes_and_partial_liquidation():
    from fishbowl.regime import route
    from fishbowl.v3 import simulate

    panel, days, codes = sample()
    dates = days[[0, 1, 2]]
    attack = {d: Basket(codes[:2], 10, 1, False) for d in dates}
    defense = {d: Basket(codes[2:4], 30, 0.85, False) for d in dates}
    both = dict(attack=attack, defense=defense)
    orders = route(pd.Series([2, 1, 0], index=dates), {"raw": both, "plus": both})
    assert len(orders) == 10
    assert orders["switch"][days[0]] == attack[days[0]]
    assert orders["cash_plus"][days[1]] == defense[days[1]]
    assert orders["half"][days[2]].budget == 0.425
    assert orders["defense"][days[2]].budget == 0.85
    assert orders["cash"][days[2]].codes == []
    panel.bars.loc[(days[3], codes[2]), "can_sell"] = False
    result = simulate(panel, orders["cash"])
    assert list(result.daily.holdings) == [0, 2, 2, 1, 0]
    assert result.daily.nav.iloc[-1] == result.daily.cash.iloc[-1]


def test_raw_uses_model_eligibility_and_ties():
    from fishbowl.regime import baskets

    d = pd.Timestamp("2018-04-30")
    rows = pd.DataFrame(dict(date=[d] * 3, code=["B", "C", "A"], F=[2.0, np.nan, 2.0], cap=1.0))
    from test_filings import report

    from fishbowl.filings import normalize

    base, enhanced, coverage = baskets(
        rows, normalize([report(2017, "2018-03-30", "2018-03-30")]), "F", 30
    )
    assert base[d].codes == enhanced[d].codes == ["A", "B"]
    assert coverage[0]["candidates"] == 2 and coverage[0]["complete"] == 0
