import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import run
from fishbowl.report import audit
from fishbowl.selection import Config


def test_monthly_plan_keeps_v1_cap_and_next_day_account():
    from fishbowl.engine import Basket

    p, d, c = sample()
    b = {d[0]: Basket(c, 20, 0.85, False), d[2]: Basket([], 20, 0.85, False)}
    r = run(p, Config(risk=False), baskets=b)
    assert list(r.daily.holdings) == [0, 12, 12, 0, 0]
    assert (r.orders.date > r.orders.signal).all()
    assert r.daily.cash.iloc[1] > 480000
    audit(r, limit=20)
    with pytest.raises(ValueError):
        audit(r)
    with pytest.raises(ValueError):
        Basket(c, 10, 0.85, False)


def test_grid_and_budget():
    from fishbowl.v3 import grid, plan

    assert len(grid()) == 160
    d = pd.Timestamp("2020-01-31")
    z = plan({d: ["A", "B"]}, 40, "D")
    assert z[d].budget == 0.85 and z[d].limit == 40
    assert plan({d: []}, 10, "H")[d].guard


def test_yearly_rule_uses_past_three_years():
    from fishbowl.v3 import elect

    rows = pd.DataFrame(
        [
            dict(
                year=y, variant=v, sharpe=1.0, max_dd=-0.1, cagr=0.1 if v == "A" else 0.2, trades=10
            )
            for y in range(2020, 2026)
            for v in "AB"
        ]
    )
    rules = elect(rows)
    assert rules[2020] == "B"
    rows.loc[rows.year == 2021, "cagr"] = [0.3, 0.1]
    other = elect(rows)
    assert other[2020] == rules[2020] and other[2021] == "A"


def test_slices_include_previous_close():
    from fishbowl.v3 import window

    n = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.to_datetime(["2019-12-31", "2020-01-02", "2020-12-31", "2021-01-04"]),
    )
    assert list(window(n, 2020, 2020)) == [1, 2, 3]


def test_walk_changes_policy_only_on_new_month_end():
    from fishbowl.v3 import switching

    days = pd.to_datetime(["2019-12-31", "2020-01-31", "2020-12-31", "2021-01-29", "2022-01-31"])
    orders = {x: dict.fromkeys(days, x) for x in ("A", "B")}
    result = switching(orders, {2020: "A", 2021: "B"})
    assert result == {days[1]: "A", days[2]: "A", days[3]: "B"}


def test_failure_on_any_window():
    from fishbowl.v3 import gates

    rows = pd.DataFrame(
        dict(
            scenario=["fixed"] * 3 + ["walk"],
            window=["validation", "test", "all", "later"],
            meets=[True, True, True, False],
        )
    )
    assert not all(gates(rows).values())
    rows.loc[3, "meets"] = True
    assert all(gates(rows).values())


def test_long_halt_must_resolve_with_same_exit():
    p, d, c = sample()
    r = run(p, Config())
    sell = r.orders.query("side=='sell'").iloc[0]
    stuck = pd.DataFrame([sell.to_dict()] * 253)
    stuck["date"] = pd.bdate_range(sell.date, periods=253)
    stuck["status"] = "blocked"
    r.orders = stuck
    with pytest.raises(ValueError, match="prolonged halt"):
        audit(r, limit=40, allow_resolved=True)
    r.orders.loc[252, "status"] = "filled"
    audit(r, limit=40, allow_resolved=True)
    with pytest.raises(ValueError):
        audit(r)


def test_delist_marks_loss_on_event_not_last_quote():
    p, d, c = sample(1)
    p.writeoffs = {d[3]: [c[0]]}
    p.bars.loc[(d[3], c[0]), "trading"] = False
    r = run(p, Config(risk=False))
    assert list(r.daily.holdings) == [0, 1, 1, 0, 0]
    assert r.daily.nav.iloc[2] - r.daily.nav.iloc[3] == 100000
    assert r.closed.pnl.iloc[0] < -100000
    assert len(r.orders) == 1
