import pandas as pd
import pytest

from fishbowl.engine import Basket, Panel
from fishbowl.v3 import simulate


def account(blocked=False):
    d = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"])
    idx = pd.MultiIndex.from_product([d, list("ABC")], names=["date", "code"])
    bars = pd.DataFrame(
        dict(
            open=10.0,
            close=10.0,
            preclose=10.0,
            trading=True,
            can_buy=True,
            can_sell=True,
            atr=0.2,
            breakdown=False,
        ),
        index=idx,
    )
    bars.at[(d[3], "A"), "can_sell"] = not blocked
    bars.at[(d[3], "C"), "close"] = 9.0
    bars.at[(d[4], "C"), "preclose"] = 9.0
    bars.at[(d[4], "C"), "close"] = 12.0
    bars.at[(d[4], "B"), "close"] = 11.0
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=d))
    dates = d[::2]
    sides = {
        "attack": {s: Basket([c], 1, 0.5, False) for s, c in zip(dates, "ABB", strict=True)},
        "defense": {s: Basket(["C"], 1, 0.5, False) for s in dates},
    }
    route = dict(zip(dates, ["attack", "defense", "attack"], strict=True))
    result = simulate(panel, {s: sides[k][s] for s, k in route.items()})
    return panel, sides, route, result


def test_net_effect_uses_new_ranking_and_daily_path():
    from fishbowl.counterfactual import replay

    panel, sides, route, actual = account()
    row, last = replay(panel, sides, route, actual)
    assert not last["complete"] and last["signal"] == max(route)
    assert row["direction"] == "attack_to_defense"
    assert row["stay_return"] > 0.04  # old sleeve rotates A to B
    assert row["actual_return"] > 0.09
    assert row["delta_pnl"] == pytest.approx(49900.0)
    assert row["delta_return"] == pytest.approx(49900 / 999599.93)
    assert row["actual_max_dd"] == pytest.approx(actual.daily.nav.iloc[3] / 999599.93 - 1)
    assert row["actual_fees"] == pytest.approx(actual.orders.fees.iloc[1:].sum())
    assert row["actual_stamp"] == pytest.approx(499.75)
    assert row["actual_slip"] == pytest.approx((50000 + 49900) * 0.005)
    assert row["actual_cost"] == pytest.approx(row["actual_fees"] + row["actual_slip"])
    assert row["delta_cost"] == pytest.approx(0)


def test_skip_blocked_buys_and_charge_delayed_exit():
    from fishbowl.counterfactual import replay

    row, _ = replay(*account(blocked=True))
    assert row["actual_fills"] == 1
    assert row["actual_stamp"] == pytest.approx(499.75)
    assert row["delta_return"] == 0


def test_detect_divergence_before_switch():
    from fishbowl.counterfactual import replay

    panel, sides, route, result = account()
    result.holdings.loc[0, "quantity"] += 1
    with pytest.raises(ValueError, match="prefix"):
        replay(panel, sides, route, result)


def test_zero_events_have_no_win_rate():
    from fishbowl.counterfactual import aggregate

    rows = aggregate([])
    assert len(rows) == 2
    assert all(r["events"] == 0 and pd.isna(r["win_rate"]) for r in rows)


def test_packed_quotes_use_full_calendar_not_account_offset():
    import numpy as np

    from fishbowl.counterfactual import replay

    panel, sides, route, actual = account()
    cal = panel.benchmark
    packed = Panel(
        pd.DataFrame(),
        {},
        {},
        pd.concat([pd.Series(100.0, index=[cal.index[0] - pd.Timedelta(days=1)]), cal]),
        symbols=list("CBA"),
    )
    packed.quotes = {k: np.vstack([np.zeros(3), v[:, ::-1]]) for k, v in panel.quotes.items()}
    packed.quotes["open"][:, 1] = 11.0
    packed.quotes["open"][3, :] = 7.0
    row, _ = replay(packed, sides, route, actual)
    assert row["actual_slip"] == pytest.approx(499.50)
    assert row["stay_slip"] > row["actual_slip"]


def test_fractional_lot_gross_uses_engine_rounding():
    from fishbowl.counterfactual import _metrics
    from fishbowl.selection import Config

    panel, _, route, actual = account()
    signal, end = sorted(route)[1:]
    sell = actual.orders.side.eq("sell")
    actual.orders = actual.orders.loc[sell].copy()
    actual.orders["quantity"] = 1010
    actual.orders["price"] = 2.9985
    opening = panel.bars["open"].unstack()
    opening["A"] = 3.0
    row = _metrics(opening, actual, signal, end, Config())
    assert row["slip"] == pytest.approx(3030 - 3028.48)
