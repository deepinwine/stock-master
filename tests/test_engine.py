import numpy as np
import pandas as pd
import pytest

from fishbowl.selection import Config


def sample(n=3):
    from fishbowl.engine import Panel

    days = pd.to_datetime(["2024-04-03", "2024-04-08", "2024-04-12", "2024-04-15", "2024-04-16"])
    codes = [f"SH{i:06d}" for i in range(12)]
    i = pd.MultiIndex.from_product([days, codes], names=["date", "code"])
    bars = pd.DataFrame(
        dict(
            open=10.0,
            close=10.0,
            preclose=10.0,
            trading=True,
            can_buy=True,
            can_sell=True,
            atr=0.4,
            breakdown=False,
        ),
        index=i,
    )
    x = pd.DataFrame(
        dict(
            score=90.0,
            slope=1.0,
            trend=True,
            base=True,
            breakout=True,
            pullback=False,
            industry="A",
            atr=0.4,
        ),
        index=codes[:n],
    )
    return (
        Panel(
            bars,
            {days[0]: x, days[2]: x.iloc[:0]},
            dict.fromkeys(days, 10),
            pd.Series(100.0, index=days),
        ),
        days,
        codes,
    )


def test_next_open_and_empty_target():
    from fishbowl.engine import run

    p, d, c = sample(7)
    r = run(p, Config(slip=0))
    assert list(r.daily.holdings) == [0, 7, 7, 0, 0]
    assert np.isclose(r.daily.cash.iloc[1], 299790)
    assert r.daily.nav.iloc[-1] == 998880
    assert r.orders.iloc[0].signal == d[0] and r.orders.iloc[0].date == d[1]
    assert len(r.closed) == 7


def test_failed_sale_blocks_slot_retry():
    from fishbowl.engine import run

    p, d, c = sample(10)
    p.frames[d[2]] = p.frames[d[0]].rename(index={c[0]: c[10]})
    p.bars.loc[(d[3], c[0]), "can_sell"] = False
    r = run(p, Config())
    assert list(r.daily.holdings) == [0, 10, 10, 10, 9]
    assert "slots" in set(r.orders.status)
    assert r.daily.cash.min() >= 0


def test_no_buy_retry_no_future_close():
    from fishbowl.engine import run

    p, d, c = sample(2)
    p.bars.loc[(d[1], c[1]), "can_buy"] = False
    r = run(p, Config())
    assert r.daily.holdings.iloc[2] == 1
    p.bars.loc[(d[1], c[0]), "close"] = 25.0
    after = run(p, Config())
    pd.testing.assert_frame_equal(r.orders.iloc[:2], after.orders.iloc[:2])


def test_outage_preserves_positions():
    from fishbowl.engine import run

    p, d, c = sample()
    p.limits[d[2]] = None
    r = run(p, Config(market=False))
    assert r.daily.holdings.iloc[-1] == 3
    assert r.daily.paused.sum() == 1


def test_split_preserves_wealth():
    from fishbowl.engine import run

    p, d, c = sample(1)
    p.bars.loc[(slice(d[2], None), c[0]), ["preclose", "open", "close"]] = 5.0
    r = run(p, Config(slip=0))
    assert r.daily.nav.iloc[2] == r.daily.nav.iloc[1]
    assert r.orders.iloc[-1].quantity == 20000


def test_hku_cash_ledger():
    from fishbowl.engine import run

    h = pytest.importorskip("hikyuu")
    p, d, c = sample(2)
    p.bars.loc[(slice(d[2], None), c[0]), ["preclose", "open", "close"]] = 5.0
    assert run(p, Config(), hku=h).daily.nav.iloc[-1] > 990000


def test_conversion_replaces_stale_position_and_carries_exit():
    from fishbowl.engine import run

    h = pytest.importorskip("hikyuu")
    p, d, c = sample(1)
    p.bars.loc[(slice(d[2], None), c[0]), "trading"] = False
    p.exchanges = {d[4]: [(c[0], c[1], 0.5)]}
    r = run(p, Config(slip=0), hku=h)
    assert r.orders.iloc[-1].code == c[1]
    assert r.orders.iloc[-1].quantity == 5000
    assert r.daily.holdings.iloc[-1] == 0
    assert r.daily.nav.iloc[-1] == 949905


def test_star_minimum_lot_and_small_full_exit():
    from fishbowl.engine import run

    p, d, c = sample(1)
    code = "SH688123"
    p.bars = p.bars.rename(index={c[0]: code}, level="code")
    p.frames[d[0]] = p.frames[d[0]].rename(index={c[0]: code})
    p.bars.loc[(slice(d[2], None), code), ["preclose", "open", "close"]] = 20
    assert run(p, Config(cash=10_000)).daily.holdings.max() == 0
    assert list(run(p, Config(cash=20_000)).orders.quantity) == [200, 100]


def test_odd_lot_rounding_does_not_compound_in_hku():
    from fishbowl.engine import run

    h = pytest.importorskip("hikyuu")
    p, d, c = sample(2)
    # Simulated share conversion: 10,000 shares become 20,342 shares.
    for code in c[:2]:
        p.bars.loc[(d[2], code), "preclose"] = 100000 / 20342
        p.bars.loc[(d[3], code), "open"] = 5.0175
    cfg = Config(slip=0)
    result = run(p, cfg, hku=h)
    plain = run(p, cfg)
    pd.testing.assert_frame_equal(result.daily, plain.daily)
    assert list(result.orders.quantity.tail(2)) == [20342, 20342]
    assert result.orders.price.iloc[-1] == 5.0175
