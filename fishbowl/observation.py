"""Cash-only July close to August close observation, independent of model fitting."""

import json

import numpy as np
import pandas as pd

from .data import _align
from .engine import Panel
from .v3 import save, simulate

SIGNAL = pd.Timestamp("2026-07-31")
LAST = pd.Timestamp("2026-08-31")


def panel_for(bars, benchmark, codes):
    dates = benchmark.index
    if (
        not dates.equals(pd.bdate_range(SIGNAL, LAST))
        or not (np.isfinite(benchmark) & benchmark.gt(0)).all()
    ):
        raise ValueError("Incomplete August calendar or benchmark")
    if not codes or set(bars.code) != codes or bars.trading.isna().any():
        raise ValueError("Incomplete August quotes or status")
    prices = {}
    for code, group in bars.groupby("code"):
        x = group.set_index("date").sort_index()
        if not x.index.equals(dates):
            raise ValueError("Missing August dates")
        prices[code] = _align(x, dates, code)
    table = pd.concat(prices, names=["code", "date"]).swaplevel().sort_index()
    table["atr"] = 0.0
    table["breakdown"] = False
    return Panel(table, {}, {}, benchmark)


def load_panel(folder, codes):
    import duckdb

    mapping = pd.DataFrame(
        [
            dict(code=c, security_id=("CN:SSE:" if c.startswith("SH") else "CN:SZSE:") + c[2:])
            for c in sorted(codes)
        ]
    )
    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        db.register("selected", mapping)
        cal = db.sql("""SELECT calendar_date FROM trade_calendar WHERE is_trading_day=1
                   AND calendar_date BETWEEN '2026-07-31' AND '2026-08-31' ORDER BY 1""").df()
        bars = db.sql("""SELECT code,trade_date AS date,open,high,low,close,preclose,volume,
                    amount,tradestatus=1 AS trading,isST=1 AS st FROM bars JOIN selected USING(security_id)
                    WHERE trade_date BETWEEN '2026-07-31' AND '2026-08-31'""").df()
    bars["date"] = bars.date.dt.as_unit("ns")
    dates = pd.DatetimeIndex(cal.calendar_date).as_unit("ns")
    tri = pd.DataFrame(json.loads((folder / "tri.json").read_text())["data"])
    tri.index = pd.to_datetime(tri.tradeDate, format="%Y%m%d")
    if not tri.indexCode.eq("H00300").all() or not tri.index.is_unique:
        raise ValueError("Invalid benchmark series")
    return panel_for(bars, tri.close.reindex(dates), codes)


def evaluate(panel, order, hku):
    if SIGNAL not in order:
        raise ValueError("Missing July decision")
    basket = order[SIGNAL]
    r = simulate(panel, {SIGNAL: basket}, hku=hku, start=SIGNAL, end=LAST)
    d = r.daily
    if (
        d.holdings.iloc[0]
        or len(r.orders) != len(basket.codes)
        or not r.orders.date.eq(d.index[1]).all()
        or not r.orders.signal.eq(SIGNAL).all()
        or not r.orders.side.eq("buy").all()
    ):
        raise ValueError("Unverified August opening orders")
    return {
        "signal": SIGNAL,
        "first": d.index[1],
        "last": d.index[-1],
        "sessions": len(d) - 1,
        "targets": len(basket.codes),
        "bought": int(r.orders.status.eq("filled").sum()),
        "return": d.nav.iloc[-1] / d.nav.iloc[0] - 1,
        "benchmark": d.benchmark.iloc[-1] / d.benchmark.iloc[0] - 1,
        "max_dd": (d.nav / d.nav.cummax() - 1).min(),
    }


def observe(folder, orders, out, hku):
    codes = {c for order in orders.values() for c in order[SIGNAL].codes}
    try:
        panel = load_panel(folder, codes)
        rows = [dict(variant=key, **evaluate(panel, order, hku)) for key, order in orders.items()]
    except (ValueError, RuntimeError) as exc:
        print("August unavailable:", exc, flush=True)
        return {"available": False, "reason": str(exc)}
    save(rows, out, "august")
    return {"available": True, "sessions": len(panel.benchmark) - 1}
