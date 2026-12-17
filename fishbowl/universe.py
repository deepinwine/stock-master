"""Monthly investible universes from local, read-only historical snapshots."""

import io
import json
import sqlite3
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _align
from .engine import Panel

POOLS = ("300", "500", "800", "1000", "1800")
START = "2015-07-01"
END = "2026-07-31"


def members(days, intervals, count):
    # Use one continuous entity key. 302132 already carries pre-rename bars.
    rows = [set() for _ in days]
    for code, start, end in intervals[["code", "start", "end"]].itertuples(index=False, name=None):
        code = {"SZ300114": "SZ302132", "SH601313": "SH601360"}.get(code, code)
        lo, hi = days.searchsorted(start), days.searchsorted(end, side="right")
        for i in range(lo, hi):
            rows[i].add(code)
    for day, row in zip(days, rows, strict=True):
        if len(row) != count:
            raise ValueError(f"Invalid membership {count} {day}: {len(row)}")
    return rows


def universe(archive, dates):
    files = {f"qlib_bin/instruments/csi{n}.txt": n for n in (300, 500, 1000)}
    groups = {}
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            if m.name not in files or not m.isfile():
                continue
            n = files[m.name]
            t = pd.read_csv(
                io.BytesIO(tar.extractfile(m).read()),
                sep=r"\s+",
                names=["code", "start", "end"],
                parse_dates=["start", "end"],
            )
            groups[n] = members(dates, t, n)
    records = []
    for i, day in enumerate(dates):
        seen = set()
        for n in files.values():
            names = groups[n][i]
            if seen & names:
                raise ValueError(f"Overlapping pools {day}")
            seen.update(names)
            records.extend((day, c, str(n)) for c in sorted(names))
    return pd.DataFrame(records, columns=["date", "code", "pool"])


def capital(days, events):
    """Effective outstanding shares and cash paid per share in trailing 365 days."""
    ix = days.union(events.index).sort_values()
    w = events.reindex(ix)
    shares = w[["totalCount", "freeCount"]].where(lambda x: x > 0).ffill() * 10000
    dividends = w.bonus.fillna(0).rolling("365D").sum() / 10000
    return pd.DataFrame(
        dict(total=shares.totalCount, floating=shares.freeCount, dividend=dividends)
    ).loc[days]


def monthly(a, dates, events, market):
    active = a.trading & a.volume.gt(0)
    b = a.loc[active]
    r = b.close / b.preclose - 1
    price = (1 + r).cumprod()
    m = market.reindex(b.index)
    weight = capital(dates, events)
    x = pd.DataFrame(
        dict(
            turn=b.turn.where(b.turn >= 0).rolling(20).mean(),
            vol=r.rolling(20).std(),
            rev=price.pct_change(20, fill_method=None),
            illiq=(r.abs() / b.amount).rolling(20).mean(),
            beta=r.rolling(20).cov(m) / m.rolling(20).var().where(lambda v: v > 1e-14),
            high52=price / price.rolling(252).max(),
            momentum=price.shift(20) / price.shift(120) - 1,
            amount=b.amount,
            avg5=b.amount.rolling(5).mean(),
            history=np.arange(1, len(b) + 1),
            st=b.st,
        ),
        index=b.index,
    ).reindex(dates)
    x["cap"] = a.close.reindex(dates) * weight.total
    x["float_cap"] = a.close.reindex(dates) * weight.floating
    x["yield_ttm"] = weight.dividend / a.close.reindex(dates)
    # Training labels are next open to following month's next open, never features.
    enter = (price * b.open / b.close).reindex(a.index).shift(-1).reindex(dates)
    x["target"] = enter.shift(-1) / enter - 1
    x["realized"] = a.index.to_series().shift(-1).reindex(dates).shift(-1)
    return x.replace([np.inf, -np.inf], np.nan)


def stock_weights(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        events = pd.read_sql_query(
            """SELECT m.market || s.code AS code, w.date, w.bonus,
                  w.totalCount, w.freeCount FROM stkWeight w
                  JOIN Stock s USING(stockid) JOIN Market m USING(marketid)
                  WHERE m.market IN ('SH','SZ') ORDER BY w.date""",
            db,
        )
    events["date"] = pd.to_datetime(events.date, format="%Y%m%d")
    if events.date.max() < pd.Timestamp(END):
        raise ValueError("Incomplete Hikyuu weight history")
    events = events[events.date <= END]
    return events.set_index("date")


def daily_returns(bars):
    valid = bars.loc[bars.trading, ["close", "preclose"]].to_numpy(float)
    if not np.isfinite(valid).all() or (valid <= 0).any():
        raise ValueError("Invalid history for volatility")
    return (bars.close / bars.preclose - 1).where(bars.trading, 0.0)


def snapshots(folder, weights, *, with_returns=False):
    import duckdb

    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        idx = (
            db.sql("""SELECT trade_date AS date, close FROM index_daily
        WHERE baostock_code='sh.000300' AND trade_date >= '2013-01-01'
        ORDER BY 1""")
            .df()
            .set_index("date")
            .close
        )
        idx.index = idx.index.as_unit("ns")
        cal = idx.index
        valid = db.sql("""SELECT calendar_date FROM trade_calendar WHERE is_trading_day=1
            AND calendar_date BETWEEN '2013-01-01' AND '2026-08-01' ORDER BY 1""").df()
        if not pd.DatetimeIndex(valid.calendar_date).as_unit("ns").equals(cal[cal <= END]) or cal[
            -1
        ] <= pd.Timestamp(END):
            raise ValueError("Incomplete calendar")
        dates = cal[:-1][cal[:-1].to_period("M") != cal[1:].to_period("M")]
        dates = dates[(dates >= START) & (dates <= END)]
        pool = universe(folder / "qlib_bin.tar.gz", dates)
        codes = sorted(set(pool.code) | {"SH600150", "SH601598"})
        db.register(
            "requested",
            pd.DataFrame(
                dict(
                    code=codes,
                    security_id=[
                        ("CN:SSE:" if c.startswith("SH") else "CN:SZSE:") + c[2:] for c in codes
                    ],
                )
            ),
        )
        sectors = db.sql("""SELECT code,snap_date AS date,industry FROM industry
            JOIN requested USING(security_id) ORDER BY 2""").df()
        sectors["industry"] = sectors.industry.str.split("-").str[0].replace("", np.nan)
        industries = sectors.pivot(index="date", columns="code", values="industry")
        industries.index = industries.index.as_unit("ns")
        industries = industries.ffill().reindex(dates, method="ffill")
        events = stock_weights(weights)
        if events.index.hasnans or events.reset_index().duplicated(["date", "code"]).any():
            raise ValueError("Invalid stock weight keys")
        groups = dict(tuple(events.groupby("code")))
        returns = idx.pct_change(fill_method=None)
        sessions = cal[(cal >= "2017-01-01") & (cal <= END)]
        if with_returns:
            risk_dates = cal[(cal >= "2016-01-01") & (cal <= END)]
            history = np.full((len(risk_dates), len(codes)), np.nan)
        fields = "open close preclose trading can_buy can_sell".split()
        quotes = {
            f: np.zeros((len(sessions), len(codes)), dtype=bool if i > 2 else float)
            for i, f in enumerate(fields)
        }
        factors = {}

        for lo in range(0, len(codes), 500):
            block = pd.DataFrame({"code": codes[lo : lo + 500]})
            db.register("chunk", block)
            prices = db.sql("""SELECT code,trade_date AS date,open,high,low,close,preclose,volume,
                amount,turn,tradestatus=1 AS trading,isST=1 AS st FROM bars
                JOIN requested USING(security_id) JOIN chunk USING(code)
                WHERE trade_date>='2013-01-01' ORDER BY code,trade_date""").df()
            prices["date"] = prices.date.dt.as_unit("ns")
            for code, bars in prices.groupby("code"):
                a = _align(bars.set_index("date"), cal, code)
                w = groups.get(code, events.iloc[:0])
                x = monthly(a, dates, w, returns)
                x["industry"] = industries.get(code)
                factors[code] = x
                part = a.loc[sessions]
                j = codes.index(code)
                if with_returns:
                    history[:, j] = daily_returns(a.loc[risk_dates])
                for f in fields:
                    quotes[f][:, j] = part[f].values
            print("loaded", len(factors), "/", len(codes), flush=True)
    if len(factors) != len(codes):
        raise ValueError(f"No prices for {set(codes) - set(factors)}")
    raw = pd.concat(factors, names=["code", "date"]).reset_index()
    frame = pool.merge(raw, on=["date", "code"], validate="one_to_one")
    tri = pd.DataFrame(json.loads((folder / "tri.json").read_text())["data"])
    tri.index = pd.to_datetime(tri.tradeDate, format="%Y%m%d")
    benchmark = tri.close.reindex(sessions)
    if not tri.indexCode.eq("H00300").all() or not (benchmark > 0).all():
        raise ValueError("Incomplete H00300 benchmark")
    quotes["atr"] = np.zeros_like(quotes["trading"])
    quotes["breakdown"] = quotes["atr"]
    panel = Panel(
        pd.DataFrame(),
        {},
        {},
        benchmark,
        {
            pd.Timestamp("2019-01-18"): [("SH600270", "SH601598", 3.8225)],
            pd.Timestamp("2025-09-16"): [("SH601989", "SH600150", 0.1339)],
        },
        symbols=codes,
        writeoffs={
            pd.Timestamp("2024-08-12"): ["SZ000982"],
            pd.Timestamp("2024-08-28"): ["SH600297"],
        },
    )
    panel.quotes = quotes
    if with_returns:
        return frame, panel, pd.DataFrame(history, index=risk_dates, columns=codes)
    return frame, panel
