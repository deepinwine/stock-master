"""Build a dated panel from point-in-time daily bars, calendar and membership."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alternatives import inputs, ranks
from .engine import Panel
from .selection import regime, score
from .signals import budgets, features


def read_members(folder, cal):
    weekly = {}
    for p in sorted(Path(folder).glob("????-??-??.txt")):
        symbols = set(p.read_text().splitlines())
        if len(symbols) != 300:
            raise ValueError(f"Incomplete membership {p.name}")
        weekly[pd.Timestamp(p.stem)] = symbols
    return {d: weekly.get(d - pd.Timedelta(days=d.weekday()), set()) for d in cal}


def supplement(members, source):
    intervals = pd.read_csv(
        source, sep="\t", names=["code", "start", "end"], parse_dates=["start", "end"]
    )
    filled = []
    for day, codes in members.items():
        if not codes:
            fallback = set(intervals.loc[(intervals.start <= day) & (intervals.end >= day), "code"])
            if len(fallback) == 300:
                members[day] = fallback
                filled.append(day)
    return filled


def snapshot(folder, fallback=False):
    """Read a local, verified FREE_DATA_v0 snapshot; no extension or network access."""
    import duckdb

    folder = Path(folder)
    with duckdb.connect(
        str(folder / "market.duckdb"), read_only=True, config={"enable_external_access": False}
    ) as db:
        index = (
            db.sql("""SELECT trade_date AS date, close AS "index"
          FROM index_daily WHERE baostock_code='sh.000300' ORDER BY 1""")
            .df()
            .set_index("date")
        )
        tri = pd.DataFrame(json.loads((folder / "tri.json").read_text())["data"])
        tri.index = pd.to_datetime(tri.tradeDate, format="%Y%m%d")
        if not tri.index.is_unique or not tri.indexCode.eq("H00300").all():
            raise ValueError("Expected CSI 300 total return series (H00300)")
        index["benchmark"] = tri.close
        cal = (
            db.sql("""SELECT calendar_date FROM trade_calendar
          WHERE is_trading_day=1 ORDER BY 1""")
            .df()
            .iloc[:, 0]
        )
        if not index.index.equals(
            pd.DatetimeIndex(cal[cal.between(index.index.min(), index.index.max())])
        ):
            raise ValueError("Index calendar gap")
        members = read_members(folder / "members", index.index)
        if fallback:
            supplement(members, folder / "qlib_bin/instruments/csi300.txt")
        codes = sorted(set().union(*members.values()))
        if not codes:
            raise ValueError("No CSI 300 snapshots")
        mapping = pd.DataFrame(
            {
                "code": codes,
                "security_id": [
                    ("CN:SSE:" if c.startswith("SH") else "CN:SZSE:") + c[2:] for c in codes
                ],
            }
        )
        db.register("universe", mapping)
        bars = db.sql("""SELECT code, trade_date AS date, open, high, low, close, preclose,
             volume, amount, turn, tradestatus=1 AS trading, isST=1 AS st
             FROM bars JOIN universe USING(security_id) ORDER BY code, trade_date""").df()
        sectors = db.sql("""SELECT code, snap_date AS date,industry
             FROM industry JOIN universe USING(security_id) ORDER BY code,snap_date""").df()
    sectors["industry"] = sectors.industry.str.extract(r"^([A-Z]|[^-]+)", expand=False)
    industry = sectors.pivot(index="date", columns="code", values="industry").reindex(
        index.index, method="ffill"
    )

    def groups():
        for code, a in bars.groupby("code", sort=False):
            x = a.drop(columns="code").set_index("date")
            x["industry"] = industry[code].reindex(x.index) if code in industry else ""
            yield code, x

    return index, groups(), members


def from_csv(folder):
    """CSV input accepts other providers with the same data contract."""
    folder = Path(folder)
    index = pd.read_csv(folder / "calendar.csv", parse_dates=["date"]).set_index("date")
    bars = pd.read_csv(folder / "bars.csv", parse_dates=["date"], dtype={"code": str})
    members = read_members(folder / "members", index.index)
    return (
        index,
        {code: f.set_index("date").drop(columns="code") for code, f in bars.groupby("code")},
        members,
    )


def _align(a, cal, code):
    if a.index.has_duplicates:
        raise ValueError(f"Duplicate date for {code}")
    a = a.reindex(cal)
    for col in ("trading", "st"):
        if not a[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Invalid {code} {col}")
    a["trading"] = a.trading.eq(1)
    if a.st[a.trading].isna().any():
        raise ValueError(f"Missing ST status {code}")
    a["st"] = a.st.eq(1)
    prices = a.loc[
        a.trading, ["open", "high", "low", "close", "preclose", "volume", "amount"]
    ].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"Invalid prices or volume for {code}")
    # Conservative open-price proxies unless the provider supplies directional flags.
    wide = code.startswith("SH688") | (
        (cal >= pd.Timestamp("2020-08-24")) & code.startswith(("SZ300", "SZ301"))
    )
    width = np.where(wide, 0.2, np.where(a.st, 0.05, 0.1))
    for field, side in (("can_buy", 1), ("can_sell", -1)):
        if field in a:
            a[field] = a[field].eq(1) & a.trading
        else:
            boundary = np.floor(a.preclose * (1 + side * width) * 100 + 0.5000001) / 100
            a[field] = a.trading & (side * a.open < side * boundary)
    if "industry" not in a:
        a["industry"] = ""
    return a


def build(index, stocks, members, hku=None, scan_on=None, *, alternative=False):
    cal = index.index
    if not cal.is_monotonic_increasing or not cal.is_unique or len(cal) == 0:
        raise ValueError("Invalid trading calendar")
    if (
        not np.isfinite(index[["index", "benchmark"]]).all().all()
        or (index[["index", "benchmark"]] <= 0).any().any()
    ):
        raise ValueError("Incomplete index / benchmark")
    weeks = cal.to_period("W-SUN")
    # Do not turn a truncated sample's final Tuesday into a weekly close.
    ends = cal[:-1][weeks[:-1] != weeks[1:]]
    if cal[-1].weekday() == 4:
        ends = ends.union(cal[-1:])
    if scan_on is not None:
        if scan_on not in cal:
            raise ValueError("Scan date is not in the trading calendar")
        ends = ends.union(pd.DatetimeIndex([scan_on]))
    idx = index["index"]
    ma = idx.rolling(20).mean()
    conditions = (idx > ma).astype(int) + (ma > idx.rolling(60).mean()) + (ma > ma.shift(5))
    days = ends[ends >= cal[min(119, len(cal) - 1)]]
    membership = {d: members.get(d, set()) for d in days}
    tables, weekly = {}, {}
    for code, bars in stocks.items() if hasattr(stocks, "items") else stocks:
        a = _align(bars, cal, code)
        if not a.trading.any():
            continue
        f = features(a, hku)
        tables[code] = a[["open", "close", "preclose", "trading", "can_buy", "can_sell"]].join(
            f[["atr", "breakdown"]]
        )
        x = f.loc[days].copy()
        x["member"] = [code in membership[d] for d in days]
        x["industry"] = a.loc[days, "industry"]
        x["close"] = a.loc[days, "close"]
        if alternative:
            x = x.join(inputs(a, idx))
        weekly[code] = x
    if not tables:
        raise ValueError("No usable bars")

    def combine(parts):
        return pd.concat(parts, names=["code", "date"]).swaplevel().sort_index()

    raw = combine(weekly)
    active = raw.loc[raw.valid & raw.member]
    summary = active.above.groupby(level="date").agg(["size", "mean"])
    ranked = score(raw)
    if alternative:
        ranked = ranks(ranked)
    frames = {d: g.droplevel("date") for d, g in ranked.groupby(level="date")}
    limits = {}
    for d in days:
        frames.setdefault(d, ranked.iloc[:0].droplevel("date"))
        if (
            len(cal) < 120
            or d not in summary.index
            or summary.at[d, "size"] < 0.8 * len(membership[d])
            or frames[d].empty
        ):
            limits[d] = None
        else:
            limits[d] = regime(conditions.at[d], summary.at[d, "mean"])
    return Panel(
        combine(tables),
        frames,
        limits,
        index.benchmark,
        {
            pd.Timestamp("2011-08-31"): [("SH600631", "SH600827", 0.861)],
            pd.Timestamp("2013-09-18"): [("SZ000527", "SZ000333", 0.3447)],
            pd.Timestamp("2015-01-26"): [("SZ000562", "SZ000166", 2.049382716)],
            pd.Timestamp("2015-06-03"): [("SH600832", "SH600637", 1 / 3.05)],
            pd.Timestamp("2015-06-08"): [("SH601299", "SH601766", 1.10)],
            pd.Timestamp("2015-12-30"): [("SZ000024", "SZ001979", 1.6008)],
            pd.Timestamp("2025-09-16"): [("SH601989", "SH600150", 0.1339)],
        },
        budgets=budgets(idx).loc[days].to_dict("index"),
    )
