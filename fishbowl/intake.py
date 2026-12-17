"""Isolated BaoStock snapshots and point-in-time coverage audit; no strategy reads these files."""

import argparse
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .coverage36 import calendar_and_members, tri
from .universe import universe
from .v3 import digest, save


def validate(frame, field, day):
    dates = pd.to_datetime(frame[field], format="%Y-%m-%d")
    valid = dates.le(pd.Timestamp(day)) if field == "updateDate" else dates.eq(pd.Timestamp(day))
    if frame.empty or not valid.all():
        raise ValueError(f"Missing or incorrect date: {day}")
    if frame.code.duplicated().any():
        raise ValueError("duplicate code")


def record(file, frame):
    with file.open("x", encoding="utf-8") as stream:
        frame.to_csv(stream, index=False)


def rows(query):
    data = []
    while query.error_code == "0" and query.next():
        data.append(query.get_row_data())
    if query.error_code != "0" or not data:
        raise ValueError(f"Missing endpoint data: {query.error_msg}")
    return pd.DataFrame(data, columns=query.fields)


def collect(folder, kind):
    import baostock as bs

    socket.setdefaulttimeout(30)
    if bs.login().error_code != "0":
        raise RuntimeError("BaoStock unavailable")
    try:
        cal = rows(bs.query_trade_dates("2026-09-24", "2026-12-17"))
        calpath = folder / "calendar.csv"
        if not calpath.exists():
            record(calpath, cal)
        days = cal.loc[cal.is_trading_day == "1", "calendar_date"].tolist()
        priority = list({d[:7]: d for d in days}.values())
        queue = [days[0], *reversed(priority)]
        if kind == "bars":
            queue.extend(reversed(days))
        for day in dict.fromkeys(queue):
            file = folder / f"{kind}-{day}.csv"
            if file.exists():
                continue
            fn = bs.query_daily_history_k_AStock if kind == "bars" else bs.query_stock_industry
            frame = rows(fn(date=day))
            validate(frame, "date" if kind == "bars" else "updateDate", day)
            if len(frame) < 5000:
                raise ValueError(f"Truncated snapshot {day}")
            record(file, frame)
            print(kind, day, len(frame), flush=True)
    finally:
        bs.logout()


def paired(series, dates, overlap):
    if (
        not dates.is_unique
        or not series.index.equals(dates)
        or not (np.isfinite(series) & series.gt(0)).all()
    ):
        raise ValueError("Invalid index or calendar")
    if abs(series.iloc[0] - overlap) > 0.005:
        raise ValueError("Index overlap mismatch")
    return len(series) - 1


def anomalies(frame):
    prices = frame["open high low close preclose".split()]
    size = frame[["amount", "volume"]]
    valid = frame.tradestatus.isin([0, 1]) & frame.isST.isin([0, 1]) & frame.adjustflag.eq(3)
    live = (np.isfinite(prices) & prices.gt(0)).all(axis=1) & (np.isfinite(size) & size.ge(0)).all(
        axis=1
    )
    live &= frame.high.ge(frame[["open", "close"]].max(axis=1)) & frame.low.le(
        frame[["open", "close"]].min(axis=1)
    )
    return int((~valid | (frame.tradestatus.eq(1) & ~live)).sum())


def compare_numbers(a, b):
    return np.isclose(a.astype(float), b.astype(float), rtol=0, atol=0.0001, equal_nan=True).all(
        axis=1
    )


def _overlap(db, day, frame, kind):
    cols = (
        "open high low close preclose volume amount turn tradestatus isST".split()
        if kind == "bars"
        else ["industry"]
    )
    table, date = ("bars", "trade_date") if kind == "bars" else ("industry", "snap_date")
    old = (
        db.execute(f"SELECT security_id,{','.join(cols)} FROM {table} WHERE {date}=?", [day])
        .df()
        .set_index("security_id")
    )
    new = frame.set_index("code")[cols]
    new.index = new.index.str.replace("sh.", "CN:SSE:", regex=False).str.replace(
        "sz.", "CN:SZSE:", regex=False
    )
    a, b = old.align(new, join="inner", axis=0)
    same = (
        (a.fillna("") == b.fillna("")).all(axis=1) if kind == "industry" else compare_numbers(a, b)
    )
    return dict(
        shared=len(a), unmatched=len(old) + len(new) - 2 * len(a), changed=int((~same).sum())
    )


def _file(path):
    return dict(
        sha256=digest(path),
        saved_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    )


def official(frame, code, size, day):
    tickers = frame["成份券代码Constituent Code"]
    market = frame["交易所Exchange"].map({"深圳证券交易所": "SZ", "上海证券交易所": "SH"})
    names = market + tickers
    if (
        len(names) != size
        or names.isna().any()
        or not names.is_unique
        or not names.str.fullmatch(r"(?:SH6|SZ[03])\d{5}").all()
        or not frame["日期Date"].eq(day).all()
        or not frame["指数代码 Index Code"].eq(code).all()
    ):
        raise ValueError("Invalid CSI snapshot")
    return set(names)


def inspect_extra(folder, extra, out):
    import duckdb

    release = "qlib_bin.manifest.json"
    fixed = [release, "members.tar.gz", "calendar.csv", "000300.json", "H00300.json"]
    files = {k: _file(extra / k) for k in fixed}
    manifest = json.loads((extra / release).read_bytes())
    if manifest["archive_sha256"] != "sha256:" + files["members.tar.gz"]["sha256"]:
        raise ValueError("Invalid Qlib digest")
    cal = pd.read_csv(extra / "calendar.csv", parse_dates=["calendar_date"])
    if (
        not pd.DatetimeIndex(cal.calendar_date).equals(pd.date_range("2026-09-24", "2026-12-17"))
        or not cal.is_trading_day.isin([0, 1]).all()
    ):
        raise ValueError("Non-contiguous calendar")
    days = pd.DatetimeIndex(cal.calendar_date[cal.is_trading_day == 1])
    qcal, latest = calendar_and_members(extra / "members.tar.gz")
    qdays = days[days <= qcal[-1]]
    if (
        not qdays.equals(qcal[qcal >= days[0]])
        or str(qcal[-1].date()) != manifest["target_trade_date"]
    ):
        raise ValueError("Inconsistent Qlib sessions")
    members = universe(extra / "members.tar.gz", qdays)
    prior_days = qdays[qdays <= "2026-12-15"]
    old = universe(folder / "qlib_bin.tar.gz", prior_days)
    revisions = len(
        old.merge(members[members.date <= prior_days[-1]], how="left", indicator=True).query(
            '_merge=="left_only"'
        )
    )
    by_date = members.groupby("date").code.agg(set).to_dict()
    changes = {}
    pools = {"000300": 300, "000905": 500, "000852": 1000}
    if any((extra / f"{code}cons.xls").exists() for code in pools):
        current = set()
        for code, size in pools.items():
            path = extra / f"{code}cons.xls"
            files[path.name] = _file(path)
            names = official(pd.read_excel(path, dtype=str), code, size, "20261217")
            prior = members[(members.date == qdays[-1]) & (members.pool == str(size))]
            if current & names:
                raise ValueError("Overlapping snapshots")
            changes[code] = len(names - set(prior.code))
            current.update(names)
        by_date[pd.Timestamp("2026-12-17")] = current
    price = pd.DataFrame(json.loads((extra / "000300.json").read_bytes())["data"])
    if not price.indexCode.eq("000300").all():
        raise ValueError("Wrong index")
    price.index = pd.to_datetime(price.tradeDate, format="%Y%m%d")
    new_tri = tri(extra / "H00300.json")
    first = str(days[0].date())
    checks = {}
    coverage = []

    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        old_close = db.execute(
            "select close from index_daily where trade_date=? and baostock_code='sh.000300'",
            [first],
        ).fetchone()[0]
        paired(price.close, days, old_close)
        added = paired(new_tri, days, tri(folder / "tri.json").loc[first])
        sector = set()
        vintage = None
        for d in days:
            day = str(d.date())
            pool = by_date.get(d)
            row = dict(date=day, price=True, tri=True, members=len(pool) if pool else None, bars=0)
            for kind, field in [("industry", "updateDate"), ("bars", "date")]:
                file = extra / f"{kind}-{day}.csv"
                if not file.is_file():
                    continue
                files[file.name] = _file(file)
                frame = pd.read_csv(file)
                validate(frame, field, day)
                if day == first:
                    checks[kind] = _overlap(db, day, frame, kind)
                codes = frame.code.str.replace(".", "", regex=False).str.upper()
                if kind == "industry":
                    sector = set(codes[frame.industry.notna()])
                    vintage = day
                    row["sector_update"] = frame.updateDate.max()
                else:
                    row.update(
                        bars=len(frame),
                        anomalies=anomalies(frame),
                        missing_quotes=len(pool - set(codes)) if pool else None,
                    )
            row.update(industry_asof=vintage, missing_industry=len(pool - sector) if pool else None)
            coverage.append(row)
    save(coverage, out, "coverage_days")
    return dict(
        files=files,
        latest=latest,
        calendar=len(days),
        index_added=added,
        overlap=checks,
        qlib_checked=len(qdays),
        official_20261217_additions_vs_last_qlib=changes,
        member_revisions=revisions,
        bar_sessions=sum(r["bars"] > 0 for r in coverage),
        status="audit_only",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=["bars", "industry"])
    args = parser.parse_args()
    collect(args.folder, args.kind)
