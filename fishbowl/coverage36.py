"""Read-only inventory. File recency alone cannot certify point-in-time coverage."""

import hashlib
import json
import sqlite3
import tarfile

import numpy as np
import pandas as pd

from .filings import YEARS, load_year
from .v3 import digest

FREEZE = "2026-12-17"


def tri(path):
    rows = pd.DataFrame(json.loads(path.read_bytes())["data"])
    dates = pd.to_datetime(rows.tradeDate, format="%Y%m%d")
    if (
        not rows.indexCode.eq("H00300").all()
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or not (np.isfinite(rows.close) & rows.close.gt(0)).all()
    ):
        raise ValueError("Invalid H00300 series")
    return pd.Series(rows.close.values, index=dates)


def extension(old, extra, calendar):
    if extra.index[0] != old.index[-1] or extra.iloc[0] != old.iloc[-1]:
        raise ValueError("H00300 overlap mismatch")
    expected = calendar[calendar >= extra.index[0]]
    if expected.empty or not extra.loc[: calendar[-1]].index.equals(expected):
        raise ValueError("H00300 calendar mismatch")
    return dict(
        added=len(extra) - 1,
        through=str(extra.index[-1].date()),
        checked_through=str(calendar[-1].date()),
        unchecked=int((extra.index > calendar[-1]).sum()),
    )


def gaps(dates, signal):
    # The historical files have no independent vintage or completeness certificates.
    issues = ["weights_uncertified", "members_unverified", "filing_vintages_unverified"]
    if signal <= FREEZE:
        issues.append("pre_freeze")
    issues.extend(k for k, v in dates.items() if k != "last_weight" and v < signal)
    return issues


def calendar_and_members(archive):
    names = {f"qlib_bin/instruments/csi{n}.txt": f"csi{n}" for n in (300, 500, 1000)}
    dates = {}
    calendar = None
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.name in names or item.name == "qlib_bin/calendars/day.txt":
                raw = tar.extractfile(item).read().decode().splitlines()
                if item.name in names:
                    dates[names[item.name]] = max(line.split()[2] for line in raw if line.strip())
                else:
                    calendar = pd.DatetimeIndex(raw)
    if (
        calendar is None
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
        or len(dates) != 3
    ):
        raise ValueError("Missing calendar or membership file")
    dates["qlib_calendar"] = str(calendar[-1].date())
    return calendar, dates


def page_fingerprint(folder):
    pages = sorted(path for year in YEARS for path in folder.glob(f"{year}-*.json"))
    joined = "".join(f"{p.name} {digest(p)}\n" for p in pages)
    return len(pages), hashlib.sha256(joined.encode()).hexdigest()


def inventory(folder, weights, reports, increment):
    import duckdb

    files = {p: digest(folder / p) for p in ["market.duckdb", "tri.json", "qlib_bin.tar.gz"]}
    files["weights"] = digest(weights)
    calendar, dates = calendar_and_members(folder / "qlib_bin.tar.gz")
    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        for name, sql in {
            "bars": "SELECT max(trade_date) FROM bars",
            "calendar": "SELECT max(calendar_date) FROM trade_calendar WHERE is_trading_day=1",
            "price": "SELECT max(trade_date) FROM index_daily WHERE baostock_code='sh.000300'",
            "industry": "SELECT max(snap_date) FROM industry",
        }.items():
            dates[name] = str(db.sql(sql).fetchall()[0][0])
    with sqlite3.connect(weights.resolve().as_uri() + "?mode=ro", uri=True) as db:
        last = db.execute("""SELECT max(w.date) FROM stkWeight w JOIN Stock s USING(stockid)
                         JOIN Market m USING(marketid) WHERE m.market IN ('SH','SZ')""").fetchone()[
            0
        ]
    dates["last_weight"] = str(pd.to_datetime(str(last), format="%Y%m%d").date())
    old = tri(folder / "tri.json")
    dates["tri"] = str(old.index[-1].date())
    supplement = None
    if increment:
        supplement = extension(old, tri(increment), calendar)
        files["tri_supplement"] = digest(increment)
    annual = pd.concat([load_year(reports, y) for y in YEARS], ignore_index=True)
    pages, files["annual_raw"] = page_fingerprint(reports)
    files["annual_normalized"] = hashlib.sha256(annual.to_csv(index=False).encode()).hexdigest()
    return dict(
        inputs=files,
        latest=dates,
        supplement=supplement,
        filings=len(annual),
        filing_pages=pages,
        fiscal_end=str(annual.period.max().date()),
        latest_available=str(annual.available.max().date()),
        freeze=FREEZE,
        earliest_signal_month="2026-12",
        holdout_months=0,
        blind_test="not_run",
        blockers=gaps(dates, "2026-12-31"),
    )
