"""Annual statement snapshots for v3.1. Network access only in the download command."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

YEARS = range(2014, 2026)
SIZE = 500
FIELDS = dict(
    SECUCODE="ticker",
    REPORTDATE="period",
    NOTICE_DATE="notice",
    UPDATE_DATE="updated",
    WEIGHTAVG_ROE="roe",
    MGJYXJJE="ocfps",
    BPS="book",
    PARENT_NETPROFIT="profit",
    SJLTZ="growth",
)


def fetch(year, page):
    query = urlencode(
        dict(
            reportName="RPT_LICO_FN_CPD",
            columns=",".join(FIELDS),
            filter=f"""(SECURITY_TYPE_CODE in ("058001001","058001008"))(REPORTDATE='{year}-12-31')""",
            sortColumns="SECUCODE",
            sortTypes=1,
            pageSize=SIZE,
            pageNumber=page,
            source="WEB",
            client="WEB",
        )
    )
    for attempt in range(4):
        try:
            with urlopen(
                "https://datacenter-web.eastmoney.com/api/data/v1/get?" + query, timeout=20
            ) as f:
                return json.load(f)
        except (URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def normalize(rows):
    x = pd.DataFrame(rows)[list(FIELDS)].rename(columns=FIELDS)
    if not x.ticker.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").fillna(False).all():
        raise ValueError("Invalid exchange ticker")
    x["code"] = (x.ticker.str[-2:] + x.ticker.str[:6]).replace(
        {"SZ300114": "SZ302132", "SH601313": "SH601360"}
    )
    for c in ["period", "notice", "updated"]:
        x[c] = pd.to_datetime(x[c]).dt.normalize().astype("datetime64[ns]")
    if x[["period", "notice", "updated"]].isna().any().any() or (x.notice < x.period).any():
        raise ValueError("Invalid filing date")
    if x.duplicated(["code", "period"]).any():
        raise ValueError("Unexpected duplicate filing")
    for c in ["roe", "ocfps", "book", "profit", "growth"]:
        x[c] = pd.to_numeric(x[c])
        if np.isinf(x[c]).any():
            raise ValueError("Infinite financial ratio")
    x["available"] = x[["notice", "updated"]].max(axis=1)
    x["cash_quality"] = x.ocfps / x.book.where(x.book > 0)
    return x[["code", "period", "available", "roe", "cash_quality", "profit", "growth"]]


def load_year(folder, year, *, download=False):
    rows = []
    page = pages = 1
    while page <= pages:
        path = folder / f"{year}-{page}.json"
        cached = path.exists()
        if cached or not download:
            raw = json.loads(path.read_bytes())
        else:
            time.sleep(0.25)
            raw = fetch(year, page)
        data = raw.get("result")
        if not raw.get("success") or not data or not data.get("data"):
            raise ValueError(f"Invalid response {year}-{page}")
        if page == 1:
            count = data["count"]
            pages = (count + SIZE - 1) // SIZE
        if (count, pages) != (data["count"], data["pages"]) or len(data["data"]) != min(
            SIZE, count - len(rows)
        ):
            raise ValueError(f"Incorrect page length or count {year}-{page}")
        rows.extend(data["data"])
        if not cached:
            with path.open("x") as f:
                json.dump(raw, f)
        page += 1
    frame = normalize(rows)
    if not frame.period.eq(pd.Timestamp(year, 12, 31)).all():
        raise ValueError("Wrong report period")
    return frame


def align(candidates, reports):
    """Keep only advances in fiscal year; late corrections must not displace newer years."""
    events = reports.sort_values(["available", "code", "period"])
    latest = events[events.period.eq(events.groupby("code").period.cummax())]
    x = candidates.copy()
    x["row"] = np.arange(len(x))
    merged = (
        pd.merge_asof(
            x.sort_values("date"),
            latest,
            by="code",
            left_on="date",
            right_on="available",
            allow_exact_matches=False,
        )
        .sort_values("row")
        .drop(columns="row")
    )
    merged.index = x.index
    stale = merged.period < merged.date - pd.DateOffset(years=3)
    merged.loc[stale, reports.columns.drop("code")] = np.nan
    merged["earnings_yield"] = merged.profit / merged.cap.where(merged.cap > 0)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/annual"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        year_data = load_year(args.out, year, download=True)
        print(year, len(year_data), flush=True)


if __name__ == "__main__":
    main()
