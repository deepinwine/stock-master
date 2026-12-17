"""v4.0 本地累计季报：两期均可见后才计算同比差，不回填修订值。"""

import json

import numpy as np
import pandas as pd

from .filings import FIELDS as ANNUAL_FIELDS
from .filings import SIZE

PERIODS = tuple(pd.date_range("2014-03-31", "2026-09-30", freq="QE").strftime("%Y-%m-%d"))
FIELDS = {k: v for k, v in ANNUAL_FIELDS.items() if v != "roe"}


def normalize(rows):
    if not rows or any(not isinstance(r, dict) or not FIELDS.keys() <= r.keys() for r in rows):
        raise ValueError("Missing quarterly field")
    x = pd.DataFrame(rows)[list(FIELDS)].rename(columns=FIELDS)
    if not x.ticker.astype(str).str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all():
        raise ValueError("Invalid exchange ticker")
    x["code"] = (x.ticker.str[-2:] + x.ticker.str[:6]).replace(
        {"SZ300114": "SZ302132", "SH601313": "SH601360"}
    )
    for col in ("period", "notice", "updated"):
        x[col] = pd.to_datetime(x[col], format="ISO8601", errors="coerce").dt.normalize()
        if x[col].isna().any() or (x[col] < x.period).any():
            raise ValueError(f"Invalid quarterly date: {col}")
    if x.duplicated(["code", "period"]).any():
        raise ValueError("Unexpected duplicate quarterly report")
    for col in ("profit", "ocfps", "book", "growth"):
        x[col] = pd.to_numeric(x[col], errors="raise")
        if np.isinf(x[col]).any():
            raise ValueError(f"Infinite quarterly field: {col}")
    x["available"] = x[["notice", "updated"]].max(axis=1)
    x["cash_quality"] = x.ocfps / x.book.where(x.book > 0)
    return x.drop(columns="ticker")


def _period(folder, period):
    rows = []
    page = pages = 1
    while page <= pages:
        path = folder / f"{period}-{page}.json"
        if not path.is_file():
            raise ValueError(f"Missing quarterly page: {path.name}")
        raw = json.loads(path.read_bytes())
        result = raw.get("result")
        if raw.get("success") is not True or not result or not isinstance(result.get("data"), list):
            raise ValueError(f"Invalid quarterly page: {path.name}")
        if page == 1:
            count = result.get("count")
            if type(count) is not int or count < 1:
                raise ValueError(f"Invalid quarterly count: {path.name}")
            pages = (count + SIZE - 1) // SIZE
        if (result.get("count"), result.get("pages")) != (count, pages):
            raise ValueError(f"Inconsistent page count: {path.name}")
        if len(result["data"]) != min(SIZE, count - len(rows)):
            raise ValueError(f"Invalid page length: {path.name}")
        rows.extend(result["data"])
        page += 1
    if len(list(folder.glob(f"{period}-*.json"))) != pages:
        raise ValueError(f"Unexpected extra page: {period}")
    reports = normalize(rows)
    if not reports.period.eq(pd.Timestamp(period)).all():
        raise ValueError(f"Wrong report period: {period}")
    return reports


def load(folder):
    return pd.concat([_period(folder, period) for period in PERIODS], ignore_index=True)


def align(candidates, reports):
    """最新可见期末不超过 18 个月。上年同期可在本次信号日前晚于本期才更新。"""
    x = candidates[["code", "date", "cap"]].copy()
    x["date"] = x.date.astype(reports.available.dtype)
    x["row"] = np.arange(len(x))
    events = reports.sort_values(["available", "code", "period"])
    latest = events[events.period.eq(events.groupby("code").period.cummax())]
    prior = reports[["code", "period", "profit", "cash_quality", "available"]].copy()
    prior["period"] = prior.period + pd.DateOffset(years=1)
    data = latest.merge(
        prior, on=["code", "period"], how="left", suffixes=("", "_prior"), validate="one_to_one"
    )
    matched = pd.merge_asof(
        x.sort_values("date"),
        data,
        by="code",
        left_on="date",
        right_on="available",
        allow_exact_matches=False,
    ).sort_values("row")
    matched.index = candidates.index
    fresh = matched.date <= matched.period + pd.DateOffset(months=18)
    paired = fresh & matched.available_prior.lt(matched.date)
    cap = matched.cap.where(matched.cap.gt(0) & np.isfinite(matched.cap))
    return pd.DataFrame(
        dict(
            period=matched.period.where(fresh),
            available=matched.available.where(fresh),
            available_prior=matched.available_prior.where(paired),
            revised=(matched.updated > matched.notice) & fresh,
            stale=matched.period.notna() & ~fresh,
            profit=((matched.profit - matched.profit_prior) / cap).where(paired),
            cashflow=(matched.cash_quality - matched.cash_quality_prior).where(paired),
        )
    )
