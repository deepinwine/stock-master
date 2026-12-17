"""Cross-check, never splice, public capital and cash distribution records."""

import json
import sqlite3

import numpy as np
import pandas as pd

from .coverage36 import FREEZE
from .intake import _file

START = "2026-07-01"


def read_pages(folder, kind):
    files, rows = {}, []

    def page(i):
        f = folder / f"{kind}-{i}.json"
        files[f.name] = _file(f)
        raw = json.loads(f.read_bytes())
        if not raw["success"] or not raw["result"]:
            raise ValueError("Invalid page")
        return raw["result"]

    first = page(1)
    for i in range(1, first["pages"] + 1):
        part = first if i == 1 else page(i)
        if any(first[k] != part[k] for k in ("pages", "count")) or not part["data"]:
            raise ValueError("Changed page count")
        rows.extend(part["data"])
    if not rows or len(rows) != first["count"]:
        raise ValueError("Incomplete record count")
    return pd.DataFrame(rows), files


def compare(frame, old, kind):
    bonus = kind == "bonus"
    date = "EX_DIVIDEND_DATE" if bonus else "END_DATE"
    x = frame[frame.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")].copy()
    x["code"] = x.SECUCODE.str[-2:] + x.SECURITY_CODE
    x["date"] = pd.to_datetime(x[date])
    notice = pd.to_datetime(x.NOTICE_DATE)
    if (
        x.empty
        or not x.date.between(START, FREEZE).all()
        or not x.SECUCODE.str[:6].eq(x.SECURITY_CODE).all()
    ):
        raise ValueError("Wrong action dates or symbols")
    keys = ["code", "date"]
    duplicates = x.duplicated(keys, keep=False)
    if bonus:
        valid = x.PRETAX_BONUS_RMB.gt(0) & x.ASSIGN_PROGRESS.eq("实施分配")
        old_values = old[old.bonus > 0]
    else:
        valid = x.TOTAL_SHARES.gt(0) & x.LISTED_A_SHARES.between(0, x.TOTAL_SHARES)
        old_values = old[old.totalCount.gt(0) & old.freeCount.gt(0)]
    usable = x[valid & ~duplicates & notice.le(FREEZE)]
    last = old.date.max()
    overlap = usable[usable.date <= last]
    match = overlap.merge(old_values, on=keys, validate="one_to_one")
    if bonus:
        same = np.isclose(match.PRETAX_BONUS_RMB * 1000, match.bonus, atol=1, rtol=0)
    else:
        same = (match.TOTAL_SHARES - match.totalCount * 10000).abs().le(10000) & (
            match.LISTED_A_SHARES - match.freeCount * 10000
        ).abs().le(10000)
    return dict(
        raw=len(frame),
        sh_sz=len(x),
        duplicate_rows=int(duplicates.sum()),
        invalid_values=int((~valid).sum()),
        late_notice=int((notice > x.date).sum()),
        future_notice=int((~notice.le(FREEZE)).sum()),
        overlap=len(overlap),
        old_only=len(old_values) - len(match),
        shared=len(match),
        within_tolerance=int(same.sum()),
        new_comparable=int((usable.date > last).sum()),
        through=str(x.date.max().date()),
    )


def audit_actions(extra, weights):
    with sqlite3.connect(weights.resolve().as_uri() + "?mode=ro", uri=True) as db:
        old = pd.read_sql_query(
            """SELECT m.market || s.code AS code, w.date, w.bonus,
                    w.totalCount, w.freeCount FROM stkWeight w
                    JOIN Stock s USING(stockid) JOIN Market m USING(marketid)
                    WHERE m.market IN ('SH','SZ') AND w.date BETWEEN 20260701 AND 20261217""",
            db,
        )
    old = old[old.code.str.fullmatch(r"(?:SH6|SZ[03])\d{5}")].copy()
    old["date"] = pd.to_datetime(old.date, format="%Y%m%d")
    if old.empty or old.duplicated(["code", "date"]).any():
        raise ValueError("Invalid Hikyuu overlap")
    result = dict(status="audit_only", last_local=str(old.date.max().date()), files={})
    for kind in ("bonus", "capital"):
        frame, files = read_pages(extra, kind)
        result["files"].update(files)
        result[kind] = compare(frame, old, kind)
    return result
