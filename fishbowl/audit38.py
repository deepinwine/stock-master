"""Recheck the frozen v3.7 files. Ex-post diagnostics only; never price or trade a gap."""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd

from .actions37 import audit_actions, read_pages
from .coverage36 import FREEZE, inventory
from .intake import inspect_extra
from .universe import universe
from .v3 import digest

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/v37"
RATIOS = {"SH601059": "0.5210", "SH601198": "0.4376"}
EVENTS = {
    "2026-10-16": "suspended",
    "2026-10-19": "delisted_pending",
    "2026-10-23": "registered",
    "2026-10-26": "certified",
    "2026-10-29": "listed",  # Unrestricted new shares only, not the old symbols.
}


def stage(day):
    return next((EVENTS[d] for d in reversed(EVENTS) if d <= day), "before_record")


def check_gaps(day, missing):
    expected = set(RATIOS) if "2026-10-19" <= day <= "2026-10-29" else set()
    if missing != expected:
        raise ValueError(f"Unexpected quote gap on {day}")


def swap_summary(extra, pools):
    missing = Counter()
    suspended = set()
    for d, pool in sorted(pools.items()):
        day = str(d.date())
        bars = pd.read_csv(extra / f"bars-{day}.csv", usecols=["code", "tradestatus"])
        codes = bars.code.str.replace(".", "", regex=False).str.upper()
        absent = pool - set(codes)
        check_gaps(day, absent)
        if absent:
            missing[stage(day)] += len(absent)
        if day == "2026-10-16":
            suspended = set(codes[bars.tradestatus.eq(0)]) & pool & set(RATIOS)
        if day == "2026-10-30" and pool.intersection(RATIOS):
            raise ValueError("Unexpected post-swap membership")
    if suspended != set(RATIOS):
        raise ValueError("Record date suspension mismatch")
    if missing.total() != 18 or pd.Timestamp("2026-10-30") not in pools:
        raise ValueError("Incomplete swap window")
    return dict(
        source="https://static.cninfo.com.cn/finalpage/2026-10-27/1225627349.PDF",
        events=EVENTS,
        ratios=RATIOS,
        suspended_on_record_date=len(suspended),
        missing_by_stage=dict(missing),
        missing_stock_days=missing.total(),
        old_symbols_in_pool_20261030=0,
    )


def verify_frozen(name, current, reference):
    def content(item):
        if "files" not in item:
            return item
        return dict(item, files={k: v["sha256"] for k, v in item["files"].items()})

    if content(current) != content(reference):
        raise ValueError(f"Frozen {name} changed")


def action_details(old, cap, cash):
    """Split v3.7 mismatches. Summing same-key payments is a cross-check, not a fix."""
    keys = ["code", "date"]

    def keyed(x, field):
        x = x[x.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")]
        code = x.SECUCODE.str[-2:] + x.SECUCODE.str[:6]
        return x.assign(code=code, date=pd.to_datetime(x[field]))

    x = keyed(cap, "END_DATE")
    valid = (
        ~x.duplicated(keys, keep=False)
        & x.TOTAL_SHARES.gt(0)
        & x.LISTED_A_SHARES.between(0, x.TOTAL_SHARES)
        & pd.to_datetime(x.NOTICE_DATE).le(FREEZE)
    )
    local = old[old.totalCount.gt(0) & old.freeCount.gt(0)]
    match = x[valid].merge(local, on=keys, validate="one_to_one")
    total = (match.TOTAL_SHARES - match.totalCount * 10000).abs().gt(10000)
    listed = (match.LISTED_A_SHARES - match.freeCount * 10000).abs().gt(10000)
    late = pd.to_datetime(match.NOTICE_DATE) > match.date
    y = keyed(cash, "EX_DIVIDEND_DATE")
    dup = y[y.duplicated(keys, keep=False)]
    sums = dup.groupby(keys).PRETAX_BONUS_RMB.sum(min_count=1).reset_index()
    paired = sums.merge(old[old.bonus.gt(0)], on=keys, validate="one_to_one")
    return dict(
        total_only=int((total & ~listed).sum()),
        listed_only=int((listed & ~total).sum()),
        both=int((total & listed).sum()),
        late_mismatches=int(((total | listed) & late).sum()),
        duplicate_groups=len(sums),
        sum_matches_local=int((paired.PRETAX_BONUS_RMB * 1000 - paired.bonus).abs().le(1).sum()),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "weights", "reports", "extra", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    out, extra = args.out, args.extra
    if out.exists():
        parser.error("Use a new output directory")
    out.mkdir(parents=True)
    inv = inventory(args.data, args.weights, args.reports, None)
    sup = inspect_extra(args.data, extra, out)
    actions = audit_actions(extra, args.weights)
    refs = {}
    for name, actual in [("inventory", inv), ("supplement", sup), ("actions", actions)]:
        ref = ARCHIVE / (name + ".json")
        verify_frozen(name, actual, json.loads(ref.read_bytes()))
        refs[ref.name] = digest(ref)
    daily = "coverage_days.csv"
    refs[daily] = digest(ARCHIVE / daily)
    if digest(out / daily) != refs[daily]:
        raise ValueError("Frozen daily coverage changed")
    days = pd.read_csv(out / daily)
    dates = pd.DatetimeIndex(days.date[days.date.between("2026-10-16", "2026-10-30")])
    members = universe(extra / "members.tar.gz", dates)
    swap = swap_summary(extra, members.groupby("date").code.agg(set).to_dict())
    if days.missing_quotes.sum() != swap["missing_stock_days"]:
        raise ValueError("Unattributed quote gap")

    with sqlite3.connect(args.weights.resolve().as_uri() + "?mode=ro", uri=True) as db:
        old = pd.read_sql_query(
            """SELECT m.market || s.code AS code, w.date, w.bonus, w.totalCount, w.freeCount
               FROM stkWeight w JOIN Stock s USING(stockid) JOIN Market m USING(marketid)
               WHERE m.market IN ('SH','SZ') AND w.date BETWEEN 20260701 AND 20261217""",
            db,
        )
    old["date"] = pd.to_datetime(old.date, format="%Y%m%d")
    detail = action_details(old, read_pages(extra, "capital")[0], read_pages(extra, "bonus")[0])
    cap = actions["capital"]
    if (
        sum(detail[k] for k in ("total_only", "listed_only", "both"))
        != cap["shared"] - cap["within_tolerance"]
    ):
        raise ValueError("Capital mismatch count changed")
    result = dict(
        status="audit_only",
        freeze=FREEZE,
        matched_v37_sha256=refs,
        historical_inputs=inv["inputs"],
        extra_files=len(sup["files"]) + len(actions["files"]),
        sessions=len(days),
        through=days.date.iloc[-1],
        new_sessions=int(days.date.gt(FREEZE).sum()),
        overlap=sup["overlap"],
        swap=swap,
        capital=cap,
        bonus=actions["bonus"],
        action_details=detail,
        blockers=inv["blockers"]
        + [
            "swap_valuation",
            "fractional_share_settlement",
            "membership_effective_date",
            "capital_mismatch",
            "duplicate_bonus_keys",
            "late_notices",
        ],
    )
    (out / "audit38.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
