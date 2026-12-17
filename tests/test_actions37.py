import json

import pandas as pd
import pytest


def test_broken_page_or_lost_rows_rejected(tmp_path):
    from fishbowl.actions37 import read_pages

    data = dict(success=True, result=dict(count=2, pages=1, data=[{"x": 1}]))
    (tmp_path / "bonus-1.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="count"):
        read_pages(tmp_path, "bonus")


def test_late_notice_and_duplicates_not_certified():
    from fishbowl.actions37 import compare

    old = pd.DataFrame(
        dict(
            code=["SH600001"],
            date=pd.to_datetime(["2026-07-02"]),
            bonus=[999],
            totalCount=[200],
            freeCount=[125],
        )
    )
    f = pd.DataFrame(
        dict(
            SECUCODE=["600001.SH"] * 4,
            SECURITY_CODE=["600001"] * 4,
            NOTICE_DATE=["2026-07-01", "2026-09-23", "2026-09-23", "2026-12-18"],
            EX_DIVIDEND_DATE=["2026-07-02", "2026-10-01", "2026-10-01", "2026-12-16"],
            PRETAX_BONUS_RMB=[1.0, 1.0, 3.0, 2.0],
            ASSIGN_PROGRESS="实施分配",
        )
    )
    r = compare(f, old, "bonus")
    assert r["shared"] == r["within_tolerance"] == 1
    assert r["duplicate_rows"] == 2 and r["future_notice"] == 1 and r["new_comparable"] == 0
    cap = (
        f.iloc[[0, 1]]
        .rename(columns={"EX_DIVIDEND_DATE": "END_DATE"})
        .assign(TOTAL_SHARES=2_001_000, LISTED_A_SHARES=1_240_000)
    )
    cap.loc[1, "NOTICE_DATE"] = "2026-10-02"
    r = compare(cap, old, "capital")
    assert r["within_tolerance"] == 1 and r["late_notice"] == 1 and r["new_comparable"] == 1
    cap.loc[0, "LISTED_A_SHARES"] = 2_100_000
    assert compare(cap, old, "capital")["invalid_values"] == 1
