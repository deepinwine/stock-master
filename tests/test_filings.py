import json

import pandas as pd
import pytest


def report(year, notice, updated, code="000001.SZ"):
    return dict(
        SECUCODE=code,
        REPORTDATE=f"{year}-12-31",
        NOTICE_DATE=notice,
        UPDATE_DATE=updated,
        WEIGHTAVG_ROE=8.0,
        MGJYXJJE=2.0,
        BPS=10.0,
        PARENT_NETPROFIT=20.0,
        SJLTZ=7.0,
    )


def test_pagination_checks_duplicates_and_incomplete_results(tmp_path):
    from fishbowl.filings import load_year

    page = dict(
        success=True, result=dict(pages=1, count=2, data=[report(2020, "2021-02-01", "2021-02-01")])
    )
    path = tmp_path / "2020-1.json"
    path.write_text(json.dumps(page))
    with pytest.raises(ValueError, match="length"):
        load_year(tmp_path, 2020)
    page["result"]["data"] *= 2
    path.write_text(json.dumps(page))
    with pytest.raises(ValueError, match="duplicate"):
        load_year(tmp_path, 2020)
    page["result"]["data"][1] = report(2020, "2021-04-01", "2021-04-03", "600000.SH")
    path.write_text(json.dumps(page))
    rows = load_year(tmp_path, 2020)
    assert set(rows.code) == {"SZ000001", "SH600000"}
    page["result"]["data"][1]["UPDATE_DATE"] = None
    path.write_text(json.dumps(page))
    with pytest.raises(ValueError, match="date"):
        load_year(tmp_path, 2020)


def test_first_usable_day_revision_and_expiry():
    from fishbowl.filings import align, normalize

    statements = normalize(
        [
            report(2018, "2019-04-01", "2020-04-30"),
            report(2019, "2020-03-31", "2020-04-29"),
            report(2020, "2021-03-31", "2021-03-29"),
        ]
    )
    dates = pd.to_datetime(
        [
            "2020-04-29",
            "2020-04-30",
            "2020-05-29",
            "2021-03-31",
            "2021-04-30",
            "2023-12-31",
            "2024-01-01",
        ]
    )
    x = pd.DataFrame(dict(date=dates, code="SZ000001", cap=100.0), index=range(10, 17))
    a = align(x, statements)
    assert a.index.equals(x.index)
    assert a.period.dt.year.fillna(0).tolist() == [0, 2019, 2019, 2019, 2020, 2020, 0]
    assert a.loc[11, "cash_quality"] == pytest.approx(0.2)
    assert a.loc[11, "earnings_yield"] == pytest.approx(0.2)
    assert a.loc[[10, 16], ["roe", "growth", "cash_quality", "earnings_yield"]].isna().all().all()
    assert (a.available.dropna() < a.date[a.available.notna()]).all()


def test_mixed_codes_and_invalid_denominators():
    from fishbowl.filings import align, normalize

    r = report(2020, "2021-03-01", "2021-03-02", "300114.SZ")
    r["BPS"] = -1
    x = pd.DataFrame(
        dict(date=pd.to_datetime(["2021-04-30"] * 2), code=["SZ302132", "SH600000"], cap=[0, 200])
    )
    a = align(x, normalize([r]))
    assert a.roe.iloc[0] == 8 and pd.isna(a.roe.iloc[1])
    assert a.cash_quality.isna().all() and a.earnings_yield.isna().all()
