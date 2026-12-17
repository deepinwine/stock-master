import json

import numpy as np
import pandas as pd
import pytest
from test_dual import statements
from test_models import example


def filing(period, **changes):
    day = str((pd.Timestamp(period) + pd.Timedelta(days=30)).date())
    return (
        dict(
            SECUCODE="000001.SZ",
            REPORTDATE=period,
            NOTICE_DATE=day,
            UPDATE_DATE=day,
            PARENT_NETPROFIT=20,
            MGJYXJJE=2,
            BPS=10,
            SJLTZ=None,
        )
        | changes
    )


def write_page(folder, period, rows, count=1, pages=1, page=1):
    data = dict(success=True, result=dict(count=count, pages=pages, data=rows))
    (folder / f"{period}-{page}.json").write_text(json.dumps(data))


def test_all_51_quarters_and_page_totals(tmp_path):
    from fishbowl.quarters40 import PERIODS, load

    assert list(PERIODS) == list(
        pd.date_range("2014-03-31", "2026-09-30", freq="QE").strftime("%Y-%m-%d")
    )
    for period in PERIODS:
        write_page(tmp_path, period, [filing(period)])
    period = PERIODS[0]
    first = [filing(period, SECUCODE=f"{i:06}.SZ") for i in range(1, 501)]
    last = [filing(period, SECUCODE="000501.SZ")]
    write_page(tmp_path, period, first, 501, 2)
    with pytest.raises(ValueError, match="page"):
        load(tmp_path)
    write_page(tmp_path, period, last, 502, 2, 2)
    with pytest.raises(ValueError, match="count"):
        load(tmp_path)
    write_page(tmp_path, period, last, 501, 2, 2)
    write_page(tmp_path, period, first[:-1], 501, 2)
    with pytest.raises(ValueError, match="length"):
        load(tmp_path)
    write_page(tmp_path, period, first, 501, 2)
    assert len(load(tmp_path)) == 551


def test_rejects_wrong_period_duplicates_missing_fields_and_bad_dates(tmp_path):
    from fishbowl.quarters40 import load

    period = "2014-03-31"
    row = filing(period)
    missing = row.copy()
    del missing["BPS"]
    for values, err in [
        ([row, row], "duplicate"),
        ([row, missing], "field"),
        ([filing("2014-06-30")], "period"),
        ([filing(period, UPDATE_DATE=None)], "date"),
        ([filing(period, NOTICE_DATE="2014-02-10")], "date"),
        ([filing(period, PARENT_NETPROFIT="inf")], "finite"),
    ]:
        write_page(tmp_path, period, values, len(values))
        with pytest.raises(ValueError, match=err):
            load(tmp_path)


def test_latest_visible_period_with_exact_visible_prior_year_and_expiry():
    from fishbowl.quarters40 import align, normalize

    quarters = normalize(
        [
            filing("2019-03-31", UPDATE_DATE="2020-05-31", PARENT_NETPROFIT=-5, MGJYXJJE=-1),
            filing("2019-06-30", UPDATE_DATE="2020-06-30", PARENT_NETPROFIT=999),
            filing("2019-12-31"),
            filing("2020-03-31", NOTICE_DATE="2020-05-01"),
            filing("2020-09-30", BPS=0),
        ]
    )
    dates = pd.to_datetime(
        [
            "2020-05-01",
            "2020-05-31",
            "2020-06-01",
            "2020-07-31",
            "2020-08-01",
            "2020-10-30",
            "2020-10-31",
            "2022-03-30",
            "2022-03-31",
        ]
    )
    x = pd.DataFrame(dict(date=dates, code="SZ000001", cap=100.0), index=range(10, 19))
    x.loc[14, "cap"] = 0
    y = align(x, quarters)
    assert y.index.equals(x.index)
    assert y.at[10, "period"] == pd.Timestamp("2019-12-31")
    assert y.at[11, "period"] == pd.Timestamp("2020-03-31")
    assert pd.isna(y.at[11, "profit"])
    assert y.loc[12:13, "profit"].tolist() == [0.25, 0.25]
    assert y.loc[12:14, "cashflow"].tolist() == pytest.approx([0.3] * 3)
    assert pd.isna(y.at[14, "profit"])
    assert y.at[15, "profit"] == pytest.approx(0.25)
    assert y.loc[16:18, ["profit", "cashflow"]].isna().all().all()
    assert y.at[17, "period"] == pd.Timestamp("2020-09-30")
    assert pd.isna(y.at[18, "period"])


def test_price_window_and_excluding_self_unknown_and_solitary_industries():
    from fishbowl.factors40 import price_signals

    days = pd.bdate_range("2020-01-02", periods=122)
    h = pd.DataFrame(0.0, index=days, columns=range(6))
    h.iloc[0, 0] = 0.5
    h.iloc[[1, 100], 0] = 0.1
    h.iloc[100, 1] = 0.2
    h.iloc[101, 0] = 0.8
    h.iloc[120, 1] = 0.3
    h.iloc[121] = 0.9
    x = pd.DataFrame(
        dict(
            date=days[120],
            code=range(6),
            industry=["X", "X", "X", "Y", None, None],
        )
    )
    y = price_signals(x, h)
    np.testing.assert_allclose(y.momentum[:3], [0.11, 0.095, -0.205])
    assert y.momentum[3:].isna().all()
    np.testing.assert_allclose(y.sigma, h.iloc[61:121].std(ddof=1))
    with pytest.raises(ValueError, match="history"):
        price_signals(x, h.iloc[2:])
    h.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="history"):
        price_signals(x, h)


def test_capped_iterates_and_reserved_slots_remain_cash():
    from fishbowl.factors40 import capped

    sigma = pd.Series([0.0, 0.01, 0.1, 1.0, 2.0, 2.0], index=list("ABCDEF"))
    basket = capped(sigma)
    assert basket.codes == list("BCDEF")
    np.testing.assert_allclose(basket.weights, [0.15, 0.15, 0.1, 0.05, 0.05])
    assert sum(basket.weights) == pytest.approx(0.5)
    assert not capped(sigma * 0).codes


def test_scores_rank_averaged_ties_and_use_fixed_weights_for_missing_values():
    from fishbowl.factors40 import scores

    x = pd.DataFrame(
        dict(
            date=pd.Timestamp("2020-03-31"),
            raw=[1.0, 1.0, 3.0],
            plus=[1.0, 2.0, 3.0],
            profit=[1.0, np.nan, 3.0],
            cashflow=[np.nan] * 3,
            momentum=[4.0, 4.0, 1.0],
        )
    )
    y = scores(x)
    np.testing.assert_allclose(y.raw_base, x.raw)
    np.testing.assert_allclose(y.plus_base, x.plus)
    assert y.at[0, "raw_mix"] == pytest.approx(0.7 * 0.25 + 0.3 * (0 + 0.5 + 0.75) / 3)
    assert y.at[0, "plus_mix"] == pytest.approx(0.3 * (0 + 0.5 + 0.75) / 3)
    assert y.at[1, "raw_profit"] == pytest.approx(0.7 * 0.25 + 0.3 * 0.5)


def test_rank_diagnostics_use_real_values_only_and_keep_fifth_memberships():
    from fishbowl.diagnostics40 import distribution

    scores = pd.Series([np.nan, *range(11)])
    labels = scores.to_numpy(copy=True) / 100
    labels[[0, 10]] = [0.9, np.nan]
    result = distribution(scores, labels)
    assert result["n"] == 10 and result["ic"] == pytest.approx(1)
    assert result["high_n"] == 2 and result["low_n"] == 3
    assert result["spread"] == pytest.approx(0.08)
    assert np.isnan(distribution(scores * 0, labels)["ic"])


def test_adjusted_prior_books_and_timestamp_precision():
    from fishbowl.quarters40 import align, normalize

    x = pd.DataFrame(
        dict(date=pd.to_datetime(["2020-06-01"]).as_unit("us"), code="SZ302132", cap=100.0)
    )
    raw = [
        filing("2019-03-31", SECUCODE="300114.SZ", BPS=-1),
        filing("2020-03-31", SECUCODE="302132.SZ"),
    ]
    y = align(x, normalize(raw))
    assert pd.isna(y.at[0, "cashflow"]) and y.at[0, "profit"] == 0
    assert y.at[0, "available_prior"] < x.at[0, "date"]


def test_all_groups_reproduce_v31_and_separate_labels(tmp_path):
    pytest.importorskip("lightgbm")
    from fishbowl.factors40 import prepare
    from fishbowl.models import ranked
    from fishbowl.regime import baskets, route

    frame = pd.concat(
        [
            example().assign(
                date=d,
                realized=d + pd.Timedelta(days=34),
                pool=pool,
                code=np.arange(12) + i * 12,
                industry="J66货币金融服务" if i == 1 else "X",
            )
            for d in pd.date_range("2015-07-31", "2017-02-28", freq="ME")
            for i, pool in enumerate(["300", "500", "1000"])
        ],
        ignore_index=True,
    )
    reports = statements().astype({"available": frame.date.dtype})
    quarters = pd.concat(
        [
            reports.assign(
                period=pd.Timestamp(y, 3, 31),
                available=pd.Timestamp(y, 4, 30),
                notice=pd.Timestamp(y, 4, 30),
                updated=pd.Timestamp(y, 4, 30),
                profit=reports.code * (y - 2015),
            )
            for y in (2015, 2016)
        ]
    )
    state = pd.Series([2, 0], index=pd.to_datetime(["2017-01-31", "2017-02-28"]))
    days = pd.bdate_range("2016-01-01", state.index[-1])
    h = pd.DataFrame(np.random.default_rng(4).normal(0, 0.01, (len(days), 36)), index=days)
    plans = {"raw": {}, "plus": {}}
    for pool, model, side, n in [("800", "E", "attack", 10), ("1800", "F", "defense", 30)]:
        x, _ = ranked(frame, pool)
        plans["raw"][side], plans["plus"][side], _ = baskets(x, reports, model, n)
    expected = route(state, plans)
    orders = prepare(frame, reports, quarters, state, h, tmp_path)
    assert orders["800_base"] == expected
    assert set(orders) == {
        f"{pool}_{name}"
        for pool in ("800", "1800")
        for name in ("base", "profit", "cashflow", "momentum", "mix", "capped")
    }
    for paths in orders.values():
        assert paths.keys() == expected.keys()
        assert paths["defense_plus"] == expected["defense_plus"]
        assert paths["defense"] == expected["defense"]
        assert paths["half"][state.index[1]].budget == 0.425
    coverage = pd.read_csv(tmp_path / "coverage.csv")
    total = coverage[coverage.industry == "all"].set_index("pool")
    assert total.candidates.to_dict() == {800: 48, 1800: 72}
    assert total.profit.tolist() == [24, 24] and coverage.financial.any()
    assert len(pd.read_csv(tmp_path / "fits.csv")) == 2
    code = expected["attack"][state.index[0]].codes[0]
    frame.loc[frame.date.eq(state.index[0]) & frame.code.eq(code), "target"] = np.nan
    assert prepare(frame, reports, quarters, state, h, tmp_path) == orders
    rows = pd.read_csv(tmp_path / "diagnostics.csv")
    assert len(rows) == 2 * 12 * 2
    first = rows[
        (rows.date == "2017-01-31") & (rows["group"] == "800_mix") & (rows["style"] == "raw")
    ].iloc[0]
    assert first.labels == first.rank_n == 23
    assert first.base_missing == 1 and not first.paired and pd.isna(first.delta)
    assert "code" not in rows and "code" not in coverage
