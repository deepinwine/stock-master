import numpy as np
import pandas as pd
import pytest
from test_dual import statements
from test_models import example


def test_percentile_averages_ties_excludes_nulls_and_neutralizes_small_groups():
    from fishbowl.factors38 import percentile

    x = pd.Series([2, 2, 3, np.nan, 4, 2, 1, 5, 6])
    group = pd.Series([1, 1, 1, 1, 2, np.nan, np.nan, 3, 3])
    assert percentile(x, group).tolist() == [0.25, 0.25, 1, 0.5, 0.5, 0.5, 0.5, 0, 1]


def test_four_uses_industry_and_blend_uses_whole_pool_not_raw_scores():
    from fishbowl.factors38 import score

    x = example().iloc[:6].assign(industry=["a", "a", "a", "b", "b", None])
    x["cap"] = [1, 2, 0, 10, 1, 1]
    x["E"] = [70, 90, 80, 40, 40, 10]
    reports = statements()
    reports["period"] = pd.Timestamp("2018-12-31")
    reports["available"] = pd.Timestamp("2019-05-30")
    reports.loc[0, "available"] = x.date[0]
    reports.loc[3, "cash_quality"] = np.nan
    reports.loc[4, "growth"] = np.nan
    reports.loc[3, "profit"] = 100e9
    y, coverage = score(x, reports)
    # 0 缺报告，1 仅有自身估值，2 总市值非法；3、4 只有一个有效现金流。
    expected = [0.375, 0.25, 0.875, 0.375, 0.625, 0.5]
    np.testing.assert_allclose(y.four, expected)
    e = np.array([0.6, 1, 0.8, 0.3, 0.3, 0])
    four = np.array([0.3, 0, 1, 0.3, 0.8, 0.6])
    np.testing.assert_allclose(y.blend, (e + four) / 2)
    row = coverage.iloc[0]
    assert (row.candidates, row.reports, row.complete) == (6, 5, 3)
    assert row.roe_neutral_rate == pytest.approx(2 / 6)
    assert row.earnings_yield_neutral_rate == pytest.approx(4 / 6)
    assert row.cash_quality_neutral_rate == pytest.approx(4 / 6)
    assert row.momentum_neutral_rate == pytest.approx(1 / 6)
    assert row.neutral_rate == pytest.approx(11 / 24)


def test_prepare_preserves_each_legacy_pool_and_ignores_future_outcomes(tmp_path):
    pytest.importorskip("lightgbm")
    from fishbowl.factors38 import prepare
    from fishbowl.models import ranked

    pools = ["300", "500", "1000"]
    frame = pd.concat(
        [
            example().assign(
                pool=pool,
                code=np.arange(12) + i * 12,
                date=d,
                realized=d + pd.Timedelta(days=34),
            )
            for d in pd.date_range("2015-07-31", "2017-02-28", freq="ME")
            for i, pool in enumerate(pools)
        ],
        ignore_index=True,
    )
    frame.loc[(frame.code == 2) & (frame.date.dt.year == 2017), "st"] = True
    x = prepare(frame, statements(), tmp_path)
    assert set(x) == {*pools, "800"}
    for pool, values in x.items():
        original, _ = ranked(frame, pool)
        pd.testing.assert_frame_equal(
            values[["code", "date", "E"]], original[["code", "date", "E"]]
        )
        assert values.date.dt.year.eq(2017).all()
    frame.loc[frame.realized.dt.year >= 2017, "target"] = np.nan
    later = statements().assign(
        period=pd.Timestamp("2016-12-31"), available=pd.Timestamp("2017-02-28"), roe=0
    )
    y = prepare(frame, pd.concat([statements(), later]), tmp_path)
    for pool, values in x.items():
        fields = ["code", "date", "E", "four", "blend"]
        pd.testing.assert_frame_equal(values[fields], y[pool][fields])
    fits = pd.read_csv(tmp_path / "fits.csv")
    assert len(fits) == 4 and fits.model.eq("E").all() and fits.latest.lt("2017-01-01").all()
    coverage = pd.read_csv(tmp_path / "coverage.csv", dtype={"pool": str})
    assert len(coverage) == 8 and set(coverage.pool) == set(x)
    assert coverage.model.eq("four").all() and coverage.min_lag.dropna().gt(0).all()


def test_size_bands_use_all_eligible_names_not_future_labels_or_800():
    from fishbowl.diagnostics38 import size_bands

    day = pd.Timestamp("2020-01-31")
    rows = pd.DataFrame(
        dict(
            date=day,
            code=range(10),
            float_cap=[1] * 8 + [np.nan, 0],
            target=[np.nan] * 4 + [0.1] * 6,
        )
    )
    values = {"300": rows[:3], "500": rows[3:7], "800": rows[:7], "1000": rows[7:]}
    bands = size_bands({k: v.iloc[::-1] for k, v in values.items()}).sort_values("code")
    assert bands.code.tolist() == list(range(10))
    assert bands.band.tolist() == ["small"] * 3 + ["middle"] * 3 + ["large"] * 2 + ["missing"] * 2


def sample(start=0):
    codes = np.arange(60) + start
    k = codes - start
    rows = pd.DataFrame(
        dict(
            code=codes,
            float_cap=1.0 + k,
            E=-k,
            four=k,
            blend=1,
            p_roe=k,
            p_cash_quality=-k,
            p_momentum=k,
            p_earnings_yield=k,
            target=k / 100,
        )
    )
    return rows.iloc[::-1].reset_index(drop=True)


def test_no_promotion_of_eleventh_and_ic_uses_valid_pairs_only():
    from fishbowl.diagnostics38 import diagnostics

    x = sample().assign(date=pd.Timestamp("2019-11-29"), realized=pd.Timestamp("2020-01-02"))
    x.loc[x.code == 0, "target"] = np.nan
    x.loc[x.code == 57, "realized"] = x.date.iloc[0]
    x.loc[x.code == 35, "realized"] = pd.Timestamp("2026-08-03")
    table = diagnostics(x).set_index("model")
    assert len(table) == 7
    a = table.loc["E"]
    assert (a.candidates, a.labels, a.missing) == (60, 57, 3)
    assert (a.ten_slots, a.ten_labels, a.ten_missing) == (10, 9, 1)
    assert a.ten == pytest.approx(0.05)
    assert a["tail"] == pytest.approx(0.105)
    assert pd.isna(a.ten_excess) and pd.isna(a.spread)
    assert a.rank_ic == pytest.approx(-1)
    assert table.loc["roe", "rank_ic"] == pytest.approx(1)
    assert table.loc["blend", "ten"] == pytest.approx(0.05)
    assert pd.isna(table.loc["blend", "rank_ic"])
    assert not table.paired.any()


def test_size_excess_uses_ceil_fifth_and_only_same_pool_band():
    from fishbowl.diagnostics38 import diagnostics

    x = sample().assign(
        date=pd.Timestamp("2020-01-31"), realized=pd.Timestamp("2020-03-02"), band="large"
    )
    x.loc[x.code < 31, "band"] = "small"
    table = diagnostics(x, by_size=True).set_index(["model", "band"])
    a = table.loc[("four", "small")]
    assert (a.candidates, a.fifth_slots, a.fifth_labels) == (31, 7, 7)
    assert a.fifth_excess == pytest.approx(0.27 - 0.15)
    assert table.at[("E", "large"), "fifth_excess"] == pytest.approx(0.335 - 0.45)


def test_diagnose_pairs_only_complete_rankings_by_exit_and_keeps_observation_separate(tmp_path):
    from fishbowl.diagnostics38 import diagnose

    dates = [
        ("2019-11-29", "2020-01-02"),
        ("2020-01-31", "2020-03-02"),
        ("2025-11-28", "2026-01-05"),
        ("2026-06-30", "2026-08-03"),
    ]
    values = {}
    for i, pool in enumerate(("300", "500", "1000")):
        x = pd.concat(
            [
                sample(i * 60).assign(date=pd.Timestamp(day), realized=pd.Timestamp(exit_day))
                for day, exit_day in dates
            ],
            ignore_index=True,
        )
        x.loc[(x.date.dt.year == 2019) & x.code.eq(0), "target"] = np.nan
        x.loc[x.code.eq(0), "float_cap"] = np.nan
        values[pool] = x
    values["800"] = pd.concat([values["300"], values["500"]], ignore_index=True)
    diagnose(values, tmp_path)
    monthly = pd.read_csv(tmp_path / "diagnostics.csv")
    summary = pd.read_csv(tmp_path / "diagnostic_periods.csv")
    size = pd.read_csv(tmp_path / "size_diagnostics.csv")
    by_size = pd.read_csv(tmp_path / "size_periods.csv")
    assert all("code" not in t for t in (monthly, summary, size, by_size))
    assert len(monthly) == 4 * 4 * 7
    assert monthly[monthly.date.eq("2026-06-30")].labels.eq(0).all()
    assert set(size.band) == {"small", "middle", "large", "missing"}
    assert set(by_size.pool) == {300, 500, 800, 1000}
    missing = by_size.query(
        "pool == 300 and model == 'four' and band == 'missing' and window == 'all'"
    )
    assert missing.candidates.item() == 2
    four = summary.query("pool == 300 and model == 'four'").set_index(["window", "sample"])
    assert four.at[("validation", "own"), "ten_months"] == 2
    assert four.at[("validation", "paired"), "ten_months"] == 1
    assert four.at[("observation", "own"), "months"] == 1
    assert four.at[("all", "own"), "months"] == 2
    assert four.at[("all", "own"), "missing"] == 1
    paired = four.loc[("all", "paired")]
    assert paired.ten_excess == pytest.approx(0.545 - 0.295)
    assert paired.spread == pytest.approx(0.545 - 0.485)
    assert paired.ten_win_rate == paired.spread_win_rate == 1
    assert paired.rank_ic == pytest.approx(1)
    assert not set(summary.loc[summary["sample"] == "paired", "model"]) - {"E", "four", "blend"}
