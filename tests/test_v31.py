import numpy as np
import pandas as pd
import pytest


def test_regime_is_lagged_one_month_with_no_last_signal_return():
    from fishbowl.v31 import monthly

    d = pd.to_datetime(["2024-12-31", "2025-01-31", "2025-02-28"])
    states = pd.Series([2, 0, 1], index=d)
    returns = monthly(states, {"attack": pd.Series([100, 120, 90], index=d)})
    assert returns.votes.tolist() == [2, 0]
    assert returns.end.tolist() == list(d[1:])
    np.testing.assert_allclose(returns.attack, [0.2, -0.25])


def test_strict_legacy_reproduction():
    from fishbowl.v31 import verify_legacy

    original = pd.read_csv("docs/v3/grid.csv")
    table = original[original.variant.isin(["800_E_10", "1800_F_30"])].copy()
    table["variant"] = table.variant.map({"800_E_10": "attack", "1800_F_30": "defense"})
    verify_legacy(table, original)
    table.iloc[0, table.columns.get_loc("sharpe")] += 0.001
    with pytest.raises(ValueError, match="baseline"):
        verify_legacy(table, original)
    with pytest.raises(ValueError, match="baseline"):
        verify_legacy(table.iloc[1:], original)


def test_fold_ignores_later_returns_and_fees():
    from fishbowl.v31 import history

    dates = pd.bdate_range("2017-01-02", "2026-07-31")
    nav = np.cumprod(1 + np.sin(np.arange(len(dates))) * 0.01 + 0.0005)
    d = pd.DataFrame(dict(nav=nav, benchmark=nav, cash=0, turnover=0, holdings=2), index=dates)
    fills = pd.Series(pd.to_datetime(["2017-01-31", "2019-12-31", "2020-01-02"]))
    first = history("cash", d, fills)
    assert len(first) == 6 and first[0]["trades"] == 2
    d.loc["2020":, "nav"] *= 10
    after = history("cash", d, fills)
    for k in ["cagr", "max_dd", "sharpe"]:
        assert first[0][k] == after[0][k]
    assert first[1]["cagr"] != after[1]["cagr"]


def test_monthly_requires_consecutive_dates():
    from fishbowl.v31 import monthly

    dates = pd.to_datetime(["2020-01-31", "2020-03-31"])
    with pytest.raises(ValueError, match="month"):
        monthly(pd.Series([1, 0], index=dates), {"attack": pd.Series([1, 2], index=dates)})


def test_start_sensitivity_cannot_backfill_later_years():
    from fishbowl.v31 import starts

    dates = pd.to_datetime(["2019-11-29", "2019-12-31", "2020-01-23", "2020-12-31", "2021-01-29"])
    plans = {"A": dict.fromkeys(dates, "A"), "B": dict.fromkeys(dates, "B")}
    cases = starts(plans, {2020: "A", 2021: "B"})
    assert list(cases["walk"].values()) == ["A", "A", "B"]
    assert list(cases["december"].values()) == ["A", "A", "A", "B"]
    assert list(cases["carry"].values()) == ["A", "A", "A", "A", "B"]
    assert list(cases["fixed_fresh"].values()) == ["A", "A", "A"]
    assert not set(cases["walk"]) & set(dates[:2])
