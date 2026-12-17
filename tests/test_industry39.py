import numpy as np
import pandas as pd
import pytest

from fishbowl.engine import Basket


def test_scan_breaks_ties_by_code_and_caps_unknown_industries_together():
    from fishbowl.industry39 import select

    x = pd.DataFrame(dict(code=list("ABCD"), industry=["I", "I", "I", "J"], four=[4, 3, 2, 1]))
    assert select(x, "four", True) == ["A", "B", "D"]
    x = pd.DataFrame(
        dict(code=list("DCBAE"), industry=["I", None, np.nan, "", "J"], four=[1, 1, 1, 1, np.nan])
    )
    assert select(x, "four", True) == ["A", "B", "D"]
    assert select(x, "four", False) == list("ABCD")


def inputs():
    days = pd.bdate_range("2019-10-01", "2020-02-03")
    dates = pd.to_datetime(["2019-12-31", "2020-01-31"])
    state = pd.Series([2, 1], index=dates)
    codes = list("ABCDEFGHIJKL")
    x = pd.DataFrame(
        [
            dict(
                date=d,
                code=c,
                E=i,
                four=-i,
                blend=i,
                F=i if i >= 2 else np.nan,
                industry="X" if i < 3 else c,
                target=np.nan,
            )
            for d in dates
            for i, c in enumerate(codes)
        ]
    )
    history = pd.DataFrame(index=days, columns=codes, dtype=float)
    history.loc[:, :] = np.where(np.arange(len(days)) % 2, 0.04, -0.04)[:, None]
    history["B"] *= 2
    history["A"] = 0.0
    history.loc[days[-1], :] = np.nan
    return {"300": x, "800": x}, x, state, history


def test_grid_keeps_cash_and_only_scales_defense_in_vol_mode(tmp_path):
    from fishbowl.industry39 import build

    values, defense, state, history = inputs()
    first, last = state.index
    orders = build(values, defense, state, history, tmp_path)
    assert len(orders) == 28
    assert orders["800_E_attack"][first] == Basket(list("LKJIHGFEDC"), 10, 1, False)
    equal = orders["300_four_cap_equal_attack"][first]
    assert equal == Basket(list("ABDEFGHIJK"), 10, 1, False)
    inv = orders["300_four_cap_inv_attack"][first]
    assert inv.codes == equal.codes[1:]
    assert sum(inv.weights) == pytest.approx(0.9)
    assert inv.weights[1] == pytest.approx(2 * inv.weights[0])
    vol = orders["300_four_cap_vol_attack"][first]
    assert vol.codes == inv.codes and sum(vol.weights) < 0.9
    assert orders["300_four_cap_vol_switch"][first] == vol
    safe = Basket(list("LKJIHGFEDC"), 30, 0.85, False)
    for name in ("300_E", "800_E", "300_blend_free_equal", "300_four_cap_inv"):
        assert orders[name + "_switch"][last] == safe
    safe_vol = orders["300_blend_cap_vol_switch"][last]
    assert safe_vol.codes == safe.codes and safe_vol.budget < safe.budget

    signals = pd.read_csv(tmp_path / "signals.csv")
    assert len(signals) == 56
    assert not signals.duplicated(["signal", "variant"]).any()
    day = signals[signals.signal == "2019-12-31"].set_index("variant")
    row = day.loc["300_four_cap_inv_attack"]
    assert (row.skipped, row.added, row.removed) == (1, 1, 1)
    assert (row.selected, row.stocks, row.zero_vol) == (10, 9, 1)
    assert row.cash == pytest.approx(0.1)
    assert row.hhi == pytest.approx(sum(w**2 for w in inv.weights))
    assert day.at["300_four_cap_equal_attack", "max_industry"] == pytest.approx(0.2)
    assert day.at["300_four_cap_vol_attack", "vol_after"] == pytest.approx(0.12)
    assert day.at["300_four_cap_vol_attack", "vol_before"] == pytest.approx(row.vol_after)


def test_risk_uses_signal_day_and_signed_covariance_shares(tmp_path):
    from fishbowl.industry39 import build

    values, defense, state, history = inputs()
    day = state.index[0]
    month = defense[(defense.date == day) & defense.code.isin(["A", "D", "E"])]
    sample = history.loc[:day].tail(60).index
    history["D"] = -history.E / 2
    history.loc[sample[-1], "E"] = 0.09
    history.loc[sample[-1], "D"] = -0.045
    history.loc[history.index < sample[0], "E"] = np.nan
    history.loc[history.index > day, "E"] = np.nan
    grid = build(dict.fromkeys(values, month), month, state.iloc[:1], history, tmp_path)
    assert grid["300_four_cap_inv_attack"][day].weights == pytest.approx([2 / 15, 1 / 15])
    risks = pd.read_csv(tmp_path / "industry_risk.csv")
    assert "code" not in risks.columns
    free = risks[risks.variant == "300_four_free_equal_attack"].set_index("industry")
    assert free.rc.to_dict() == pytest.approx({"X": 0.0, "D": -1.0, "E": 2.0})
    signals = pd.read_csv(tmp_path / "signals.csv").set_index("variant")
    row = signals.loc["300_four_free_equal_attack"]
    assert row.min_stock_rc == pytest.approx(-1.0)
    assert row.hhi == pytest.approx(0.03)
    assert row.vol_before == pytest.approx(history.loc[sample, "E"].std() * 0.05 * np.sqrt(252))
    assert row.scale == 1.0


def test_zero_variance_blank_contributions_and_no_substitution(tmp_path):
    from fishbowl.industry39 import build

    values, defense, state, history = inputs()
    history.loc[:, :] = 0.01
    orders = build(values, defense, state, history, tmp_path)
    assert not orders["300_four_free_vol_attack"][state.index[0]].allocations()
    rows = pd.read_csv(tmp_path / "signals.csv")
    assert rows.max_industry_rc.isna().all() and rows.min_stock_rc.isna().all()
    assert rows.scale.eq(1).all()


def test_perfect_offset_has_no_variance_or_contribution():
    from fishbowl.industry39 import _risk

    move = np.arange(60) * 0.01
    sample = np.asfortranarray(np.column_stack((move, -move)))
    vol, rc = _risk(sample, np.array([0.1, 0.1]))
    assert vol == 0 and np.isnan(rc).all()


def test_inverse_volatility_offset_ignores_roundoff_but_not_tiny_returns():
    from fishbowl.industry39 import _inverse, _risk

    x = np.arange(60) / 2048
    sample = np.column_stack((x, -3 * x))
    inv, returns = _inverse(Basket(["A", "B"], 10, 1, False), sample)
    vol, rc = _risk(returns, np.array(inv.weights))
    assert vol == 0 and np.isnan(rc).all()

    tiny = x * 1e-19
    vol, rc = _risk(tiny[:, None], np.array([0.1]))
    assert vol == pytest.approx(tiny.std(ddof=1) * 0.1 * np.sqrt(252), rel=1e-12, abs=0)
    assert rc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("problem", ["short", "missing", "duplicate", "nonfinite", "unsorted"])
def test_invalid_risk_window_refused(problem, tmp_path):
    from fishbowl.industry39 import build

    values, defense, state, history = inputs()
    day = state.index[0]
    if problem == "short":
        history = history.iloc[10:]
    if problem == "missing":
        history = history.drop(day)
    if problem == "duplicate":
        history = pd.concat([history, history.loc[[day]]]).sort_index()
    if problem == "nonfinite":
        history.loc[day, "B"] = np.inf
    if problem == "unsorted":
        history = history.iloc[::-1]
    with pytest.raises(ValueError, match="history"):
        build(values, defense, state, history, tmp_path)


def attribution_inputs():
    dates = pd.to_datetime(["2019-12-31", "2020-01-31", "2026-06-30"])
    ends = pd.to_datetime(["2020-02-03", "2020-03-02", "2026-08-03"])
    x = pd.DataFrame(
        [
            dict(date=d, code=c, target=r, realized=t, industry=g)
            for d, t in zip(dates, ends, strict=True)
            for c, g, r in [("A", "I", 0.2), ("B", "I", 0.0), ("C", None, -0.05)]
        ]
    )
    x.loc[(x.date == dates[1]) & (x.code == "B"), "target"] = np.nan
    orders = {
        "300_four_cap_equal_attack": dict.fromkeys(
            dates, Basket(["A", "C"], 10, 1, False, weights=(0.4, 0.1))
        ),
        "300_four_free_equal_attack": dict.fromkeys(
            dates, Basket(["B"], 10, 1, False, weights=(0.4,))
        ),
    }
    return {"300": x}, orders


def test_decomposition_full_pairs_only_by_realization_year_and_without_top(tmp_path):
    from fishbowl.attribution39 import diagnose

    values, orders = attribution_inputs()
    diagnose(values, orders, tmp_path)
    monthly = pd.read_csv(tmp_path / "attribution.csv")
    x = monthly[monthly.variant == "300_four_cap_equal_attack"].set_index("signal")
    row = x.loc["2019-12-31"]
    assert row.allocation == pytest.approx(0.01)
    assert row.selection == pytest.approx(0.04)
    assert row.cash == pytest.approx(-0.025)
    assert row.excess == pytest.approx(0.025)
    assert pd.isna(x.at["2026-06-30", "excess"])
    assert x.at["2020-01-31", "labels"] == 2
    assert "code" not in pd.read_csv(tmp_path / "attribution_industry.csv")
    valid = monthly.dropna(subset="excess")
    assert np.allclose(valid.allocation + valid.selection + valid.cash, valid.excess)
    summary = pd.read_csv(tmp_path / "attribution_periods.csv")
    assert set(summary.window) == {"validation", "all"}
    pairs = pd.read_csv(tmp_path / "attribution_pairs.csv").set_index("window")
    row = pairs.loc["validation"]
    assert row.months == 2 and row.paired == 1 and row.coverage == 0.5
    assert row.excess_diff == pytest.approx(0.075)
    assert row.top_industry == "I"
    assert row.top_contribution == pytest.approx(0.08)
    assert row.without_top == pytest.approx(-0.005)
    assert not row.positive_without_top


def test_roundoff_after_removing_only_contributor_is_not_positive():
    from fishbowl.attribution39 import _pair

    columns = ["allocation", "selection", "cash", "excess"]
    a = pd.DataFrame([[0.1, 0.2, 0.0, 0.1 + 0.2]], columns=columns)
    effects = pd.DataFrame({"I": [0.3, 0.0]}, index=pd.MultiIndex.from_tuples([("a", 0), ("b", 0)]))
    row = _pair(a, a * 0, effects, "a", "b")
    assert not row["positive_without_top"]
    assert row["without_top"] == 0


def test_reject_inconsistent_realization_dates(tmp_path):
    from fishbowl.attribution39 import diagnose

    values, orders = attribution_inputs()
    values["300"].loc[1, "realized"] = pd.Timestamp("2020-01-31")
    with pytest.raises(ValueError, match="realized"):
        diagnose(values, orders, tmp_path)


def test_no_complete_pair_preserves_coverage_and_blank_effects(tmp_path):
    from fishbowl.attribution39 import diagnose

    values, orders = attribution_inputs()
    values["300"]["target"] = np.nan
    diagnose(values, orders, tmp_path)
    pairs = pd.read_csv(tmp_path / "attribution_pairs.csv")
    assert pairs.months.eq(2).all() and pairs.paired.eq(0).all()
    assert pairs.excess_diff.isna().all() and pairs.without_top.isna().all()
