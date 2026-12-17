import pandas as pd
import pytest

from fishbowl.engine import Basket


def data():
    dates = pd.bdate_range("2026-07-31", "2026-08-31")
    benchmark = pd.Series(100.0, index=dates)
    bars = pd.DataFrame(
        dict(
            code="SH600000",
            date=dates,
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            preclose=10.0,
            volume=1e6,
            amount=1e7,
            trading=True,
            st=False,
        )
    )
    bars.loc[21, ["close", "high"]] = 10.5
    return bars, benchmark


def test_only_july_signal_no_annualization_or_exits():
    from fishbowl.observation import evaluate, panel_for

    bars, benchmark = data()
    panel = panel_for(bars, benchmark, {"SH600000"})
    orders = {
        benchmark.index[0]: Basket(["SH600000"], 10, 0.8, False),
        benchmark.index[5]: Basket([], 10, 1.0, False),
    }
    row = evaluate(panel, orders, None)
    assert row["sessions"] == 21 and row["bought"] == 1
    assert row["first"] == pd.Timestamp("2026-08-03")
    # 8,000 shares at 10.005: 40 slippage, 24.012 commission before cent rounding.
    assert row["return"] == pytest.approx((4000 - 40 - 24.01) / 1e6, abs=1e-12)
    assert "cagr" not in row and "sharpe" not in row
    with pytest.raises(ValueError, match="July"):
        evaluate(panel, {benchmark.index[5]: orders[benchmark.index[5]]}, None)


@pytest.mark.parametrize("failure", ["benchmark", "missing_bar", "gap", "stock", "status"])
def test_incomplete_observation_must_not_be_valued(failure):
    from fishbowl.observation import panel_for

    bars, benchmark = data()
    codes = {"SH600000"}
    if failure == "benchmark":
        benchmark.iloc[8] = float("nan")
    if failure == "missing_bar":
        bars = bars.drop(6)
    if failure == "gap":
        benchmark = benchmark.drop(benchmark.index[4])
        bars = bars.drop(4)
    if failure == "stock":
        codes.add("SH600001")
    if failure == "status":
        bars["trading"] = bars.trading.astype("boolean")
        bars.loc[3, "trading"] = None
    with pytest.raises(ValueError):
        panel_for(bars, benchmark, codes)


def test_blocked_buy_is_not_a_position():
    from fishbowl.observation import evaluate, panel_for

    bars, benchmark = data()
    bars.loc[1, ["open", "high", "low", "close"]] = 11.0
    p = panel_for(bars, benchmark, {"SH600000"})
    row = evaluate(p, {benchmark.index[0]: Basket(["SH600000"], 10, 1.0, False)}, None)
    assert row["bought"] == 0 and row["return"] == 0


def test_v33_requires_empty_output_directory(tmp_path):
    from fishbowl.v33 import main

    (tmp_path / "existing").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--weights", "none", "--out", str(tmp_path)])
    assert exc.value.code == 2
