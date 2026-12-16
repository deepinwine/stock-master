import numpy as np
import pandas as pd
import pytest

from fishbowl.__main__ import demo, main
from fishbowl.data import build


def test_all_three_requirements_and_grid():
    from fishbowl.forward import BASE, grid22, meets
    from fishbowl.optimize import candidates

    g = grid22()
    assert len(g) == len(set(g.values())) == 48
    assert g[BASE] == candidates()["quality_wide_biweekly_vol8"]
    row = dict(cagr=0.20, sharpe=0.8, max_dd=-0.15)
    assert meets(row)
    for k, v in row.items():
        assert not meets({**row, k: v - 0.000001})
        assert not meets({**row, k: np.nan})


def test_fallback_does_not_relabel_failure():
    from fishbowl.forward import choose

    d = pd.DataFrame(
        dict(
            variant=list("abcde"),
            trades=[10, 1, 100, 200, 0],
            cagr=[0.10, 0.07, 0.25, 0.30, 0.50],
            sharpe=[0.85, 1.2, 1.5, 0.6, 10],
            max_dd=[-0.13, -0.1, -0.16, -0.15, -0.02],
        )
    )
    assert choose(d) == ("a", "risk")
    assert choose(d.iloc[2:]) == ("d", "sharpe_fallback")
    assert choose(d.iloc[[2]]) == ("c", "drawdown_fallback")
    with pytest.raises(ValueError):
        choose(d.iloc[-1:])


def test_training_is_strictly_prior_and_five_complete_calendar_years():
    from fishbowl.forward import folds

    years = folds()
    assert years[2019] == ("2014-01-01", "2018-12-31")
    assert years[2025] == ("2020-01-01", "2024-12-31")
    assert list(years) == list(range(2019, 2026))


def test_no_validation_on_short_data(tmp_path):
    from fishbowl.forward import forward

    p = build(*demo())
    with pytest.raises(ValueError, match="coverage"):
        forward(p, None, tmp_path)
    with pytest.raises(SystemExit):
        main(["forward", "--source", "demo", "--start", "2022-01-01"])


def test_bond_benchmark_is_not_risk_free_and_start_cash():
    from fishbowl.forward import ratios

    d = pd.date_range("2020-01-01", periods=4)
    x = pd.Series([100, 110, 105, 118], index=d)
    z = pd.Series([100, 100, 103, 102], index=d)
    q = ratios(x, x, z)
    excess = x.pct_change() - z.pct_change()
    assert q["vs_short"] == pytest.approx(excess.mean() / excess.std() * np.sqrt(252))
    assert np.isnan(ratios(z, x, z)["vs_short"])


def test_double_cost_changes_all_four_stock_costs():
    from fishbowl.forward import BASE, grid22, stress

    c = grid22()[BASE]
    b = stress(c)
    for k in ("slip", "min_fee", "commission", "stamp"):
        assert getattr(b, k) == getattr(c, k) * 2


def test_single_equity_variant_and_restrictions(tmp_path):
    main(
        [
            "backtest",
            "--source",
            "demo",
            "--variant",
            "efficient_trend_brake_cash",
            "--out",
            str(tmp_path),
        ]
    )
    assert "multiplier" in pd.read_csv(tmp_path / "daily.csv")
    with pytest.raises(SystemExit):
        main(["forward", "--source", "demo"])
    with pytest.raises(SystemExit):
        main(["forward", "--source", "snapshot", "--variant", "quality_vol8_open_cash"])
    with pytest.raises(SystemExit):
        main(["backtest", "--source", "demo", "--locked", "unused.json"])
