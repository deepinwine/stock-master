import numpy as np
import pandas as pd
import pytest

from fishbowl.selection import Config


def test_metrics_and_alignment():
    from fishbowl.performance import risk_metrics

    cal = pd.bdate_range("2020-01-01", periods=4)
    n = pd.Series([100, 110, 88, 96.8], index=cal)
    b = pd.Series([10, 10, 11, 11], index=cal)
    a = risk_metrics(n, b)
    assert a["sortino"] == pytest.approx(0)
    assert a["volatility"] == pytest.approx(np.std([0.1, -0.2, 0.1], ddof=1) * np.sqrt(252))
    assert a["information"] == pytest.approx(
        np.mean([0.1, -0.3, 0.1]) / np.std([0.1, -0.3, 0.1], ddof=1) * np.sqrt(252)
    )
    assert np.isnan(risk_metrics(b, b)["information"])
    assert np.isnan(risk_metrics(b, b)["sortino"])
    with pytest.raises(ValueError):
        risk_metrics(n.iloc[:-1], b)
    with pytest.raises(ValueError):
        risk_metrics(n.where(n != 88), b)


def test_paired_bootstrap_and_degenerate_columns():
    from fishbowl.performance import bootstrap_sharpe

    r = pd.DataFrame({"x": [0.1, -0.02, 0.03, -0.04] * 20, "flat": [0.0] * 80})
    r["y"] = r.x
    a = bootstrap_sharpe(r, replicates=51, block=7)
    assert list(a.columns) == list(r.columns) and len(a) == 51
    assert (a.x - a.y).eq(0).all()
    assert a.flat.isna().all()
    pd.testing.assert_frame_equal(a, bootstrap_sharpe(r, replicates=51, block=7))


def test_delayed_index_timing_pause_and_costs():
    from fishbowl.performance import index_timing

    d = pd.bdate_range("2023-01-01", periods=6)
    b = pd.Series([100, 200, 300, 150, 165, 200], index=d)
    caps = {d[0]: 10, d[1]: None, d[3]: 0}
    free = Config(commission=0, stamp=0, min_fee=0, slip=0)
    x = index_timing(b, caps, free)
    np.testing.assert_allclose(x.nav, [1, 1, 1.5, 0.75, 0.825, 0.825])
    np.testing.assert_allclose(x.exposure, [0, 1, 1, 1, 0, 0])
    y = index_timing(b, caps, Config())
    assert y.nav.iloc[-1] < x.nav.iloc[-1]
    assert y.turnover.sum() == pytest.approx(2)
    assert y.nav.iloc[0] == 1
    assert y.cost.gt(0).sum() == 2
    pd.testing.assert_frame_equal(index_timing(b.iloc[:4], caps, free), x.iloc[:4])


def test_timing_weights_drift_between_signals():
    from fishbowl.performance import index_timing

    d = pd.bdate_range("2023-01-01", periods=4)
    b = pd.Series([100, 100, 200, 100], index=d)
    x = index_timing(b, {d[0]: 4}, Config(commission=0, stamp=0, min_fee=0, slip=0))
    np.testing.assert_allclose(x.nav, [1, 1, 1.4, 1])
    assert x.exposure.iloc[2] == pytest.approx(0.8 / 1.4)


def test_duckdb_precision_is_not_calendar_drift():
    from fishbowl.performance import risk_metrics

    d = pd.bdate_range("2020-01-01", periods=4)
    nav = pd.Series([10, 11, 9, 10], index=d)
    b = nav.set_axis(d.as_unit("us"))
    assert np.isnan(risk_metrics(nav, b)["information"])
    with pytest.raises(ValueError):
        risk_metrics(nav, b.shift(1, freq="D"))
