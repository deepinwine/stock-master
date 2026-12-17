import numpy as np
import pandas as pd
import pytest
from test_models import example

from fishbowl import models


def statements():
    i = np.arange(12)
    return pd.DataFrame(
        dict(
            code=i,
            period=pd.Timestamp("2014-12-31"),
            available=pd.Timestamp("2015-05-29"),
            growth=i,
            roe=i * 2,
            profit=i * 1e9,
            cash_quality=i / 20,
        )
    )


def test_labels_preserve_actual_magnitudes():
    x = example().iloc[:3].copy()
    x["target"] = [-0.06, 0, 0.3]
    assert models.response(x, "return").tolist() == [-0.06, 0, 0.3]
    assert models.response(x, "loss").tolist() == [0.06, 0, 0]
    with pytest.raises(ValueError):
        models.response(x, "unknown")


def test_annual_features_use_only_past_reports_keep_all_candidates():
    from fishbowl.dual import with_filings

    days = pd.to_datetime(["2015-05-29", "2015-06-30", "2018-01-31"])
    x = pd.concat([example().assign(date=d) for d in days], ignore_index=True)
    r = statements()
    r.loc[0, "growth"] = np.nan
    joined, stats = with_filings(x, r)
    assert joined.index.equals(x.index)
    assert joined.available.notna().sum() == 12
    assert joined.earnings_yield.iloc[13] == 0.1
    assert stats.complete.tolist() == [0, 11, 0]
    assert stats.reports.tolist() == [0, 12, 0]
    assert stats.min_lag.iloc[1] == 32
    with pytest.raises(ValueError):
        with_filings(x, pd.concat([r, r]))
    with pytest.raises(ValueError):
        with_filings(x, r.assign(available=pd.Timestamp("2014-12-29")))


def test_forecast_same_universe_no_future_revision_or_label_leakage():
    pytest.importorskip("lightgbm")
    from fishbowl.dual import METHODS, forecast

    f = pd.concat(
        [
            example().assign(pool="300", date=d, realized=d + pd.Timedelta(days=34))
            for d in pd.date_range("2014-01-31", "2017-06-30", freq="ME")
        ],
        ignore_index=True,
    )
    f.target = (f.target - 0.4) / 5
    r = statements()
    x, logs, coverage = forecast(f, r)
    assert len(x) == 72 and len(METHODS) == 5 and len(coverage) == 42
    assert len(logs) == 5 and len({row["rows"] for row in logs}) == 1
    assert all(row["latest"] < "2017-01-01" for row in logs)
    for suffix in ("", "_fin"):
        a = x["ret" + suffix]
        b = x["loss" + suffix]
        np.testing.assert_allclose(x["dual" + suffix], a - b)
        assert b.ge(0).all() and b.max() > 0 and a.max() > 0.02
    f.loc[f.realized.dt.year >= 2017, "target"] *= 100
    later = r.assign(
        period=pd.Timestamp("2016-12-31"), available=pd.Timestamp("2017-06-30"), roe=100
    )
    z, _, _ = forecast(f, pd.concat([r, later]))
    pd.testing.assert_frame_equal(x[list(METHODS)], z[list(METHODS)])
    legacy, _ = models.ranked(f, "800")
    pd.testing.assert_series_equal(legacy.E, x.E)
