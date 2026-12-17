import numpy as np
import pandas as pd
import pytest
from test_models import example

from fishbowl import models


def test_positive_class_is_per_month_and_ties_use_code_not_input_order():
    x = example()
    x.loc[:5, "date"] = pd.Timestamp("2019-12-31")
    x.loc[6, "target"] = x.loc[11, "target"]
    y = models.top_fifth(x.iloc[::-1])
    assert y.index.equals(x.index[::-1])
    assert sorted(y.index[y == 1]) == [4, 5, 6, 11]


def test_binary_uses_no_future_labels_or_features_and_logs_same_rows():
    pytest.importorskip("lightgbm")
    x = pd.concat(
        [
            example().assign(date=d, realized=d + pd.Timedelta(days=34))
            for d in pd.date_range("2014-01-31", "2017-06-30", freq="ME")
        ],
        ignore_index=True,
    )
    x = models.scores(x)
    prob, log = models.predictions(x, binary=True)
    assert log[0]["latest"] < "2017-01-01" and prob.dropna().between(0, 1).all()
    assert prob.dropna().nunique() > 1
    x.loc[x.realized.dt.year >= 2017, "target"] *= -1
    other, _ = models.predictions(x, binary=True)
    assert models.predictions(x)[1] == log
    pd.testing.assert_series_equal(prob, other)


def test_missing_and_unrealized_do_not_promote_eleventh():
    from fishbowl.conviction import diagnostics

    x = pd.concat([example()] * 5, ignore_index=True)
    x["code"] = np.arange(60)
    x["E"] = x["target"] = -x.code.astype(float)
    x["prob"] = -x.E
    x.loc[0, "target"] = np.nan
    x.loc[1, "realized"] = pd.Timestamp("2020-03-04")
    t = diagnostics(x, pd.Timestamp("2020-03-03")).set_index(["model", "band"])
    assert len(t) == 8
    a = t.loc["E", "ten"]
    assert (a.slots, a.labels, a.gross, a.hit) == (10, 8, -5.5, 1)
    assert t.loc[("E", "fifth"), "slots"] == 12
    assert t.loc[("E", "tail"), "gross"] == -10.5
    assert t.loc[("prob", "ten"), "hit"] == 0
    assert t.loc[("prob", "rest"), "labels"] == 46
    assert not diagnostics(x, x.date[0]).labels.any()
