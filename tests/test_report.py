import numpy as np
import pandas as pd
from test_engine import sample

from fishbowl.engine import run
from fishbowl.selection import Config


def test_simple_path():
    from fishbowl.report import metrics

    nav = pd.Series([100, 120, 90, 110], index=pd.bdate_range("2023-01-02", periods=4))
    m = metrics(nav)
    assert np.isclose(m["return"], 0.1)
    assert np.isclose(m["max_dd"], -0.25)


def test_metrics_and_attribution():
    from fishbowl.report import attribution, summarize

    p, _, _ = sample(3)
    r = run(p, Config())
    m = summarize(r)
    assert m["fees"] > 0 and m["return"] < 0 and m["closed"] == 3
    t = attribution(r.closed)
    assert t.loc["breakout", "wins"] == 0
    assert np.isclose(t.pnl.sum(), r.daily.nav.iloc[-1] - 1e6)


def test_experiments_holdout():
    from fishbowl.report import periods, variants

    assert variants()["full"] == Config()
    assert not variants()["dual"].market
    assert periods()["test"] == ("2023-01-01", "2025-12-31")
