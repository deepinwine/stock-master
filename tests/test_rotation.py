import numpy as np
import pandas as pd
import pytest


def cross():
    n = 16
    return pd.DataFrame(
        dict(
            date=pd.Timestamp("2020-01-31"),
            code=list("ABCDEFGHIJKLMNOP"),
            industry=["a"] * 5 + ["b"] * 6 + ["c"] * 4 + [None],
            E=np.arange(n, dtype=float),
            momentum=[0, 0, 0, 1, 10] + [0.1] * 6 + [1] * 5,
            target=np.arange(n) / 100,
            realized=pd.Timestamp("2020-03-02"),
        )
    )


def test_equal_industry_weight_median_and_fallback():
    from fishbowl.rotation import scores

    x = scores(cross())
    assert x.sector.tolist() == [0.25] * 5 + [0.75] * 6 + [0.5] * 5
    assert x["within"].iloc[4] == pytest.approx(0.9)
    assert x["within"].iloc[11] == x.pool_rank.iloc[11] == 11.5 / 16
    assert x["within"].iloc[-1] == x.pool_rank.iloc[-1]
    assert x.mix.iloc[4] == pytest.approx(0.7 * 0.9 + 0.3 * 0.25)
    assert x.rotation.iloc[4] == pytest.approx(0.7 * 4.5 / 16 + 0.3 * 0.25)
    assert x.stock_ok.sum() == x.sector_ok.sum() == 11


def test_momentum_and_score_coverage_separate_and_midrank():
    from fishbowl.rotation import scores

    x = cross()
    x.loc[0, "momentum"] = np.nan
    x.loc[0, "E"] = 1
    s = scores(x)
    assert s.pool_rank.iloc[0] == 1 / 16
    assert s.stock_ok.sum() == 11 and s.sector_ok.sum() == 6
    assert s.sector.iloc[0] == 0.5 and s["within"].iloc[0] == 0.2


def test_future_dates_and_labels_do_not_change_current_ranks():
    from fishbowl.rotation import scores

    x = cross()
    second = x.assign(date=pd.Timestamp("2020-02-28"), momentum=-x.momentum, E=-x.E)
    both = pd.concat([x.assign(target=-x.target), second], ignore_index=True)
    pd.testing.assert_frame_equal(scores(x), scores(both).iloc[: len(x)])
    with pytest.raises(ValueError, match="Duplicate"):
        scores(pd.concat([x, x], ignore_index=True))


def test_ic_spread_and_missing_labels_do_not_refill_buckets():
    from fishbowl.rotation import diagnostics, scores

    x = cross()
    states = pd.Series([2], index=[x.date.iloc[0]])
    ranks = scores(x)

    def diag(cut):
        return diagnostics(ranks, x, states, pd.Timestamp(cut)).set_index("method")

    d = diag("2020-03-02")
    assert len(d) == 4 and d.loc["pool_rank", "ic"] == pytest.approx(1.0)
    assert d.loc["pool_rank", "spread"] == pytest.approx(0.13)
    assert diag("2020-03-01").labels.sum() == 0
    x.loc[15, "target"] = np.nan
    d = diag("2020-03-02")
    assert d.loc["pool_rank", "labels"] == 15
    assert d.loc["pool_rank", "spread"] == pytest.approx(0.125)
    assert d.loc["pool_rank", "top_count"] == 2
