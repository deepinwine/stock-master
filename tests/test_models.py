import numpy as np
import pandas as pd
import pytest


def example():
    k = np.arange(12)
    x = pd.DataFrame(
        dict(
            code=k,
            date=pd.Timestamp("2020-01-31"),
            turn=k + 1.0,
            vol=1.0,
            rev=0.0,
            illiq=0.0,
            industry=np.repeat(["X", "Y"], 6),
            float_cap=np.exp(k % 4),
            beta=0.8,
            cap=1e10,
            avg5=1e8,
            yield_ttm=0.015,
            history=300,
            st=False,
            amount=1e8,
            high52=k / 12,
            momentum=k,
            realized=pd.Timestamp("2020-03-02"),
            target=k / 12,
        )
    )
    return x


def test_factors_per_date():
    from fishbowl.models import scores

    f = example()
    v = scores(f)
    assert v.A.iloc[0] > v.A.iloc[-1]
    assert np.allclose(v.B.groupby(f.industry).mean(), 0)
    assert abs(v.C.corr(np.log(f.float_cap))) < 1e-8
    f.loc[1, "st"] = True
    f.loc[2, "amount"] = 1e8 - 1
    assert set(scores(f).code) == set(range(12)) - {1, 2}


def test_filters():
    from fishbowl.models import defensive

    f = example()
    for i, col in enumerate(["beta", "cap", "avg5", "yield_ttm"]):
        f.loc[i, col] *= 1.01 if i == 0 else 0.99
    f.loc[4, "cap"] = np.nan
    assert defensive(f).tolist() == [False] * 5 + [True] * 7


def test_training_cutoff():
    from fishbowl.models import training

    x = example()
    x.loc[0, "realized"] = pd.Timestamp("2021-01-01")
    x.loc[1, "date"] = pd.Timestamp("2015-12-31")
    x.loc[2, "target"] = np.nan
    assert training(x, 2021).code.tolist() == list(range(3, 12))


def test_walk_excludes_future():
    pytest.importorskip("lightgbm")
    from fishbowl.models import predictions, scores

    frames = []
    for date in pd.date_range("2015-07-31", "2017-06-30", freq="ME"):
        f = example()
        f["date"] = date
        f["realized"] = date + pd.Timedelta(days=34)
        frames.append(f)
    x = scores(pd.concat(frames, ignore_index=True))
    y, log = predictions(x)
    assert len(log) == 1 and log[0]["latest"] < "2017-01-01"
    x.loc[x.realized.dt.year >= 2017, "target"] *= -10
    z, _ = predictions(x)
    pd.testing.assert_series_equal(y, z)
    assert y.dropna().shape == (72,)


def test_all_scores_keep_filter_and_order():
    from fishbowl.models import combine, scores

    x = example()
    x.loc[0, "cap"] = 1
    v = combine(scores(x), x.turn)
    assert pd.isna(v.D.iloc[0]) and pd.isna(v.F.iloc[0])
    assert v.E.idxmax() == 11 and v.F.idxmax() == 11
    assert v.G.notna().all() and v.H.between(0, 1).all()
