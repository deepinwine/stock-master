import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def bars(n=150):
    dates = pd.bdate_range("2020-01-01", periods=n)
    c = 20 + np.arange(n) * 0.025
    return pd.DataFrame(
        dict(
            open=c,
            high=c + 0.2,
            low=c - 0.2,
            close=c,
            volume=100.0,
            amount=c * 100,
            preclose=np.r_[c[0], c[:-1]],
            trading=True,
            st=False,
        ),
        index=dates,
    )


def test_new_high_excludes_today_and_needs_same_day_volume():
    from fishbowl.signals import features

    a = bars()
    a.loc[a.index[-1], ["close", "high"]] += 0.45
    assert not features(a).iloc[-1].breakout
    a.loc[a.index[-1], "volume"] = 200
    r = features(a).iloc[-1]
    assert r.breakout and r.state == "S2"


def test_pullback_and_prefix():
    from fishbowl.signals import features

    a = bars()
    a.loc[a.index[-2], "volume"] = 70
    a.loc[a.index[-1], ["close", "high"]] += 0.22
    assert features(a).iloc[-1].state == "S4"
    assert_frame_equal(features(a.iloc[:-1]), features(a).iloc[:-1])


def test_ex_date_and_suspension():
    from fishbowl.signals import features

    a = bars()
    a.loc[a.index[-1], ["open", "high", "low", "close", "preclose"]] /= 2
    f = features(a)
    assert np.isclose(f.atr.iloc[-1], 0.2)
    assert np.isclose(f.distance.iloc[-1], f.distance.iloc[-2])
    assert not f.ready.iloc[118] and f.ready.iloc[119]
    a.loc[a.index[-5], "trading"] = False
    assert not features(a).ready.iloc[-1]


def test_hikyuu_indicator_parity():
    import pytest

    from fishbowl.signals import features

    hku = pytest.importorskip("hikyuu")
    a = bars()
    assert_frame_equal(features(a, hku), features(a), atol=1e-8)


def test_flat_and_trend():
    from fishbowl.signals import features

    a = bars()
    assert features(a).state.iloc[-1] == "S3"
    a.loc[:, ["open", "high", "low", "close", "preclose"]] = 10.0
    assert not features(a).ready.iloc[-1]


def test_exact_ma_touch_is_not_above():
    import pytest

    from fishbowl.signals import features

    h = pytest.importorskip("hikyuu")
    a = bars(120)
    a.loc[a.index[-20:], ["close", "open"]] = 2.51
    a.loc[a.index[-20:], ["high", "low"]] = [2.52, 2.5]
    a["preclose"] = a.close.shift().fillna(20)
    for backend in (h, None):
        assert not features(a, backend).above.iloc[-1]
