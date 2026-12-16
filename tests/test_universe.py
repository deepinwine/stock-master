import numpy as np
import pandas as pd
import pytest


def test_member_intervals_inclusive_and_identity():
    from fishbowl.universe import members

    d = pd.to_datetime(["2024-05-10", "2024-05-13", "2024-05-14"])
    t = pd.DataFrame(
        {"code": ["SZ300114", "SZ302132", "SH600000"], "start": d[[0, 0, 2]], "end": d[[1, 1, 2]]}
    )
    assert members(d, t, 1) == [{"SZ302132"}, {"SZ302132"}, {"SH600000"}]
    with pytest.raises(ValueError, match="membership"):
        members(d, t.iloc[:2], 1)


def test_weight_dates_units_and_expiration():
    from fishbowl.universe import capital

    days = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2021-01-01"])
    w = pd.DataFrame(
        dict(bonus=[15000, 0], totalCount=[50, 100], freeCount=[20, 80]), index=days[1:3]
    )
    x = capital(days, w)
    assert np.isnan(x.total.iloc[0])
    assert x.total.iloc[1] == 500000 and x.floating.iloc[2] == 800000
    assert x.dividend.tolist() == [0, 1.5, 1.5, 0]


def test_unseen_future_cannot_change_features():
    from fishbowl.universe import monthly

    days = pd.bdate_range("2020-01-01", periods=320)
    close = np.arange(10.0, 330.0)
    frame = pd.DataFrame(
        dict(
            open=close - 0.2,
            close=close,
            preclose=close - 1,
            amount=1e8,
            volume=1e7,
            turn=5.0,
            st=False,
            trading=True,
        ),
        index=days,
    )
    events = pd.DataFrame(dict(bonus=[20000], totalCount=[50], freeCount=[20]), index=days[:1])

    def compute():
        return monthly(frame, days[[265, 286]], events, frame.close.pct_change())

    before = compute()
    assert before.iloc[0].target == pytest.approx((close[287] - 0.2) / (close[266] - 0.2) - 1)
    assert before.iloc[0].realized == days[287]
    assert before.iloc[0].high52 == 1
    frame.loc[days[287], "open"] *= 2
    after = compute()
    assert before.target.iloc[0] != after.target.iloc[0]
    pd.testing.assert_frame_equal(before.drop(columns="target"), after.drop(columns="target"))


def test_legacy_training_codes_use_continuous_history():
    from fishbowl.universe import members

    d = pd.to_datetime(["2015-07-31"])
    t = pd.DataFrame(dict(code=["SH601313"], start=d, end=d))
    assert members(d, t, 1) == [{"SH601360"}]


def test_chinext_rename_preserves_opening_limits():
    from fishbowl.data import _align

    days = pd.to_datetime(["2020-08-21", "2020-08-24", "2025-02-17", "2025-02-18", "2025-02-19"])
    prices = [11, 11, 11, 8, 12]
    bars = pd.DataFrame(
        dict(
            open=prices,
            high=prices,
            low=prices,
            close=prices,
            preclose=10,
            volume=100,
            amount=1000,
            trading=True,
            st=False,
        ),
        index=days,
    )
    for code in ["SZ300114", "SZ302132"]:
        aligned = _align(bars, days, code)
        assert aligned.can_buy.tolist() == [False, True, True, True, False]
        assert aligned.can_sell.tolist() == [True, True, True, False, True]
