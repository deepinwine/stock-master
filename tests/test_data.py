import pandas as pd
import pytest
from test_signals import bars


def populate():
    a = bars(155)
    index = pd.DataFrame({"index": a.close, "benchmark": a.close}, index=a.index)
    return index, {"SH600000": a}, {day: {"SH600000"} for day in a.index}


def test_calendar_holiday_and_missing():
    from fishbowl.data import build

    idx, stocks, members = populate()
    friday = idx.index[idx.index.weekday == 4][-2]
    idx = idx.drop(friday)
    thursday = friday - pd.Timedelta(days=1)
    del members[thursday]
    panel = build(idx, stocks, members)
    assert thursday in panel.frames and panel.limits[thursday] is None
    assert len(panel.frames) > 1


def test_data_integrity():
    from fishbowl.data import build

    idx, stocks, members = populate()
    stocks["SH600000"].iloc[-1, 0] = -5
    with pytest.raises(ValueError):
        build(idx, stocks, members)


def test_complete_prefix():
    from fishbowl.data import build
    from fishbowl.engine import run
    from fishbowl.selection import Config

    idx, stocks, members = populate()
    cfg = Config(mode="ma", risk=False, market=False)
    full = run(build(idx, stocks, members), cfg)
    stop = idx.index[-12]
    assert full.orders.shape[0] > 0
    part = run(build(idx.loc[:stop], stocks, members), cfg)
    pd.testing.assert_frame_equal(part.daily, full.daily.loc[:stop])
    pd.testing.assert_frame_equal(part.orders, full.orders[full.orders.date <= stop])


def test_signal_day_and_future_universe():
    from fishbowl.data import build

    idx, stocks, members = populate()
    d = idx.index[-3]
    f = build(idx, stocks, members, scan_on=d).frames[d]
    assert f.index.tolist() == ["SH600000"]
    assert f.iloc[0].state == "S3"
    assert f.iloc[0].score == 47.0


def test_research_mergers_use_final_ratios():
    from fishbowl.data import build

    exchanges = build(*populate()).exchanges
    assert exchanges[pd.Timestamp("2013-09-18")] == [("SZ000527", "SZ000333", 0.3447)]
    assert exchanges[pd.Timestamp("2015-12-30")] == [("SZ000024", "SZ001979", 1.6008)]
