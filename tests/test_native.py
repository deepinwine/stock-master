import pandas as pd
import pytest

h = pytest.importorskip("hikyuu")


def test_native_historical_bars():
    from fishbowl.data import build
    from fishbowl.native import from_hikyuu

    cal = pd.bdate_range("2024-01-01", periods=130)
    code = "SH600000"
    s = h.Stock("SH", "600000", "demo")
    s.valid = True
    s.type = h.constant.STOCKTYPE_A
    s.set_krecord_list(
        [
            h.KRecord(h.Datetime(int(day.strftime("%Y%m%d"))), 10.0, 11.0, 9.0, 10.0, 2000.0, 200.0)
            for day in cal
        ]
    )
    index = pd.DataFrame({"index": 100.0, "benchmark": 101.0}, index=cal)
    status = pd.DataFrame({"preclose": 10.0, "trading": True, "st": False}, index=cal)
    members = {d: {code} for d in cal}

    def load(query, meta):
        return build(*from_hikyuu({code: s}, query, index, members, {code: meta}), hku=h)

    panel = load(h.Query(0), status)
    assert panel.bars.loc[(cal[0], code), "open"] == 10
    assert len(panel.frames) > 0
    with pytest.raises(ValueError, match="unadjusted"):
        load(h.Query(0, ktype=h.Query.WEEK), status)
    with pytest.raises(ValueError, match="unadjusted"):
        load(h.Query(0, recover_type=h.Query.FORWARD), status)
    with pytest.raises(ValueError, match="status"):
        load(h.Query(0), status.iloc[1:])
    with pytest.raises(ValueError, match="KData"):
        load(h.Query(10), status)
