import pandas as pd
import pytest


def test_wrong_date_and_duplicates_rejected():
    from fishbowl.intake import validate

    frame = pd.DataFrame({"date": ["2026-12-16"], "code": ["sh.600000"]})
    with pytest.raises(ValueError, match="date"):
        validate(frame, "date", "2026-12-17")
    with pytest.raises(ValueError, match="duplicate"):
        validate(pd.concat([frame, frame]), "date", "2026-12-16")


def test_write_once(tmp_path):
    from fishbowl.intake import record

    file = tmp_path / "sample.csv"
    record(file, pd.DataFrame({"code": ["old"]}))
    with pytest.raises(FileExistsError):
        record(file, pd.DataFrame({"code": ["new"]}))
    assert pd.read_csv(file).code.item() == "old"


def test_industry_keeps_prior_vintage_but_rejects_future():
    from fishbowl.intake import validate

    x = pd.DataFrame({"updateDate": ["2026-12-14"], "code": ["sh.600000"]})
    validate(x, "updateDate", "2026-12-16")
    with pytest.raises(ValueError, match="date"):
        validate(x, "updateDate", "2026-12-11")


def test_price_series_must_align_and_match_overlap():
    from fishbowl.intake import paired

    dates = pd.date_range("2026-12-15", periods=2)
    extra = pd.Series([40.12, 41.5], index=dates)
    assert paired(extra, dates, 40.121) == 1
    with pytest.raises(ValueError, match="overlap"):
        paired(extra, dates, 40.126)
    with pytest.raises(ValueError, match="calendar"):
        paired(extra.iloc[:1], dates, 40.12)


def test_halted_bar_allowed_but_missing_status_not_silently_filled():
    from fishbowl.intake import anomalies

    row = dict(
        open=0,
        high=0,
        low=0,
        close=0,
        preclose=0,
        amount=0,
        volume=0,
        tradestatus=0,
        adjustflag=3,
        isST=0,
    )
    assert (
        anomalies(pd.DataFrame([row, dict(row, tradestatus=1), dict(row, tradestatus=None)])) == 2
    )


def test_matching_missing_volume_is_not_zero():
    from fishbowl.intake import compare_numbers

    x = pd.DataFrame({"volume": pd.Series([None, None, 10], dtype="Int64")})
    assert compare_numbers(x, pd.DataFrame({"volume": [None, 0.0, 10.0]})).tolist() == [
        True,
        False,
        True,
    ]


def test_official_file_only_valid_on_printed_day():
    from fishbowl.intake import official

    x = pd.DataFrame(
        {
            "日期Date": ["20261217"],
            "指数代码 Index Code": ["000300"],
            "成份券代码Constituent Code": ["000001"],
            "交易所Exchange": ["深圳证券交易所"],
        }
    )
    assert official(x, "000300", 1, "20261217") == {"SZ000001"}
    with pytest.raises(ValueError, match="snapshot"):
        official(x, "000300", 1, "20261216")
    with pytest.raises(ValueError, match="snapshot"):
        official(x, "000905", 1, "20261217")
    with pytest.raises(ValueError, match="snapshot"):
        official(pd.concat([x, x]), "000300", 2, "20261217")
