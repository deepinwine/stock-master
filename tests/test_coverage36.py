import pandas as pd
import pytest


def test_reject_revision_and_missing_trading_day():
    from fishbowl.coverage36 import extension

    x = pd.Series([12.0, 13.0, 14.0], index=pd.bdate_range("2026-09-23", periods=3))
    assert extension(x.iloc[:2], x.iloc[1:], x.index)["added"] == 1
    with pytest.raises(ValueError, match="overlap"):
        extension(x.iloc[:2], x.iloc[1:] + 1, x.index)
    with pytest.raises(ValueError, match="calendar"):
        extension(x.iloc[:2], x.iloc[1:], x.index.append(pd.DatetimeIndex(["2026-09-28"])))


def test_last_event_not_certified_history_and_no_retrospective_blind_test():
    from fishbowl.coverage36 import gaps

    dates = dict(bars="2026-12-31", last_weight="2026-12-31", tri="2026-12-31")
    reasons = gaps(dates, "2026-12-17")
    assert "weights_uncertified" in reasons
    assert "members_unverified" in reasons
    assert "filing_vintages_unverified" in reasons
    assert "pre_freeze" in reasons
    assert "bars" not in reasons
    assert "bars" in gaps(dates, "2027-01-31")


def test_nonempty_output_is_never_reused(tmp_path):
    from fishbowl.v36 import main

    (tmp_path / "existing").mkdir()
    with pytest.raises(SystemExit) as error:
        main(["--weights", "unused", "--out", str(tmp_path)])
    assert error.value.code == 2


def test_page_fingerprint_includes_raw_disclosure_dates(tmp_path):
    from fishbowl.coverage36 import page_fingerprint

    file = tmp_path / "2025-1.json"
    file.write_text('{"notice":"2026-04-15","updated":"2026-04-30"}')
    before = page_fingerprint(tmp_path)
    file.write_text('{"notice":"2026-04-16","updated":"2026-04-30"}')
    assert before != page_fingerprint(tmp_path)
