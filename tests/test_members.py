import pandas as pd
import pytest


def test_no_future_or_partial_snapshot():
    from fishbowl.members import check

    frame = pd.DataFrame({"code": [f"sh.{i:06}" for i in range(300)], "updateDate": "2020-01-06"})
    assert len(check(frame, "2020-01-06")) == 300
    for day, rows in [("2020-01-05", frame), ("2020-01-06", frame.iloc[1:]), ("2020-01-14", frame)]:
        with pytest.raises(ValueError):
            check(rows, day)


def test_supplement_only_missing_weeks(tmp_path):
    from fishbowl.data import supplement

    day = pd.Timestamp("2020-02-07")
    source = tmp_path / "csi300.txt"
    source.write_text("".join(f"SH{i:06d}\t2020-02-01\t2020-02-28\n" for i in range(300)))
    m = {day: set(), day - pd.Timedelta(days=7): set(), day + pd.Timedelta(days=7): {"OLD"}}
    assert supplement(m, source) == [day]
    assert len(m[day]) == 300 and m[day + pd.Timedelta(days=7)] == {"OLD"}
