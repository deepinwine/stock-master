import pandas as pd
import pytest


def test_no_future_or_partial_snapshot():
    from fishbowl.members import check

    frame = pd.DataFrame({"code": [f"sh.{i:06}" for i in range(300)], "updateDate": "2020-01-06"})
    assert len(check(frame, "2020-01-06")) == 300
    for day, rows in [("2020-01-05", frame), ("2020-01-06", frame.iloc[1:]), ("2020-01-14", frame)]:
        with pytest.raises(ValueError):
            check(rows, day)
