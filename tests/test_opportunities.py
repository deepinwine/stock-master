import pandas as pd
import pytest

from fishbowl.engine import Basket, Panel
from fishbowl.v3 import simulate


def test_delay_skip_and_unfinished_windows():
    from fishbowl.opportunities import episodes

    d = pd.date_range("2020-01-31", periods=7, freq="ME")
    ref = dict(zip(d, "DAADAAD", strict=True))
    ref = {s: "attack" if v == "A" else "defense" for s, v in ref.items()}
    trial = dict.fromkeys(d, "defense")
    trial[d[2]] = "mix"
    a, b = episodes(ref, trial)
    assert a["delay"] == 1 and a["end"] == d[3]
    assert b["skipped"] and b["end"] == d[6]
    ref[d[-1]] = "attack"
    assert episodes(ref, trial)[-1]["end"] is None


def test_common_prefix_and_skipped_opportunity():
    from fishbowl.opportunities import common

    d = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"])
    idx = pd.MultiIndex.from_product([d, list("AB")], names=["date", "code"])
    bars = pd.DataFrame(
        dict(
            open=10.0,
            close=10.0,
            preclose=10.0,
            trading=True,
            can_sell=True,
            can_buy=True,
            atr=0.3,
            breakdown=False,
        ),
        index=idx,
    )
    bars.at[(d[-1], "B"), "close"] = 9.0
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=d))
    dates = d[::2]
    ref = dict(zip(dates, ["defense", "attack", "defense"], strict=True))
    trial = dict.fromkeys(dates, "defense")
    sides = {
        key: {s: Basket([c], 1, 0.5, False) for s in dates}
        for key, c in [("defense", "A"), ("attack", "B")]
    }
    result = simulate(panel, {s: sides[k][s] for s, k in ref.items()})
    rows = common(panel, sides, ref, {"trial": trial, "switch": ref}, result)
    assert len(rows) == 4
    for r in rows:
        assert r["wrong"]
        if r["variant"] == "trial":
            assert r["gain_pnl"] > 0 and r["skipped"]
            assert r["candidate_return"] == r["defense_return"]
        else:
            assert r["gain_pnl"] == 0
    truncated = {dates[0]: "defense", dates[1]: "attack"}
    pending = common(panel, sides, truncated, {"switch": truncated}, result)
    assert [(r["window"], r["complete"]) for r in pending] == [("month", False), ("episode", False)]
    missing = dict(ref)
    missing[d[-1] + pd.Timedelta(days=1)] = missing.pop(d[-1])
    with pytest.raises(ValueError, match="window"):
        common(panel, sides, missing, {"switch": missing}, result)
    result.daily.at[d[2], "cash"] += 1
    with pytest.raises(ValueError, match="prefix"):
        common(panel, sides, ref, {"trial": trial}, result)
