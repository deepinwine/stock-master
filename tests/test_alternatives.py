import numpy as np
import pandas as pd
import pytest
from test_engine import sample
from test_signals import bars

from fishbowl.engine import run
from fishbowl.selection import Config, select


def test_factor_prefix_beta_lookback_and_turnover():
    from fishbowl.alternatives import inputs

    a = bars(300).assign(turn=3.0)
    f = inputs(a, a.close)
    pd.testing.assert_frame_equal(f.iloc[:-10], inputs(a.iloc[:-10], a.close.iloc[:-10]))
    assert f.beta.iloc[-1] == pytest.approx(1, abs=1e-6)
    assert f.turn20.iloc[-1] == pytest.approx(3.0)
    assert f.high52.iloc[-1] == pytest.approx(1.0)
    assert f.high52.iloc[:251].isna().all()
    with pytest.raises(ValueError, match="turn"):
        inputs(a.drop(columns="turn"), a.close)


def test_factor_directions_and_large_sector():
    from fishbowl.alternatives import ranks

    x = pd.DataFrame(
        dict(
            turn20=[3, 2, 1],
            sd20=[3, 2, 1],
            beta=[3, 2, 1],
            ret20=[3, 2, 1],
            ret5=[3, 2, 1],
            ret60=[1, 2, 3],
            industry=["A", "A", "B"],
        )
    )
    x.index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2020-02-01")], list("ABC")], names=["date", "code"]
    )
    a = ranks(x)
    for key in ["reversal", "defensive", "sector"]:
        assert a[key].idxmax()[1] == "C"


def test_drop_two_without_fishbowl_filter_and_refill_missing():
    from fishbowl.alternatives import alternatives

    g = alternatives()
    assert len(g) == len(set(g.values())) == 24
    c = Config(mode="defensive", allocation="full10")
    f = pd.DataFrame(
        dict(defensive=range(20), trend=False, base=False), index=[str(i) for i in range(20)]
    )
    assert list(select(f, [], 10, c)) == [str(i) for i in range(19, 9, -1)]
    held = list("0123456789")
    t = select(f, held, 10, c, blocked=["0"])
    assert set(held) - t.keys() == set("012") and len(t) == 10
    f["defensive"] = np.nan
    assert not select(f, held, 10, c)


def test_non_fishbowl_ignores_breakdown_not_stop():
    p, d, c = sample(1)
    p.frames[d[0]]["high52"] = 0.8
    p.frames[d[2]] = p.frames[d[0]]
    p.bars.loc[(d[1], c[0]), "breakdown"] = True
    p.bars.loc[(d[3], c[0]), "close"] = 9
    r = run(p, Config(mode="high52", allocation="full10"))
    assert list(r.orders.reason) == ["high52", "stop"]
    assert r.orders.date.iloc[-1] == d[4]


def test_alternative_panel_and_scan(tmp_path):
    from fishbowl.__main__ import demo, main
    from fishbowl.data import build

    x = bars(300).assign(turn=1.5)
    p = build(
        pd.DataFrame({"index": x.close, "benchmark": x.close}),
        {"A": x},
        {d: {"A"} for d in x.index},
        alternative=True,
    )
    assert "reversal" in p.frames[max(p.frames)]
    assert "turn" in next(iter(demo()[1].values()))
    main(
        ["scan", "--source", "demo", "--variant", "defensive_vol8_managed", "--out", str(tmp_path)]
    )
    assert "defensive" in pd.read_csv(tmp_path / "scan.csv")
    with pytest.raises(SystemExit):
        main(["compare", "--source", "demo"])
