import pytest
from test_engine import sample

from fishbowl.engine import run
from fishbowl.selection import Config


@pytest.mark.parametrize("reason", ["stop", "breakdown", "trail"])
def test_risk(reason):
    p, d, c = sample(1)
    p.frames.pop(d[2])
    if reason == "breakdown":
        p.bars.loc[(d[1], c[0]), "breakdown"] = True
    elif reason == "stop":
        p.bars.loc[(d[1], c[0]), "close"] = 8.5
        p.bars.loc[(d[2], c[0]), "preclose"] = 8.5
    else:
        p.bars.loc[(d[1], c[0]), "close"] = 12.0
        p.bars.loc[(d[2], c[0]), "preclose"] = 12.0
    r = run(p, Config())
    assert r.orders.iloc[-1].reason == reason
    assert r.orders.iloc[-1].date == d[3 if reason == "trail" else 2]
    assert run(p, Config(risk=False)).daily.holdings.iloc[-1] == 1
