import numpy as np
import pandas as pd
import pytest
from test_rotation import cross

from fishbowl.rotation import scores


def test_ten_policies_no_retention_on_switch_and_same_day_ties():
    from fishbowl.v33 import grid

    x = cross()
    y = x.assign(date=pd.Timestamp("2020-02-28"))
    z = pd.concat([x, y], ignore_index=True)
    z.loc[z.code == "O", "E"] = 15
    states = pd.Series([2, 1], index=[x.date.iloc[0], y.date.iloc[0]])
    a, b = states.index
    defense = {d: ("A", "B") for d in states.index}
    orders = grid(states, scores(z), defense)
    assert len(orders) == 10
    assert orders["switch"][a].codes[:2] == ["O", "P"]
    assert orders["switch_within"][a] == orders["attack_within"][a]
    assert orders["switch_rotation"][a] == orders["attack_rotation"][a]
    assert orders["switch_mix"][b] == orders["defense"][b]
    assert not orders["switch_mix"][b].buffer and orders["switch_mix"][b].budget == 0.85
    assert orders["defense_both"][a].min_days == 40 and orders["defense_both"][a].buffer
    with pytest.raises(ValueError, match="month"):
        grid(states, scores(x), defense)
    with pytest.raises(ValueError, match="month"):
        grid(states, scores(z), {a: ("A",)})
    with pytest.raises(ValueError, match="month"):
        grid(pd.concat([states, states]), scores(z), defense)


def test_industry_ties_use_original_prediction():
    from fishbowl.v33 import grid

    x = cross().iloc[:10]
    day = x.date.iloc[0]
    orders = grid(pd.Series([2], index=[day]), scores(x), {day: ()})
    assert orders["attack_within"][day].codes[:4] == ["J", "E", "I", "D"]


def test_next_period_attribution_uses_complete_sessions_and_original_signal():
    from fishbowl.v33 import attribution

    dates = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-23", "2020-02-03", "2020-02-28"])
    d = pd.DataFrame(
        dict(nav=[100, 110, 120, 100, 90], cash=[100, 55, 0, 0, 90], turnover=[999, 11, 24, 10, 0]),
        index=dates,
    )
    s = pd.Series([1, 2, 1], index=dates[[0, 2, 4]])
    t = attribution("switch", s, d)
    assert len(t) == 2
    assert t.strong.tolist() == [False, True]
    assert t.changed.tolist() == [False, True]
    np.testing.assert_allclose(t["return"], [0.2, -0.25])
    np.testing.assert_allclose(t.turnover, [0.3, 0.1])
    np.testing.assert_allclose(t.exposure, [0.75, 0.5])
    assert t.sessions.tolist() == [2, 2]
    with pytest.raises(ValueError, match="month"):
        attribution("switch", s.iloc[[0, 2]], d)


def test_v32_reference_includes_double_retention():
    from fishbowl.v31 import verify_legacy
    from fishbowl.v33 import BASELINES

    old = pd.read_csv("docs/v32/grid.csv")
    verify_legacy(old, old, BASELINES)
    assert set(BASELINES) == {"attack", "defense", "switch", "defense_both"}
    bad = old.copy()
    bad.loc[bad.variant == "defense_both", "turnover"] += 0.001
    with pytest.raises(ValueError, match="defense_both"):
        verify_legacy(bad, old, BASELINES)


def test_compare_exports_standard_cost_attribution(tmp_path):
    from test_engine import sample

    from fishbowl.engine import Basket, Panel
    from fishbowl.v31 import compare
    from fishbowl.v33 import attribution

    p, old, c = sample()
    days = pd.bdate_range("2017-01-01", "2026-07-31")
    bars = p.bars.loc[old[0]].reindex([c[0]] * len(days))
    bars.index = pd.MultiIndex.from_product([days, c[:1]], names=["date", "code"])
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=days))
    anchors = days[~days.to_period("M").duplicated(keep="last")]
    orders = {
        "attack": {
            d: Basket(c[:1] if i % 2 == 0 else [], 1, 0.5, False) for i, d in enumerate(anchors)
        }
    }
    compare(
        panel,
        pd.Series(2, index=anchors),
        orders,
        tmp_path,
        None,
        None,
        baselines={},
        attribution=attribution,
    )
    result = pd.read_csv(tmp_path / "attribution.csv")
    assert len(result) == 114
    np.testing.assert_allclose(result["return"], pd.read_csv(tmp_path / "months.csv").attack)
    assert result.turnover.iloc[0] > 0.49
