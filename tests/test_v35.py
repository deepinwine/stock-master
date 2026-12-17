import numpy as np
import pandas as pd
import pytest
from test_v34 import inputs

from fishbowl.v31 import verify_legacy


def test_v34_observation_compares_only_existing_fields_and_never_skips_real_windows():
    old = pd.read_csv("docs/v34/grid.csv")
    compare = old.copy()
    controls = {k: k for k in ("defense", "defense_vol", "attack_vol", "switch")}
    compare.loc[old.window == "observation", ["turnover", "cagr", "sharpe"]] = 0.5
    verify_legacy(compare, old, controls)
    for window, col in [
        ("observation", "return"),
        ("observation", "avg_exposure"),
        ("observation", "max_dd"),
        ("all", "cagr"),
        ("validation", "sharpe"),
    ]:
        bad = compare.copy()
        bad.loc[(bad.variant == "attack_vol") & (bad.window == window), col] += 0.1
        with pytest.raises(ValueError, match="attack_vol"):
            verify_legacy(bad, old, controls)


def example():
    states, x, safe, h = inputs()
    return states, x.assign(ret=x.prob, dual=-x.prob, ret_fin=1.0, dual_fin=x.prob), safe, h


def test_twelve_policies_fixed_slots_two_defense_controls_and_same_ties():
    from fishbowl.v35 import BASELINES, grid

    s, x, d, h = example()
    orders, signals = grid(s, x, d, h)
    strong, weak = s.index
    assert set(BASELINES) == {"switch", "defense", "defense_vol", "attack_vol"}
    assert len(orders) == 12 and len(signals) == 12
    assert orders["switch"][strong].codes == list("ABC")
    assert orders["switch_ret"][strong].codes == list("CAB")
    assert orders["switch_dual"][strong].codes == list("BAC")
    for suffix in ("", "_ret", "_dual", "_ret_fin", "_dual_fin"):
        a = orders["attack_vol" + suffix]
        b = orders["switch" + suffix]
        assert b[weak] == orders["defense"][weak] and b[weak].budget == 0.85
        assert a[weak].codes == b[strong].codes and a[strong].limit == 10
        assert not a[strong].guard and a[strong].budget < 1 == b[strong].budget
    assert signals.query("model=='F'").scale.eq(1).all()


def test_grid_rejects_missing_data_and_duplicates():
    from fishbowl.v35 import grid

    s, x, d, h = example()
    for bad in (x.iloc[:3], pd.concat([x, x]), x.assign(ret_fin=np.nan)):
        with pytest.raises(ValueError):
            grid(s, bad, d, h)
    with pytest.raises(ValueError):
        grid(s, x, d, h.drop(s.index[0]))
    with pytest.raises(ValueError):
        grid(s, x, {}, h)
