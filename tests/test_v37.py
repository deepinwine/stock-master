import pandas as pd
import pytest


def test_four_gates_per_fixed_policy_not_best_windows():
    from fishbowl.v37 import gates

    grid = pd.DataFrame(
        [
            dict(variant=k, window=w, meets=(k == "a" or w != "test"))
            for k in ["a", "b"]
            for w in ["validation", "test", "all"]
        ]
    )
    main = pd.DataFrame({"variant": ["a", "b"], "meets": [True, True]})
    result = gates(grid, main)
    assert result["a"]["accepted"] and not result["b"]["accepted"]
    with pytest.raises(ValueError):
        gates(grid.iloc[1:], main)


def test_no_legacy_mismatch_tolerated():
    from fishbowl.v37 import verify_cash

    base = pd.read_csv("docs/v36/comparison.csv")
    verify_cash(base, base)
    x = base.copy()
    x.loc[x.variant == "switch", "max_dd"] -= 0.01
    with pytest.raises(ValueError, match="baseline"):
        verify_cash(x, base)


def test_existing_output_refused(tmp_path):
    from fishbowl.v37 import main

    (tmp_path / "already").mkdir()
    with pytest.raises(SystemExit) as ex:
        main(["--weights", "absent", "--out", str(tmp_path)])
    assert ex.value.code == 2


def test_signal_audit_keeps_both_indicators_and_stages():
    from fishbowl.asymmetric import paths
    from fishbowl.v37 import signal_table

    state = pd.DataFrame(
        dict(base=[True], trend=[False], breadth=[0.6], valid=[1800]),
        index=pd.to_datetime(["2020-01-23"]),
    )
    table = signal_table(paths(state), state)
    assert table.columns.is_unique and table.shape == (1, 16)
    assert table.trend.item() == "defense" and table.breadth.item() == "attack"
    assert table.signal_breadth.item() == 0.6 and not table.signal_trend.item()


def test_august_cash_resets_staging():
    from fishbowl.v37 import august_paths

    days = pd.to_datetime(["2026-06-30", "2026-07-31"])
    state = pd.DataFrame(dict(base=True, trend=True, breadth=0.7), index=days)
    assert august_paths(state)["switch_step"] == {days[-1]: "mix"}
