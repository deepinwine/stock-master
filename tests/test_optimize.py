import json

import numpy as np
import pandas as pd
import pytest

from fishbowl.__main__ import demo, main
from fishbowl.data import build


def test_predeclared_grid_and_isolated_controls():
    from fishbowl.optimize import candidates, neighbors

    g = candidates()
    assert len(g) == len(set(g.values())) == 36
    for name, cfg in g.items():
        assert name == "_".join([cfg.mode, cfg.retention, cfg.cadence, cfg.allocation])
        assert len(neighbors(name)) == 6
        for key in neighbors(name):
            assert sum(a != b for a, b in zip(key.split("_"), name.split("_"), strict=True)) == 1


def test_gate_then_sharpe_and_tie_breaks():
    from fishbowl.optimize import freeze

    dev = pd.DataFrame(
        {
            "variant": list("abcdefg"),
            "sharpe": [2, 1, 1, 1, 3, np.nan, 0.2],
            "max_dd": [-0.2501, -0.25, -0.25, -0.25, 0, 0, -0.05],
            "trades": [5, 10, 10, 10, 0, 10, 5],
            "turnover": [5, 6, 5, 5, 0, 0, 1],
        }
    )
    assert freeze(dev) == ("c", True)
    dev.loc[2, "max_dd"] = -0.26
    assert freeze(dev) == ("d", True)
    with pytest.raises(ValueError, match="tradable"):
        freeze(dev.iloc[4:6])
    assert freeze(dev.iloc[[0, 2]]) == ("a", False)


def test_drawdown_length_includes_unrecovered_tail():
    from fishbowl.optimize import underwater

    x = pd.Series([10, 11, 9, 11, 10, 8, 9], index=pd.date_range("2020-01-01", periods=7))
    stats = underwater(x)
    assert str(stats["peak"].date()) == "2020-01-04"
    assert str(stats["trough"].date()) == "2020-01-06"
    assert pd.isna(stats["recovery"]) and stats["longest_underwater"] == 3
    assert underwater(x.iloc[:4])["recovery"] == x.index[3]
    assert underwater(x.cummax())["longest_underwater"] == 0


def test_gate_rejects_one_failed_window():
    from fishbowl.optimize import passes

    focal = dict(sharpe=0.5, max_dd=-0.2)
    base = dict(sharpe=0.4, max_dd=-0.22)
    assert passes(focal, base)
    assert not passes(base, base)
    assert not passes(dict(focal, max_dd=-0.23), base)
    assert not passes(dict(focal, max_dd=-0.26), dict(base, max_dd=-0.3))


def test_no_training_on_test_window(tmp_path):
    from fishbowl.optimize import optimize

    with pytest.raises(ValueError, match="development"):
        optimize(build(*demo()), tmp_path)


def test_cli_replay_is_labeled_and_does_not_claim_validation(tmp_path):
    main(["optimize", "--source", "demo", "--out", str(tmp_path)])
    meta = json.loads((tmp_path / "manifest.json").read_text())
    dev = pd.read_csv(tmp_path / "development.csv")
    assert len(dev) == 36 and meta["focus"] in set(dev.variant)
    assert meta["config"]["allocation"] in {"flat", "vol8", "vol12"}
    assert meta["source"] == "demo" and not meta["accepted"]
    rows = pd.read_csv(tmp_path / "comparison.csv")
    assert set(rows.window) == {"development", "test", "all"}
    assert len(rows.query("window=='all'")) == 11
    assert (tmp_path / meta["focus"] / "orders.csv").is_file()
    assert (tmp_path / "effects.csv").is_file()
    main(["scan", "--source", "demo", "--variant", meta["focus"], "--out", str(tmp_path / "scan")])
    scan = pd.read_csv(tmp_path / "scan" / "scan.csv")
    assert scan.target_weight.between(0, 0.1).all()
    assert scan.cap.eq(10).all()
