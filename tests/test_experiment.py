from dataclasses import asdict

import pandas as pd
import pytest


def test_only_one_axis_changes():
    from fishbowl.experiment import comparisons, grid

    g = grid()
    assert len(g) == 12
    assert len(set(g.values())) == 12
    for effect, after, before in comparisons():
        if effect not in ("ranking", "wide", "protect", "timing"):
            continue
        a, b = asdict(g[after]), asdict(g[before])
        fields = {k for k in a if a[k] != b[k]}
        assert fields == {{"ranking": "mode", "timing": "market"}.get(effect, "retention")}
        if effect == "timing":
            assert g[after].market and not g[before].market
        if effect == "ranking":
            assert g[after].mode == "quality"
    assert g["quality_wide_on"].rebalance_band == 0.02


def test_research_demo_and_scan(tmp_path):
    from fishbowl.__main__ import main

    main(["research", "--source", "demo", "--out", str(tmp_path)])
    results = pd.read_csv(tmp_path / "comparison.csv")
    full = results[results.window == "all"].set_index("variant")
    assert len(full) == 19
    assert {
        "v1",
        "H00300",
        "quality_protect_off",
        "quality_wide_on",
        "timed_index",
        "matched_index",
    } <= set(full.index)
    assert full.at["matched_index", "avg_exposure"] == pytest.approx(
        full.at["timed_index", "avg_exposure"]
    )
    effects = pd.read_csv(tmp_path / "effects.csv").query("window=='all'")
    pair = effects[effects.after == "quality_wide_on"].query("effect=='timing'").iloc[0]
    direct = effects.query("effect=='protect_vs_wide' and after=='quality_protect_on'").iloc[0]
    assert direct.before == "quality_wide_on"
    assert direct.valid_draws == 2000
    assert pair.delta_sharpe == pytest.approx(
        full.at["quality_wide_on", "sharpe"] - full.at["quality_wide_off", "sharpe"], abs=1e-7
    )
    assert pair.lower <= pair.upper
    assert (tmp_path / "interactions.csv").exists()
    main(
        [
            "scan",
            "--source",
            "demo",
            "--variant",
            "quality_wide_on",
            "--out",
            str(tmp_path / "scan"),
        ]
    )
    scan = pd.read_csv(tmp_path / "scan" / "scan.csv")
    assert scan.quality.is_monotonic_decreasing
    main(
        [
            "backtest",
            "--source",
            "demo",
            "--variant",
            "quality_wide_on",
            "--out",
            str(tmp_path / "one"),
        ]
    )
    a = pd.read_csv(tmp_path / "one" / "metrics.csv", index_col=0)
    assert a.at["strategy", "sharpe"] == pytest.approx(full.at["quality_wide_on", "sharpe"])
    assert a.at["strategy", "sortino"] == pytest.approx(full.at["quality_wide_on", "sortino"])
    with pytest.raises(SystemExit):
        main(["research", "--source", "demo", "--variant", "quality_wide_on"])


def test_no_cost_index_is_a_control():
    from test_engine import sample

    from fishbowl.experiment import _indices

    p, d, _ = sample(1)
    rows = _indices(p, p.benchmark)
    assert rows["gross_timed_index"][0].iloc[-1] == 1
    assert rows["timed_index"][0].iloc[-1] < 1
