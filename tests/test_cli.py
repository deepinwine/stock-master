import pandas as pd
import pytest


def test_cli_demo_and_scan(tmp_path):
    from fishbowl.__main__ import main

    out = tmp_path / "demo"
    main(["backtest", "--source", "demo", "--out", str(out)])
    daily = pd.read_csv(out / "daily.csv")
    assert daily.holdings.max() > 0 and daily.holdings.max() <= 10
    assert (out / "manifest.json").exists()
    main(["scan", "--source", "demo", "--out", str(out / "scan")])
    s = pd.read_csv(out / "scan" / "scan.csv")
    assert {"state", "score", "rank", "candidate", "industry"}.issubset(s.columns)
    assert not s.empty
    with pytest.raises(ValueError):
        main(["scan", "--source", "demo", "--date", "2000-01-01", "--out", str(out / "bad")])


def test_no_signal_audit():
    from test_engine import sample

    from fishbowl.engine import run
    from fishbowl.report import audit
    from fishbowl.selection import Config

    panel, _, _ = sample(0)
    audit(run(panel, Config()))
