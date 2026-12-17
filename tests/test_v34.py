import numpy as np
import pandas as pd
import pytest


def inputs():
    dates = pd.bdate_range("2016-10-03", "2017-02-28")
    states = pd.Series([2, 0], index=pd.to_datetime(["2017-01-31", "2017-02-28"]))
    x = pd.DataFrame(
        [dict(date=day, code=c, E=1.0, prob=i) for day in states.index for i, c in enumerate("BAC")]
    )
    defense = dict.fromkeys(states.index, ("B", "D"))
    history = pd.DataFrame(
        {c: np.where(np.arange(len(dates)) % 2, 0.06, -0.06) for c in "ABCD"}, index=dates
    )
    return states, x, defense, history


def test_full_grid_and_vol_only_guard_only_differences():
    from fishbowl.v34 import grid

    states, x, defense, history = inputs()
    strong, weak = states.index
    orders, details = grid(states, x, defense, history)
    assert len(orders) == 21 and len(details) == 14
    for suffix in ("", "_prob"):
        for risk in ("", "_vol", "_vol_guard"):
            attack = orders["attack" + suffix + risk]
            switch = orders["switch" + suffix + risk]
            assert switch[strong] == attack[strong]
            assert switch[weak] == orders["defense" + risk][weak]
            assert orders["mix" + suffix + risk][strong].codes[-1] == "D"
    assert orders["attack"][strong].codes == list("ABC")
    assert orders["attack_prob"][strong].codes == list("CAB")
    assert orders["attack_vol"][strong].budget < 1
    assert not orders["mix_vol"][weak].guard
    assert orders["mix_vol_guard"][weak].guard
    assert orders["mix_vol_guard"][weak].weights == orders["mix_vol"][weak].weights
    assert orders["defense_vol"][weak].budget == 0.85
    assert details.query("variant=='mix'").overlap.eq(1).all()
    assert details.query("variant=='mix'").scale.lt(1).all()


@pytest.mark.parametrize("bad", ["date", "missing", "duplicate", "state", "prediction", "history"])
def test_rejects_gaps_or_invalid_scores(bad):
    from fishbowl.v34 import grid

    s, x, d, h = inputs()
    if bad == "date":
        s = pd.concat([s, s])
    elif bad == "missing":
        d.pop(s.index[0])
    elif bad == "duplicate":
        x = pd.concat([x, x])
    elif bad == "state":
        s.iloc[1] = 3
    elif bad == "prediction":
        x.loc[0, "prob"] = np.nan
    elif bad == "history":
        h = h.drop(s.index[0])
    with pytest.raises(ValueError):
        grid(s, x, d, h)


def test_predict_both_objectives_from_same_known_history():
    pytest.importorskip("lightgbm")
    from test_models import example

    from fishbowl.v34 import forecast

    f = pd.concat(
        [
            example().assign(pool="300", date=d, realized=d + pd.Timedelta(days=34))
            for d in pd.date_range("2014-01-31", "2017-06-30", freq="ME")
        ],
        ignore_index=True,
    )
    x, logs = forecast(f)
    assert x.date.min().year == 2017 and len(x) == 72 and x.prob.between(0, 1).all()
    assert len(logs) == 2 and logs[0]["rows"] == logs[1]["rows"]
    assert logs[0]["latest"] == logs[1]["latest"] < "2017-01-01"
    f.loc[f.realized.dt.year >= 2017, "target"] *= -1
    y, _ = forecast(f)
    pd.testing.assert_frame_equal(x[["E", "prob"]], y[["E", "prob"]])


@pytest.mark.parametrize("key,values", [("year", [2025, 2026]), ("window", ["all", "observation"])])
def test_observation_has_no_annualized_metrics_or_gate(tmp_path, key, values):
    from fishbowl.v34 import save_summary

    rows = pd.DataFrame(
        {
            key: values,
            "return": [0.21, 0.15],
            "max_dd": [-0.1, -0.12],
            "cagr": [0.21, 0.27],
            "meets": [True, True],
            "turnover": [12.0, 8.0],
            "sharpe": [1.0, 1.0],
        }
    )
    save_summary(rows, tmp_path, "summary")
    out = pd.read_csv(tmp_path / "summary.csv")
    assert out["return"].tolist() == [0.21, 0.15] and out.max_dd.tolist() == [-0.1, -0.12]
    assert out.loc[1, ["meets", "sharpe", "turnover", "cagr"]].isna().all()
    assert out.at[0, "meets"] and out.at[0, "cagr"] == 0.21 and rows.at[1, "cagr"] == 0.27
