import pandas as pd
import pytest


def test_wins_and_misses_use_first_month_labels_not_episode_outcomes():
    from fishbowl.verify37 import paired

    x = pd.DataFrame(
        dict(
            variant="test",
            double=False,
            window="episode",
            complete=True,
            wrong=[True, False],
            signal=["2020-06-30", "2021-12-31"],
            delay=[1, None],
            skipped=[False, True],
            gain_return=[0.03, -0.04],
            gain_pnl=[300, -400],
            candidate_max_dd=-0.05,
            immediate_max_dd=-0.11,
            candidate_cost_bps=10,
            immediate_cost_bps=15,
        )
    )
    row = paired(x).iloc[0]
    assert row.delayed == row.skipped == 1
    assert row.wrong_gain == 0.03 and row.correct_missed == 0.04
    assert row.correct_missed_pnl == 400 and row.wrong_gain_pnl == 300
    assert row.dd_gain == pytest.approx(0.06) and row.cost_difference_bps == -5
    with pytest.raises(ValueError, match="duplicate"):
        paired(pd.concat([x, x]))


def test_independent_recount_rejects_wrong_drawdown():
    from fishbowl.verify37 import recount

    nav = pd.Series(
        [100.0, 110.0, 99.0, 120.0], index=pd.date_range("2020-01-01", periods=4, freq="120D")
    )
    r = nav.pct_change().dropna()
    reported = pd.Series(
        dict(
            cagr=1.2 ** (365.25 / 360) - 1,
            sharpe=r.mean() / r.std() * 252**0.5,
            max_dd=-0.10,
            meets=True,
        )
    )
    recount(nav, reported)
    reported.max_dd = -0.09
    with pytest.raises(ValueError, match="metric"):
        recount(nav, reported)
