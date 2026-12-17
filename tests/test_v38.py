import numpy as np
import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import Panel
from fishbowl.factors38 import MODELS, POOLS
from fishbowl.forward import GOALS, meets
from fishbowl.v3 import simulate
from fishbowl.v31 import verify_legacy


def test_all_routes_share_candidates_and_execute_at_next_open():
    from fishbowl.v38 import orders_for

    original, _, codes = sample()
    days = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"])
    bars = original.bars.copy()
    bars.index = pd.MultiIndex.from_product([days, codes], names=["date", "code"])
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=days))
    dates = days[::2]
    state = pd.Series([2, 1, 0], index=dates)
    x = pd.DataFrame(
        [
            dict(date=d, code=c, E=0.5, four=i, blend=i, F=1 if i == 11 else np.nan, target=np.nan)
            for d in dates
            for i, c in reversed(list(enumerate(codes)))
        ]
    )
    values = dict.fromkeys(POOLS, x)
    orders = orders_for(values, x, state)
    assert len(orders) == 24
    for pool in POOLS:
        for model in MODELS:
            attack = orders[f"{pool}_{model}_attack"]
            switch = orders[f"{pool}_{model}_switch"]
            for day in dates:
                b = attack[day]
                assert b.codes == (codes[:10] if model == "E" else codes[:1:-1])
                assert b.budget == 1 and b.limit == 10 and not b.guard
                if state[day] == 2:
                    assert switch[day] == b
                else:
                    assert switch[day].codes == [codes[-1]]
                    assert switch[day].budget == 0.85 and switch[day].limit == 30
    order = orders["800_E_switch"]
    d = simulate(panel, order).daily
    assert d.holdings.tolist() == [0, 10, 10, 1, 1]
    cash = simulate(panel, order, start=days[1]).daily
    assert cash.cash.iloc[:2].eq(1_000_000).all() and cash.holdings.iloc[2] == 1
    assert simulate(panel, order, double=True).daily.nav.iloc[-1] < d.nav.iloc[-1]
    with pytest.raises(ValueError, match="month"):
        orders_for(values, x[x.date != dates[1]], state)


def test_active_returns_use_daily_difference_and_calendar_month_wins():
    from fishbowl.relative38 import relative

    dates = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"])
    nav = pd.Series([100, 105, 110, 95, 95], index=dates)
    ref = pd.Series([100, 90, 100, 100, 100], index=dates)
    row = relative(nav, ref)
    active = np.array([0.05 + 0.1, 110 / 105 - 100 / 90, 95 / 110 - 1, 0])
    assert row["tracking_error"] == pytest.approx(np.std(active, ddof=1) * np.sqrt(252))
    assert row["information"] == pytest.approx(active.mean() * 252 / row["tracking_error"])
    assert row["cagr_diff"] == pytest.approx(0.95 ** (365.25 / 59) - 1)
    assert row["months"] == 2 and row["month_win_rate"] == 0.5
    assert relative(nav.iloc[1:], ref.iloc[1:])["months"] == 2
    same = relative(nav, nav)
    assert same["tracking_error"] == 0 and np.isnan(same["information"])
    assert same["month_win_rate"] == 0
    with pytest.raises(ValueError, match="aligned"):
        relative(nav, ref.iloc[1:])


def test_relative_accounts_do_not_mix_paths_pools_or_costs():
    from fishbowl.relative38 import comparisons

    dates = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-31", "2020-02-28"])
    paths = {}
    for pool in POOLS:
        for model in MODELS:
            for path in ("attack", "switch"):
                paths[f"{pool}_{model}_{path}"] = pd.DataFrame(
                    dict(nav=[100, 100, 101, 102 + len(paths)], benchmark=100, cash=10, turnover=1),
                    index=dates,
                )
    rows = pd.DataFrame(comparisons(paths, "validation", double=True))
    assert rows.double.all() and rows.window.eq("validation").all()
    row = rows[rows.variant == "300_blend_switch"].set_index("kind")
    assert row.reference.to_dict() == dict(
        selection="300_E_switch",
        benchmark="H00300",
        pool="800_blend_switch",
        switch="300_blend_attack",
    )
    nav = paths["300_blend_switch"].nav
    ref = paths["300_E_switch"].nav
    diff = (nav.iloc[-1] / 100) ** (365.25 / 59) - (ref.iloc[-1] / 100) ** (365.25 / 59)
    assert row.at["selection", "cagr_diff"] == pytest.approx(diff)
    assert row.at["selection", "turnover"] == pytest.approx((1 / nav.iloc[1:]).mean() * 252)
    assert row.at["selection", "ref_avg_exposure"] == pytest.approx((1 - 10 / ref.iloc[1:]).mean())


@pytest.mark.parametrize("label", ["grid", "stress", "comparison"])
def test_both_v36_baselines_must_match(label):
    from fishbowl.v38 import BASE, verify_cash

    prior = pd.read_csv(f"docs/v36/{label}.csv")
    current = prior[prior.variant.isin(["attack", "switch"])].copy()
    current["variant"] = "800_E_" + current.variant

    def check():
        if label == "comparison":
            verify_cash(current, prior)
        else:
            verify_legacy(current, prior, BASE)

    check()
    current.iloc[-1, current.columns.get_loc("max_dd")] -= 0.0001
    with pytest.raises(ValueError, match="baseline"):
        check()


@pytest.mark.parametrize("failed", ["validation", "test", "all", "cash", "later"])
def test_acceptance_and_strict_selection_are_separate(failed):
    from fishbowl.relative38 import improvement
    from fishbowl.v38 import gates

    key = "800_blend_attack"
    windows = ["validation", "test", "all", "later", "cash"]
    rows = []
    for w in windows:
        record = dict(GOALS)
        if w == failed:
            record["cagr"] -= 1e-12
        rows.append(dict(variant=key, window=w, meets=meets(record)))
    grid = pd.DataFrame(rows)
    cash = grid[grid.window == "cash"]
    checks = gates(grid[grid.window != "cash"], cash)
    assert checks[key]["accepted"] == (failed == "later")
    paired = grid.assign(kind="selection", double=False, cagr_diff=1e-12)
    paired.loc[paired.window == failed, "cagr_diff"] = 0
    extra = pd.concat(
        [
            paired.assign(variant="800_blend_switch"),
            paired.assign(kind="benchmark", cagr_diff=0),
            paired.assign(double=True, cagr_diff=0),
        ]
    )
    result = improvement(pd.concat([paired, extra]))
    assert list(result) == [key]
    assert result[key]["improved"] == (failed == "later")
    with pytest.raises(ValueError):
        improvement(paired[paired.window != "cash"])


def test_observation_is_separate_and_not_annualized(tmp_path):
    from fishbowl.engine import Basket
    from fishbowl.v38 import observation

    p, d, codes = sample()
    days = pd.bdate_range("2025-12-31", "2026-07-31")
    bars = p.bars.loc[d[0]].reindex([codes[0]] * len(days))
    bars.index = pd.MultiIndex.from_product([days, codes[:1]], names=["date", "code"])
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=days))
    month_ends = days[~days.to_period("M").duplicated(keep="last")]
    order = dict.fromkeys(month_ends, Basket(codes[:1], 10, 1, False))
    observation(panel, {"800_E_attack": order}, tmp_path, None)
    row = pd.read_csv(tmp_path / "observation.csv")
    assert row[["cagr", "sharpe", "turnover", "meets"]].isna().all().all()
    daily = pd.read_csv(tmp_path / "observation_800_E_attack.csv", index_col=0, parse_dates=True)
    assert daily.loc["2026-01"].cash.eq(1_000_000).all()
    assert daily.loc["2026-02"].holdings.eq(1).all()


def test_august_is_cash_only_and_logs_its_own_nav(tmp_path):
    from test_observation import data

    from fishbowl.engine import Basket
    from fishbowl.observation import SIGNAL, panel_for
    from fishbowl.v38 import august

    bars, benchmark = data()
    panel = panel_for(bars, benchmark, {"SH600000"})
    order = {
        SIGNAL: Basket(["SH600000"], 10, 1, False),
        benchmark.index[3]: Basket([], 10, 1, False),
    }
    assert august(panel, {"800_E_attack": order}, tmp_path, None) == {
        "available": True,
        "sessions": 21,
    }
    row = pd.read_csv(tmp_path / "august.csv").iloc[0]
    assert row.bought == 1 and "cagr" not in row
    daily = pd.read_csv(tmp_path / "august_800_E_attack.csv")
    assert daily.cash.iloc[0] == 1_000_000 and daily.holdings.iloc[1:].eq(1).all()
    assert row["return"] == pytest.approx(daily.nav.iloc[-1] / daily.nav.iloc[0] - 1)


def test_output_directory_cannot_be_reused(tmp_path):
    from fishbowl.v38 import main

    (tmp_path / "prior").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--weights", "absent", "--out", str(tmp_path)])
    assert exc.value.code == 2
