from itertools import product

import numpy as np
import pandas as pd
import pytest
from test_v39 import example

from fishbowl.engine import Basket
from fishbowl.forward import GOALS, meets
from fishbowl.v3 import FOLDS


def test_every_group_elects_only_its_ten_candidates_each_year():
    from fishbowl.accounts40 import elect_groups

    names = ["attack", "defense", "switch", "half", "cash"]
    names += [n + "_plus" for n in names]
    groups = [
        f"{pool}_{s}"
        for pool in ("800", "1800")
        for s in ("base", "profit", "cashflow", "momentum", "mix", "capped")
    ]
    expected, rows = {}, []
    for i, group in enumerate(groups):
        expected[group] = {}
        for year in FOLDS:
            winner = expected[group][year] = names[(i + year) % 10]
            for key in names:
                rows.append(
                    dict(
                        group=group,
                        year=year,
                        start=year - 3,
                        end=year - 1,
                        variant=key,
                        cagr=i + (key == winner),
                        trades=1,
                        sharpe=1,
                        max_dd=-0.1,
                    )
                )
    training = pd.DataFrame(rows)
    rules, selection = elect_groups(training)
    assert rules == expected
    assert selection.selected.sum() == 72
    assert selection.groupby(["group", "year"]).selected.sum().eq(1).all()
    with pytest.raises(ValueError, match="candidate"):
        elect_groups(training.iloc[1:])
    training.loc[0, "end"] += 1
    with pytest.raises(ValueError, match="year"):
        elect_groups(training)


def test_locked_uses_the_original_route_names_but_current_group_stocks():
    from fishbowl.accounts40 import scenarios

    dates = pd.date_range("2019-11-30", "2021-01-31", freq="ME")
    orders = {
        name: dict.fromkeys(dates, Basket([code], 10, 1, False))
        for name, code in [("attack", "A"), ("defense", "B")]
    }
    rules = {2020: "defense", 2021: "attack"}
    old = {2020: "attack", 2021: "defense"}
    plans = scenarios(orders, rules, old)
    assert list(plans["walk"]) == list(dates[2:])
    assert list(plans["december"]) == list(dates[1:])
    assert list(plans["carry"]) == list(dates)
    assert plans["walk"][dates[-2]].codes == ["B"]
    assert plans["walk"][dates[-1]].codes == ["A"]
    assert plans["locked"][dates[-2]].codes == ["A"]
    assert plans["locked"][dates[-1]].codes == ["B"]
    assert plans["fixed"][dates[-1]].codes == ["B"]


def test_replay_cash_and_december_are_distinct_and_reprice_the_same_signals():
    from fishbowl.accounts40 import replay, stats

    panel, dates, _, order = example()
    cash = replay(panel, order, "walk", False, None)
    assert cash.index.equals(dates[1:])
    assert cash.cash.iloc[:2].eq(1_000_000).all()
    assert cash.max_stock.iloc[2] == pytest.approx(11 * 10000 / cash.nav.iloc[2])
    locked = replay(panel, order, "locked", False, None)
    pd.testing.assert_frame_equal(cash, locked)
    december = replay(panel, order, "december", False, None)
    assert december.index.equals(dates)
    assert december.holdings.tolist() == [0, 1, 1, 4, 3]
    summary = stats(december, 2020, 2020)
    assert summary["max_stock"] == pytest.approx(11 * 9900 / december.nav.iloc[3])
    assert summary["stamp"] == pytest.approx(99.95)
    assert summary["cost"] == pytest.approx(1_000_000 - december.nav.iloc[-1])
    doubled = replay(panel, order, "walk", True, None)
    assert doubled.slip.sum() == 300
    assert doubled.nav.iloc[-1] < cash.nav.iloc[-1]


@pytest.mark.parametrize("failed", ["validation", "test", "all", "later"])
def test_gates_never_substitute_locked_double_or_fixed_later(failed):
    from fishbowl.accounts40 import acceptance

    rows = []
    for group, scenario, double, window in product(
        ["800_base", "1800_mix"],
        ["fixed", "walk", "locked"],
        [False, True],
        ["validation", "test", "all", "later"],
    ):
        values = dict(GOALS)
        if (
            group == "1800_mix"
            and not double
            and window == failed
            and scenario == ("walk" if window == "later" else "fixed")
        ):
            values["cagr"] -= 1e-12
        rows.append(
            dict(group=group, scenario=scenario, double=double, window=window, meets=meets(values))
        )
    checks = acceptance(pd.DataFrame(rows))
    assert checks["800_base"]["accepted"]
    assert not checks["1800_mix"]["accepted"]
    assert not checks["1800_mix"][failed]


@pytest.mark.parametrize("label", ["grid", "stress", "selection", "starts"])
def test_baseline_rejects_drift_in_any_candidate_or_start(label):
    from fishbowl.accounts40 import verify_baseline

    original = pd.read_csv(f"docs/v31/{label}.csv")
    table = original.assign(group="800_base")
    verify_baseline(label, table, original)
    col = "selected" if label == "selection" else "max_dd"
    table.loc[len(table) - 1, col] = True if col == "selected" else -0.9
    with pytest.raises(ValueError, match="baseline"):
        verify_baseline(label, table, original)


def test_relative_uses_same_cost_aligned_benchmark_and_matching_pool():
    from fishbowl.accounts40 import comparisons

    _, dates, _, _ = example()
    paths = {}
    for i, group in enumerate(
        ["800_base", "1800_base", "800_mix", "1800_mix", "800_capped", "1800_capped"]
    ):
        for scenario in ("walk", "locked"):
            paths[group, scenario] = pd.DataFrame(
                dict(
                    nav=[100, 98, 101, 102 + i + (scenario == "walk")],
                    benchmark=[100, 102, 101, 110],
                    cash=10,
                    turnover=1,
                    cost=i,
                ),
                index=dates[1:],
            )
    table = pd.DataFrame(comparisons(paths, "walk", "later", True))
    assert table.double.all()
    rows = table[table.group == "1800_capped"].set_index("kind")
    assert rows.reference.to_dict() == dict(
        benchmark="H00300",
        baseline="800_base",
        pool="800_capped",
        selection="1800_base",
        weight="1800_mix",
        locked="1800_capped",
    )
    assert rows.loc["locked", "ref_scenario"] == "locked"
    assert rows.loc["selection", "ref_scenario"] == "walk"
    assert rows.loc["locked", "cagr_diff"] == pytest.approx(
        1.08 ** (365.25 / 57) - 1.07 ** (365.25 / 57)
    )
    assert rows.loc["benchmark", "months"] == 2
    d = paths["1800_capped", "walk"]
    r = d[["nav", "benchmark"]].pct_change().iloc[1:]
    assert rows.loc["benchmark", "tracking_error"] == pytest.approx(
        (r.nav - r.benchmark).std() * np.sqrt(252)
    )
    d.iloc[-1, d.columns.get_loc("benchmark")] += 1
    with pytest.raises(ValueError, match="benchmark"):
        comparisons(paths, "walk", "later", True)


def test_reject_nonempty_output_folder(tmp_path):
    from fishbowl.v40 import main

    (tmp_path / "prior").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--weights", "absent", "--out", str(tmp_path)])
    assert exc.value.code == 2


def test_replay_comparison_matches_both_walk_and_fixed_at_each_cost():
    from fishbowl.accounts40 import verify_baseline

    prior = pd.read_csv("docs/v31/comparison.csv")
    table = prior[prior.scenario != "H00300"].copy()
    table["group"] = "800_base"
    table["double"] = table.scenario.str.endswith("_double")
    table["scenario"] = table.scenario.str.removesuffix("_double")
    verify_baseline("comparison", table, prior)
    table.loc[table.scenario.eq("walk") & table.double, "sharpe"] += 0.01
    with pytest.raises(ValueError, match="baseline"):
        verify_baseline("comparison", table, prior)


def test_quarter_digest_rejects_changes_in_name_or_content(tmp_path):
    import hashlib

    from fishbowl.v40 import quarter_digest

    expected = ""
    for name in ("10.json", "2.json"):
        (tmp_path / name).write_bytes(name.encode())
        expected += name + ":" + hashlib.sha256(name.encode()).hexdigest() + "\n"
    frozen = hashlib.sha256(expected.encode()).hexdigest()
    assert quarter_digest(tmp_path) == frozen
    (tmp_path / "2.json").rename(tmp_path / "3.json")
    assert quarter_digest(tmp_path) != frozen


def yearly_sample():
    from fishbowl.engine import Panel

    dates = pd.date_range("2017-01-31", "2026-07-31", freq="ME")
    bars = pd.DataFrame(
        dict(
            open=10.0,
            close=10.0,
            preclose=10.0,
            trading=True,
            can_buy=True,
            can_sell=True,
            atr=0.4,
            breakdown=False,
        ),
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "code"]),
    )
    bars.loc[(pd.Timestamp("2020-02-29"), "A"), "close"] = 20
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=dates))
    order = dict.fromkeys(dates, Basket(["A"], 10, 1, False))
    return panel, order


def test_candidate_training_excludes_future_returns_and_double_cost(tmp_path):
    from fishbowl.accounts40 import candidates

    panel, order = yearly_sample()
    tables, training, paths = candidates(panel, {"attack": order}, "800_base", tmp_path, None)
    assert len(training) == 6
    assert training[0]["year"] == 2020 and training[0]["return"] < 0
    assert training[1]["year"] == 2021 and training[1]["return"] > 0
    assert tables.keys() == {"grid", "stress"}
    assert len(tables["grid"]) == len(tables["stress"]) == 6
    for double, name in [(False, "grid"), (True, "stress")]:
        d = pd.read_csv(tmp_path / f"{name}_800_base_attack.csv")
        assert d.nav.iloc[-1] == paths["attack", double].nav.iloc[-1]


def test_selected_paths_preserve_cost_and_yearly_labels(tmp_path):
    from fishbowl.accounts40 import candidates, selected_paths

    panel, order = yearly_sample()
    group = "1800_mix"
    orders = {"attack": order, "cash": dict.fromkeys(order, Basket([], 10, 1, False))}
    rules = dict.fromkeys(FOLDS, "attack")
    locked = dict.fromkeys(FOLDS, "cash")
    _, training, fixed = candidates(panel, orders, group, tmp_path, None)
    assert all(r["trades"] == 0 for r in training if r["variant"] == "cash")
    paths, rows, annual = selected_paths(
        panel, orders, group, rules, locked, fixed, True, tmp_path, None
    )
    assert paths[group, "locked"].holdings.eq(0).all()
    assert (tmp_path / "1800_mix_walk_double_daily.csv").exists()
    table = pd.DataFrame(rows)
    assert table.double.all() and len(table) == 21
    assert table[table.scenario.eq("walk")].cost.sum() > 0
    annual = pd.DataFrame(annual)
    assert annual[annual.scenario.eq("locked")].variant.eq("cash").all()
    assert annual[annual.scenario.eq("walk")].variant.eq("attack").all()


def test_accounts_refuse_an_incomplete_order_matrix_before_simulation(tmp_path):
    from fishbowl.accounts40 import GROUPS, VARIANTS, accounts

    panel, order = yearly_sample()
    plans = {g: dict.fromkeys(VARIANTS, order) for g in GROUPS}
    del plans["1800_mix"]["defense"]
    with pytest.raises(ValueError, match="candidates"):
        accounts(panel, plans, tmp_path, None, tmp_path)
    assert not list(tmp_path.iterdir())


def test_observations_reset_to_the_frozen_candidate_and_do_not_annualize(tmp_path):
    from fishbowl.engine import Panel
    from fishbowl.observation import LAST, SIGNAL
    from fishbowl.v40 import followup

    panel, order = yearly_sample()
    group = "800_base"
    plans = {group: {"attack": order, "cash": dict.fromkeys(order, Basket([], 10, 1, False))}}
    names = {group: {2020: "cash", **{y: "attack" for y in range(2021, 2026)}}}
    days = pd.bdate_range(SIGNAL, LAST)
    bars = panel.bars.iloc[: len(days)].copy()
    bars.index = pd.MultiIndex.from_product([days, ["A"]], names=["date", "code"])
    august = Panel(bars, {}, {}, pd.Series(100.0, index=days))
    followup(panel, august, plans, names, tmp_path, None)
    observation = pd.read_csv(tmp_path / "observation.csv").iloc[0]
    assert observation.group == group and observation.variant == "cash"
    assert observation["return"] == 0
    assert observation[["meets", "cagr", "sharpe", "turnover"]].isna().all()
    last = pd.read_csv(tmp_path / "august.csv").iloc[0]
    assert last.variant == "cash" and last.targets == 0 and last["return"] == 0
    windows = pd.read_csv(tmp_path / "origins.csv")
    assert len(windows) == 37 and windows.group.eq(group).all()
    assert windows.variant.eq("walk").all() and windows.turnover.gt(0).all()
