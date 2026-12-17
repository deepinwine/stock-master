from itertools import product

import numpy as np
import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import Basket, Panel
from fishbowl.forward import GOALS, meets
from fishbowl.v31 import verify_legacy


def example():
    panel, _, codes = sample()
    days = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"])
    bars = panel.bars.copy()
    bars.index = pd.MultiIndex.from_product([days, codes], names=["date", "code"])
    bars.loc[(days[3], codes[0]), "can_sell"] = False
    bars.loc[(days[3], codes[1]), "close"] = 11
    bars.loc[(days[4], codes[1]), "preclose"] = 11
    order = {
        days[0]: Basket(codes[:1], 10, 1, False),
        days[2]: Basket(codes[1:4], 10, 1, False),
        days[4]: Basket([], 10, 1, False),
    }
    return Panel(bars, {}, {}, pd.Series(100.0, index=days)), days, codes, order


def test_cash_reset_next_open_and_realized_fees():
    from fishbowl.v39 import account

    panel, days, _, order = example()
    history = account(panel, order, False, None, cash=False)
    assert history.daily.holdings.tolist() == [0, 1, 1, 4, 3]
    first = history.orders.iloc[0]
    assert (first.signal, first.date, first.price) == (days[0], days[1], 10.005)
    assert history.daily.stamp.tolist() == [0, 0, 0, 0, 99.95]
    assert history.daily.slip.sum() == (10000 * 2 + 9900 * 3) * 0.005
    assert history.daily.fees.sum() == pytest.approx(history.orders.fees.sum())
    assert history.daily.cost.sum() == pytest.approx(1_000_000 - history.daily.nav.iloc[-1])
    cash = account(panel, order, False, None, cash=True)
    assert cash.daily.index.equals(days[1:])
    assert cash.daily.cash.iloc[:2].eq(1_000_000).all()
    assert cash.daily.holdings.tolist() == [0, 0, 3, 3]
    assert cash.orders.date.eq(days[3]).all() and cash.daily.stamp.sum() == 0
    pressure = account(panel, order, True, None, cash=True)
    assert pressure.daily.slip.sum() == 300
    assert pressure.daily.nav.iloc[-1] < cash.daily.nav.iloc[-1]


def test_actual_includes_blocked_positions_at_next_close_grouped_by_signal():
    from fishbowl.v39 import account, actual

    panel, days, codes, order = example()
    sectors = pd.DataFrame(
        {codes[0]: ["旧", "甲", "乙"], codes[1]: ["甲", "甲", "乙"], codes[2]: [None, "", "甲"]},
        index=days[[0, 2, 3]],
    )
    result = account(panel, order, False, None, cash=False)
    table = pd.DataFrame(actual(result, sectors))
    assert table.signal.tolist() == [days[0], days[2]]
    row = table.iloc[-1]
    nav = result.daily.at[days[3], "nav"]
    assert row.date == days[3] and row.industries == 2 and row.stocks == 4
    # 旧仓 1 万股，后买三只各 9900 股；缺失与空字符串合并为一个行业。
    assert row.max_stock == pytest.approx(9900 * 11 / nav)
    assert row.max_industry == pytest.approx(208900 / nav)
    assert row.exposure == pytest.approx(406900 / nav)
    assert row.hhi == pytest.approx((208900**2 + 198000**2) / nav**2)
    blocked = account(panel, {days[0]: Basket([], 10, 1, False)}, False, None, cash=False)
    assert actual(blocked, sectors)[0]["hhi"] == 0


def test_sector_snapshots_follow_old_holdings_without_future_data(tmp_path):
    from fishbowl.v39 import sector_history

    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect(str(tmp_path / "market.duckdb")) as db:
        db.sql("""create table industry(security_id varchar, snap_date date, industry varchar)""")
        db.sql("""insert into industry values ('CN:SSE:600001', '2020-01-15', '甲-1'),
            ('CN:SSE:600001', '2020-02-22', ''), ('CN:SSE:600001', '2020-03-01', '乙-2'),
            ('CN:SZSE:000001', '2020-01-31', '丙-1')""")
    dates = pd.date_range("2019-12-31", periods=4, freq="ME")
    x = sector_history(tmp_path, dates, ["SH600001", "SZ000001"])
    assert x.SH600001.tolist() == ["未知", "甲", "甲", "乙"]
    assert x.SZ000001.tolist() == ["未知", "丙", "丙", "丙"]


def test_comparisons_fix_the_other_dimensions_and_costs():
    from fishbowl.relative39 import comparisons

    _, days, _, _ = example()
    names = [f"{p}_E_{s}" for p, s in product(("300", "800"), ("attack", "switch"))]
    names += [
        "300_" + "_".join(items)
        for items in product(
            ("four", "blend"), ("cap", "free"), ("equal", "inv", "vol"), ("attack", "switch")
        )
    ]
    paths = {
        name: pd.DataFrame(
            dict(
                nav=[100, 95, 105, 101, 100 + i],
                benchmark=[100, 100, 120, 115, 110],
                cash=10,
                turnover=1,
                cost=[90, i, 0, 0, 0],
            ),
            index=days,
        )
        for i, name in enumerate(names)
    }
    rows = pd.DataFrame(comparisons(paths, "validation", True))
    assert rows.double.all() and rows.window.eq("validation").all()
    key = "300_blend_cap_vol_switch"
    group = rows[rows.variant == key].set_index("kind")
    assert group.reference.to_dict() == dict(
        cap="300_blend_free_vol_switch",
        vol="300_blend_cap_inv_switch",
        selection="300_E_switch",
        benchmark="H00300",
        switch="300_blend_cap_vol_attack",
    )
    assert (
        rows[(rows.variant == "300_four_free_inv_attack") & (rows.kind == "inv")].reference.item()
        == "300_four_free_equal_attack"
    )
    assert rows[rows.kind == "pool"].reference.tolist() == ["800_E_attack", "800_E_switch"]
    row = group.loc["benchmark"]
    d = paths[key]
    assert row.cagr_diff == pytest.approx(
        (d.nav.iloc[-1] / 100) ** (365.25 / 59) - 1.1 ** (365.25 / 59)
    )
    assert row.month_win_rate == 0.5 and row.months == 2
    assert row.max_dd_diff == pytest.approx(-0.05 - (110 / 120 - 1))
    assert row.cost == names.index(key)
    ret = d[["nav", "benchmark"]].pct_change().iloc[1:]
    sharpe = ret.mean() / ret.std() * np.sqrt(252)
    assert row.sharpe_diff == pytest.approx(sharpe.nav - sharpe.benchmark)
    assert row.tracking_error == pytest.approx((ret.nav - ret.benchmark).std() * np.sqrt(252))
    assert row.avg_exposure == pytest.approx((1 - d.cash / d.nav).iloc[1:].mean())
    assert row.turnover == pytest.approx((1 / d.nav.iloc[1:]).mean() * 252)


def test_defensive_cash_periods_use_adjacent_signal_closes():
    from fishbowl.relative39 import defensive

    days = pd.to_datetime(
        ["2019-12-31", "2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"]
    )
    votes = pd.Series([0, 1, 2, 0], index=days[[0, 1, 3, 5]])
    key, ref = "300_four_free_vol_switch", "300_four_free_inv_switch"
    orders = {
        name: dict.fromkeys(votes.index, Basket(["a"], 1, budget, False))
        for name, budget in [(key, 0.45), (ref, 0.85)]
    }
    paths = {
        key: pd.DataFrame(dict(nav=[100, 120, 110, 110, 140], cash=60), index=days[1:]),
        ref: pd.DataFrame(dict(nav=[200, 180, 180, 180, 100], cash=18), index=days[1:]),
    }
    rows = defensive(paths, orders, votes, False)
    assert len(rows) == 1
    row = rows[0]
    assert row["signal"] == days[1] and row["end"] == days[3]
    assert row["reduced"] and row["target"] == 0.45 and row["ref_target"] == 0.85
    assert row["exposure"] == 0.5 and row["ref_exposure"] == 0.9
    assert row["return_diff"] == pytest.approx(0.2)


@pytest.mark.parametrize("label", ["grid", "stress", "comparison"])
def test_all_eight_baselines_must_match(label):
    from fishbowl.v39 import BASE, verify_cash

    prior = pd.read_csv(f"docs/v38/{label}.csv")
    assert len(BASE) == 8
    current = prior[prior.variant.isin(BASE.values())].copy()
    current["variant"] = current.variant.map({old: name for name, old in BASE.items()})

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
def test_acceptance_never_pools_variants_or_replaces_cash_with_later(failed):
    from fishbowl.v39 import gates

    rows = []
    for key in ("300_four_cap_equal_attack", "300_four_cap_inv_attack"):
        for w in ("validation", "test", "all", "later", "cash"):
            values = dict(GOALS)
            if "equal" in key and w == failed:
                values["cagr"] -= 1e-12
            rows.append(dict(variant=key, window=w, meets=meets(values)))
    t = pd.DataFrame(rows)
    checks = gates(t[t.window != "cash"], t[t.window == "cash"])
    assert checks["300_four_cap_equal_attack"]["accepted"] == (failed == "later")
    assert checks["300_four_cap_inv_attack"]["accepted"]


def test_rejects_nonempty_output_folder_before_work(tmp_path):
    from fishbowl.v39 import main

    (tmp_path / "prior").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--weights", "absent", "--out", str(tmp_path)])
    assert exc.value.code == 2
