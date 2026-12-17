"""Stock Master v3.8：固定四个股票池、三种排序、两条仓位路径。"""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .audit38 import verify_frozen
from .breadth import ranking
from .coverage36 import inventory
from .diagnostics38 import diagnose
from .factors38 import MODELS, POOLS, prepare
from .filings import YEARS, load_year
from .forward import GOALS
from .models import ranked
from .observation import LAST, SIGNAL, evaluate, load_panel
from .regime import votes
from .relative38 import comparisons, improvement
from .universe import snapshots
from .v3 import FOLDS, WINDOWS, digest, measure, plan, save, simulate
from .v31 import index_prices, verify_legacy
from .v32 import ORIGINS, fresh
from .v34 import save_summary
from .v37 import gates

BASE = {"800_E_attack": "attack", "800_E_switch": "switch"}


def orders_for(values, defense, state):
    if (
        state.empty
        or not state.isin([0, 1, 2]).all()
        or not state.index.to_period("M").equals(
            pd.period_range(state.index[0], state.index[-1], freq="M")
        )
    ):
        raise ValueError("Invalid market votes or missing signal month")

    def sleeve(x, model, n):
        order = ranking(x, model)
        if set(order) != set(state.index):
            raise ValueError("Missing signal month")
        return plan({d: list(names) for d, names in order.items()}, n, model)

    safe = sleeve(defense, "F", 30)
    orders = {}
    for pool in POOLS:
        for model in MODELS:
            attack = sleeve(values[pool], model, 10)
            orders[f"{pool}_{model}_attack"] = attack
            orders[f"{pool}_{model}_switch"] = {
                day: attack[day] if score == 2 else safe[day] for day, score in state.items()
            }
    return orders


def verify_cash(table, prior):
    """与旧版两种成本的独立现金账户对账，不用连续持仓的 later 段。"""
    metrics = ["return", *GOALS, "avg_exposure", "turnover", "avg_stocks"]
    current = table[table.variant.isin(BASE)].copy()
    current["variant"] = current.variant.map(BASE)
    keys = ["variant", "double"]
    a = current.set_index(keys).sort_index()[metrics]
    b = prior[prior.variant.isin(BASE.values())].set_index(keys).sort_index()[metrics]
    if (
        len(a) != len(BASE) * 2
        or not a.index.is_unique
        or not a.index.equals(b.index)
        or not np.allclose(a, b, atol=1e-9, rtol=0)
    ):
        raise ValueError("v3.6 cash baseline mismatch")


def accounts(panel, orders, out, hku, archive):
    cash, annual, relative = [], [], []
    for double, label in [(False, "grid"), (True, "stress")]:
        history, independent, rows = {}, {}, []
        for name, order in orders.items():
            d = simulate(panel, order, hku=hku, double=double).daily
            history[name] = d
            d.to_csv(out / f"{label}_{name}.csv", index_label="date")
            for w, years in WINDOWS.items():
                rows.append(dict(variant=name, window=w, **measure(d, *years)))

            # 单独开账：首月现金，不能沿用 2019 年 12 月的信号。
            d = simulate(
                panel, order, hku=hku, double=double, start="2020-01-01", end="2025-12-31"
            ).daily
            independent[name] = d
            suffix = "_double" if double else ""
            d.to_csv(out / f"{name}{suffix}_daily.csv", index_label="date")
            cash.append(dict(variant=name, double=double, **measure(d, 2020, 2025)))
            if not double:
                annual.extend(dict(variant=name, year=y, **measure(d, y, y)) for y in FOLDS)
            print(label, "history and cash", name, flush=True)

        table = pd.DataFrame(rows)
        verify_legacy(table, pd.read_csv(archive / f"{label}.csv"), BASE)
        save_summary(table, out, label)
        if not double:
            grid = table
        print("v3.6 reproduced", label, flush=True)
        for w in ("development", "validation", "test", "all"):
            relative.extend(comparisons(history, w, double))
        relative.extend(comparisons(independent, "cash", double))

    cash = pd.DataFrame(cash)
    verify_cash(cash, pd.read_csv(archive / "comparison.csv"))
    print("v3.6 reproduced cash, both costs", flush=True)
    save(cash, out, "comparison")
    save(annual, out, "annual")
    relative = pd.DataFrame(relative)
    save(relative, out, "relative")
    return gates(grid, cash[~cash.double]), improvement(relative)


def observation(panel, orders, out, hku):
    rows = []
    for name, order in orders.items():
        d = simulate(panel, order, start="2026-01-01", hku=hku).daily
        d.to_csv(out / f"observation_{name}.csv", index_label="date")
        rows.append(dict(variant=name, window="observation", **measure(d, 2026, 2026)))
    save_summary(rows, out, "observation")


def august(panel, orders, out, hku):
    rows = []
    for name, order in orders.items():
        row = evaluate(panel, order, hku)
        rows.append(dict(variant=name, **row))
        # 旧版 evaluate 只返回汇总；独立重放保留本地日账本并核对区间收益。
        d = simulate(panel, {SIGNAL: order[SIGNAL]}, start=SIGNAL, end=LAST, hku=hku).daily
        if d.nav.iloc[-1] / d.nav.iloc[0] - 1 != row["return"]:
            raise ValueError("August replay mismatch")
        d.to_csv(out / f"august_{name}.csv", index_label="date")
    save(rows, out, "august")
    return {"available": True, "sessions": len(panel.benchmark) - 1}


def rolling(panel, orders, out, hku):
    rows = []
    traces = []
    for name, order in orders.items():
        for start in ORIGINS:
            daily = fresh(panel, order, start, hku)
            first, last = daily.index[[0, -1]]
            info = dict(variant=name, origin=str(start))
            rows.append(
                dict(**info, first=first, last=last, **measure(daily, first.year, last.year))
            )
            traces.append(daily.assign(**info))
        print("cash starts", name, len(ORIGINS), flush=True)
    save(rows, out, "origins")
    pd.concat(traces).to_csv(out / "origin_paths.csv", index_label="date")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v38"))
    parser.add_argument("--archive", type=Path, default=Path("docs/v36"))
    parser.add_argument("--inventory", type=Path, default=Path("docs/v37/inventory.json"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    print("checking frozen inputs", rev, flush=True)
    audit = inventory(args.data, args.weights, args.reports, None)
    verify_frozen("inventory", audit, json.loads(args.inventory.read_bytes()))
    (out / "inventory.json").write_text(json.dumps(audit, indent=2) + "\n")
    hku = None
    if args.hku:
        import hikyuu as hku

    frame, panel = snapshots(args.data, args.weights)
    reports = pd.concat([load_year(args.reports, y) for y in YEARS], ignore_index=True)
    print("ranking four pools", flush=True)
    values = prepare(frame, reports, out)
    print("ranking 1800 defense", flush=True)
    defense, fits = ranked(frame, "1800")
    save([dict(pool="1800", model="F", **r) for r in fits], out, "defense_fits")
    calendar = panel.benchmark.index
    dates = calendar[~calendar.to_period("M").duplicated(keep="last")]
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete research calendar")
    state = votes(index_prices(args.data), dates)
    state.rename("votes").to_csv(out / "signals.csv", index_label="signal")
    orders = orders_for(values, defense, state)
    checks, gains = accounts(panel, orders, out, hku, args.archive)
    print("2026 independent observations", flush=True)
    observation(panel, orders, out, hku)
    codes = {c for order in orders.values() for c in order[SIGNAL].codes}
    august_meta = august(load_panel(args.data, codes), orders, out, hku)
    rolling(panel, orders, out, hku)
    print("gross diagnostic periods", flush=True)
    diagnose(values, out)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    meta = dict(
        commit=rev,
        inputs=audit["inputs"],
        archive={k: digest(args.archive / k) for k in ("grid.csv", "stress.csv", "comparison.csv")},
        versions={k: version(k) for k in packages},
        policies=len(orders),
        starts_per_policy=len(ORIGINS),
        origins=len(ORIGINS) * len(orders),
        goals=GOALS,
        checks=checks,
        improvement=gains,
        august=august_meta,
        blind_test=audit["blind_test"],
        rows=len(frame),
        symbols=frame.code.nunique(),
        sessions=len(calendar),
        months=len(state),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
