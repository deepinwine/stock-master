"""Stock Master v3.6: fixed, annual and market-state selection under two risk budgets."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .allocation import scaled, volatility
from .breadth import ranking
from .counterfactual import aggregate, replay
from .coverage36 import inventory
from .forward import GOALS, choose
from .models import ranked
from .observation import observe
from .regime import votes
from .universe import snapshots
from .v3 import FOLDS, WINDOWS, digest, measure, plan, save, simulate
from .v31 import history, index_prices, verify_legacy
from .v32 import ORIGINS, fresh
from .v34 import save_summary

TIERS = {"": "raw", "_vol": "vol"}
SIDES = ("attack", "defense")


def baskets(attack, defense, returns):
    if not attack or attack.keys() != defense.keys():
        raise ValueError("Missing sleeve month")
    base = dict(attack=attack, defense=defense)
    controlled = {
        key: {s: scaled(b, volatility(returns, s, b)) for s, b in orders.items()}
        for key, orders in base.items()
    }
    return {"": base, "_vol": controlled}


def elections(table):
    if not (table.start.eq(table.year - 3) & table.end.eq(table.year - 1)).all():
        raise ValueError("Invalid election history")
    choices = {suffix: {} for suffix in TIERS}
    for year, rows in table.groupby("year"):
        for suffix in TIERS:
            pair = {k + suffix for k in SIDES}
            group = rows[rows.variant.isin(pair)]
            if len(group) != 2 or set(group.variant) != pair:
                raise ValueError("Missing election candidate")
            choices[suffix][int(year)] = choose(group)[0]
    return choices


def routes(state, choices=None):
    days = state.index
    if (
        state.empty
        or not days.to_period("M").equals(pd.period_range(days[0], days[-1], freq="M"))
        or not state.isin([0, 1, 2]).all()
    ):
        raise ValueError("Invalid state or missing signal month")
    result = {}
    for suffix in TIERS:
        for side in SIDES:
            result[side + suffix] = dict.fromkeys(days, side)
        result["switch" + suffix] = {s: "attack" if v == 2 else "defense" for s, v in state.items()}
        if choices is not None:
            result["annual" + suffix] = {
                s: choices[suffix][s.year].removesuffix(suffix) for s in days
            }
    return result


def verdict(grid, results, choices):
    answer = {}
    for suffix, tier in TIERS.items():
        key = choices[suffix][2020]
        fixed = grid[grid.variant == key].set_index("window")
        gates = {w: bool(fixed.at[w, "meets"]) for w in ("validation", "test", "all")}
        walk = results[(results.variant == "annual" + suffix) & ~results.double]
        gates["later"] = bool(walk.meets.item())
        answer[tier] = dict(fixed=key, gates=gates, accepted=all(gates.values()))
    return answer


def prepare(folder, frame, returns, out):
    fits = []
    sides = []
    for pool, model, n in [("800", "E", 10), ("1800", "F", 30)]:
        values, logs = ranked(frame, pool)
        order = ranking(values, model)
        sides.append(plan({d: list(names) for d, names in order.items()}, n, model))
        fits.extend(dict(pool=pool, model=model, **r) for r in logs)
    dates = pd.DatetimeIndex(sorted(sides[0]))
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete research calendar")
    save(fits, out, "fits")
    return votes(index_prices(folder), dates), baskets(*sides, returns)


def orders_for(sides, paths):
    return {
        key: {d: sides["_vol" if key.endswith("_vol") else ""][side][d] for d, side in path.items()}
        for key, path in paths.items()
    }


def calibrate(panel, state, sides, out, hku, archive):
    orders = orders_for(sides, routes(state))
    history_rows = []
    grids = []
    for double, label in [(False, "grid"), (True, "stress")]:
        rows = []
        for key, order in orders.items():
            result = simulate(panel, order, hku=hku, double=double)
            daily = result.daily
            for w, years in WINDOWS.items():
                rows.append(dict(variant=key, window=w, **measure(daily, *years)))
            if not double and key.startswith(SIDES):
                fills = result.orders.loc[result.orders.status == "filled", "date"]
                history_rows.extend(history(key, daily, fills))
                history_rows.append(
                    dict(
                        year=2026,
                        variant=key,
                        start=2023,
                        end=2025,
                        trades=int(fills.dt.year.between(2023, 2025).sum()),
                        **measure(daily, 2023, 2025),
                    )
                )
        table = pd.DataFrame(rows)
        verify_legacy(table, pd.read_csv(archive / (label + ".csv")), {k: k for k in orders})
        save_summary(table, out, label)
        grids.append(table)
        print("v3.4 verified", label, flush=True)
    candidates = pd.DataFrame(history_rows)
    choices = elections(candidates)
    candidates["selected"] = [
        r.variant == choices["_vol" if r.variant.endswith("_vol") else ""][r.year]
        for r in candidates.itertuples()
    ]
    save(candidates, out, "selection")
    return grids[0], choices


def compare(panel, state, sides, choices, out, hku):
    paths = routes(state[state.index.year.isin(FOLDS)], choices)
    orders = orders_for(sides, paths)
    signals = pd.DataFrame(paths)
    signals["votes"] = state.loc[signals.index]
    signals.to_csv(out / "signals.csv", index_label="signal")
    main, yearly, carry, events, summary = [], [], [], [], []
    for key, order in orders.items():
        suffix = "_vol" if key.endswith("_vol") else ""
        pair = sides[suffix]
        for double in (False, True):
            info = dict(variant=key, double=double)
            result = simulate(
                panel, order, hku=hku, double=double, start="2020-01-01", end="2025-12-31"
            )
            daily = result.daily
            main.append(dict(**info, **measure(daily, 2020, 2025)))
            name = key + ("_double" if double else "")
            daily.to_csv(out / (name + "_daily.csv"), index_label="date")
            if not double:
                yearly.extend(dict(variant=key, year=y, **measure(daily, y, y)) for y in FOLDS)
            if key.startswith(("annual", "switch")):
                rows = replay(panel, pair, paths[key], result, hku=hku, double=double)
                events.extend({**info, **r} for r in rows)
                summary.extend({**info, **r} for r in aggregate(rows))
            if key.startswith("annual"):
                frozen = pair[choices[suffix][2020].removesuffix(suffix)]
                prior = {d: b for d, b in frozen.items() if d.year < 2020}
                old = simulate(panel, {**prior, **order}, hku=hku, double=double, end="2025-12-31")
                carry.append(dict(**info, **measure(old.daily, 2020, 2025)))
        print("cash and replays", key, flush=True)
    for label, rows in [
        ("comparison", main),
        ("annual", yearly),
        ("carry", carry),
        ("events", events),
        ("directions", summary),
    ]:
        save(rows, out, label)
    return pd.DataFrame(main), orders


def origins(panel, orders, out, hku):
    rows = []
    paths = []
    for key, order in orders.items():
        for start in ORIGINS:
            d = fresh(panel, order, start, hku)
            first, last = d.index[[0, -1]]
            rows.append(
                dict(
                    variant=key,
                    origin=str(start),
                    first=first,
                    last=last,
                    **measure(d, first.year, last.year),
                )
            )
            paths.append(d[["nav", "cash", "holdings"]].assign(variant=key, origin=str(start)))
        print("cash starts", key, len(ORIGINS), flush=True)
    save(rows, out, "origins")
    pd.concat(paths).to_csv(out / "origin_paths.csv", index_label="date")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--increment", type=Path, help="Audit-only H00300 extension")
    parser.add_argument("--out", type=Path, default=Path("outputs/v36"))
    parser.add_argument("--archive", type=Path, default=Path("docs/v34"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    hku = None
    if args.hku:
        import hikyuu as hku
    audit = inventory(args.data, args.weights, args.reports, args.increment)
    (out / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
    frame, panel, returns = snapshots(args.data, args.weights, with_returns=True)
    state, sides = prepare(args.data, frame, returns, out)
    grid, choices = calibrate(panel, state, sides, out, hku, args.archive)
    results, orders = compare(panel, state, sides, choices, out, hku)
    checks = verdict(grid, results, choices)
    print("historical gates", checks, flush=True)
    observations = orders_for(sides, routes(state[state.index.year == 2026], choices))
    rows = []
    for key, order in observations.items():
        d = simulate(panel, order, hku=hku, start="2026-01-01").daily
        rows.append(dict(variant=key, window="observation", **measure(d, 2026, 2026)))
    save_summary(rows, out, "observation")
    august = observe(args.data, observations, out, hku)
    origins(panel, orders, out, hku)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    meta = dict(
        commit=rev,
        versions={k: version(k) for k in packages},
        policies=len(orders),
        starts_per_policy=len(ORIGINS),
        august=august,
        rows=len(frame),
        symbols=frame.code.nunique(),
        sessions=len(panel.benchmark),
        rules={tier: choices[s] for s, tier in TIERS.items()},
        goals=GOALS,
        historical=checks,
        blind_test=audit["blind_test"],
        archive={k: digest(args.archive / k) for k in ("grid.csv", "stress.csv")},
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
