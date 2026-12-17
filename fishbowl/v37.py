"""Stock Master v3.7: asymmetric entry and staged allocation."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .asymmetric import add_mix, conditions, paths
from .counterfactual import replay
from .coverage36 import inventory
from .forward import GOALS
from .intake import inspect_extra
from .observation import SIGNAL, observe
from .opportunities import common
from .universe import snapshots
from .v3 import FOLDS, WINDOWS, measure, save, simulate
from .v31 import verify_legacy
from .v32 import ORIGINS, fresh
from .v34 import save_summary
from .v36 import orders_for, prepare

BASE = {"switch": "switch", "switch_vol": "switch_vol"}


def gates(grid, main):
    verdict = {}
    for name in main.variant.unique():
        fixed = grid[grid.variant == name]
        checks = {
            w: bool(fixed.loc[fixed.window == w, "meets"].item())
            for w in ("validation", "test", "all")
        }
        checks["cash"] = bool(main.loc[main.variant == name, "meets"].item())
        verdict[name] = dict(**checks, accepted=all(checks.values()))
    return verdict


def verify_cash(table, prior):
    metrics = ["return", *GOALS, "turnover", "avg_exposure", "avg_stocks"]

    def extract(x):
        return x.loc[x.variant.isin(BASE)].set_index(["variant", "double"]).sort_index()[metrics]

    a, b = extract(table), extract(prior)
    if (
        len(a) != 4
        or not a.index.is_unique
        or not a.index.equals(b.index)
        or not np.allclose(a, b, atol=1e-9, rtol=0)
    ):
        raise ValueError("v3.6 cash baseline mismatch")


def historical(panel, state, sides, out, hku, archive):
    orders = orders_for(sides, paths(state))
    standard = None
    for double, label in [(False, "grid"), (True, "stress")]:
        rows = []
        for key, order in orders.items():
            daily = simulate(panel, order, hku=hku, double=double).daily
            for w, years in WINDOWS.items():
                rows.append(dict(variant=key, window=w, **measure(daily, *years)))
            daily.nav.to_csv(out / (label + "_" + key + ".csv"), index_label="date")
        frame = pd.DataFrame(rows)
        verify_legacy(frame, pd.read_csv(archive / (label + ".csv")), BASE)
        save_summary(frame, out, label)
        if not double:
            standard = frame
        print("v3.6 reproduced", label, flush=True)
    return standard


def signal_table(routes, live):
    return pd.DataFrame(routes).join(live.add_prefix("signal_"))


def compare(panel, state, sides, out, hku, archive):
    live = state[state.index.year.isin(FOLDS)]
    routes = paths(live)
    orders = orders_for(sides, routes)
    signal_table(routes, live).to_csv(out / "signals.csv", index_label="signal")
    totals, yearly, events, paired, exits = [], [], [], [], []
    for double in (False, True):
        for suffix in ("", "_vol"):
            ref = "switch" + suffix
            group = {k: v for k, v in routes.items() if k.endswith("_vol") == bool(suffix)}
            pair = sides[suffix]
            account = simulate(
                panel, orders[ref], start="2020-01-01", end="2025-12-31", double=double, hku=hku
            )
            paired.extend(common(panel, pair, routes[ref], group, account, hku=hku, double=double))
            days = sorted(live.index)
            for name, route in group.items():
                result = (
                    account
                    if name == ref
                    else simulate(
                        panel,
                        orders[name],
                        start="2020-01-01",
                        end="2025-12-31",
                        double=double,
                        hku=hku,
                    )
                )
                d = result.daily
                info = dict(variant=name, double=double)
                totals.append(dict(**info, **measure(d, 2020, 2025)))
                d.to_csv(
                    out / (name + ("_double" if double else "") + "_daily.csv"), index_label="date"
                )
                if not double:
                    yearly.extend(dict(variant=name, year=y, **measure(d, y, y)) for y in FOLDS)
                rows = replay(panel, pair, route, result, hku=hku, double=double)
                events.extend({**info, **r} for r in rows)
                by_day = {r["signal"]: r for r in rows}
                for i, s in enumerate(days[1:], 1):
                    prev = days[i - 1]
                    if routes[ref][prev] == "attack" and routes[ref][s] == "defense":
                        e = by_day.get(s, {})
                        exits.append(
                            dict(
                                **info,
                                signal=s,
                                complete=i < len(days) - 1,
                                prior=route[prev],
                                skipped=route[prev] == "defense",
                                dd_improvement=e.get("delta_max_dd"),
                                net_advantage=e.get("delta_return"),
                            )
                        )
                print("cash and events", name, double, len(rows), flush=True)
    table = pd.DataFrame(totals)
    verify_cash(table, pd.read_csv(archive / "comparison.csv"))
    for k, rows in [
        ("comparison", totals),
        ("annual", yearly),
        ("events", events),
        ("opportunities", paired),
        ("exits", exits),
    ]:
        save(rows, out, k)
    return table[~table.double]


def rolling(panel, state, sides, out, hku):
    rows = []
    traces = []
    for start in ORIGINS:
        subset = state.loc[start.start_time : (start + 35).end_time]
        routes = paths(subset)
        for name, order in orders_for(sides, routes).items():
            daily = fresh(panel, order, start, hku)
            first, last = daily.index[[0, -1]]
            info = dict(variant=name, origin=str(start))
            rows.append(
                dict(
                    **info,
                    first=first,
                    last=last,
                    first_stage=routes[name][subset.index[0]],
                    **measure(daily, first.year, last.year),
                )
            )
            traces.append(daily[["nav", "cash", "holdings"]].assign(**info))
        print("verified cash starts", start, flush=True)
    save(rows, out, "origins")
    pd.concat(traces).to_csv(out / "origin_paths.csv", index_label="date")


def august_paths(state):
    return paths(state.loc[[SIGNAL]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/v37"))
    parser.add_argument("--archive", type=Path, default=Path("docs/v36"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    audit = inventory(args.data, args.weights, args.reports, None)
    (out / "inventory.json").write_text(json.dumps(audit, indent=2) + "\n")
    if args.extra:
        extra = inspect_extra(args.data, args.extra, out)
        (out / "supplement.json").write_text(json.dumps(extra, indent=2) + "\n")
    hku = None
    if args.hku:
        import hikyuu as hku
    frame, panel, history = snapshots(args.data, args.weights, with_returns=True)
    votes, sides = prepare(args.data, frame, history, out)
    state = conditions(args.data, frame, history.index, votes)
    add_mix(sides, history)
    state.to_csv(out / "conditions.csv", index_label="signal")
    grid = historical(panel, state, sides, out, hku, args.archive)
    cash = compare(panel, state, sides, out, hku, args.archive)
    decisions = gates(grid, cash)
    obs = orders_for(sides, paths(state[state.index.year == 2026]))
    partial = []
    for name, order in obs.items():
        d = simulate(panel, order, start="2026-01-01", hku=hku).daily
        partial.append(dict(variant=name, window="observation", **measure(d, 2026, 2026)))
    save_summary(partial, out, "observation")
    august = observe(args.data, orders_for(sides, august_paths(state)), out, hku)
    rolling(panel, state, sides, out, hku)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    meta = dict(
        commit=rev,
        versions={p: version(p) for p in packages},
        policies=len(cash),
        origins=len(ORIGINS) * len(cash),
        goals=GOALS,
        checks=decisions,
        august=august,
        blind_test=audit["blind_test"],
        rows=len(frame),
        symbols=frame.code.nunique(),
        sessions=len(panel.benchmark),
        months=len(state),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
