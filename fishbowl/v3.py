"""Stock Master v3: fixed month-end experiments with one continuous walk-forward."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from itertools import product
from pathlib import Path

import pandas as pd

from .engine import Basket, run
from .forward import GOALS, choose, meets, stress
from .models import NAMES, ranked
from .performance import risk_metrics
from .report import audit, save_result
from .selection import Config
from .universe import POOLS, snapshots

FOLDS = range(2020, 2026)
WINDOWS = {
    "development": (2017, 2019),
    "validation": (2020, 2022),
    "test": (2023, 2025),
    "all": (2017, 2025),
    "observation": (2026, 2026),
    "later": (2020, 2025),
}


def grid():
    return {
        f"{pool}_{model}_{n}": (pool, model, n)
        for pool, model, n in product(POOLS, NAMES, (10, 20, 30, 40))
    }


def plan(order, n, model):
    return {
        d: Basket(names[:n], n, 0.85 if model in "DF" else 1.0, model == "H")
        for d, names in order.items()
    }


def elect(table):
    return {y: choose(table.loc[table.year == y])[0] for y in FOLDS}


def window(series, start, end):
    first = series.index.searchsorted(pd.Timestamp(start, 1, 1))
    return series.iloc[max(0, first - 1) :].loc[: str(end)]


def prepare(frame, out):
    baskets = {}
    fits = []
    coverage = []
    for pool in POOLS:
        values, training = ranked(frame, pool)
        fits.extend(dict(pool=pool, **r) for r in training)
        groups = values.groupby("date")
        if groups.ngroups != 115:
            raise ValueError("Missing monthly cross section")
        for model in NAMES:
            order = {}
            for d, x in groups:
                valid = x.dropna(subset=[model]).sort_values(
                    [model, "code"], ascending=[False, True]
                )
                order[d] = valid.code.tolist()[:40]
                coverage.append(dict(pool=pool, model=model, date=d, candidates=len(valid)))
            for name, (p, m, n) in grid().items():
                if p == pool and model == m:
                    baskets[name] = plan(order, n, m)
        print("ranked", pool, flush=True)
    save(fits, out, "fits")
    save(coverage, out, "coverage")
    return baskets


def save(rows, out, name):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.10f")


def simulate(panel, order, *, hku=None, double=False, start="2017-01-01", end="2026-07-31"):
    cfg = Config(risk=False, market=False)
    r = run(panel, stress(cfg) if double else cfg, start, end, hku=hku, baskets=order)
    audit(r, limit=max(b.limit for b in order.values()), allow_resolved=True)
    return r


def measure(d, a, b):
    part = window(d, a, b)
    nav = part.nav
    ret = risk_metrics(nav, part.benchmark)
    days = part.loc[str(a) :]
    return dict(
        **ret,
        meets=meets(ret),
        sessions=len(days),
        avg_exposure=(1 - days.cash / days.nav).mean(),
        turnover=(days.turnover / days.nav).mean() * 252,
        max_stocks=days.holdings.max(),
        avg_stocks=days.holdings.mean(),
    )


def compare(panel, orders, out):
    table = []
    fits = []
    for j, (key, (pool, model, n)) in enumerate(grid().items(), 1):
        r = simulate(panel, orders[key])
        d = r.daily
        traded = r.orders.loc[r.orders.status == "filled"]
        for label, (a, b) in WINDOWS.items():
            table.append(
                dict(variant=key, pool=pool, model=model, limit=n, window=label, **measure(d, a, b))
            )
        for y in FOLDS:
            mask = traded.date.dt.year.between(y - 3, y - 1)
            fits.append(
                dict(
                    year=y,
                    variant=key,
                    start=y - 3,
                    end=y - 1,
                    trades=int(mask.sum()),
                    **measure(d, y - 3, y - 1),
                )
            )
        if j % 20 == 0:
            print("simulated", j, flush=True)
    save(table, out, "grid")
    fits = pd.DataFrame(fits)
    names = elect(fits)
    fits["selected"] = fits.variant == fits.year.map(names)
    save(fits, out, "selection")
    return pd.DataFrame(table), names


def switching(orders, names):
    return {
        day: basket
        for year, key in names.items()
        for day, basket in orders[key].items()
        if day.year == year
    }


def gates(table):
    return {
        w: bool(table.loc[(table.scenario == key) & (table.window == w), "meets"].item())
        for key, w in [
            ("fixed", "validation"),
            ("fixed", "test"),
            ("fixed", "all"),
            ("walk", "later"),
        ]
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(panel, orders, table, names, out, hku, *, save_summary=save):
    focus = names[2020]
    selected = orders[focus]
    rolling = switching(orders, names)
    comparisons = []
    yearly = []
    for k, baskets in [("fixed", selected), ("walk", rolling)]:
        is_walk = k == "walk"
        ranges = {"later": (2020, 2025)} if is_walk else WINDOWS
        dates = {"start": "2020-01-01", "end": "2025-12-31"} if is_walk else {}
        for double in (False, True):
            label = k + "_double" if double else k
            r = simulate(panel, baskets, hku=hku, double=double, **dates)
            save_result(r, out / label, extended=True)
            d = r.daily
            for window_name, (a, b) in ranges.items():
                comparisons.append(dict(scenario=label, window=window_name, **measure(d, a, b)))
            if not double:
                for year in FOLDS if is_walk else range(2017, 2027):
                    yearly.append(
                        dict(
                            scenario=k,
                            year=year,
                            variant=names[year] if is_walk else focus,
                            **measure(d, year, year),
                        )
                    )
                if not is_walk:
                    main = table.loc[table.variant == focus].set_index("window")
                    for row in comparisons:
                        if row["scenario"] == "fixed":
                            for metric in GOALS:
                                if abs(main.at[row["window"], metric] - row[metric]) > 1e-10:
                                    raise ValueError("Fixed rerun differs")
    for name, (a, b) in WINDOWS.items():
        bench = window(panel.benchmark, a, b)
        values = risk_metrics(bench, bench)
        comparisons.append(dict(scenario="H00300", window=name, **values, meets=meets(values)))
    save_summary(yearly, out, "annual")
    save_summary(comparisons, out, "comparison")
    return gates(pd.DataFrame(comparisons))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stock Master monthly v3")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/v3"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    hku = None
    if args.hku:
        import hikyuu as hku
    frame, panel = snapshots(args.data, args.weights)
    orders = prepare(frame, out)
    table, names = compare(panel, orders, out)
    passed = validate(panel, orders, table, names, out, hku)
    paths = [args.data / n for n in ("market.duckdb", "tri.json", "qlib_bin.tar.gz")] + [
        args.weights
    ]
    files = {
        k: digest(p)
        for k, p in zip(["market", "H00300", "intervals", "weights"], paths, strict=True)
    }
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()
    meta = dict(
        commit=rev,
        inputs=files,
        versions={
            p: version(p)
            for p in ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
        },
        rows=len(frame),
        symbols=frame.code.nunique(),
        sessions=len(panel.benchmark),
        goals=GOALS,
        focus=names[2020],
        rules=names,
        gates=passed,
        accepted=all(passed.values()),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
