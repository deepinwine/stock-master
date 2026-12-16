"""Descriptive checks only. Run from the repository root after installing the project."""

import argparse
from dataclasses import replace
from pathlib import Path

import hikyuu as hku

from fishbowl.universe import snapshots
from fishbowl.v3 import WINDOWS, grid, measure, prepare, save, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("data/stock.db"))
    parser.add_argument("--out", type=Path, default=Path("outputs/diagnostics"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    frame, panel = snapshots(args.data, args.weights)
    orders = prepare(frame, out)
    rows = []
    for key in ["800_E_10", "1800_F_10", "1800_F_30", "800_G_30", "800_C_20"]:
        for double in (False, True):
            r = simulate(panel, orders[key], hku=hku, double=double)
            for name, (a, b) in WINDOWS.items():
                rows.append(
                    dict(variant=key, double_cost=double, window=name, **measure(r.daily, a, b))
                )
            for year in range(2017, 2026):
                rows.append(
                    dict(
                        variant=key,
                        double_cost=double,
                        window=str(year),
                        **measure(r.daily, year, year),
                    )
                )
            fresh = simulate(
                panel, orders[key], hku=hku, double=double, start="2023-01-01", end="2025-12-31"
            )
            rows.append(
                dict(
                    variant=key,
                    double_cost=double,
                    window="test_fresh",
                    **measure(fresh.daily, 2023, 2025),
                )
            )
        print(key, flush=True)
    save(rows, out, "posthoc")

    rows = []
    for key, (pool, model, n) in grid().items():
        if model != "E":
            continue
        defense = orders[f"{pool}_F_{n}"]
        for case in ("budget", "slots"):
            chosen = {}
            for d, b in orders[key].items():
                codes = b.codes if case == "budget" else b.codes[: len(defense[d].codes)]
                chosen[d] = replace(b, budget=0.85, codes=codes)
                if case == "slots":
                    assert len(codes) == len(defense[d].codes)
            r = simulate(panel, chosen)
            for name, (a, b) in WINDOWS.items():
                rows.append(
                    dict(
                        variant=key,
                        pool=pool,
                        limit=n,
                        control=case,
                        window=name,
                        **measure(r.daily, a, b),
                    )
                )
        print(key, flush=True)
    save(rows, out, "controls")


if __name__ == "__main__":
    main()
