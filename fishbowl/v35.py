"""Stock Master v3.5: return magnitude, downside risk and annual financial features."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .allocation import TARGET, WINDOW, scaled, volatility
from .breadth import ranking
from .conviction import diagnostics
from .dual import METHODS, errors, forecast, periods
from .filings import YEARS, load_year
from .forward import GOALS
from .models import ranked
from .observation import observe
from .regime import votes
from .universe import END, snapshots
from .v3 import digest, plan, save, validate
from .v31 import compare, index_prices, sensitivity
from .v32 import ORIGINS, origins
from .v33 import attribution
from .v34 import save_summary

BASELINES = {k: k for k in ("defense", "defense_vol", "switch", "attack_vol")}


def grid(states, x, defense, history):
    dates = states.index
    if (
        not len(dates)
        or not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
        or set(dates) != set(x.date)
        or set(dates) != set(defense)
        or not states.isin([0, 1, 2]).all()
        or not history.index.is_unique
        or not history.index.is_monotonic_increasing
        or not dates.isin(history.index).all()
    ):
        raise ValueError("Invalid dates, market states or incomplete history")
    if x.duplicated(["date", "code"]).any() or not np.isfinite(x[list(METHODS)]).all().all():
        raise ValueError("Duplicate candidates or missing scores")

    safe = plan({day: list(names) for day, names in defense.items()}, 30, "F")
    orders = {"defense": safe}
    rows = []
    for model in ("F", *METHODS):
        suffix = "" if model == "E" else "_" + model
        if model == "F":
            base = safe
            key = "defense_vol"
        else:
            base = plan({d: list(names[:10]) for d, names in ranking(x, model).items()}, 10, "E")
            key = "attack_vol" + suffix
            orders["switch" + suffix] = {
                d: base[d] if votes == 2 else safe[d] for d, votes in states.items()
            }
        controlled = {}
        for day, b in base.items():
            vol = volatility(history, day, b)
            controlled[day] = scaled(b, vol)
            rows.append(
                dict(
                    date=day,
                    model=model,
                    votes=states.at[day],
                    targets=len(b.codes),
                    volatility=vol,
                    scale=controlled[day].budget / b.budget,
                )
            )
        orders[key] = controlled
    return orders, pd.DataFrame(rows)


def prepare(folder, frame, history, reports, out):
    attack, logs, coverage = forecast(frame, reports)
    defense, fit_d = ranked(frame, "1800")
    logs.extend(dict(pool="1800", model="F", **r) for r in fit_d)
    dates = pd.DatetimeIndex(attack.date.unique()).sort_values()
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete evaluation period")
    states = votes(index_prices(folder), dates)
    orders, details = grid(states, attack, ranking(defense, "F"), history)
    save(details, out, "signals")
    save(logs, out, "fits")
    save(coverage, out, "coverage")
    stats = diagnostics(attack, pd.Timestamp(END), methods=METHODS)
    save(stats, out, "diagnostics")
    save(periods(stats), out, "periods")
    save(errors(attack, pd.Timestamp(END)), out, "errors")
    return states, orders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v35"))
    parser.add_argument("--baseline", type=Path, default=Path("docs/v34/grid.csv"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    hku = None
    if args.hku:
        import hikyuu as hku
    legacy = pd.read_csv(args.baseline)
    reports = pd.concat([load_year(args.reports, y) for y in YEARS], ignore_index=True)
    annual_hash = hashlib.sha256(reports.to_csv(index=False).encode()).hexdigest()
    frame, panel, history = snapshots(args.data, args.weights, with_returns=True)
    states, orders = prepare(args.data, frame, history, reports, out)
    table, names = compare(
        panel,
        states,
        orders,
        out,
        hku,
        legacy,
        baselines=BASELINES,
        attribution=attribution,
        save_summary=save_summary,
    )
    passed = validate(panel, orders, table, names, out, hku, save_summary=save_summary)
    sensitivity(panel, orders, names, out, hku)
    origins(panel, orders, names, out, hku)
    august = observe(args.data, orders, out, hku)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    files = {p: digest(args.data / p) for p in ["market.duckdb", "tri.json", "qlib_bin.tar.gz"]}
    files.update(
        annual_normalized=annual_hash, weights=digest(args.weights), baseline=digest(args.baseline)
    )
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()
    meta = dict(
        commit=rev,
        inputs=files,
        versions={p: version(p) for p in packages},
        volatility_window=WINDOW,
        volatility_target=TARGET,
        objectives=["rank", "return", "loss"],
        filings=len(reports),
        methods=METHODS,
        august=august,
        policies=len(orders),
        starts_per_policy=len(ORIGINS),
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
