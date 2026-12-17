"""Stock Master v3.4: prediction targets, sleeve mixing and portfolio risk."""

import argparse
import json
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .allocation import TARGET, WINDOW, mix, scaled, volatility
from .breadth import ranking
from .conviction import diagnostics
from .forward import GOALS
from .models import predictions, ranked, scores
from .observation import observe
from .regime import votes
from .universe import END, snapshots
from .v3 import digest, plan, save, validate
from .v31 import compare, index_prices, sensitivity
from .v32 import BASELINES, ORIGINS, origins
from .v33 import attribution


def forecast(frame):
    x = scores(frame.loc[frame.pool.isin(["300", "500"])])
    logs = []
    for model in ("E", "prob"):
        x[model], fits = predictions(x, binary=model == "prob")
        logs.extend(dict(pool="800", model=model, **r) for r in fits)
    return x[x.date.dt.year >= 2017], logs


def grid(states, x, defense, history):
    dates = states.index
    if (
        not len(dates)
        or not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
        or set(dates) != set(x.date)
        or set(dates) != set(defense)
        or not states.isin([0, 1, 2]).all()
        or not history.index.is_monotonic_increasing
        or not history.index.is_unique
        or not dates.isin(history.index).all()
    ):
        raise ValueError("Invalid signal month, history or market state")
    if x.duplicated(["date", "code"]).any() or not np.isfinite(x[["E", "prob"]]).all().all():
        raise ValueError("Duplicate stock or missing prediction")

    safe = plan({d: list(names) for d, names in defense.items()}, 30, "F")
    base = {"defense": safe}
    for model, suffix in [("E", ""), ("prob", "_prob")]:
        ranks = ranking(x, model)
        attack = plan({d: list(names) for d, names in ranks.items()}, 10, "E")
        base["attack" + suffix] = attack
        base["switch" + suffix] = {d: attack[d] if v == 2 else safe[d] for d, v in states.items()}
        base["mix" + suffix] = {d: mix(attack[d], safe[d]) for d in dates}

    orders = {}
    details = []
    for name, decisions in base.items():
        controlled = {}
        for day, b in decisions.items():
            vol = volatility(history, day, b)
            adjusted = scaled(b, vol)
            controlled[day] = adjusted
            overlap = 0
            if name.startswith("mix"):
                attack = base[name.replace("mix", "attack")][day]
                overlap = len(attack.codes) + len(safe[day].codes) - len(b.codes)
            details.append(
                dict(
                    date=day,
                    variant=name,
                    votes=states.at[day],
                    targets=len(b.codes),
                    overlap=overlap,
                    exposure=sum(b.allocations().values()),
                    volatility=vol,
                    scale=adjusted.budget / b.budget,
                )
            )
        orders[name] = decisions
        orders[name + "_vol"] = controlled
        orders[name + "_vol_guard"] = {d: replace(b, guard=True) for d, b in controlled.items()}
    return orders, pd.DataFrame(details)


def prepare(folder, frame, history, out):
    attack, logs = forecast(frame)
    defense, fit_d = ranked(frame, "1800")
    logs.extend(dict(pool="1800", model="F", **r) for r in fit_d)
    dates = pd.DatetimeIndex(attack.date.unique()).sort_values()
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete evaluation period")
    states = votes(index_prices(folder), dates)
    orders, details = grid(states, attack, ranking(defense, "F"), history)
    save(details, out, "signals")
    save(logs, out, "fits")
    save(diagnostics(attack, pd.Timestamp(END)), out, "diagnostics")
    return states, orders


def save_summary(rows, out, name):
    """Never extrapolate the partial observation year in published tables."""
    summary = pd.DataFrame(rows).copy()
    partial = summary.window.eq("observation") if "window" in summary else summary.year.eq(2026)
    annual = ["cagr", "sharpe", "calmar", "volatility", "sortino", "information", "turnover"]
    summary.loc[partial, summary.columns.intersection(annual)] = np.nan
    summary["meets"] = summary.meets.astype("boolean").mask(partial)
    save(summary, out, name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/v34"))
    parser.add_argument("--baseline", type=Path, default=Path("docs/v31/grid.csv"))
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
    frame, panel, history = snapshots(args.data, args.weights, with_returns=True)
    states, orders = prepare(args.data, frame, history, out)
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
    files.update(weights=digest(args.weights), baseline=digest(args.baseline))
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()
    meta = dict(
        commit=rev,
        inputs=files,
        versions={p: version(p) for p in packages},
        volatility_window=WINDOW,
        volatility_target=TARGET,
        objectives=["regression", "binary"],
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
