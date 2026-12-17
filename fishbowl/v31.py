"""Stock Master v3.1: ten preregistered monthly policies, including weak-market cash."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .filings import YEARS, load_year
from .forward import GOALS
from .models import ranked
from .regime import baskets, route, votes
from .universe import snapshots
from .v3 import FOLDS, WINDOWS, digest, elect, measure, save, simulate, switching, validate


def monthly(states, paths):
    dates = states.index
    if not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M")):
        raise ValueError("Missing month for state attribution")
    rows = pd.DataFrame(dict(signal=dates[:-1], end=dates[1:], votes=states.iloc[:-1].values))
    for name, nav in paths.items():
        marks = nav.loc[dates]
        rows[name] = marks.pct_change(fill_method=None).iloc[1:].values
    return rows


def verify_legacy(table, original, baselines=None):
    metrics = ["return", *GOALS, "avg_exposure", "turnover", "avg_stocks"]
    if baselines is None:
        baselines = {"attack": "800_E_10", "defense": "1800_F_30"}
    for name, old in baselines.items():

        def sample(frame, key):
            return frame.loc[frame.variant == key].set_index("window").sort_index()[metrics]

        new, prior = sample(table, name), sample(original, old)
        # From v3.4 onward the partial year is not annualized in public summaries.
        annual = ["turnover", "cagr", "sharpe"]
        if (
            prior.index.is_unique
            and "observation" in prior.index
            and prior.loc["observation", annual].isna().all()
        ):
            new.loc[new.index == "observation", annual] = 0.0
            prior.loc["observation", annual] = 0.0
        if (
            list(new.index) != sorted(WINDOWS)
            or not prior.index.equals(new.index)
            or not np.allclose(new, prior, atol=1e-9, rtol=0)
        ):
            raise ValueError(f"Legacy baseline mismatch: {name}")


def history(key, daily, filled):
    return [
        dict(
            year=y,
            variant=key,
            start=y - 3,
            end=y - 1,
            trades=int(filled.dt.year.between(y - 3, y - 1).sum()),
            **measure(daily, y - 3, y - 1),
        )
        for y in FOLDS
    ]


def index_prices(folder):
    import duckdb

    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        price = (
            db.sql("""SELECT trade_date AS date,close FROM index_daily
            WHERE baostock_code='sh.000300' AND trade_date BETWEEN '2016-01-01' AND '2026-07-31'
            ORDER BY 1""")
            .df()
            .set_index("date")
            .close
        )
    price.index = price.index.as_unit("ns")
    return price


def prepare(folder, frame, reports, out):
    price = index_prices(folder)
    dates = pd.DatetimeIndex(frame.loc[frame.date.dt.year >= 2017, "date"].unique()).sort_values()
    if len(dates) != 115:
        raise ValueError("Incomplete evaluation period")
    states = votes(price, dates)
    coverage = []
    fits = []
    plans = {"raw": {}, "plus": {}}
    for side, pool, model, n in [("attack", "800", "E", 10), ("defense", "1800", "F", 30)]:
        values, training = ranked(frame, pool)
        fits.extend(dict(pool=pool, **r) for r in training)
        raw, plus, summary = baskets(values, reports, model, n)
        coverage.extend(summary)
        plans["raw"][side] = raw
        plans["plus"][side] = plus
        print("ranked", side, flush=True)
    save(fits, out, "fits")
    save(coverage, out, "coverage")
    return states, route(states, plans)


def compare(
    panel, states, orders, out, hku, legacy, *, baselines=None, attribution=None, save_summary=save
):
    details = []
    table = []
    stress = []
    fits = []
    paths = {"H00300": panel.benchmark}
    for key, order in orders.items():
        for double in [False, True]:
            result = simulate(panel, order, double=double, hku=hku)
            daily = result.daily
            rows = stress if double else table
            for window, (a, b) in WINDOWS.items():
                rows.append(dict(variant=key, window=window, **measure(daily, a, b)))
            if not double:
                fills = result.orders.loc[result.orders.status == "filled", "date"]
                fits.extend(history(key, daily, fills))
                paths[key] = daily.nav
                if attribution is not None:
                    details.append(attribution(key, states, daily))
        print("simulated", key, flush=True)
    table = pd.DataFrame(table)
    verify_legacy(table, legacy, baselines)
    fits = pd.DataFrame(fits)
    names = elect(fits)
    fits["selected"] = fits.variant == fits.year.map(names)
    save(fits, out, "selection")
    save_summary(table, out, "grid")
    save_summary(stress, out, "stress")
    save(monthly(states, paths), out, "months")
    if details:
        save(pd.concat(details, ignore_index=True), out, "attribution")
    pd.DataFrame(paths).to_csv(out / "paths.csv", index_label="date")
    return table, names


def starts(orders, names):
    """Post-hoc only: preserve the annual choices, vary the initial account."""
    walk = switching(orders, names)
    fixed = orders[names[2020]]
    prior = {d: b for d, b in fixed.items() if d.year < 2020}
    last = max(prior)
    return dict(
        walk=walk,
        december={last: prior[last], **walk},
        carry={**prior, **walk},
        fixed_fresh={d: fixed[d] for d in walk},
    )


def sensitivity(panel, orders, names, out, hku):
    rows = []
    for mode, signals in starts(orders, names).items():
        for double in (False, True):
            start = (
                "2017-01-01"
                if mode == "carry"
                else "2019-12-31"
                if mode == "december"
                else "2020-01-01"
            )
            d = simulate(
                panel, signals, hku=hku, double=double, start=start, end="2025-12-31"
            ).daily
            for w in ["later", "validation", "test"]:
                rows.append(dict(mode=mode, double=double, window=w, **measure(d, *WINDOWS[w])))
    save(rows, out, "starts")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v31"))
    parser.add_argument("--baseline", type=Path, default=Path("docs/v3/grid.csv"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    hku = None
    if args.hku:
        import hikyuu as hku
    reports = pd.concat([load_year(args.reports, year) for year in YEARS], ignore_index=True)
    annual_hash = hashlib.sha256(reports.to_csv(index=False).encode()).hexdigest()
    legacy = pd.read_csv(args.baseline)
    frame, panel = snapshots(args.data, args.weights)
    states, orders = prepare(args.data, frame, reports, out)
    table, names = compare(panel, states, orders, out, hku, legacy)
    passed = validate(panel, orders, table, names, out, hku)
    sensitivity(panel, orders, names, out, hku)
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
        filings=len(reports),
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
