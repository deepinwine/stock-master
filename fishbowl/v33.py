"""Stock Master v3.3: industry rotation and attack attribution."""

import argparse
import json
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .breadth import HOLD, ranking
from .engine import Basket
from .forward import GOALS
from .models import ranked
from .observation import observe
from .regime import votes
from .rotation import METHODS, MIN_NAMES, STOCK_WEIGHT, diagnostics, ordered, scores
from .universe import END, snapshots
from .v3 import digest, save, validate
from .v31 import compare, index_prices, sensitivity
from .v32 import ORIGINS, origins

BASELINES = {name: name for name in ("attack", "switch", "defense", "defense_both")}


def grid(states, ranks, defense):
    dates = states.index
    if (
        not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
        or set(dates) != set(ranks.date)
        or set(dates) != set(defense)
    ):
        raise ValueError("Duplicate or missing signal month")
    if not states.isin([0, 1, 2]).all():
        raise ValueError("Invalid trend state")
    safe = {
        d: Basket(list(names[:30]), 30, 0.85, False, candidates=names, sleeve="defense")
        for d, names in defense.items()
    }
    orders = {
        "defense": safe,
        "defense_both": {d: replace(b, min_days=HOLD, buffer=True) for d, b in safe.items()},
    }
    for method, suffix in METHODS.items():
        attack = {
            day: Basket(ordered(x, method).code.head(10).tolist(), 10, 1.0, False, sleeve="attack")
            for day, x in ranks.groupby("date")
        }
        orders["attack" + suffix] = attack
        orders["switch" + suffix] = {
            d: attack[d] if vote == 2 else safe[d] for d, vote in states.items()
        }
    return orders


def attribution(key, states, daily):
    """Month-end to month-end, excluding the decision day's trading."""
    dates = states.index
    months = daily.index.to_period("M")
    if not dates.equals(daily.index[~months.duplicated(keep="last")]):
        raise ValueError("Missing month-end mark")
    strong = states.eq(2)
    changed = strong.ne(strong.shift(fill_value=strong.iloc[0]))
    rows = []
    for signal, end in zip(dates[:-1], dates[1:], strict=True):
        part = daily.loc[signal:end].iloc[1:]
        rows.append(
            dict(
                variant=key,
                signal=signal,
                end=end,
                strong=strong.at[signal],
                changed=changed.at[signal],
                sessions=len(part),
                turnover=(part.turnover / part.nav).sum(),
                exposure=(1 - part.cash / part.nav).mean(),
                **{"return": part.nav.iloc[-1] / daily.at[signal, "nav"] - 1},
            )
        )
    return pd.DataFrame(rows)


def prepare(folder, frame, out):
    attack, fit_a = ranked(frame, "800")
    defense, fit_d = ranked(frame, "1800")
    dates = pd.DatetimeIndex(attack.date.unique()).sort_values()
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete evaluation period")
    states = votes(index_prices(folder), dates)
    ranks = scores(attack)
    safe = ranking(defense, "F")
    orders = grid(states, ranks, safe)
    summary = ranks.groupby("date").agg(
        candidates=("code", "size"),
        industries=("industry", "nunique"),
        stock_ok=("stock_ok", "sum"),
        sector_ok=("sector_ok", "sum"),
    )
    summary["votes"] = states
    summary["defensive"] = {d: len(names) for d, names in safe.items()}
    save(summary.reset_index(), out, "signals")
    save(
        [dict(pool=pool, **row) for pool, log in [("800", fit_a), ("1800", fit_d)] for row in log],
        out,
        "fits",
    )
    save(diagnostics(ranks, attack, states, pd.Timestamp(END)), out, "diagnostics")
    return states, orders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/v33"))
    parser.add_argument("--baseline", type=Path, default=Path("docs/v32/grid.csv"))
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
    frame, panel = snapshots(args.data, args.weights)
    states, orders = prepare(args.data, frame, out)
    table, names = compare(
        panel, states, orders, out, hku, legacy, baselines=BASELINES, attribution=attribution
    )
    passed = validate(panel, orders, table, names, out, hku)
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
        minimum_sessions=HOLD,
        min_industry_size=MIN_NAMES,
        stock_weight=STOCK_WEIGHT,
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
