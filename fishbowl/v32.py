"""Stock Master v3.2: breadth, retention and independent 36-month cash starts."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .breadth import HOLD, prepare
from .forward import GOALS
from .selection import Config
from .universe import snapshots
from .v3 import digest, measure, save, simulate, switching, validate
from .v31 import compare, sensitivity

BASELINES = {name: name for name in ("attack", "defense", "switch")}
ORIGINS = pd.period_range("2020-01", "2023-01", freq="M")


def fresh(panel, order, start, hku):
    """No inherited positions or December signals; only month-end decisions."""
    first, last = start.start_time, (start + 35).end_time
    dates = panel.benchmark.loc[first:last].index
    months = dates.to_period("M")
    anchors = dates[~months.duplicated(keep="last")]
    if len(anchors) != 36 or set(anchors) != {d for d in order if first <= d <= last}:
        raise ValueError("Missing or misplaced month-end decision")
    daily = simulate(panel, order, hku=hku, start=first, end=last).daily
    if not daily.index.equals(dates) or not daily.loc[: anchors[0], "cash"].eq(Config().cash).all():
        raise ValueError("Invalid cash start or calendar")
    return daily


def origins(panel, orders, names, out, hku):
    policies = {
        "fixed": orders[names[2020]],
        "walk": switching(orders, names),
        "switch": orders["switch"],
    }
    paths = []
    rows = []
    for mode, order in policies.items():
        for start in ORIGINS:
            d = fresh(panel, order, start, hku)
            first, last = d.index[0], d.index[-1]
            rows.append(
                dict(
                    mode=mode,
                    origin=str(start),
                    first=first,
                    last=last,
                    **measure(d, first.year, last.year),
                )
            )
            paths.append(d[["nav", "cash", "holdings"]].assign(mode=mode, origin=str(start)))
        print("cash starts", mode, len(ORIGINS), flush=True)
    save(rows, out, "origins")
    pd.concat(paths).to_csv(out / "origin_paths.csv", index_label="date")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/v32"))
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
    frame, panel = snapshots(args.data, args.weights)
    states, orders = prepare(args.data, frame, out)
    table, names = compare(panel, states, orders, out, hku, legacy, baselines=BASELINES)
    passed = validate(panel, orders, table, names, out, hku)
    sensitivity(panel, orders, names, out, hku)
    origins(panel, orders, names, out, hku)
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
