"""Recount archived v3.7 results and audit completed data downloads separately."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .actions37 import audit_actions
from .intake import inspect_extra
from .v3 import WINDOWS, digest, save
from .v37 import BASE, gates

GROUP = ["variant", "double"]


def paired(opps):
    keys = GROUP + ["window"]
    if opps.duplicated(keys + ["signal"]).any():
        raise ValueError("duplicate opportunity")
    results = []
    for idx, x in opps.groupby(keys, sort=False):
        y = x.loc[x.complete]
        wrong, correct = y[y.wrong.eq(True)], y[y.wrong.eq(False)]
        results.append(
            dict(zip(keys, idx, strict=True))
            | dict(
                complete=len(y),
                incomplete=len(x) - len(y),
                delayed=y.delay.gt(0).sum(),
                skipped=y.skipped.sum(),
                wrong=len(wrong),
                correct=len(correct),
                wrong_gain=wrong.gain_return.mean(),
                correct_missed=-correct.gain_return.mean(),
                wrong_gain_pnl=wrong.gain_pnl.mean(),
                correct_missed_pnl=-correct.gain_pnl.mean(),
                mean_gain=y.gain_return.mean(),
                mean_gain_pnl=y.gain_pnl.mean(),
                dd_gain=(y.candidate_max_dd - y.immediate_max_dd).mean(),
                cost_difference_bps=(y.candidate_cost_bps - y.immediate_cost_bps).mean(),
            )
        )
    return pd.DataFrame(results)


def recount(nav, row):
    if not nav.index.is_unique or not nav.index.is_monotonic_increasing or not nav.gt(0).all():
        raise ValueError("Invalid NAV")
    daily = nav.pct_change(fill_method=None).dropna()
    growth = (nav.iloc[-1] / nav.iloc[0]) ** (365.25 / (nav.index[-1] - nav.index[0]).days) - 1
    sharpe = daily.mean() / daily.std() * np.sqrt(252)
    drawdown = (nav / nav.cummax() - 1).min()
    if not np.allclose(
        [growth, sharpe, drawdown], [row.cagr, row.sharpe, row.max_dd], atol=1e-9, rtol=0
    ):
        raise ValueError("NAV metric mismatch")
    if (growth >= 0.2 and sharpe >= 0.8 and drawdown >= -0.15) != row.meets:
        raise ValueError("Acceptance mismatch")


def verify_nav(run, cash, grid, stress, origins):
    def path(name):
        return pd.read_csv(run / (name + ".csv"), index_col="date", parse_dates=["date"])

    for label, table in [("grid", grid), ("stress", stress)]:
        for k, x in table.groupby("variant"):
            nav = path(label + "_" + k).nav
            for _, r in x.iterrows():
                if r.window == "observation":
                    continue
                a, b = WINDOWS[r.window]
                start = max(0, nav.index.searchsorted(pd.Timestamp(a, 1, 1)) - 1)
                recount(nav.iloc[start:].loc[: str(b)], r)
    for _, r in cash.iterrows():
        daily = path(r.variant + ("_double" if r.double else "") + "_daily")
        recount(daily.nav, r)
    keys = ["variant", "origin"]
    traces = path("origin_paths")
    accounts = origins.set_index(keys, verify_integrity=True)
    groups = traces.groupby(keys)
    if groups.ngroups != 444 or len(accounts) != 444:
        raise ValueError("Missing 36-month starts")
    for idx, x in groups:
        period = x.index.to_period("M")
        months = pd.period_range(idx[1], periods=36, freq="M")
        first = x[period == months[0]]
        if (
            not period.unique().equals(months)
            or first.holdings.any()
            or not first.cash.eq(1_000_000).all()
        ):
            raise ValueError("Invalid cash start")
        recount(x.nav, accounts.loc[idx])


def verify_events(events, opps, archive):
    original = events.loc[events.variant.isin(BASE)].reset_index(drop=True)
    old = pd.read_csv(archive / "events.csv")
    sort = GROUP + ["signal"]

    def baseline(x):
        return x[x.variant.isin(BASE)].sort_values(sort).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        baseline(original), baseline(old), check_exact=False, rtol=0, atol=1e-9
    )

    def equal(a, b):
        if not np.allclose(a, b, rtol=0, atol=1e-8):
            raise ValueError("Inconsistent paired results")

    for frame, prefixes in [
        (events, ["actual_", "stay_"]),
        (opps, ["candidate_", "defense_", "immediate_"]),
    ]:
        x = frame[frame.complete]
        for p in prefixes:
            equal(x[p + "fees"], x[p + "stamp"] + x[p + "commission"])
            equal(x[p + "cost"], x[p + "fees"] + x[p + "slip"])
            equal(x[p + "return"], x[p + "pnl"] / x.initial_nav)
        if frame is events:
            for col in x.filter(regex="^delta_"):
                k = col.removeprefix("delta_")
                equal(x[col], x["actual_" + k] - x["stay_" + k])
        else:
            for k in ["return", "pnl"]:
                equal(x["gain_" + k], x["candidate_" + k] - x["immediate_" + k])
    ref = original.query("direction=='defense_to_attack' and complete")
    if ref.signal.nunique() != 8 or len(ref) != 32:
        raise ValueError("Original entry count")
    ref = ref.rename(columns={"variant": "base"})
    x = opps.assign(base=np.where(opps.variant.str.endswith("_vol"), "switch_vol", "switch"))
    joint = x.merge(
        ref, on=["base", "double", "signal"], validate="many_to_one", suffixes=("", "_ref")
    )
    if (
        len(joint) != 384
        or not joint.complete.all()
        or not joint.wrong.eq(joint.delta_return < 0).all()
    ):
        raise ValueError("Missing or misclassified pair")
    m = joint[joint.window == "month"]
    equal(m.initial_nav, m.initial_nav_ref)
    for col in ref.filter(regex="^actual_"):
        k = col.removeprefix("actual_")
        equal(m["immediate_" + k], m[col])
        equal(m["defense_" + k], m["stay_" + k])


def summaries(events, origins, opps, out):
    save(paired(opps), out, "paired")
    rows = []
    for (name, double, direction), x in events.groupby(GROUP + ["direction"], sort=False):
        y = x[x.complete]
        row = dict(
            variant=name,
            double=double,
            direction=direction,
            complete=len(y),
            pending=len(x) - len(y),
            net_wins=y.delta_return.gt(0).sum(),
            dd_wins=y.delta_max_dd.gt(0).sum(),
        )
        for k in ("return", "max_dd", "daily_vol", "turnover", "cost_bps", "cost", "pnl"):
            for p in ("actual_", "stay_", "delta_"):
                row["mean_" + p + k] = y[p + k].mean()
        rows.append(row)
    save(rows, out, "directions")
    save(
        origins.groupby("variant")
        .agg(
            starts=("origin", "size"),
            passed=("meets", "sum"),
            floor_cagr=("cagr", "min"),
            median_cagr=("cagr", "median"),
            median_sharpe=("sharpe", "median"),
            worst_dd=("max_dd", "min"),
        )
        .reset_index(),
        out,
        "starts",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["run", "out", "extra", "data", "weights"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("docs/v36"))
    args = parser.parse_args(argv)
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")

    def load(name):
        return pd.read_csv(run / (name + ".csv"))

    meta = json.loads((run / "manifest.json").read_bytes())
    inputs = json.loads((run / "inventory.json").read_bytes())["inputs"]
    for key in ("weights", "market.duckdb", "qlib_bin.tar.gz", "tri.json"):
        if digest(args.weights if key == "weights" else args.data / key) != inputs[key]:
            raise ValueError("Historical inputs changed")
    cash, grid, stress, origins = map(load, ["comparison", "grid", "stress", "origins"])
    events, opps = map(load, ["events", "opportunities"])
    if len(cash) != 24 or cash.variant.nunique() != 12 or cash.duplicated(GROUP).any():
        raise ValueError("Missing policy")
    for f in [grid, stress]:
        if len(f) != 72 or f.duplicated(["variant", "window"]).any():
            raise ValueError("Missing historical window")
    verify_nav(run, cash, grid, stress, origins)
    if gates(grid, cash[~cash.double]) != meta["checks"]:
        raise ValueError("Gate mismatch")
    verify_events(events, opps, args.archive)
    summaries(events, origins, opps, out)
    audit = dict(
        simulation=meta["commit"],
        verification=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip(),
        historical_windows=120,
        cash_accounts=len(cash),
        cash_starts=len(origins),
        opportunities=opps.signal.nunique(),
        paired_rows=len(opps),
        events=int(events.complete.sum()),
        pending=int((~events.complete).sum()),
        accepted=sum(x["accepted"] for x in meta["checks"].values()),
    )
    print(audit, flush=True)
    for name, item in [
        ("verification", audit),
        ("supplement", inspect_extra(args.data, args.extra, out)),
        ("actions", audit_actions(args.extra, args.weights)),
    ]:
        (out / (name + ".json")).write_text(json.dumps(item, indent=2) + "\n")


if __name__ == "__main__":
    main()
