"""v2.1: freeze a development result before any evaluation windows are run."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from .engine import run
from .experiment import ALTERNATE, FOCUS, _difference, grid
from .performance import BLOCK, bootstrap_sharpe, risk_metrics
from .report import audit, periods, save_result, summarize
from .selection import Config

LIMIT = 0.25
PRIMARY = ALTERNATE  # v2 quality_protect_on
AXES = ("ranking", "retention", "cadence", "allocation")


def candidates():
    return {
        "_".join((mode, policy, step, size)): Config(
            mode=mode, retention=policy, cadence=step, allocation=size
        )
        for mode, policy, step, size in product(
            ("quality", "risk"),
            ("wide", "protect"),
            ("weekly", "biweekly", "monthly"),
            ("flat", "vol8", "vol12"),
        )
    }


def neighbors(name):
    changes = {}
    for key in candidates():
        diff = [
            axis for axis, a, b in zip(AXES, name.split("_"), key.split("_"), strict=True) if a != b
        ]
        if len(diff) == 1:
            changes[key] = diff[0]
    return changes


def freeze(dev):
    live = dev.loc[(dev.trades > 0) & np.isfinite(dev.sharpe) & np.isfinite(dev.max_dd)]
    if live.empty:
        raise ValueError("No tradable development candidates")
    eligible = live.loc[live.max_dd >= -LIMIT]
    keys = ["sharpe", "max_dd"] if not eligible.empty else ["max_dd", "sharpe"]
    pool = eligible if not eligible.empty else live
    ranked = pool.sort_values(keys + ["turnover", "variant"], ascending=[False, False, True, True])
    return ranked.iloc[0].variant, not eligible.empty


def passes(row, base):
    return bool(
        row["sharpe"] > base["sharpe"]
        and row["max_dd"] >= -LIMIT
        and row["max_dd"] >= base["max_dd"]
    )


def underwater(nav):
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    highs = nav.index[dd == 0]
    peak = highs[highs <= trough][-1]
    lengths = np.diff(np.r_[np.flatnonzero(dd == 0), len(dd)]) - 1
    return dict(
        peak=peak,
        trough=trough,
        recovery=highs[highs > trough].min(),
        longest_underwater=int(lengths.max()),
    )


def _row(nav, b):
    return dict(
        start=b.index[0],
        end=b.index[-1],
        sessions=len(b),
        **risk_metrics(nav, b),
        **underwater(nav),
    )


def _evaluate(panel, cfg, window, detail=None, hku=None):
    r = run(panel, cfg, *window, hku=hku if detail else None)
    audit(r)
    if detail:
        save_result(r, detail, extended=True)
    d = r.daily
    info = {
        **summarize(r),
        **_row(d.nav, d.benchmark),
        "final_nav": d.nav.iloc[-1],
        "median_days": r.closed.days.median(),
        "decisions": len(r.plans),
    }
    return info, d.nav


def _scenarios(focus):
    g = candidates()
    cfg = g[focus]
    return {
        focus: cfg,
        PRIMARY: grid()[PRIMARY],
        FOCUS: grid()[FOCUS],
        **{n: g[n] for n in neighbors(focus)},
        "double_cost": replace(
            cfg,
            commission=2 * cfg.commission,
            min_fee=2 * cfg.min_fee,
            slip=2 * cfg.slip,
            stamp=2 * cfg.stamp,
        ),
    }


def optimize(panel, folder, hku=None, *, synthetic=False):
    windows = periods()
    if synthetic:
        # Simulate the protocol on two artificial years, never issue a pass.
        windows = {
            "development": windows["validation"],
            "test": windows["test"],
            "all": windows["all"],
        }
    if len(panel.benchmark.loc[slice(*windows["development"])]) < 3:
        raise ValueError("Missing development history; do not fit on later windows")
    folder.mkdir(parents=True, exist_ok=True)
    dev = []
    for name, cfg in candidates().items():
        info, _ = _evaluate(panel, cfg, windows["development"])
        dev.append(dict(variant=name, **info))
    dev = pd.DataFrame(dev)
    dev["eligible"] = (dev.trades > 0) & np.isfinite(dev.sharpe) & (dev.max_dd >= -LIMIT)
    focus, qualified = freeze(dev)
    dev["selected"] = dev.variant == focus
    dev.to_csv(folder / "development.csv", index=False, float_format="%.10f")
    print("frozen", focus, "eligible", int(dev.eligible.sum()), flush=True)

    scenarios = _scenarios(focus)
    controls = {
        **neighbors(focus),
        PRIMARY: "vs_primary",
        FOCUS: "vs_wide",
        "double_cost": "cost",
        "H00300": "vs_index",
    }
    gates = {}
    results = []
    effects = []
    for label, window in windows.items():
        b = panel.benchmark.loc[slice(*window)]
        if len(b) < 3:
            continue
        rows = {"H00300": dict(avg_exposure=1.0, **_row(b, b))}
        navs = {"H00300": b}
        for name, cfg in scenarios.items():
            detail = folder / name if label == "all" and name in (focus, PRIMARY, FOCUS) else None
            rows[name], navs[name] = _evaluate(panel, cfg, window, detail, hku)
        if label in ("validation", "test", "all"):
            gates[label] = passes(rows[focus], rows[PRIMARY])
        results.extend(dict(window=label, variant=n, **row) for n, row in rows.items())
        draws = None
        if label == "all" and len(b) > BLOCK:
            draws = bootstrap_sharpe(pd.DataFrame(navs).pct_change(fill_method=None).iloc[1:])
        for name, axis in controls.items():
            effects.append(
                dict(
                    window=label,
                    effect=axis,
                    after=focus,
                    before=name,
                    **_difference(rows, draws, (focus, name)),
                )
            )
        print(label, "complete", flush=True)
    for stem, data in (("comparison", results), ("effects", effects)):
        pd.DataFrame(data).to_csv(folder / f"{stem}.csv", index=False, float_format="%.10f")
    accepted = not synthetic and qualified and len(gates) == 3 and all(gates.values())
    return dict(
        focus=focus,
        primary=PRIMARY,
        drawdown_limit=LIMIT,
        development_pass=qualified,
        gates=gates,
        accepted=accepted,
        eligible=int(dev.eligible.sum()),
        trials=len(dev),
    )
