"""Fixed, crossed experiments. A comparison never selects its own best variant."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from .engine import run
from .performance import BLOCK, bootstrap_sharpe, index_timing, risk_metrics
from .report import audit, periods, save_result, summarize
from .selection import Config

MODES = ("legacy", "quality")
POLICIES = ("normal", "wide", "protect")
TIMING = ("off", "on")
FOCUS = "quality_wide_on"
ALTERNATE = "quality_protect_on"


def grid():
    return {
        f"{mode}_{policy}_{timing}": Config(mode=mode, retention=policy, market=timing == "on")
        for mode, policy, timing in product(MODES, POLICIES, TIMING)
    }


def comparisons():
    for policy, t in product(POLICIES, TIMING):
        yield "ranking", f"quality_{policy}_{t}", f"legacy_{policy}_{t}"
    for mode, t in product(MODES, TIMING):
        yield "protect_vs_wide", f"{mode}_protect_{t}", f"{mode}_wide_{t}"
        for policy in POLICIES[1:]:
            yield policy, f"{mode}_{policy}_{t}", f"{mode}_normal_{t}"
    for mode, policy in product(MODES, POLICIES):
        yield "timing", f"{mode}_{policy}_on", f"{mode}_{policy}_off"
    yield "entry_bridge", "legacy_normal_on", "v1"
    yield "index_timing", "timed_index", "matched_index"
    yield "index_gross", "gross_timed_index", "matched_index"
    yield "index_vs_hold", "timed_index", "H00300"
    for name in (FOCUS, ALTERNATE):
        yield "vs_v1", name, "v1"
        yield "vs_index", name, "H00300"


def interactions():
    """(A on − A off) with B on, less the same change with B off."""
    for p in POLICIES:
        yield (
            "ranking:timing",
            p,
            (f"quality_{p}_on", f"legacy_{p}_on", f"quality_{p}_off", f"legacy_{p}_off"),
        )
    for p in POLICIES[1:]:
        for t in TIMING:
            yield (
                f"ranking:{p}",
                t,
                (
                    f"quality_{p}_{t}",
                    f"legacy_{p}_{t}",
                    f"quality_normal_{t}",
                    f"legacy_normal_{t}",
                ),
            )
        for m in MODES:
            yield (
                f"{p}:timing",
                m,
                (f"{m}_{p}_on", f"{m}_normal_on", f"{m}_{p}_off", f"{m}_normal_off"),
            )


def _difference(rows, draws, keys):
    # + - for paired contrasts, + - - + for differences in differences.
    signs = [1, -1, -1, 1][: len(keys)]
    fields = ("sharpe", "cagr", "max_dd", "avg_exposure", "turnover", "avg_days", "sortino")
    result = {
        f"delta_{k}": sum(s * rows[n].get(k, np.nan) for n, s in zip(keys, signs, strict=True))
        for k in fields
    }
    if draws is not None:
        diff = sum(s * draws[n] for n, s in zip(keys, signs, strict=True)).dropna()
        result["valid_draws"] = len(diff)
        if len(diff) >= len(draws) * 0.95:
            result["lower"], result["upper"] = diff.quantile([0.025, 0.975])
    return result


def _indices(panel, b):
    timed = index_timing(b, panel.limits, Config())
    gross = index_timing(b, panel.limits, Config(commission=0, min_fee=0, stamp=0, slip=0))
    # Weight at each close earns the following day's return. This comparator
    # uses a retrospective mean only for attribution, never for a live order.
    avg = timed.exposure.iloc[:-1].mean()
    matched = (1 + avg * b.pct_change(fill_method=None).fillna(0)).cumprod()
    return {
        "H00300": (b, {"avg_exposure": 1.0}),
        "timed_index": (timed.nav, {"avg_exposure": avg, "turnover": timed.turnover.mean() * 252}),
        "gross_timed_index": (
            gross.nav,
            {"avg_exposure": avg, "turnover": gross.turnover.mean() * 252},
        ),
        "matched_index": (matched, {"avg_exposure": avg}),
    }


def _scenarios(label):
    scenarios = {"v1": Config(), **grid()}
    if label == "all":
        focus = scenarios[FOCUS]
        scenarios.update(
            zero_cost=replace(focus, commission=0, min_fee=0, stamp=0, slip=0),
            double_slip=replace(focus, slip=0.001),
        )
    return scenarios


def research(panel, folder, hku=None):
    summary, effects, joint = [], [], []
    for label, (start, end) in periods().items():
        b = panel.benchmark.loc[start:end]
        if len(b) < 3:
            continue
        navs = {}
        rows = {}
        for name, (nav, info) in _indices(panel, b).items():
            navs[name] = nav
            rows[name] = {**info, **risk_metrics(nav, b)}
        for name, cfg in _scenarios(label).items():
            detailed = label == "all" and name in ("v1", FOCUS, ALTERNATE)
            r = run(panel, cfg, start, end, hku=hku if detailed else None)
            audit(r)
            navs[name] = r.daily.nav
            rows[name] = {
                **summarize(r),
                **risk_metrics(r.daily.nav, b),
                "median_days": r.closed.days.median(),
                "final_nav": r.daily.nav.iloc[-1],
            }
            if detailed:
                save_result(r, folder / name, extended=True)
        draws = None
        if label == "all" and len(b) > BLOCK:
            returns = pd.DataFrame(navs).pct_change(fill_method=None).iloc[1:]
            draws = bootstrap_sharpe(returns)
        for name, row in rows.items():
            summary.append(
                dict(
                    window=label,
                    variant=name,
                    start=b.index[0],
                    end=b.index[-1],
                    sessions=len(b),
                    **row,
                )
            )
        for effect, after, before in comparisons():
            effects.append(
                dict(
                    window=label,
                    effect=effect,
                    after=after,
                    before=before,
                    **_difference(rows, draws, (after, before)),
                )
            )
        for effect, context, keys in interactions():
            joint.append(
                dict(
                    window=label,
                    effect=effect,
                    context=context,
                    contrast=" ".join(keys),
                    **_difference(rows, draws, keys),
                )
            )
        print(label, "complete", flush=True)
    if not summary:
        raise ValueError("Insufficient data within fixed experiment windows")
    folder.mkdir(parents=True, exist_ok=True)
    for stem, items in [("comparison", summary), ("effects", effects), ("interactions", joint)]:
        pd.DataFrame(items).to_csv(folder / f"{stem}.csv", index=False, float_format="%.8f")
    return pd.DataFrame(summary)
