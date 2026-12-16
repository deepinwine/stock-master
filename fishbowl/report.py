"""Return statistics use decimal fractions; turnover counts both sides."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .engine import run
from .selection import Config


def periods():
    return {
        "development": ("2010-07-01", "2018-12-31"),
        "validation": ("2019-01-01", "2022-12-31"),
        "test": ("2023-01-01", "2025-12-31"),
        "observation": ("2026-01-01", "2026-09-24"),
        "all": ("2010-07-01", "2026-09-24"),
    }


def variants():
    basic = Config(market=False, risk=False)
    return {
        **{m: replace(basic, mode=m) for m in ("ma", "score", "breakout", "pullback", "dual")},
        "regime": Config(risk=False),
        "full": Config(),
        "constrained": Config(industry_limit=3, band=0.02),
    }


def metrics(nav):
    ret = nav.pct_change(fill_method=None).dropna()
    total = nav.iloc[-1] / nav.iloc[0] - 1
    days = (nav.index[-1] - nav.index[0]).days
    annual = (1 + total) ** (365.25 / days) - 1 if days else np.nan
    dd = (nav / nav.cummax() - 1).min()
    return {
        "return": total,
        "cagr": annual,
        "max_dd": dd,
        "sharpe": ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan,
        "calmar": annual / -dd if dd < 0 else np.nan,
    }


def summarize(result):
    d = result.daily
    m = metrics(d.nav)
    return dict(
        m,
        avg_exposure=(1 - (d.cash + d.get("reserve", 0)) / d.nav).mean(),
        turnover=(d.turnover / d.nav).sum() * 252 / len(d),
        fees=result.orders.fees.sum(),
        blocked=(result.orders.status != "filled").sum(),
        paused=d.paused.sum(),
        closed=len(result.closed),
        avg_days=result.closed.days.mean(),
        max_stocks=d.holdings.max(),
        min_cash=d.cash.min(),
        trades=(result.orders.status == "filled").sum(),
    )


def attribution(closed):
    data = []
    for mode, x in closed.groupby("mode"):
        returns = x["return"]
        pos = returns[returns > 0]
        neg = returns[returns < 0]
        data.append(
            [
                mode,
                len(x),
                x.pnl.sum(),
                len(pos),
                len(pos) / len(x),
                -pos.mean() / neg.mean() if len(neg) else np.nan,
                x.days.mean(),
            ]
        )
    return pd.DataFrame(
        data, columns="mode count pnl wins win_rate payoff avg_days".split()
    ).set_index("mode")


def save_result(result, folder, *, extended=False):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("daily", "orders", "closed", "holdings", "plans"):
        getattr(result, name).to_csv(folder / f"{name}.csv", index=name == "daily")
    attribution(result.closed).to_csv(folder / "attribution.csv")
    stats = summarize(result)
    benchmark = metrics(result.daily.benchmark)
    if extended:
        from .performance import risk_metrics

        stats.update(risk_metrics(result.daily.nav, result.daily.benchmark))
        benchmark = risk_metrics(result.daily.benchmark, result.daily.benchmark)
    pd.DataFrame([stats, benchmark], index=["strategy", "H00300"]).to_csv(folder / "metrics.csv")


def audit(result, *, limit=10, allow_resolved=False):
    d = result.daily
    mv = result.holdings.groupby("date").value.sum().reindex(d.index, fill_value=0).astype(float)
    if (
        not np.allclose(d.nav, d.cash + mv + d.get("reserve", 0), atol=0.01, rtol=0)
        or ("reserve" in d and (d.reserve.min() < 0 or not np.isfinite(d.reserve).all()))
        or d.cash.min() < 0
        or d.holdings.max() > limit
    ):
        raise ValueError("NAV, cash or position invariant violated")
    if not (result.orders.date > result.orders.signal).all():
        raise ValueError("An order used a future signal")
    # Terminal suspensions and unhandled mergers can strand a slot indefinitely.
    orders = result.orders
    blocked = orders.loc[(orders.side == "sell") & (orders.status == "blocked")]
    waits = blocked.groupby(["code", "signal"]).date.nunique()
    if allow_resolved and (waits >= 252).any():
        keys = ["code", "signal"]
        filled = orders[(orders.side == "sell") & (orders.status == "filled")]
        done = filled.groupby(keys).date.max().reindex(waits.index)
        waits = waits[~(done > blocked.groupby(keys).date.max())]
    if (waits >= 252).any():
        raise ValueError(f"Review missing corporate action or prolonged halt: {waits.idxmax()}")


def study(panel, folder, hku=None):
    """Fixed parameters across all samples. Each window starts in cash."""
    rows = []
    for label, (start, end) in periods().items():
        benchmark = panel.benchmark.loc[start:end]
        if len(benchmark) < 2:
            continue
        rows.append(dict(window=label, variant="H00300", **metrics(benchmark)))
        scenarios = variants()
        if label == "development":
            scenarios.update({f"entry_{x}": Config(entry=x) for x in (65, 75)})
        if label == "all":
            scenarios.update(
                {
                    "double_slip": Config(slip=0.001),
                    "zero_cost": Config(slip=0, commission=0, min_fee=0, stamp=0),
                }
            )
        for name, cfg in scenarios.items():
            r = run(panel, cfg, start, end, hku=hku if name == "full" and label == "all" else None)
            audit(r)
            rows.append(dict(window=label, variant=name, **summarize(r)))
            if name == "full":
                save_result(r, folder / label)
        print(label, "complete", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "comparison.csv", index=False, float_format="%.8f")
    return summary
