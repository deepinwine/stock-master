"""Paired risk diagnostics. No future data from these diagnostics enters orders."""

import numpy as np
import pandas as pd

from .report import metrics

BLOCK = 20
REPLICATES = 2000
SEED = 20261216


def risk_metrics(nav, benchmark):
    """Return ratios at zero risk-free rate and zero minimum acceptable return."""
    if (
        not nav.index.as_unit("ns").equals(benchmark.index.as_unit("ns"))
        or not nav.index.is_unique
        or not nav.index.is_monotonic_increasing
    ):
        raise ValueError("Expected aligned, unique, sorted NAVs")
    prices = np.column_stack((nav, benchmark))
    if len(prices) < 3 or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Expected at least three positive prices per path")
    r, b = (prices[1:] / prices[:-1] - 1).T
    vol = r.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    active = r - b
    tracking = active.std(ddof=1)

    def ratio(x, y):
        return np.sqrt(252) * x / y if y > 1e-14 else np.nan

    rolling = pd.Series(r).rolling(252)
    sharpes = (rolling.mean() / rolling.std().where(lambda v: v > 1e-14)) * np.sqrt(252)
    valid = sharpes.dropna()
    return dict(
        metrics(nav),
        volatility=vol * np.sqrt(252),
        sharpe=ratio(r.mean(), vol),
        sortino=ratio(r.mean(), downside),
        information=ratio(active.mean(), tracking),
        rolling_positive=(valid > 0).mean(),
        rolling_windows=len(valid),
    )


def bootstrap_sharpe(returns, replicates=REPLICATES, block=BLOCK):
    """Each replicate resamples the same circular blocks for every column."""
    values = returns.to_numpy(dtype=float).T
    n = len(returns)
    if n < 2 or replicates < 1 or not 1 <= block <= n or not np.isfinite(values).all():
        raise ValueError("Invalid block, sample length or returns")
    rng = np.random.default_rng(SEED)
    out = np.full((replicates, len(values)), np.nan)
    for i in range(0, replicates, 32):
        batch = out[i : i + 32]
        starts = rng.integers(n, size=(len(batch), (n + block - 1) // block, 1))
        indices = (starts + np.arange(block)).reshape(len(batch), -1)[:, :n] % n
        for j, col in enumerate(values):
            x = col[indices]
            sd = x.std(axis=1, ddof=1)
            np.divide(x.mean(axis=1) * np.sqrt(252), sd, out=batch[:, j], where=sd > 1e-14)
    return pd.DataFrame(out, columns=returns.columns)


def index_timing(benchmark, limits, cfg):
    """Trade a fractional index proxy at the following close, drift between trades."""
    nav = 1.0
    weight = 0.0
    target = None
    rows = []
    for day, r in benchmark.pct_change(fill_method=None).fillna(0).items():
        growth = 1 + weight * r
        nav *= growth
        weight = weight * (1 + r) / growth
        turnover = cost = 0.0
        if target is not None:
            turnover = abs(target - weight)
            if turnover > 1e-12:
                commission = max(cfg.min_fee / cfg.cash, nav * turnover * cfg.commission)
                cost = commission + nav * turnover * (
                    cfg.slip + (cfg.stamp if target < weight else 0)
                )
                nav -= cost
            weight = target
        rows.append((nav, weight, turnover, cost))
        cap = limits.get(day)
        target = cap / 10 if cap is not None else None
    return pd.DataFrame(
        rows, columns=["nav", "exposure", "turnover", "cost"], index=benchmark.index
    )
