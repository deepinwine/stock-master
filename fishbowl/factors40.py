"""两池各自训练 E，仅重排进攻侧；每组仍由 v3.1 的十条路径单独选型。"""

import numpy as np
import pandas as pd

from .diagnostics40 import coverage, diagnostics
from .dual import with_filings
from .engine import Basket
from .factors38 import percentile
from .models import ranked
from .quarters40 import align
from .regime import baskets, blend, route
from .v3 import save

FACTORS = ("profit", "cashflow", "momentum")
SCHEMES = ("base", *FACTORS, "mix", "capped")
STYLES = ("raw", "plus")


def price_signals(x, history):
    """取含信号日在内的 120 个交易日。history 是参考价调整、停牌记零的日收益。"""
    if (
        not history.index.is_unique
        or not history.index.is_monotonic_increasing
        or not history.columns.is_unique
        or not x.date.isin(history.index).all()
        or not x.code.isin(history.columns).all()
    ):
        raise ValueError("Misaligned price history")
    parts = []
    for day, group in x.groupby("date"):
        sample = history.loc[:day].tail(120)[group.code].to_numpy(float)
        if len(sample) != 120 or not np.isfinite(sample).all() or (sample <= -1).any():
            raise ValueError(f"Short or invalid price history on {day}")
        gross = (1 + sample[:-20]).prod(axis=0) - 1
        recent = sample[-60:]
        sigma = np.where(np.ptp(recent, axis=0) == 0, 0.0, recent.std(axis=0, ddof=1))
        parts.append(pd.DataFrame(dict(gross=gross, sigma=sigma), index=group.index))
    result = pd.concat(parts).reindex(x.index)
    industry = x.industry.replace(["", "未知"], np.nan)
    peers = result.gross.groupby([x.date, industry])
    others = peers.transform("count") - 1
    result["momentum"] = result.gross - (peers.transform("sum") - result.gross) / others.where(
        others > 0
    )
    return result[["momentum", "sigma"]]


def capped(sigma):
    """仅分配有效名额预算，反复锁定触碰 15% 上限的股票，空位不递补。"""
    if not np.isfinite(sigma).all() or sigma.lt(0).any():
        raise ValueError("Invalid stock volatility")
    valid = sigma[sigma.gt(0)]
    inv = 1 / valid.to_numpy(float)
    remaining = len(inv) / 10
    weights = np.zeros(len(inv))
    free = np.ones(len(inv), dtype=bool)
    while free.any():
        weights[free] = remaining * inv[free] / inv[free].sum()
        full = free & (weights > 0.15)
        if not full.any():
            break
        weights[full] = 0.15
        free[full] = False
        remaining -= 0.15 * full.sum()
    return Basket(valid.index.tolist(), 10, 1, False, weights=tuple(weights))


def scores(x):
    ranks = percentile(x[list(FACTORS)], x.date)
    ranks["mix"] = ranks.mean(axis=1)
    result = {"mix": ranks["mix"]}
    original = percentile(x[list(STYLES)], x.date)
    for style in STYLES:
        result[f"{style}_base"] = x[style]
        for name in ranks:
            result[f"{style}_{name}"] = 0.7 * original[style] + 0.3 * ranks[name]
    return pd.DataFrame(result)


def _signals(values, reports, quarters, history):
    x = values[["date", "code", "industry", "cap", "E"]].rename(columns={"E": "raw"})
    annual, _ = with_filings(x, reports)
    x["plus"] = blend(annual)
    x = x.join(align(x, quarters)).join(price_signals(x, history))
    x["complete"] = x[list(FACTORS)].notna().all(axis=1)
    return x.join(scores(x))


def _attacks(signals):
    plans = {name: {style: {} for style in STYLES} for name in SCHEMES}
    for day, month in signals.groupby("date"):
        for style in STYLES:
            for name in ("base", *FACTORS, "mix"):
                top = month.sort_values([f"{style}_{name}", "code"], ascending=[False, True]).head(
                    10
                )
                plans[name][style][day] = Basket(top.code.tolist(), 10, 1, False)
                if name == "mix":
                    plans["capped"][style][day] = capped(top.set_index("code").sigma)
    return plans


def prepare(frame, reports, quarters, state, history, out):
    dates = state.index
    if state.empty or not dates.to_period("M").equals(
        pd.period_range(dates[0], dates[-1], freq="M")
    ):
        raise ValueError("Missing signal month")
    reports = reports.assign(available=reports.available.astype(frame.date.dtype))
    orders, fits, counts, monthly = {}, [], [], []
    values = {}
    for pool in ("800", "1800"):
        x, training = ranked(frame, pool)
        if (
            x.duplicated(["date", "code"]).any()
            or not np.isfinite(x.E).all()
            or set(x.date) != set(dates)
        ):
            raise ValueError(f"Duplicate, incomplete or invalid candidates for pool {pool}")
        values[pool] = x
        fits.extend(dict(pool=pool, model="E", **row) for row in training)

    raw, plus, _ = baskets(values["1800"], reports, "F", 30)
    defense = {"raw": raw, "plus": plus}
    for pool, x in values.items():
        signals = _signals(x, reports, quarters, history)
        attacks = _attacks(signals)
        for name, paths in attacks.items():
            plans = {s: dict(attack=paths[s], defense=defense[s]) for s in STYLES}
            orders[f"{pool}_{name}"] = route(state, plans)
        counts.append(coverage(signals).assign(pool=pool))
        monthly.append(diagnostics(signals, x[["target", "realized"]], attacks, pool))
    save(fits, out, "fits")
    save(pd.concat(counts, ignore_index=True), out, "coverage")
    save(pd.concat(monthly, ignore_index=True), out, "diagnostics")
    return orders
