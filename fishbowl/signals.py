"""Causal single-security indicators. Prices in the output use that day's units."""

import numpy as np
import pandas as pd


def _average(series, n, hku):
    # All prices and ranges are in 1e-8 ticks. Accumulate integers so that
    # a mathematical half tick cannot drift to opposite sides of a tie.
    ticks = (series * 1e8).round()
    if hku is None:
        mean = ticks.rolling(n).mean()
    else:
        indicator = hku.MA(hku.PRICELIST(ticks.to_numpy(dtype=float)), n)
        values = indicator.to_np()["value0"].copy()
        values[: n - 1] = np.nan
        mean = pd.Series(values, index=series.index)
    return mean.round() / 1e8


def budgets(index):
    """Close-only gross targets, never estimates of the portfolio's future volatility."""
    slow = index.rolling(120).mean()
    flags = (index > slow).astype(int) + (index.rolling(60).mean() > slow)
    cap = (0.30 + 0.35 * flags).where(slow.notna())
    vol = index.pct_change(fill_method=None).rolling(60).std() * np.sqrt(252)
    return pd.DataFrame(
        {f"vol{n}": np.minimum(cap, (n / 100) / vol.clip(lower=1e-14)) for n in (8, 12)}
    ).assign(trend=cap)


def features(bars, hku=None):
    """One row per exchange day, sorted. Halted days do not add a price observation."""
    if bars.index.has_duplicates or not bars.index.is_monotonic_increasing:
        raise ValueError("Expected unique ordered trading dates")
    active = bars.trading & (bars.volume > 0)
    a = bars.loc[active]
    if a.empty:
        raise ValueError("No active bars")
    # The previous close published on the ex-date is in today's share units.
    # Chain forward, then convert dimensional quantities back to raw units.
    factor = (a.close.shift() / a.preclose).fillna(1).cumprod()
    # Make exact touches deterministic across rolling-sum implementations.
    c, h, low = ((a[field] * factor).round(8) for field in ("close", "high", "low"))
    v = a.volume
    ma = _average(c, 20, hku).round(8)
    slow = _average(c, 60, hku).round(8)
    rising = ma > ma.shift(5)
    above = c > ma
    three = above.rolling(3).sum() == 3
    breakdown = ((c < ma).rolling(3).sum() == 3) & (ma < ma.shift(5))
    strength = above.rolling(20).mean()
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    atr = _average(tr, 14, hku).round(8).where(lambda x: x > 0)
    line = (0.7 * ma + 0.3 * slow).round(8)
    distance = (c - line) / atr
    slope = (ma - ma.shift(5)) / atr
    dif = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd = dif - dif.ewm(span=9, adjust=False).mean()
    v5 = v.shift().rolling(5).mean()
    event = (c > h.shift().rolling(20).max()) & (v > 1.2 * v5)
    breakout = (
        (event.rolling(5).max() == 1)
        & three
        & rising
        & (macd > 0)
        & (distance > 0)
        & (distance <= 3)
    )
    dip = ((low - ma).abs() <= 0.5 * atr) & (v < v5)
    pullback = (
        (dip.shift(1, fill_value=False).rolling(5).max() == 1)
        & (strength >= 0.75)
        & (ma > slow)
        & rising
        & above
        & (c > h.shift())
        & (distance > 0)
        & (distance <= 2)
    )
    trend = above & rising & (distance > 0)
    fading = breakdown | ((macd < 0) & (macd < macd.shift()) & (strength >= 0.5))
    squeeze = (slope.abs() <= 0.25) & (atr <= atr.shift(5))
    state = np.select(
        [pullback, breakout, fading, trend, squeeze], ["S4", "S2", "S5", "S3", "S1"], default="S0"
    )
    ret = c.pct_change(fill_method=None)
    sd60 = ret.rolling(60).std()
    vol10 = v.rolling(10).sum()
    dd = np.full(len(c), np.nan)
    if len(c) >= 20:
        windows = np.lib.stride_tricks.sliding_window_view(c.to_numpy(), 20)
        dd[19:] = (1 - windows / np.maximum.accumulate(windows, axis=1)).max(axis=1)
    f = pd.DataFrame(
        dict(
            ma20=ma / factor,
            ma60=slow / factor,
            line=line / factor,
            atr=atr / factor,
            distance=distance,
            slope=slope,
            spread=ma / slow - 1,
            strength=strength,
            ret20=c.pct_change(20, fill_method=None),
            ret60=c.pct_change(60, fill_method=None),
            skip=c.shift(5) / c.shift(60) - 1,
            efficiency=c.diff(60) / c.diff().abs().rolling(60).sum().replace(0, np.nan),
            relative=c.shift(20) / c.shift(119) - 1,
            sharpe60=ret.rolling(60).mean() * np.sqrt(252) / sd60.where(sd60 > 1e-14),
            down60=ret.clip(upper=0).pow(2).rolling(60).mean().pow(0.5),
            momentum=macd / atr,
            upvol=(v * (ret > 0)).rolling(10).sum() / vol10,
            obv=(v * np.sign(ret)).rolling(10).sum() / vol10,
            downside=ret.clip(upper=0).pow(2).rolling(20).mean().pow(0.5),
            drawdown=dd,
            volatility=atr / c,
            liquidity=a.amount.rolling(20).mean(),
            breakout=breakout,
            pullback=pullback,
            trend=trend,
            base=trend & three,
            breakdown=breakdown,
            state=state,
            above=above,
            valid=ma.notna(),
            warm=c.expanding().count() >= 120,
        ),
        index=a.index,
    ).reindex(bars.index)
    for key in ["breakout", "pullback", "trend", "base", "breakdown", "above", "valid", "warm"]:
        f[key] = f[key].eq(True)
    f["ready"] = f.warm & (active.rolling(5).sum() == 5) & ~bars.st & f.atr.notna()
    return f
