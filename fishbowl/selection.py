"""Cross-sectional scoring and portfolio decisions with no execution assumptions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    mode: str = "dual"
    entry: float = 70
    hold: float = 55
    market: bool = True
    risk: bool = True
    industry_limit: int = 0
    band: float = 0
    cash: float = 1_000_000
    slip: float = 0.0005
    commission: float = 0.0003
    min_fee: float = 5
    stamp: float = 0.001

    def __post_init__(self):
        if self.mode not in ("ma", "score", "dual", "breakout", "pullback"):
            raise ValueError("Unknown entry mode")
        if (
            not 0 <= self.hold <= self.entry <= 100
            or not 0 <= self.band < 0.1
            or self.industry_limit < 0
        ):
            raise ValueError("Invalid selection parameters")
        if (
            not 0 < self.cash < np.inf
            or not 0 <= self.min_fee < np.inf
            or not all(0 <= x < 1 for x in (self.slip, self.commission, self.stamp))
        ):
            raise ValueError("Invalid costs or initial cash")


def regime(conditions, breadth):
    if not np.isfinite(breadth) or not np.isfinite(conditions):
        return None
    total = conditions * 20 + (
        40 if breadth >= 0.7 else 30 if breadth >= 0.5 else 15 if breadth >= 0.35 else 0
    )
    return (
        10 if total >= 80 else 7 if total >= 60 else 4 if total >= 40 else 2 if total >= 20 else 0
    )


def score(frame):
    """MultiIndex (date, code); the same-date benchmark subtracts a constant from returns."""
    raw = (
        "slope spread strength ret20 ret60 momentum upvol obv downside drawdown volatility".split()
    )
    a = frame.loc[frame.ready & frame.member].sort_index()
    g = a.liquidity.groupby(level="date")
    a = (
        a.loc[g.rank(method="first") > np.floor(g.transform("count") * 0.1)]
        .dropna(subset=raw)
        .copy()
    )
    grouped = a[raw].groupby(level="date")
    n = a.groupby(level="date").slope.transform("size")
    p = (grouped.rank() - 1).div((n - 1).replace(0, np.nan), axis=0).fillna(0.5) * 100
    a["T"] = 0.4 * p.slope + 0.3 * p.spread + 0.3 * p.strength
    a["M"] = 0.5 * p.ret20 + 0.3 * p.ret60 + 0.2 * p.momentum
    a["V"] = 0.4 * p.upvol + 0.3 * p.obv + 30 * (a.breakout | a.pullback)
    a["R"] = 100 - 0.5 * p.downside - 0.3 * p.drawdown - 0.2 * p.volatility
    a["score"] = 0.4 * a["T"] + 0.3 * a.M + 0.2 * a.V + 0.1 * a.R
    return a


def select(a, held, cap, cfg, blocked=()):
    """Return an ordered mapping of target symbols to entry or retention reasons."""
    if cap == 0 or a.empty:
        return {}
    field = "slope" if cfg.mode == "ma" else "score"
    order = a.sort_index().sort_values(field, ascending=False, kind="stable")
    ranked = order.loc[order.trend].head(15)
    target = {}
    counts = {}

    def add(code, kind):
        if code in blocked or code in target or len(target) >= cap:
            return
        if cfg.industry_limit:
            sector = a.at[code, "industry"]
            if (
                not isinstance(sector, str)
                or not sector
                or counts.get(sector, 0) >= cfg.industry_limit
            ):
                return
            counts[sector] = counts.get(sector, 0) + 1
        target[code] = kind

    for code in ranked.index:
        if code in held and (cfg.mode == "ma" or a.at[code, "score"] >= cfg.hold):
            add(code, "retain")
    if cfg.mode in ("ma", "score"):
        eligible = order.base
    elif cfg.mode == "dual":
        eligible = order.breakout | order.pullback
    else:
        eligible = order[cfg.mode]
    if cfg.mode != "ma":
        eligible = eligible & (order.score >= cfg.entry)
    for code in order.index[eligible][:10]:
        if code not in held:
            kind = cfg.mode
            if kind == "dual":
                kind = "pullback" if a.at[code, "pullback"] else "breakout"
            add(code, kind)
    return target
