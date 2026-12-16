"""Cross-sectional scoring and portfolio decisions with no execution assumptions."""

from dataclasses import dataclass

import numpy as np

MODES_ALT = ("defensive", "reversal", "sector", "high52")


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
    retention: str = "normal"
    allocation: str = "legacy"
    cadence: str = "weekly"
    reserve: str = "cash"
    guard: bool = False

    @property
    def rank_field(self):
        if self.mode in MODES_ALT:
            return self.mode
        return {
            "efficient": "efficient",
            "ma": "slope",
            "quality": "quality",
            "risk": "risk_score",
        }.get(self.mode, "score")

    @property
    def research(self):
        return self.mode in ("legacy", "quality", "risk", "efficient", *MODES_ALT)

    @property
    def rebalance_band(self):
        return 0.02 if self.retention == "wide" else self.band

    def __post_init__(self):
        if (
            self.allocation not in ("legacy", "flat", "vol8", "vol12", "trend", "full10")
            or self.reserve not in ("cash", "total", "short")
            or self.cadence not in ("weekly", "biweekly", "monthly")
            or (
                self.allocation != "legacy"
                and (
                    self.mode not in ("quality", "risk", "efficient", *MODES_ALT) or not self.market
                )
            )
            or (self.allocation == "legacy" and self.cadence != "weekly")
        ):
            raise ValueError("Invalid allocation or cadence")
        if not self.research and self.mode not in ("ma", "score", "dual", "breakout", "pullback"):
            raise ValueError("Unknown entry mode")
        if self.retention not in ("normal", "wide", "protect") or (
            self.retention != "normal" and not self.research
        ):
            raise ValueError("Invalid retention policy for entry mode")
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
    if "skip" in a:
        raw.append("skip")
    grouped = a[raw].groupby(level="date")
    n = a.groupby(level="date").slope.transform("size")
    p = (grouped.rank() - 1).div((n - 1).replace(0, np.nan), axis=0).fillna(0.5) * 100
    a["T"] = 0.4 * p.slope + 0.3 * p.spread + 0.3 * p.strength
    a["M"] = 0.5 * p.ret20 + 0.3 * p.ret60 + 0.2 * p.momentum
    a["V"] = 0.4 * p.upvol + 0.3 * p.obv + 30 * (a.breakout | a.pullback)
    a["R"] = 100 - 0.5 * p.downside - 0.3 * p.drawdown - 0.2 * p.volatility
    a["score"] = 0.4 * a["T"] + 0.3 * a.M + 0.2 * a.V + 0.1 * a.R
    if "skip" in a:
        a["quality"] = (p.skip + 200 - p.downside - p.drawdown) / 3
    if "sharpe60" in a:
        risk = a[["sharpe60", "relative", "down60"]].groupby(level="date")
        # Missing or constant-return series get the midpoint, not a top rank.
        q = ((risk.rank() - 1) / (risk.transform("count") - 1).replace(0, np.nan)).fillna(0.5)
        a["risk_score"] = 30 * q.sharpe60 + 20 * q.relative + 50 * (1 - q.down60)
    if "efficiency" in a:
        r = a[["efficiency", "relative", "distance"]].groupby(level="date")
        q = ((r.rank() - 1) / (r.transform("count") - 1).replace(0, np.nan)).fillna(0.5)
        a["efficient"] = (q.efficiency + q.relative + 1 - q.distance) * 100 / 3
    return a


def select(a, held, cap, cfg, blocked=(), *, ages=None):
    """Return an ordered mapping of target symbols to entry or retention reasons."""
    if cap == 0 or a.empty:
        return {}
    order = a.sort_index().sort_values(cfg.rank_field, ascending=False, kind="stable")
    if cfg.mode in MODES_ALT:
        names = order.index[order[cfg.rank_field].notna() & ~order.index.isin(blocked)]
        existing = [c for c in names if c in held][:cap]
        # Only voluntarily replace the two weakest names outside the preferred set.
        preferred = set(names[:cap])
        drop = [c for c in existing if c not in preferred][-2:]
        result = {c: "retain" for c in existing if c not in drop}
        for c in names:
            if len(result) == cap:
                break
            if c not in held:
                result[c] = cfg.mode
        return result
    ranked = order.loc[order.trend]
    cutoff = 40 if cfg.retention == "wide" else 15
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

    for rank, code in enumerate(ranked.index, start=1):
        if code not in held:
            continue
        if rank > cutoff:
            if cfg.retention != "protect":
                break
            if ages is None or code not in ages:
                raise ValueError("Missing position age")
            if ages[code] >= 20:
                continue
        if cfg.research or cfg.mode == "ma" or a.at[code, "score"] >= cfg.hold:
            add(code, "retain")
    if cfg.research or cfg.mode in ("ma", "score"):
        eligible = order.base
    elif cfg.mode == "dual":
        eligible = order.breakout | order.pullback
    else:
        eligible = order[cfg.mode]
    if not cfg.research and cfg.mode != "ma":
        eligible = eligible & (order.score >= cfg.entry)
    for code in order.index[eligible][:10]:
        if code not in held:
            kind = cfg.mode
            if kind == "dual":
                kind = "pullback" if a.at[code, "pullback"] else "breakout"
            add(code, kind)
    return target
