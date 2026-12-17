"""Daily event loop. Signals are immutable until the next open."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from .capital import Reserve, brake
from .ledger import Ledger
from .selection import MODES_ALT, select


@dataclass
class Panel:
    bars: pd.DataFrame
    frames: dict
    limits: dict
    benchmark: pd.Series
    exchanges: dict = field(default_factory=dict)
    budgets: dict = field(default_factory=dict)
    symbols: list = field(default_factory=list)
    writeoffs: dict = field(default_factory=dict)

    @cached_property
    def quotes(self):
        fields = "open close preclose trading can_buy can_sell atr breakdown".split()
        return {
            name: self.bars[name].unstack().reindex(self.benchmark.index).to_numpy()
            for name in fields
        }


@dataclass
class Basket:
    codes: list
    limit: int
    budget: float
    guard: bool
    candidates: tuple[str, ...] = ()
    min_days: int = 0
    buffer: bool = False
    sleeve: str = ""
    weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if not (0 < self.limit <= 40 and 0 < self.budget <= 1):
            raise ValueError("Invalid basket size or budget")
        if len(self.codes) > self.limit or len(set(self.codes)) != len(self.codes):
            raise ValueError("Oversized or duplicate basket")
        if self.weights is not None and (
            len(self.weights) != len(self.codes)
            or any(not np.isfinite(w) or w <= 0 for w in self.weights)
            or sum(self.weights) > self.budget + 1e-12
            or self.buffer
            or self.min_days
        ):
            raise ValueError("Invalid basket weights or retention policy")
        if self.min_days < 0:
            raise ValueError("Invalid minimum age")
        if (self.buffer or self.min_days) and (
            self.candidates[: self.limit] != tuple(self.codes)
            or len(set(self.candidates)) != len(self.candidates)
        ):
            raise ValueError("Invalid candidate ranking")

    def allocations(self):
        if self.weights is None:
            return dict.fromkeys(self.codes, self.budget / self.limit)
        return dict(zip(self.codes, self.weights, strict=True))

    def targets(self, ages, exits, switched):
        """Prioritize eligible holdings, then keep execution in current rank order."""
        top = [c for c in self.codes if c not in exits]
        if switched or not (self.buffer or self.min_days):
            return top
        held = ages.keys() - exits
        young = [c for c in self.candidates if c in held and ages[c] < self.min_days]
        boundary = self.limit * 3 // 2 if self.buffer else 0
        buffered = [c for c in self.candidates[:boundary] if c in held]
        selected = set(list(dict.fromkeys(young + buffered + top))[: self.limit])
        return [c for c in self.candidates if c in selected]


@dataclass
class Position:
    qty: int
    mark: float
    cost: float
    proceeds: float
    start: int
    source: str
    entry: float
    atr: float
    peak: float


@dataclass
class Result:
    daily: pd.DataFrame
    orders: pd.DataFrame
    closed: pd.DataFrame
    holdings: pd.DataFrame
    plans: pd.DataFrame


def schedule(frames, cadence):
    """Use all weekly anchors, including unavailable weeks and dates before the run."""
    days = pd.DatetimeIndex(sorted(frames))
    if cadence == "monthly":
        days = days[~days.to_period("M").duplicated()]
    elif cadence == "biweekly":
        days = days[(days - pd.Timestamp("2010-01-04")).days % 14 < 7]
    return set(days)


def allocation(panel, day, cfg):
    if cfg.allocation == "legacy":
        return (panel.limits[day] if cfg.market else 10), 0.1
    if cfg.allocation == "flat":
        return 10, 0.05
    if cfg.allocation == "full10":
        return 10, 0.1
    budget = panel.budgets.get(day, {}).get(cfg.allocation, np.nan)
    if not 0 < budget <= 1:
        raise ValueError(f"Invalid market budget on {day}")
    return 10, budget / 10


def run(
    panel, cfg, start=None, end=None, hku=None, *, indices=None, yearly=None, costs=1, baskets=None
):
    if baskets is not None and (yearly or cfg.reserve != "cash" or cfg.risk):
        raise ValueError(
            "Monthly baskets require unlevered standalone cash mode without daily exits"
        )
    cal = panel.benchmark.index
    dates = cal[(cal >= pd.Timestamp(start or cal[0])) & (cal <= pd.Timestamp(end or cal[-1]))]
    if dates.empty:
        raise ValueError("No sessions in requested range")
    symbols = panel.symbols or list(panel.bars["open"].unstack().columns)
    codes = {c: i for i, c in enumerate(symbols)}
    q = panel.quotes
    ledger = Ledger(hku, dates[0], cfg.cash) if hku else None
    cash = cfg.cash
    pos = {}
    orders, closed, daily, holdings, plans = [], [], [], [], []
    exits = {}
    buys = {}
    previous_sleeve = None
    decisions = schedule(panel.frames, cfg.cadence)
    policies = [cfg] if yearly is None else [yearly[y] for y in dates.year.unique()]
    if any(c.cadence != cfg.cadence or c.cash != cfg.cash for c in policies):
        raise ValueError("Cannot change cadence or initial cash during a run")
    assets = {c.reserve for c in policies} - {"cash"}
    changes = {}
    if assets:
        if indices is None or not assets.issubset(indices.columns) or not indices.index.equals(cal):
            raise ValueError("Missing or misaligned reserve index")
        for name in assets:
            x = indices[name]
            if not np.isfinite(x).all() or (x <= 0).any():
                raise ValueError("Invalid reserve index")
            changes[name] = x.pct_change(fill_method=None).to_numpy()
    reserve = Reserve()
    history = []
    peak = cfg.cash
    previous = dates[0]
    overlay = bool(assets or yearly or cfg.guard)
    for i in cal.get_indexer(dates):
        day = cal[i]
        if yearly is not None:
            cfg = yearly[day.year]
        turnover = 0.0

        def quote(field, code, i=i):
            return q[field][i, codes[code]]

        def tradable(code):
            return quote("trading", code) == 1 and quote("open", code) > 0

        # Treat the adjustment in reference price as reinvested distributions.
        for code, p in pos.items():
            ref = quote("preclose", code)
            if not tradable(code) or not ref > 0 or abs(ref - p.mark) < 1e-6:
                continue
            ratio = ref / p.mark
            shares = int(np.floor(p.qty / ratio + 1e-8))
            residual = round(max(0.0, p.qty * p.mark - shares * ref), 2)
            cash = round(cash + residual, 2)
            if ledger:
                ledger.book(day, code, ref, shares - p.qty, residual, action=True)
                ledger.verify(day, code, shares, cash)
            p.proceeds += residual
            p.qty = shares
            p.mark = ref
            p.entry *= ratio
            p.peak *= ratio
            p.atr *= ratio

        def mark(code):
            return quote("open", code) if tradable(code) else pos[code].mark

        for old, new, ratio in panel.exchanges.get(day, ()):
            if old not in pos:
                continue
            if new not in codes or not tradable(new):
                raise ValueError(f"Missing conversion quote {day} {new}")
            p = pos.pop(old)
            shares = int(np.floor(p.qty * ratio + 1e-8))
            if ledger:
                ledger.book(day, old, p.mark, -p.qty, 0, action=True)
                ledger.verify(day, old, 0, cash)
                ledger.book(day, new, mark(new), shares, 0, action=True)
                ledger.verify(day, new, shares + (pos[new].qty if new in pos else 0), cash)
            if new in pos:
                pos[new].qty += shares
                pos[new].cost += p.cost
                pos[new].proceeds += p.proceeds
                pos[new].source = "merged"
            else:
                p.qty = shares
                p.mark = mark(new)
                p.entry /= ratio
                p.atr /= ratio
                p.peak /= ratio
                pos[new] = p
            if old in exits:
                signal, _, _ = exits.pop(old)
                exits.setdefault(new, (signal, "exchange_exit", None))
                buys.pop(new, None)
            buys.pop(old, None)

        # A confirmed delisting without an exchange is a non-cash writeoff.
        for c in panel.writeoffs.get(day, ()):
            buys.pop(c, None)
            exits.pop(c, None)
            if c not in pos:
                continue
            p = pos.pop(c)
            if ledger:
                ledger.book(day, c, p.mark, -p.qty, 0, action=True)
                ledger.verify(day, c, 0, cash)
            closed.append(
                (
                    c,
                    cal[p.start],
                    day,
                    "writeoff",
                    i - p.start,
                    p.proceeds - p.cost,
                    p.proceeds / p.cost - 1,
                )
            )

        wealth = cash + reserve.value + sum(p.qty * mark(c) for c, p in pos.items())

        def record(code, signal, side, why, status, num=0, price=0.0, fee=0.0, day=day):
            orders.append((day, signal, code, side, why, status, num, price, fee))

        def fill(code, signal, side, why, num, day=day, cfg=cfg):
            nonlocal cash, turnover
            sign = 1 if side == "buy" else -1
            price = round(mark(code) * (1 + sign * cfg.slip), 4)
            while num > 0:
                value = round(price * num, 2)
                fee = round(
                    max(cfg.min_fee, cfg.commission * value)
                    + (cfg.stamp * value if sign < 0 else 0),
                    2,
                )
                if sign < 0 or value + fee <= cash:
                    break
                num -= 100
            full_exit = sign < 0 and num == pos[code].qty
            if num <= 0 or (code.startswith("SH688") and num < 200 and not full_exit):
                record(code, signal, side, why, "cash_or_lot")
                return 0, 0.0, 0.0
            cash = round(cash - sign * value - fee, 2)
            turnover += value
            if ledger:
                ledger.book(day, code, price, sign * num, fee, gross=value)
                ledger.verify(day, code, (pos[code].qty if code in pos else 0) + sign * num, cash)
            record(code, signal, side, why, "filled", num, price, fee)
            return num, price, value + sign * fee

        # Retry full exits. Reductions and purchases expire after one opening.
        reductions = {}
        desired = {}
        for c, (signal, *_, weight) in buys.items():
            if tradable(c):
                existing = pos[c].qty if c in pos else 0
                diff = wealth * weight / mark(c) - existing
                band = (
                    cfg.rebalance_band
                    if cfg.allocation == "legacy"
                    else (0.2 * weight if cfg.retention == "wide" else cfg.band)
                )
                if existing and abs(diff) * mark(c) / wealth <= band:
                    continue
                if diff < 0:
                    reductions[c] = (signal, "reduce", int(-diff / 100) * 100)
                    continue
                desired[c] = int(diff / 100) * 100
        for c, (signal, why, num) in {**reductions, **exits}.items():
            p = pos[c]
            if num == 0:
                continue
            if not tradable(c) or quote("can_sell", c) != 1:
                record(c, signal, "sell", why, "blocked")
                continue
            count, price, net = fill(c, signal, "sell", why, p.qty if num is None else num)
            p.qty -= count
            p.proceeds += net
            if not p.qty:
                closed.append(
                    (
                        c,
                        cal[p.start],
                        day,
                        p.source,
                        i - p.start,
                        p.proceeds - p.cost,
                        p.proceeds / p.cost - 1,
                    )
                )
                del pos[c]
                exits.pop(c, None)
        for c, (signal, kind, limit, atr, reference, _) in buys.items():
            if not tradable(c) or quote("can_buy", c) != 1:
                record(c, signal, "buy", kind, "blocked")
                continue
            if c not in desired or (c in pos and not desired[c]):
                continue
            if c not in pos and len(pos) >= limit:
                record(c, signal, "buy", kind, "slots")
                continue
            count, price, spent = fill(c, signal, "buy", kind, desired[c])
            if count:
                if c not in pos:
                    pos[c] = Position(
                        0,
                        price,
                        0,
                        0,
                        i,
                        kind,
                        price,
                        atr * quote("preclose", c) / reference,
                        price,
                    )
                pos[c].qty += count
                pos[c].cost += spent
        buys = {}
        for c, p in pos.items():
            if tradable(c):
                p.mark = quote("close", c)
                p.peak = max(p.peak, p.mark)
                if cfg.risk:
                    broken = cfg.mode not in MODES_ALT and quote("breakdown", c)
                    why = risk_exit(p, broken, quote("atr", c))
                    if why:
                        exits.setdefault(c, (day, why, None))
            holdings.append((day, c, p.qty, p.mark, p.qty * p.mark))
        nav = cash + sum(p.qty * p.mark for p in pos.values())
        if overlay:
            before = cash
            initial = reserve.value
            change = changes[reserve.asset][i] if initial else 0.0
            cash = reserve.settle(
                cash,
                nav + initial,
                cfg.reserve,
                change,
                (day - previous).days,
                # Store the opening capital before charging any transaction.
                day == dates[0] or day in decisions,
                costs,
            )
            pnl = round(cash - before + reserve.value - initial, 2)
            nav = nav - before + cash + reserve.value
            if ledger:
                ledger.transfer(day, before, cash)
            previous = day
            peak = max(peak, nav)
            history.append(
                (
                    reserve.asset,
                    reserve.value,
                    pnl,
                    reserve.turnover,
                    reserve.fee + reserve.carry,
                    brake(nav, peak) if cfg.guard else 1,
                )
            )
        paused = False
        if baskets is not None:
            peak = max(peak, nav)
            if day in baskets:
                rule = baskets[day]
                multiplier = brake(nav, peak) if rule.guard else 1
                ages = {c: i + 1 - p.start for c, p in pos.items()}
                names = rule.targets(ages, exits, rule.sleeve != previous_sleeve)
                previous_sleeve = rule.sleeve
                for c in sorted(pos.keys() - set(names)):
                    exits.setdefault(c, (day, "rotation", None))
                # Retention may substitute a name only for equal-weight baskets.
                weights = (
                    dict.fromkeys(names, rule.budget / rule.limit)
                    if rule.weights is None
                    else rule.allocations()
                )
                for c in names:
                    weight = weights[c] * multiplier
                    buys[c] = (day, "monthly", rule.limit, 0, quote("close", c), weight)
                invested = sum(weights[c] for c in names) * multiplier
                plans.append((day, rule.limit, " ".join(names), max(0, 1 - invested)))
        elif day in panel.frames:
            cap = panel.limits[day]
            if cap is None:
                paused = True
            elif day not in decisions:
                for c in sorted(pos.keys() - set(panel.frames[day].index)):
                    exits.setdefault(c, (day, "eligibility", None))
            else:
                cap, weight = allocation(panel, day, cfg)
                if cfg.guard:
                    weight *= brake(nav, peak)
                frame = panel.frames[day]
                ages = {c: i + 1 - p.start for c, p in pos.items()}
                target = select(frame, pos, cap, cfg, blocked=exits, ages=ages)
                for c in sorted(pos.keys() - target.keys()):
                    exits.setdefault(c, (day, "rotation", None))
                for c, kind in target.items():
                    buys[c] = (day, kind, cap, frame.at[c, "atr"], quote("close", c), weight)
                plans.append((day, cap, " ".join(target), 1 - weight * len(target)))
        daily.append((day, nav, cash, len(pos), turnover, paused, panel.benchmark.at[day]))
    account = pd.DataFrame(
        daily, columns="date nav cash holdings turnover paused benchmark".split()
    ).set_index("date")
    if overlay:
        account = account.join(
            pd.DataFrame(
                history,
                index=account.index,
                columns="asset reserve bond_pnl bond_turnover bond_fees multiplier".split(),
            )
        )
    return Result(
        account,
        pd.DataFrame(
            orders, columns="date signal code side reason status quantity price fees".split()
        ),
        pd.DataFrame(closed, columns="code entry exit mode days pnl return".split()),
        pd.DataFrame(holdings, columns="date code quantity close value".split()),
        pd.DataFrame(plans, columns="date cap targets target_cash".split()),
    )


def risk_exit(p, broken, atr):
    if p.mark < p.entry - 2 * p.atr:
        return "stop"
    if broken == 1:
        return "breakdown"
    if p.peak >= p.entry + 3 * p.atr and p.peak - p.mark >= 3 * atr:
        return "trail"
    return None
