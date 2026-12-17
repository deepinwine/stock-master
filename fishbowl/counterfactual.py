"""One signal only: replay the original account, changing just this month's sleeve."""

import numpy as np
import pandas as pd

from .forward import stress
from .selection import Config
from .v3 import simulate


def _same_prefix(actual, stay, signal):
    if not actual.daily.loc[:signal].equals(stay.daily.loc[:signal]):
        raise ValueError("Cash or NAV prefix mismatch")
    for a, b in [(actual.orders, stay.orders), (actual.holdings, stay.holdings)]:
        if not a[a.date <= signal].equals(b[b.date <= signal]):
            raise ValueError("Orders or holdings prefix mismatch")


def _metrics(openings, result, signal, end, cfg):
    d = result.daily.loc[signal:end]
    nav = d.nav
    initial = nav.iloc[0]
    orders = result.orders
    fills = orders[(orders.date > signal) & (orders.date <= end) & (orders.status == "filled")]
    stamp = slip = 0.0
    for f in fills.itertuples():
        opening = openings.at[f.date, f.code]
        if not np.isfinite(opening) or opening <= 0:
            raise ValueError("Missing opening price")
        sell = f.side == "sell"
        # itertuples converts the engine's NumPy scalars to Python floats.
        gross = round(np.float64(f.price) * f.quantity, 2)
        if sell:
            stamp += round(gross * cfg.stamp, 2)
        slip += (opening * f.quantity - gross) * (1 if sell else -1)
    fees = fills.fees.sum()
    cost = fees + slip
    return {
        "return": nav.iloc[-1] / initial - 1,
        "pnl": nav.iloc[-1] - initial,
        "max_dd": (nav / nav.cummax() - 1).min(),
        "daily_vol": nav.pct_change(fill_method=None).std(),
        "turnover": d.turnover.iloc[1:].sum() / initial,
        "fills": len(fills),
        "fees": fees,
        "stamp": stamp,
        "commission": fees - stamp,
        "slip": slip,
        "cost": cost,
        "cost_bps": cost / initial * 1e4,
    }


def replay(panel, sides, route, actual, *, hku=None, double=False):
    """Keys are unscaled sleeve names; sides holds the baskets of one risk tier."""
    symbols = panel.symbols or list(panel.bars["open"].unstack().columns)
    openings = pd.DataFrame(
        panel.quotes["open"], index=panel.benchmark.index, columns=symbols, copy=False
    )
    days = sorted(route)
    cfg = stress(Config()) if double else Config()
    events = []
    order = {s: sides[k][s] for s, k in route.items()}
    for i, day in enumerate(days[1:], 1):
        old, new = route[days[i - 1]], route[day]
        if old == new:
            continue
        row = dict(signal=day, direction=f"{old}_to_{new}", complete=i + 1 < len(days))
        events.append(row)
        if not row["complete"]:
            continue
        end = days[i + 1]
        if end.to_period("M") != day.to_period("M") + 1 or end not in actual.daily.index:
            raise ValueError("Incomplete event window")
        stay = simulate(
            panel,
            {**order, day: sides[old][day]},
            start=actual.daily.index[0],
            end=end,
            hku=hku,
            double=double,
        )
        _same_prefix(actual, stay, day)
        row.update(
            end=end,
            initial_nav=actual.daily.at[day, "nav"],
            sessions=len(actual.daily.loc[day:end]) - 1,
        )
        a = _metrics(openings, actual, day, end, cfg)
        b = _metrics(openings, stay, day, end, cfg)
        for key, value in a.items():
            row["actual_" + key] = value
            row["stay_" + key] = b[key]
            row["delta_" + key] = value - b[key]
    return events


def aggregate(events):
    rows = []
    for direction in ("attack_to_defense", "defense_to_attack"):
        subset = [e for e in events if e["direction"] == direction]
        frame = pd.DataFrame([e for e in subset if e["complete"]])
        row = dict(
            direction=direction,
            events=len(frame),
            incomplete=len(subset) - len(frame),
            win_rate=np.nan,
        )
        if not frame.empty:
            row["win_rate"] = frame.delta_return.gt(0).mean()
            for k in ("return", "pnl", "max_dd", "daily_vol", "turnover", "cost", "cost_bps"):
                for prefix in ("actual_", "stay_", "delta_"):
                    row["mean_" + prefix + k] = frame[prefix + k].mean()
        rows.append(row)
    return rows
