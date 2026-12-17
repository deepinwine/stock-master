"""Stock Master v3.3: industry rotation and attack attribution."""

from dataclasses import replace

import pandas as pd

from .breadth import HOLD, ranking
from .engine import Basket
from .models import ranked
from .regime import votes
from .rotation import METHODS, diagnostics, ordered, scores
from .universe import END
from .v3 import save
from .v31 import index_prices

BASELINES = {name: name for name in ("attack", "switch", "defense", "defense_both")}


def grid(states, ranks, defense):
    dates = states.index
    if (
        not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
        or set(dates) != set(ranks.date)
        or set(dates) != set(defense)
    ):
        raise ValueError("Duplicate or missing signal month")
    if not states.isin([0, 1, 2]).all():
        raise ValueError("Invalid trend state")
    safe = {
        d: Basket(list(names[:30]), 30, 0.85, False, candidates=names, sleeve="defense")
        for d, names in defense.items()
    }
    orders = {
        "defense": safe,
        "defense_both": {d: replace(b, min_days=HOLD, buffer=True) for d, b in safe.items()},
    }
    for method, suffix in METHODS.items():
        attack = {
            day: Basket(ordered(x, method).code.head(10).tolist(), 10, 1.0, False, sleeve="attack")
            for day, x in ranks.groupby("date")
        }
        orders["attack" + suffix] = attack
        orders["switch" + suffix] = {
            d: attack[d] if vote == 2 else safe[d] for d, vote in states.items()
        }
    return orders


def attribution(key, states, daily):
    """Month-end to month-end, excluding the decision day's trading."""
    dates = states.index
    months = daily.index.to_period("M")
    if not dates.equals(daily.index[~months.duplicated(keep="last")]):
        raise ValueError("Missing month-end mark")
    strong = states.eq(2)
    changed = strong.ne(strong.shift(fill_value=strong.iloc[0]))
    rows = []
    for signal, end in zip(dates[:-1], dates[1:], strict=True):
        part = daily.loc[signal:end].iloc[1:]
        rows.append(
            dict(
                variant=key,
                signal=signal,
                end=end,
                strong=strong.at[signal],
                changed=changed.at[signal],
                sessions=len(part),
                turnover=(part.turnover / part.nav).sum(),
                exposure=(1 - part.cash / part.nav).mean(),
                **{"return": part.nav.iloc[-1] / daily.at[signal, "nav"] - 1},
            )
        )
    return pd.DataFrame(rows)


def prepare(folder, frame, out):
    attack, fit_a = ranked(frame, "800")
    defense, fit_d = ranked(frame, "1800")
    dates = pd.DatetimeIndex(attack.date.unique()).sort_values()
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete evaluation period")
    states = votes(index_prices(folder), dates)
    ranks = scores(attack)
    safe = ranking(defense, "F")
    orders = grid(states, ranks, safe)
    summary = ranks.groupby("date").agg(
        candidates=("code", "size"),
        industries=("industry", "nunique"),
        stock_ok=("stock_ok", "sum"),
        sector_ok=("sector_ok", "sum"),
    )
    summary["votes"] = states
    summary["defensive"] = {d: len(names) for d, names in safe.items()}
    save(summary.reset_index(), out, "signals")
    save(
        [dict(pool=pool, **row) for pool, log in [("800", fit_a), ("1800", fit_d)] for row in log],
        out,
        "fits",
    )
    save(diagnostics(ranks, attack, states, pd.Timestamp(END)), out, "diagnostics")
    return states, orders
