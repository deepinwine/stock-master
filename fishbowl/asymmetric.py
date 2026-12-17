"""Monthly asymmetric entry; exits depend only on the original index signal."""

import numpy as np
import pandas as pd

from .allocation import mix, scaled, volatility
from .breadth import signals
from .v31 import index_prices


def confirm(price, calendar):
    if (
        not price.index.equals(calendar)
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
        or not (np.isfinite(price) & price.gt(0)).all()
    ):
        raise ValueError("Invalid price calendar")
    strong = price.gt(price.rolling(120).mean()) & price.gt(price.shift(60))
    return strong.rolling(5).sum().eq(5)


def conditions(folder, frame, calendar, votes):
    price = index_prices(folder)
    trend = confirm(price, calendar)
    monthly = signals(price, frame[frame.date.isin(votes.index)])
    if not monthly.index.equals(votes.index) or not monthly.trend_votes.eq(votes).all():
        raise ValueError("Unaligned market state")
    return pd.DataFrame(
        dict(
            base=votes.eq(2),
            trend=trend.loc[votes.index],
            breadth=monthly.breadth,
            valid=monthly.valid,
        )
    )


def advance(stage, base, eligible, step):
    if not base:
        return "defense"
    if stage != "defense":
        return "attack"
    if not eligible:
        return "defense"
    return "mix" if step else "attack"


def paths(states):
    dates = states.index
    if (
        states.empty
        or not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
        or not states.breadth.between(0, 1).all()
        or states[["base", "trend"]].isna().any().any()
    ):
        raise ValueError("Invalid signal month or condition")
    routes = {}
    for name, eligible in [
        ("switch", states.base),
        ("trend", states.trend),
        ("breadth", states.breadth.gt(0.5)),
    ]:
        for step in (False, True):
            stage = "defense"
            route = {}
            for date, base, enter in zip(dates, states.base, eligible, strict=True):
                stage = advance(stage, base, enter, step)
                route[date] = stage
            key = name + ("_step" if step else "")
            routes[key] = route
            routes[key + "_vol"] = route.copy()
    return routes


def add_mix(sides, history):
    raw = sides[""]
    raw["mix"] = {d: mix(b, raw["defense"][d]) for d, b in raw["attack"].items()}
    sides["_vol"]["mix"] = {d: scaled(b, volatility(history, d, b)) for d, b in raw["mix"].items()}
