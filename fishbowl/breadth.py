"""Month-end market breadth and the preregistered v3.2 policy grid."""

import numpy as np
import pandas as pd

from .engine import Basket
from .models import ranked
from .regime import votes
from .v3 import save
from .v31 import index_prices

HOLD = 40


def signals(price, frame):
    sizes = frame.groupby("date").code.nunique()
    if sizes.empty or not sizes.eq(1800).all() or len(frame) != 1800 * len(sizes):
        raise ValueError("Invalid breadth universe")
    valid = np.isfinite(frame.rev) & frame.amount.gt(0) & np.isfinite(frame.amount)
    rising = valid & frame.rev.gt(0)
    state = pd.DataFrame(dict(valid=valid, rising=rising)).groupby(frame.date).sum()
    if state.valid.lt(1440).any():
        raise ValueError("Insufficient breadth coverage")
    state["breadth"] = state.rising / state.valid
    state["trend_votes"] = votes(price, state.index)
    returns = price.pct_change(fill_method=None)
    long_vol = returns.rolling(120).std().reindex(state.index)
    if long_vol.isna().any():
        raise ValueError("Insufficient volatility history")
    state["calm"] = returns.rolling(20).std().loc[state.index] <= long_vol
    state["votes"] = state.trend_votes + state.breadth.gt(0.5) + state.calm
    state["original_attack"] = state.trend_votes.eq(2)
    state["new_attack"] = state.votes.ge(3)
    return state


def ranking(values, model):
    return {
        day: tuple(
            group.dropna(subset=[model]).sort_values([model, "code"], ascending=[False, True]).code
        )
        for day, group in values.groupby("date")
    }


def grid(states, attack, defense):
    if any(set(side) != set(states.index) for side in (attack, defense)):
        raise ValueError("Missing signal month")
    orders = {}
    for suffix, buffer, age in [
        ("", False, 0),
        ("_buffer", True, 0),
        ("_hold", False, HOLD),
        ("_both", True, HOLD),
    ]:
        for sleeve, ranks, limit, budget in [
            ("attack", attack, 10, 1.0),
            ("defense", defense, 30, 0.85),
        ]:
            orders[sleeve + suffix] = {
                d: Basket(
                    list(names[:limit]),
                    limit,
                    budget,
                    False,
                    candidates=names,
                    sleeve=sleeve,
                    buffer=buffer,
                    min_days=age,
                )
                for d, names in ranks.items()
            }
        for name, regime in [("switch", states.original_attack), ("breadth", states.new_attack)]:
            orders[name + suffix] = {
                d: orders[("attack" if offensive else "defense") + suffix][d]
                for d, offensive in regime.items()
            }
    return orders


def prepare(folder, frame, out):
    states = signals(index_prices(folder), frame.loc[frame.date.dt.year >= 2017])
    if not states.index.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete evaluation period")
    fits = []
    ranks = {}
    for pool, model in [("800", "E"), ("1800", "F")]:
        values, training = ranked(frame, pool)
        fits.extend(dict(pool=pool, **row) for row in training)
        ranks[pool] = ranking(values, model)
        states[model + "_candidates"] = {d: len(names) for d, names in ranks[pool].items()}
        print("ranked", pool, flush=True)
    orders = grid(states, ranks["800"], ranks["1800"])
    save(states.reset_index(), out, "signals")
    save(fits, out, "fits")
    return states.votes, orders
