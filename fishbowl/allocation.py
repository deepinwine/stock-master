"""Single-account stock weights and ex-ante basket risk."""

from dataclasses import replace

import numpy as np

from .engine import Basket

WINDOW = 60
TARGET = 0.12


def mix(attack, defense):
    weights = {}
    for side in (attack, defense):
        for code, weight in side.allocations().items():
            weights[code] = weights.get(code, 0.0) + weight / 2
    return Basket(
        list(weights),
        attack.limit + defense.limit,
        (attack.budget + defense.budget) / 2,
        False,
        weights=tuple(weights.values()),
    )


def volatility(history, day, basket):
    sample = history.loc[:day, basket.codes].tail(WINDOW)
    if (
        len(sample) != WINDOW
        or sample.index[-1] != day
        or not sample.index.is_unique
        or not sample.index.is_monotonic_increasing
        or not np.isfinite(sample.values).all()
    ):
        raise ValueError(f"Invalid volatility history on {day}")
    weights = np.array(list(basket.allocations().values()))
    return float((sample.values @ weights).std(ddof=1) * np.sqrt(252))


def scaled(basket, vol):
    if vol <= TARGET:
        return basket
    scale = TARGET / vol
    weights = None if basket.weights is None else tuple(w * scale for w in basket.weights)
    return replace(basket, budget=basket.budget * scale, weights=weights)
