"""Predefined, month-end routing rules. Nothing here uses forward returns."""

from dataclasses import replace

import numpy as np

from .filings import align
from .v3 import plan

FINANCIAL = ["roe", "cash_quality", "earnings_yield", "growth"]


def votes(price, dates):
    if (
        not price.index.is_unique
        or not price.index.is_monotonic_increasing
        or not (np.isfinite(price) & price.gt(0)).all()
    ):
        raise ValueError("Invalid price history")
    avg = price.rolling(120).mean()
    if avg.reindex(dates).isna().any():
        raise ValueError("Insufficient index history")
    return (price.gt(avg).astype(int) + price.gt(price.shift(60)).astype(int)).loc[dates]


def blend(x):
    ranks = x[["raw", *FINANCIAL]].groupby(x.date).rank(pct=True)
    return 0.7 * ranks.raw + 0.3 * ranks[FINANCIAL].fillna(0.5).mean(axis=1)


def baskets(values, reports, model, n):
    valid = values.loc[values[model].notna(), ["date", "code", "cap", model]].rename(
        columns={model: "raw"}
    )
    x = align(valid, reports)
    x["plus"] = blend(x)
    coverage = []
    original = {}
    enhanced = {}
    for day, group in x.groupby("date"):
        for score, basket in [("raw", original), ("plus", enhanced)]:
            basket[day] = (
                group.sort_values([score, "code"], ascending=[False, True]).code.head(n).tolist()
            )
        age = (day - group.period).dt.days
        coverage.append(
            dict(
                date=day,
                model=model,
                candidates=len(group),
                reports=age.count(),
                complete=group[FINANCIAL].notna().all(axis=1).sum(),
                age_sum=age.sum(),
                age_max=age.max(),
                min_lag=(day - group.available).dt.days.min(),
                changed=len(set(original[day]) - set(enhanced[day])),
            )
        )
    return plan(original, n, model), plan(enhanced, n, model), coverage


def route(states, plans):
    if not states.isin([0, 1, 2]).all() or not states.index.is_unique:
        raise ValueError("Invalid market votes")
    result = {}
    for style, suffix in [("raw", ""), ("plus", "_plus")]:
        offense = plans[style]["attack"]
        defense = plans[style]["defense"]
        if any(set(side) != set(states.index) for side in (offense, defense)):
            raise ValueError("Missing signal month")
        result["attack" + suffix] = offense
        result["defense" + suffix] = defense
        for name in ("switch", "half", "cash"):
            signals = {}
            for day, state in states.items():
                b = offense[day] if state == 2 else defense[day]
                if state == 0 and name == "half":
                    b = replace(b, budget=b.budget / 2)
                if state == 0 and name == "cash":
                    b = replace(b, codes=[])
                signals[day] = b
            result[name + suffix] = signals
    return result
