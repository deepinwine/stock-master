"""Annual predictions of open-to-open returns and unconditional loss magnitudes."""

import numpy as np

from .filings import align
from .models import FEATURES, predictions, scores
from .regime import FINANCIAL

METHODS = ("E", "ret", "dual", "ret_fin", "dual_fin")


def with_filings(x, reports):
    if (
        reports.duplicated(["code", "period"]).any()
        or reports[["code", "period", "available"]].isna().any().any()
        or (reports.available < reports.period).any()
    ):
        raise ValueError("Invalid annual filing dates or duplicate keys")
    joined = align(x, reports.assign(available=reports.available.astype(x.date.dtype)))
    lag = (joined.date - joined.available).dt.days
    if lag.dropna().le(0).any() or not np.isfinite(joined[FINANCIAL].fillna(0)).all().all():
        raise ValueError("Unavailable or invalid financial features")
    counts = joined.assign(lag=lag, complete=joined[FINANCIAL].notna().all(axis=1)).groupby("date")
    coverage = counts.agg(
        candidates=("code", "size"),
        reports=("available", "count"),
        complete=("complete", "sum"),
        min_lag=("lag", "min"),
        **{col: (col, "count") for col in FINANCIAL},
    )
    return joined, coverage.reset_index()


def forecast(frame, reports):
    eligible = scores(frame.loc[frame.pool.isin(["300", "500"])])
    x, coverage = with_filings(eligible, reports)
    logs = []

    def fit(name, target, features):
        values, log = predictions(x, target=target, features=features)
        logs.extend(dict(pool="800", model=name, **row) for row in log)
        return values

    x["E"] = fit("E", "rank", FEATURES)
    for suffix, features in [("", FEATURES), ("_fin", FEATURES + FINANCIAL)]:
        ret = fit("ret" + suffix, "return", features)
        loss = fit("loss" + suffix, "loss", features).clip(lower=0)
        x["ret" + suffix] = ret
        x["loss" + suffix] = loss
        x["dual" + suffix] = ret - loss
    return x.loc[x.date.dt.year >= 2017], logs, coverage
