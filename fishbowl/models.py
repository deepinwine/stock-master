"""Point-in-time factor ranks and annual, purged LightGBM fits."""

import numpy as np
import pandas as pd

FACTORS = ["turn", "vol", "rev", "illiq"]
FEATURES = FACTORS + ["beta", "high52", "momentum", "yield_ttm", "float_cap", "avg5", "B", "C"]
NAMES = "ABCDEFGH"


def zscore(data, dates):
    group = data.groupby(dates)
    sd = group.transform("std", ddof=0)
    return (data - group.transform("mean")) / sd.mask(sd == 0, 1)


def composite(data, dates):
    z = zscore(data, dates)
    return (z.illiq - z.turn - z.vol - z.rev) / 4


def scores(rows):
    # Standardize before the liquidity cut, just as in the reference experiment.
    x = rows.loc[rows.history.ge(250) & rows.st.eq(False)].dropna(subset=FACTORS).copy()
    raw = x[FACTORS]
    x["A"] = composite(raw, x.date)
    by_industry = raw - raw.groupby([x.date, x.industry]).transform("mean")
    x["B"] = composite(by_industry, x.date)
    # Sequential industry demeaning, then regress on log circulating value per date.
    valid = x.float_cap.gt(0) & x.industry.notna()
    logcap = np.log(x.float_cap.where(valid))
    m = logcap - logcap.groupby(x.date).transform("mean")
    y = by_industry.where(valid, axis=0)
    y = y - y.groupby(x.date).transform("mean")
    variance = (m * m).groupby(x.date).transform("sum")
    cov = y.mul(m, axis=0).groupby(x.date).transform("sum")
    fitted = cov.mul(m / variance.replace(0, np.nan), axis=0)
    x["C"] = composite(y - fitted, x.date)
    return x.loc[x.amount.ge(1e8)].copy()


def defensive(x):
    return x.beta.le(0.8) & x.cap.ge(1e10) & x.avg5.ge(1e8) & x.yield_ttm.ge(0.015)


def training(x, year):
    ok = (
        x.date.dt.year.between(year - 5, year - 1)
        & (x.realized.dt.year < year)
        & (x.realized > x.date)
        & x.target.notna()
    )
    return x.loc[ok]


def top_fifth(sample):
    """Binary target on known outcomes, aligned with the original feature rows."""
    order = sample.sort_values(["date", "target", "code"], ascending=[True, False, True])
    groups = order.groupby("date")
    labels = groups.cumcount() * 5 < groups.target.transform("size")
    return labels.astype(int).reindex(sample.index)


def response(sample, target):
    if target == "rank":
        return sample.target.groupby(sample.date).rank(pct=True) - 0.5
    if target == "return":
        return sample.target
    if target == "loss":
        return (-sample.target).clip(lower=0)
    raise ValueError(f"Unknown regression target: {target}")


def predictions(x, *, binary=False, target="rank", features=FEATURES):
    import lightgbm as lgb

    if binary and target != "rank":
        raise ValueError("Cannot combine a regression target with classification")
    matrix = x[features].groupby(x.date).rank(pct=True)
    result = pd.Series(np.nan, index=x.index)
    log = []
    for year in range(2017, x.date.dt.year.max() + 1):
        sample = training(x, year)
        test = x.index[x.date.dt.year == year]
        if sample.date.nunique() < 12 or not len(test):
            raise ValueError(f"Missing training or prediction months: {year}")
        labels = top_fifth(sample) if binary else response(sample, target)
        data = lgb.Dataset(matrix.loc[sample.index], label=labels)
        model = lgb.train(
            dict(
                objective="binary" if binary else "regression",
                learning_rate=0.05,
                num_leaves=15,
                min_data_in_leaf=50,
                seed=20261216,
                deterministic=True,
                force_col_wise=True,
                num_threads=3,
                verbosity=-1,
            ),
            data,
            num_boost_round=60,
        )
        result.loc[test] = model.predict(matrix.loc[test], num_threads=3)
        log.append(
            dict(
                year=year,
                rows=len(sample),
                months=sample.date.nunique(),
                earliest=str(sample.date.min().date()),
                latest=str(sample.realized.max().date()),
                predictions=len(test),
            )
        )
    return result, log


def combine(x, prediction):
    v = x.copy()
    eligible = defensive(v)
    v["D"] = (
        v.yield_ttm.groupby(v.date).rank(pct=True) - v.beta.groupby(v.date).rank(pct=True)
    ).where(eligible)
    v["E"] = prediction
    v["F"] = v.E.where(eligible)
    ranks = v[["C", "E", "high52"]].groupby(v.date).rank(pct=True)
    v["G"] = (ranks.C + ranks.high52) / 2
    v["H"] = (ranks.C + ranks.E + v.G.groupby(v.date).rank(pct=True)) / 3
    return v


def ranked(frame, pool):
    pick = {"800": ["300", "500"], "1800": ["300", "500", "1000"]}.get(pool, [pool])
    x = scores(frame.loc[frame.pool.isin(pick)])
    prediction, log = predictions(x)
    values = combine(x, prediction)
    return values[values.date.dt.year >= 2017], log
