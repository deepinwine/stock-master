"""Monthly stock and sector scores; forward labels enter diagnostics only."""

import numpy as np
import pandas as pd

METHODS = {"pool_rank": "", "within": "_within", "rotation": "_rotation", "mix": "_mix"}
MIN_NAMES = 5
STOCK_WEIGHT = 0.7


def _percentile(grouped):
    return (grouped.rank(method="average") - 0.5) / grouped.transform("count")


def scores(values):
    """One observation per eligible stock. Rank sectors once each, not by size."""
    x = values[["date", "code", "industry", "E", "momentum"]].copy()
    if x.duplicated(["date", "code"]).any():
        raise ValueError("Duplicate stock on signal date")
    if x[["date", "code"]].isna().any().any() or not np.isfinite(x.E).all():
        raise ValueError("Missing candidate or prediction")
    x["industry"] = x.industry.replace("", np.nan)
    x["momentum"] = x.momentum.where(np.isfinite(x.momentum))
    x["pool_rank"] = _percentile(x.groupby("date").E)
    groups = x.groupby(["date", "industry"])
    x["stock_ok"] = groups.E.transform("count").ge(MIN_NAMES)
    x["within"] = _percentile(groups.E).where(x.stock_ok, x.pool_rank)
    sectors = groups.momentum.agg(["median", "count"])
    momentum = sectors["median"].where(sectors["count"] >= MIN_NAMES)
    industry_rank = _percentile(momentum.groupby(level="date"))
    x = x.join(industry_rank.rename("sector"), on=["date", "industry"], validate="many_to_one")
    x["sector_ok"] = x.sector.notna()
    x["sector"] = x.sector.fillna(0.5)
    for name, base in [("rotation", "pool_rank"), ("mix", "within")]:
        x[name] = (STOCK_WEIGHT * x[base] + (1 - STOCK_WEIGHT) * x.sector).round(14)
    return x


def ordered(x, method):
    return x.sort_values([method, "E", "code"], ascending=[False, False, True])


def diagnostics(ranks, values, states, cutoff):
    """Use the original quintile membership even when a return is missing."""
    x = ranks.merge(
        values[["date", "code", "target", "realized"]],
        on=["date", "code"],
        how="left",
        validate="one_to_one",
    )
    ok = (x.realized > x.date) & (x.realized <= cutoff) & np.isfinite(x.target)
    x["target"] = x.target.where(ok)
    rows = []
    for day, g in x.groupby("date"):
        n = len(g) // 5
        if not n:
            raise ValueError("Too few candidates for quintiles")
        for method in METHODS:
            z = ordered(g, method)
            top = z.target.head(n).dropna()
            bottom = z.target.tail(n).dropna()
            valid = z.loc[z.target.notna()]
            ic = np.nan
            if valid[method].nunique() > 1 and valid.target.nunique() > 1:
                ic = valid[method].rank().corr(valid.target.rank())
            rows.append(
                dict(
                    date=day,
                    strong=states.at[day] == 2,
                    method=method,
                    candidates=len(g),
                    labels=len(valid),
                    latest=valid.realized.max(),
                    ic=ic,
                    top_count=len(top),
                    bottom_count=len(bottom),
                    top=top.mean(),
                    bottom=bottom.mean(),
                    spread=top.mean() - bottom.mean(),
                )
            )
    return pd.DataFrame(rows)
