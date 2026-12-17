"""同池 E、行业四因子与等权融合：先形成分数，再查验未来收益。"""

import numpy as np
import pandas as pd

from .dual import with_filings
from .models import ranked
from .v3 import save

POOLS = ("300", "500", "800", "1000")
MODELS = ("E", "four", "blend")
FACTORS = ("roe", "earnings_yield", "cash_quality", "momentum")


def percentile(values, groups, *, neutral=True):
    """平均并列名次映射到两端点；保留填分前的缺失，供覆盖率审计。"""
    grouped = values.where(np.isfinite(values)).groupby(groups)
    span = grouped.transform("count") - 1
    p = (grouped.rank(method="average") - 1) / span.where(span > 0)
    return p.fillna(0.5) if neutral else p


def score(values, reports):
    x, coverage = with_filings(values, reports)
    raw = x[list(FACTORS)]
    ranks = percentile(raw, [x.date, x.industry], neutral=False)
    filled = ranks.fillna(0.5)
    x = x.join(filled.add_prefix("p_"))
    x["four"] = filled.mean(axis=1)
    x["blend"] = percentile(x[["E", "four"]], x.date).mean(axis=1)

    # 旧版 complete 含增长率；本版改为四个原始因子均齐全，不把自然中位算作填分。
    counts = raw.groupby(x.date).count()
    counts["complete"] = raw.notna().all(axis=1).groupby(x.date).sum()
    neutral = ranks.isna().groupby(x.date).mean().add_suffix("_neutral_rate")
    neutral["neutral_rate"] = neutral.mean(axis=1)
    stats = coverage[["date", "candidates", "reports", "min_lag"]]
    return x, stats.join(counts, on="date").join(neutral, on="date")


def prepare(frame, reports, out):
    values, fits, coverage = {}, [], []
    for pool in POOLS:
        eligible, logs = ranked(frame, pool)
        if eligible.duplicated(["date", "code"]).any() or not np.isfinite(eligible.E).all():
            raise ValueError("Duplicate candidates or missing E scores")
        values[pool], stats = score(eligible, reports)
        coverage.append(stats.assign(pool=pool, model="four"))
        fits.extend(dict(pool=pool, model="E", **row) for row in logs)
    save(pd.concat(coverage, ignore_index=True), out, "coverage")
    save(fits, out, "fits")
    return values
