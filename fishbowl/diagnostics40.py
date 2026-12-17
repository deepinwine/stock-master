"""固定当月进攻名单后才检查标签。毛收益按开盘兑现日归期，不替代交易账本。"""

import numpy as np
import pandas as pd

from .universe import END


def coverage(x):
    """年度全池及各行业汇总，计数均按合格股月，年龄/可见滞后按自然日。"""
    stats = x.assign(
        year=x.date.dt.year,
        industry=x.industry.fillna("未知").replace("", "未知"),
        age=(x.date - x.period).dt.days,
        lag=(x.date - x.available).dt.days,
        prior_lag=(x.date - x.available_prior).dt.days,
    )
    fields = dict(
        candidates=("code", "size"),
        reports=("period", "count"),
        paired=("available_prior", "count"),
        revised=("revised", "sum"),
        stale=("stale", "sum"),
        complete=("complete", "sum"),
        profit=("profit", "count"),
        cashflow=("cashflow", "count"),
        momentum=("momentum", "count"),
        age_mean=("age", "mean"),
        age_max=("age", "max"),
        min_lag=("lag", "min"),
        prior_min_lag=("prior_lag", "min"),
    )
    total = stats.groupby("year", as_index=False).agg(**fields).assign(industry="all")
    detail = stats.groupby(["year", "industry"], as_index=False).agg(**fields)
    table = pd.concat([total, detail], ignore_index=True)
    table["financial"] = table.industry.str.contains(r"^J\d{2}|金融|资本市场服务|保险业|银行|证券")
    return table


def distribution(scores, labels):
    """同分按输入的代码升序。先取首尾五分组，不因缺标签递补；IC 双方仅在交集重排。"""
    values = scores.to_numpy(float)
    order = np.argsort(-values, kind="stable")
    order = order[np.isfinite(values[order])]
    fifth = (len(order) + 4) // 5
    high = labels[order[:fifth]]
    low = labels[order[len(order) - fifth :]]
    high, low = high[np.isfinite(high)], low[np.isfinite(low)]
    valid = np.isfinite(values) & np.isfinite(labels)
    pairs = pd.DataFrame(dict(score=values[valid], label=labels[valid]))
    ic = pairs.rank().corr().iat[0, 1] if len(pairs) > 1 else np.nan
    top = high.mean() if len(high) else np.nan
    bottom = low.mean() if len(low) else np.nan
    return dict(
        n=len(pairs),
        ic=ic,
        fifth=fifth,
        high_n=len(high),
        low_n=len(low),
        high=top,
        low=bottom,
        spread=top - bottom,
    )


def _top(basket, labels):
    weights = basket.allocations()
    missing = sum(not np.isfinite(labels[code]) for code in weights)
    gross = sum(w * labels[code] for code, w in weights.items()) if not missing else np.nan
    return gross, missing


def diagnostics(x, outcomes, attacks, pool):
    """只接受独立选定后的路径。基准是同池、同风格的原前十，零权重不需标签。"""
    rows = []
    for day, month in x.join(outcomes).sort_values("code").groupby("date"):
        if month.realized.nunique() > 1:
            raise ValueError(f"Conflicting realized dates on {day}")
        settled = (month.realized > day) & (month.realized <= pd.Timestamp(END))
        labels = month.target.where(settled & np.isfinite(month.target))
        known = dict(zip(month.code, labels, strict=True))
        common = dict(
            pool=pool,
            date=day,
            realized=month.realized.where(settled).max(),
            candidates=len(month),
            labels=labels.count(),
            missing=labels.isna().sum(),
            equal=labels.mean(),
        )
        factors = {}
        for name in attacks:
            model = "mix" if name == "capped" else name
            if model != "base" and model not in factors:
                signal = month[model]
                if model == "mix":
                    signal = signal.where(month.complete)
                raw = distribution(signal, labels.to_numpy())
                factors[model] = {"factor_" + field: value for field, value in raw.items()}
            for style, path in attacks[name].items():
                base = attacks["base"][style][day]
                basket = path[day]
                selected = attacks[model][style][day].codes
                overlap = len(set(selected) & set(base.codes))
                ten, missing = _top(basket, known)
                ref, ref_missing = _top(base, known)
                paired = not (missing or ref_missing) and common["labels"] > 0
                stats = distribution(month[f"{style}_{model}"], labels.to_numpy())
                rows.append(
                    dict(
                        **common,
                        group=f"{pool}_{name}",
                        style=style,
                        rank_ic=stats.pop("ic"),
                        rank_n=stats.pop("n"),
                        **stats,
                        **factors.get(model, {}),
                        ten=ten,
                        ten_slots=len(basket.codes),
                        ten_missing=missing,
                        ten_excess=ten - common["equal"],
                        base_ten=ref,
                        base_missing=ref_missing,
                        paired=paired,
                        delta=ten - ref if paired else np.nan,
                        overlap=overlap,
                        changed=len(selected) - overlap,
                    )
                )
    return pd.DataFrame(rows)
