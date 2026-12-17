"""纯进攻目标的开盘到开盘毛收益分解。先选定名单，再核验成交标签。"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .industry39 import industries
from .universe import END
from .v3 import WINDOWS, save

EFFECTS = ("allocation", "selection", "cash", "excess")


def _month(day, rows, orders):
    """同池所有合格且已兑现的股票等权，行业按信号日快照固定。"""
    realized = rows.realized.max()
    settled = pd.notna(realized) and day < realized <= pd.Timestamp(END)
    mask = settled & rows.realized.notna() & np.isfinite(rows.target)
    known = rows.loc[mask, ["code", "industry", "target"]].set_index("code")
    returns = known.target.to_dict()
    sectors = industries(known.industry)
    labels = sectors.to_dict()
    counts = Counter(labels.values())
    means = known.target.groupby(sectors).mean().to_dict()
    equal = known.target.mean()
    coverage = dict(
        signal=day,
        realized=realized if settled else pd.NaT,
        candidates=len(rows),
        labels=len(known),
        equal=equal,
    )
    for name, plan in orders.items():
        weights = plan[day].allocations()
        missing = len(weights.keys() - returns.keys())
        row = dict(variant=name, **coverage, stocks=len(weights), missing=missing)
        if missing or not returns:
            yield dict(**row, gross=np.nan, **dict.fromkeys(EFFECTS, np.nan)), []
            continue

        gross = 0.0
        totals, selection = defaultdict(float), defaultdict(float)
        for code, weight in weights.items():
            label = labels[code]
            gross += weight * returns[code]
            totals[label] += weight
            selection[label] += weight * (returns[code] - means[label])
        detail = []
        for label, mean in means.items():
            benchmark = counts[label] / len(returns)
            allocation = (totals[label] - benchmark) * (mean - equal)
            detail.append(
                dict(
                    variant=name,
                    signal=day,
                    realized=realized,
                    industry=label,
                    weight=totals[label],
                    benchmark=benchmark,
                    industry_return=mean,
                    allocation=allocation,
                    selection=selection[label],
                )
            )
        row.update(
            gross=gross,
            allocation=sum(item["allocation"] for item in detail),
            selection=sum(selection.values()),
            cash=-(1 - sum(weights.values())) * equal,
            excess=gross - equal,
        )
        explained = row["allocation"] + row["selection"] + row["cash"]
        if not np.isclose(explained, row["excess"], rtol=0, atol=1e-12):
            raise ValueError(f"Unbalanced attribution for {name} on {day}")
        yield row, detail


def _references(name):
    if "_cap_" in name:
        yield "cap", name.replace("_cap_", "_free_")
    if "_inv_" in name:
        yield "inv", name.replace("_inv_", "_equal_")
    if "_vol_" in name:
        yield "vol", name.replace("_vol_", "_inv_")
    if "_E_" not in name:
        yield "selection", "300_E_attack"


def _pair(a, b, effects, name, ref):
    """逐对排除任一边缺标签的信号月；先按行业跨月平均，再扣除最大一项。"""
    same = a.excess.notna() & b.excess.notna()
    dates = same[same].index
    result = dict(months=len(a), paired=len(dates), coverage=same.mean())
    if not len(dates):
        return dict(
            **result,
            **{key + "_diff": np.nan for key in EFFECTS},
            top_industry=None,
            top_contribution=np.nan,
            without_top=np.nan,
            positive_without_top=None,
        )
    diff = a.loc[dates, list(EFFECTS)] - b.loc[dates, list(EFFECTS)]
    result.update({key + "_diff": val for key, val in diff.mean().items()})
    # 行业在部分月份可能不存在，这些月计零。该期间从未出现者不参与比较。
    sector = effects.loc[name].loc[dates] - effects.loc[ref].loc[dates]
    average = sector.dropna(axis=1, how="all").fillna(0).mean()
    top = average.idxmax()
    net = result["excess_diff"] - average[top]
    # 与收益分解的误差容限一致，避免将舍入残差报告为正贡献。
    if abs(net) <= 1e-12:
        net = 0.0
    return dict(
        **result,
        top_industry=top,
        top_contribution=average[top],
        without_top=net,
        positive_without_top=net > 0,
    )


def _periods(monthly, detail):
    effects = detail.assign(effect=detail.allocation + detail.selection).pivot(
        index=["variant", "signal"], columns="industry", values="effect"
    )
    periods, pairs = [], []
    for window, (start, end) in WINDOWS.items():
        if window == "later":
            continue
        part = monthly[monthly.realized.dt.year.between(start, end)]
        groups = {k: g.set_index("signal") for k, g in part.groupby("variant")}
        for name, a in groups.items():
            key = dict(variant=name, window=window)
            periods.append(
                dict(
                    **key,
                    months=len(a),
                    valid=a.excess.count(),
                    candidates=a.candidates.sum(),
                    labels=a.labels.sum(),
                    coverage=a.labels.sum() / a.candidates.sum(),
                    stocks=a.stocks.sum(),
                    missing=a.missing.sum(),
                    **a[list(EFFECTS)].mean().to_dict(),
                )
            )
            for kind, ref in _references(name):
                if ref in groups:
                    stats = _pair(a, groups[ref], effects, name, ref)
                    pairs.append(dict(**key, kind=kind, reference=ref, **stats))
    return periods, pairs


def diagnose(values, orders, out):
    dates = pd.concat([x[["date", "realized"]] for x in values.values()])
    if dates.groupby("date").realized.nunique().gt(1).any():
        raise ValueError("Conflicting realized dates for one signal")
    rows, sectors = [], []
    for pool, x in values.items():
        attacks = {
            name: path
            for name, path in orders.items()
            if name.startswith(pool + "_") and name.endswith("_attack")
        }
        for day, month in x.groupby("date"):
            for row, details in _month(day, month, attacks):
                rows.append(row)
                sectors.extend(details)
    monthly = pd.DataFrame(rows)
    detail = pd.DataFrame(
        sectors,
        columns=[
            "variant",
            "signal",
            "realized",
            "industry",
            "weight",
            "benchmark",
            "industry_return",
            "allocation",
            "selection",
        ],
    )
    periods, pairs = _periods(monthly, detail)
    save(monthly, out, "attribution")
    save(detail, out, "attribution_industry")
    save(periods, out, "attribution_periods")
    save(pairs, out, "attribution_pairs")
