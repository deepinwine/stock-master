"""信号月行业名额、单股权重、组合控波与目标风险贡献。"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .allocation import TARGET, WINDOW, scaled
from .engine import Basket
from .v3 import save


def industries(column):
    return column.fillna("未知").replace("", "未知")


def _scan(ranked, labels, cap):
    names, counts, skipped = [], Counter(), 0
    for code in ranked:
        label = labels[code]
        if cap and counts[label] == 2:
            skipped += 1
            continue
        names.append(code)
        counts[label] += 1
        if len(names) == 10:
            break
    return names, skipped


def _rank(x, model):
    return x.dropna(subset=[model]).sort_values([model, "code"], ascending=[False, True]).code


def select(x, model, cap):
    """名额仅按当月排名和行业分配，与次月能否交易或是否有标签无关。"""
    labels = industries(x.set_index("code").industry).to_dict()
    return _scan(_rank(x, model), labels, cap)[0]


def _inverse(equal, returns):
    # 常数列直接排除，避免浮点数求均值的舍入误差将零波动变成极高权重。
    valid = np.ptp(returns, axis=0) > 0
    codes = [c for c, keep in zip(equal.codes, valid, strict=True) if keep]
    inv = 1 / returns[:, valid].std(axis=0, ddof=1)
    weights = tuple(inv / inv.sum() * (len(codes) / 10)) if codes else ()
    return Basket(codes, 10, 1, False, weights=weights), returns[:, valid]


def _risk(returns, weights):
    """按组合方差的份额计算有符号贡献，样本协方差和方差的分母相消。"""
    weighted = returns * weights
    portfolio = weighted.sum(axis=1)
    # 对冲前的绝对收益规模决定权重舍入及逐项求和的误差，不设绝对波动下限。
    scale = np.abs(weighted).sum(axis=1).max()
    if np.ptp(portfolio) <= np.finfo(float).eps * (len(weights) + 2) * scale:
        return 0.0, np.full(len(weights), np.nan)
    centered = portfolio - portfolio.mean()
    covariance = (returns - returns.mean(axis=0)).T @ centered
    rc = weights * covariance / (centered @ centered)
    return portfolio.std(ddof=1) * np.sqrt(252), rc


def _target(basket, labels, returns, changes, control=False):
    weights = np.array(list(basket.allocations().values()))
    vol, rc = _risk(returns, weights)
    if control:
        basket = scaled(basket, vol)
    scale = TARGET / vol if control and vol > TARGET else 1.0
    weights *= scale
    sectors, shares = defaultdict(float), defaultdict(float)
    for code, weight, share in zip(basket.codes, weights, rc, strict=True):
        label = labels[code]
        sectors[label] += weight
        shares[label] += share
    stats = dict(
        **changes,
        stocks=len(weights),
        zero_vol=changes["selected"] - len(weights),
        exposure=weights.sum(),
        cash=1 - weights.sum(),
        industries=len(sectors),
        max_stock=max(weights, default=0),
        max_industry=max(sectors.values(), default=0),
        # 行业权重以净值为分母，不剔除现金后重新归一化。
        hhi=sum(w**2 for w in sectors.values()),
        vol_before=vol,
        scale=scale,
        vol_after=vol * scale,
        min_stock_rc=min(rc, default=np.nan),
        max_stock_rc=max(rc, default=np.nan),
        min_industry_rc=min(shares.values(), default=np.nan),
        max_industry_rc=max(shares.values(), default=np.nan),
    )
    detail = [dict(industry=g, weight=w, rc=shares[g]) for g, w in sectors.items()]
    return basket, stats, detail


def _targets(month, model, sample):
    labels = industries(month.set_index("code").industry).to_dict()
    ranked = _rank(month, model).tolist()
    original = ranked[: 30 if model == "F" else 10]
    for cap in [False, True] if model in ("four", "blend") else [False]:
        codes, skipped = _scan(ranked, labels, True) if cap else (original, 0)
        changes = dict(
            selected=len(codes),
            skipped=skipped,
            added=len(set(codes) - set(original)),
            removed=len(set(original) - set(codes)),
        )
        if any(c not in sample for c in codes):
            raise ValueError("Missing risk history")
        returns = sample[codes].to_numpy(float)
        if not np.isfinite(returns).all():
            raise ValueError("Nonfinite risk history")
        if model == "F":
            safe = Basket(codes, 30, 0.85, False)
            yield "F", _target(safe, labels, returns, changes)
            yield "F_vol", _target(safe, labels, returns, changes, control=True)
            return
        equal = Basket(codes, 10, 1, False)
        base = _target(equal, labels, returns, changes)
        if model == "E":
            yield "E", base
            return
        name = model + ("_cap" if cap else "_free")
        yield name + "_equal", base
        inv, valid = _inverse(equal, returns)
        yield name + "_inv", _target(inv, labels, valid, changes)
        yield name + "_vol", _target(inv, labels, valid, changes, control=True)


def _months(x, dates, *models):
    if x.duplicated(["date", "code"]).any() or set(x.date) != set(dates):
        raise ValueError("Duplicate candidate or missing signal month")
    # 选股与仓位计算不接收任何收益标签或兑现日。
    return dict(tuple(x.groupby("date")[["code", "industry", *models]]))


def build(values, defense, state, history, out):
    """每个进攻目标只生成一次。切换路径防御月共用 F 或其组合控波版本。"""
    dates = state.index
    if (
        state.empty
        or not state.isin([0, 1, 2]).all()
        or not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))
    ):
        raise ValueError("Invalid market votes or missing signal month")
    if (
        not history.index.is_unique
        or not history.index.is_monotonic_increasing
        or not history.columns.is_unique
        or not dates.isin(history.index).all()
    ):
        raise ValueError("Misaligned risk history")
    pools = {
        "300": _months(values["300"], dates, "E", "four", "blend"),
        "800": _months(values["800"], dates, "E"),
    }
    safe = _months(defense, dates, "F")
    orders, signals, detail = defaultdict(dict), [], []
    for day, votes in state.items():
        sample = history.loc[:day].tail(WINDOW)
        if len(sample) != WINDOW:
            raise ValueError(f"Short risk history on {day}")
        defensive = dict(_targets(safe[day], "F", sample)) if votes != 2 else {}
        for pool, model in [("300", "E"), ("800", "E"), ("300", "four"), ("300", "blend")]:
            for rule, attack in _targets(pools[pool][day], model, sample):
                for path in ("attack", "switch"):
                    name = f"{pool}_{rule}_{path}"
                    defend = path == "switch" and votes != 2
                    fallback = "F_vol" if rule.endswith("_vol") else "F"
                    basket, stats, risks = defensive[fallback] if defend else attack
                    orders[name][day] = basket
                    key = dict(variant=name, signal=day)
                    signals.append(dict(**key, votes=votes, defense=defend, **stats))
                    detail.extend(dict(**key, **risk) for risk in risks)
    save(signals, out, "signals")
    save(detail, out, "industry_risk")
    return dict(orders)
