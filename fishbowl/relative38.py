"""同日、同成本的账户差额。选股、市场、换池与切换各有独立的参照。"""

import numpy as np

from .v3 import WINDOWS, window


def relative(nav, ref):
    """按共同净值起点计算年化差，月胜率含首月，平局不算胜。"""
    dates = nav.index
    if (
        not dates.equals(ref.index)
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or len(dates) < 3
    ):
        raise ValueError("Expected aligned, unique and sorted daily NAVs")
    prices = np.column_stack((nav, ref))
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Expected finite positive daily NAVs")
    growth = (prices[-1] / prices[0]) ** (365.25 / (dates[-1] - dates[0]).days) - 1
    returns = prices[1:] / prices[:-1] - 1
    active = returns[:, 0] - returns[:, 1]
    sd = active.std(ddof=1)
    # 验证、测试保留上一年最后收盘；独立起点以账户首日现金为基数。
    ends = ~dates.to_period("M").duplicated(keep="last")
    ends[0] = True
    marks = prices[ends]
    monthly = marks[1:] / marks[:-1] - 1
    return dict(
        cagr=growth[0],
        ref_cagr=growth[1],
        cagr_diff=growth[0] - growth[1],
        tracking_error=sd * np.sqrt(252),
        information=active.mean() / sd * np.sqrt(252) if sd > 1e-14 else np.nan,
        months=len(monthly),
        month_win_rate=(monthly[:, 0] > monthly[:, 1]).mean(),
    )


def references(name):
    pool, model, path = name.split("_")
    if model != "E":
        yield "selection", f"{pool}_E_{path}"
    yield "benchmark", "H00300"
    if pool != "800":
        yield "pool", f"800_{model}_{path}"
    if path == "switch":
        yield "switch", f"{pool}_{model}_attack"


def comparisons(paths, label, double):
    """每次只传入一种成本和一个起点的日账本，现金起点不继承历史仓位。"""
    years = (2020, 2025) if label == "cash" else WINDOWS[label]
    periods = {k: window(d, *years) for k, d in paths.items()}
    stats = {}
    for name, d in periods.items():
        days = d.loc[str(years[0]) :]
        stats[name] = dict(
            turnover=(days.turnover / days.nav).mean() * 252,
            avg_exposure=(1 - days.cash / days.nav).mean(),
        )

    rows = []
    for name, d in periods.items():
        for kind, ref in references(name):
            benchmark = d.benchmark if kind == "benchmark" else periods[ref].nav
            rows.append(
                dict(
                    variant=name,
                    double=double,
                    window=label,
                    kind=kind,
                    reference=ref,
                    **relative(d.nav, benchmark),
                    **stats[name],
                    **{"ref_" + k: v for k, v in stats.get(ref, {}).items()},
                )
            )
    return rows


def improvement(table):
    """只判定标准成本下同池纯进攻相对 E 的四段未舍入年化差。"""
    attacks = table[
        ~table.double & table.kind.eq("selection") & table.variant.str.endswith("_attack")
    ]
    result = {}
    for name, rows in attacks.groupby("variant"):
        checks = {
            w: bool(rows.loc[rows.window == w, "cagr_diff"].item() > 0)
            for w in ("validation", "test", "all", "cash")
        }
        result[name] = dict(**checks, improved=all(checks.values()))
    return result
