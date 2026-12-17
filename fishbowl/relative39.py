"""同起点、同成本的扣费账户配对；防御月另按相邻信号收盘核算。"""

from itertools import pairwise

from .performance import risk_metrics
from .relative38 import relative
from .v3 import WINDOWS, window


def references(name):
    path = name.rsplit("_", 1)[1]
    yield "benchmark", "H00300"
    if "_E_" not in name:
        yield "selection", f"300_E_{path}"
    elif name.startswith("300_"):
        yield "pool", f"800_E_{path}"
    for kind, control in (("cap", "free"), ("inv", "equal"), ("vol", "inv")):
        if f"_{kind}_" in name:
            yield kind, name.replace(f"_{kind}_", f"_{control}_")
    if path == "switch":
        yield "switch", name.removesuffix("switch") + "attack"


def comparisons(paths, label, double):
    years = (2020, 2025) if label == "cash" else WINDOWS[label]
    periods = {k: window(d, *years) for k, d in paths.items()}
    stats = {}
    navs = {}
    for name, d in periods.items():
        if "H00300" not in navs:
            navs["H00300"] = d.benchmark
            stats["H00300"] = {}
        elif not d.benchmark.equals(navs["H00300"]):
            raise ValueError("Account benchmarks differ")
        navs[name] = d.nav
        days = d.loc[str(years[0]) :]
        stats[name] = dict(
            turnover=(days.turnover / days.nav).mean() * 252,
            avg_exposure=(1 - days.cash / days.nav).mean(),
            cost=days.cost.sum(),
            cost_bps=days.cost.sum() / d.nav.iloc[0] * 1e4,
        )
    for name, nav in navs.items():
        metrics = risk_metrics(nav, navs["H00300"])
        stats[name].update(sharpe=metrics["sharpe"], max_dd=metrics["max_dd"])

    rows = []
    for name in periods:
        for kind, ref in references(name):
            a, b = stats[name], stats[ref]
            rows.append(
                dict(
                    variant=name,
                    window=label,
                    double=double,
                    kind=kind,
                    reference=ref,
                    **relative(navs[name], navs[ref]),
                    **a,
                    **{"ref_" + k: v for k, v in b.items()},
                    **{k + "_diff": a[k] - v for k, v in b.items()},
                )
            )
    return rows


def defensive(paths, orders, state, double):
    """仅对独立现金账户，差异包含此前持仓路径，不归为单次降仓的因果效应。"""
    rows = []
    for name, d in paths.items():
        if not name.endswith("_vol_switch"):
            continue
        ref = name.replace("_vol_", "_inv_")
        control = paths[ref]
        dates = d.index
        signals = state.loc[dates[0] : dates[-1]]
        if not dates.equals(control.index) or not signals.index.isin(dates).all():
            raise ValueError("Misaligned defensive accounts")
        for signal, end in pairwise(signals.index):
            if end.to_period("M") != signal.to_period("M") + 1:
                raise ValueError("Missing signal month")
            if signals.at[signal] == 2:
                continue
            date = dates[dates.get_loc(signal) + 1]
            target = sum(orders[name][signal].allocations().values())
            base = sum(orders[ref][signal].allocations().values())
            ret = d.nav.at[end] / d.nav.at[signal] - 1
            old = control.nav.at[end] / control.nav.at[signal] - 1
            rows.append(
                dict(
                    variant=name,
                    reference=ref,
                    double=double,
                    signal=signal,
                    end=end,
                    date=date,
                    reduced=target < base,
                    target=target,
                    ref_target=base,
                    exposure=1 - d.cash.at[date] / d.nav.at[date],
                    ref_exposure=1 - control.cash.at[date] / control.nav.at[date],
                    **{"return": ret},
                    ref_return=old,
                    return_diff=ret - old,
                )
            )
    return rows
