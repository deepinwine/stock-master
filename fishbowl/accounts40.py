"""v4.0 账户：十选一在各组独立进行，同一套标准成本选择用于压力重放。"""

import numpy as np
import pandas as pd

from .factors40 import SCHEMES
from .performance import risk_metrics
from .relative38 import relative
from .v3 import FOLDS, WINDOWS, elect, gates, save, switching, window
from .v31 import history, starts, verify_legacy
from .v34 import save_summary
from .v39 import account, summary

BASE = "800_base"
GROUPS = [f"{pool}_{scheme}" for pool in ("800", "1800") for scheme in SCHEMES]
VARIANTS = [
    name + suffix
    for suffix in ("", "_plus")
    for name in ("attack", "defense", "switch", "half", "cash")
]
STARTS = ("walk", "december", "carry", "fixed_fresh")
LATER = ("validation", "test", "later")


def elect_groups(training):
    keys = ["group", "year", "variant"]
    expected = pd.MultiIndex.from_product([GROUPS, FOLDS, VARIANTS])
    if not training.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or duplicate annual candidates")
    if not (training.start.eq(training.year - 3) & training.end.eq(training.year - 1)).all():
        raise ValueError("Expected three prior years only")
    rules, selected = {}, []
    for group, rows in training.groupby("group", sort=False):
        names = rules[group] = elect(rows)
        selected.append(rows.assign(selected=rows.variant.eq(rows.year.map(names))))
    return rules, pd.concat(selected, ignore_index=True)


def scenarios(orders, names, original):
    """仅锁定 800 原版的年度规则名，各组仍从自己的候选中取当月篮子。"""
    return dict(
        fixed=orders[names[2020]],
        locked=switching(orders, original),
        **starts(orders, names),
    )


def acceptance(table):
    checks = {}
    for group, rows in table[~table.double].groupby("group"):
        passed = gates(rows)
        checks[group] = dict(**passed, accepted=all(passed.values()))
    return checks


def verify_baseline(label, table, prior):
    """在屏蔽观察期年化之前核验 v3.1。旧版双成本场景以 _double 结尾。"""
    current = table[table.group == BASE].copy()
    if label in ("grid", "stress"):
        verify_legacy(current, prior, {k: k for k in VARIANTS})
        return
    if label == "comparison":
        prior = prior[prior.scenario != "H00300"]
        current = current[
            (current.scenario == "fixed")
            | ((current.scenario == "walk") & (current.window == "later"))
        ].copy()
        current.loc[current.double, "scenario"] += "_double"
    keys = {
        "selection": ["year", "variant"],
        "starts": ["mode", "double", "window"],
        "comparison": ["scenario", "window"],
    }[label]
    expected = prior.set_index(keys).sort_index()
    new = current.set_index(keys).sort_index()[expected.columns]
    if (
        not expected.index.is_unique
        or not expected.index.equals(new.index)
        or not np.allclose(
            expected.astype(float), new.astype(float), atol=1e-9, rtol=0, equal_nan=True
        )
    ):
        raise ValueError(f"v3.1 baseline mismatch: {label}")


def daily_path(result):
    """每个交易日的单股收盘市值峰值，分母为当日含现金的收盘净值。"""
    d = result.daily
    peak = result.holdings.groupby("date").value.max().reindex(d.index, fill_value=0)
    return d.assign(max_stock=peak.astype(float) / d.nav)


def replay(panel, order, scenario, double, hku):
    cash = scenario in ("walk", "locked", "fixed_fresh")
    d = daily_path(account(panel, order, double, hku, cash=cash))
    if scenario == "december":
        # 2019 年末之前无订单，保留首笔信号日的现金作基数。
        return d.loc["2019-12-31":"2025"]
    if scenario == "carry":
        return d.loc[:"2025"]
    return d


def stats(d, start, end):
    return dict(**summary(d, start, end), max_stock=d.loc[str(start) : str(end), "max_stock"].max())


def references(group, scenario):
    pool, scheme = group.split("_")
    yield "benchmark", "H00300", scenario
    if group != BASE:
        yield "baseline", BASE, scenario
    if scheme != "base":
        yield "selection", f"{pool}_base", scenario
    if pool != "800":
        yield "pool", f"800_{scheme}", scenario
    if scheme == "capped":
        yield "weight", f"{pool}_mix", scenario
    if scenario == "walk":
        yield "locked", group, "locked"


def comparisons(paths, scenario, label, double):
    """同起点、同成本配对；walk 与 locked 都在 2020 年初独立建账。"""
    years = WINDOWS[label]
    groups = [g for g, mode in paths if mode == scenario]
    benchmark = window(paths[groups[0], scenario], *years).benchmark
    navs = {"H00300": benchmark}
    metrics = {}
    for group in groups:
        for mode in [scenario, "locked"] if scenario == "walk" else [scenario]:
            d = window(paths[group, mode], *years)
            if not d.benchmark.equals(benchmark):
                raise ValueError("Different account benchmarks")
            navs[group, mode] = d.nav
            days = d.loc[str(years[0]) :]
            metrics[group, mode] = dict(
                avg_exposure=(1 - days.cash / days.nav).mean(),
                turnover=(days.turnover / days.nav).mean() * 252,
                cost=days.cost.sum(),
                cost_bps=days.cost.sum() / d.nav.iloc[0] * 1e4,
            )
    metrics["H00300"] = {}
    for key, nav in navs.items():
        risk = risk_metrics(nav, benchmark)
        metrics[key].update(sharpe=risk["sharpe"], max_dd=risk["max_dd"])

    rows = []
    for group in groups:
        key = group, scenario
        for kind, ref, ref_mode in references(group, scenario):
            target = ref if kind == "benchmark" else (ref, ref_mode)
            a, b = metrics[key], metrics[target]
            rows.append(
                dict(
                    group=group,
                    scenario=scenario,
                    double=double,
                    window=label,
                    kind=kind,
                    reference=ref,
                    ref_scenario=ref_mode,
                    **relative(navs[key], navs[target]),
                    **a,
                    **{"ref_" + k: v for k, v in b.items()},
                    **{k + "_diff": a[k] - v for k, v in b.items()},
                )
            )
    return rows


def candidates(panel, orders, group, out, hku):
    """只将标准成本的连续账户交给 v3.1 生成逐年选型记录。"""
    tables, training, paths = {"grid": [], "stress": []}, [], {}
    for variant, order in orders.items():
        for double, label in ((False, "grid"), (True, "stress")):
            result = account(panel, order, double, hku, cash=False)
            d = paths[variant, double] = daily_path(result)
            d.to_csv(out / f"{label}_{group}_{variant}.csv", index_label="date")
            for name, years in WINDOWS.items():
                tables[label].append(
                    dict(group=group, variant=variant, window=name, **stats(d, *years))
                )
            if not double:
                filled = pd.to_datetime(result.orders.loc[result.orders.status == "filled", "date"])
                training.extend(dict(group=group, **r) for r in history(variant, d, filled))
    return tables, training, paths


def selected_paths(panel, orders, group, rules, locked, fixed, double, out, hku):
    paths, rows, annual = {}, [], []
    suffix = "_double" if double else ""
    for mode, order in scenarios(orders, rules, locked).items():
        if mode == "fixed":
            d = fixed[rules[2020], double]
        else:
            d = replay(panel, order, mode, double, hku)
        paths[group, mode] = d
        d.to_csv(out / f"{group}_{mode}{suffix}_daily.csv", index_label="date")
        info = dict(group=group, scenario=mode, double=double)
        for label in WINDOWS if mode == "fixed" else LATER:
            rows.append(dict(**info, window=label, **stats(d, *WINDOWS[label])))
        for y in range(2017, 2027) if mode == "fixed" else FOLDS:
            names = locked if mode == "locked" else rules
            name = rules[2020] if mode in ("fixed", "fixed_fresh") else names[y]
            annual.append(dict(**info, year=y, variant=name, **stats(d, y, y)))
    return paths, rows, annual


def accounts(panel, orders, out, hku, archive):
    if set(orders) != set(GROUPS) or any(set(v) != set(VARIANTS) for v in orders.values()):
        raise ValueError("Expected exactly 12 groups of ten v3.1 candidates")

    grid, stress, training, fixed = [], [], [], {}
    for group in GROUPS:
        print("ten candidates, both costs", group, flush=True)
        tables, fits, fixed[group] = candidates(panel, orders[group], group, out, hku)
        if group == BASE:
            for label, rows in tables.items():
                verify_baseline(label, pd.DataFrame(rows), pd.read_csv(archive / f"{label}.csv"))
            print("v3.1 grid and stress reproduced", flush=True)
        grid.extend(tables["grid"])
        stress.extend(tables["stress"])
        training.extend(fits)

    rules, selection = elect_groups(pd.DataFrame(training))
    verify_baseline("selection", selection, pd.read_csv(archive / "selection.csv"))
    print("v3.1 annual choices reproduced", rules[BASE], flush=True)
    save(selection, out, "selection")
    save_summary(grid, out, "grid")
    save_summary(stress, out, "stress")

    comparison, yearly, paired = [], [], []
    for double in (False, True):
        paths = {}
        for group in GROUPS:
            print("replay annual rules", group, "double", double, flush=True)
            daily, rows, annual = selected_paths(
                panel,
                orders[group],
                group,
                rules[group],
                rules[BASE],
                fixed[group],
                double,
                out,
                hku,
            )
            paths.update(daily)
            comparison.extend(rows)
            yearly.extend(annual)
        for scenario in ("fixed", "locked", *STARTS):
            for label in ("development", "all", *LATER) if scenario == "fixed" else LATER:
                paired.extend(comparisons(paths, scenario, label, double))

    comparison = pd.DataFrame(comparison)
    modes = comparison[comparison.scenario.isin(STARTS)].rename(columns={"scenario": "mode"})
    for label, table in [("comparison", comparison), ("starts", modes)]:
        verify_baseline(label, table, pd.read_csv(archive / f"{label}.csv"))
        save_summary(table, out, label)
    print("v3.1 walk and alternative starts reproduced", flush=True)
    save_summary(yearly, out, "annual")
    save(paired, out, "relative")
    return rules, acceptance(comparison)
