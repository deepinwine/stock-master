"""v2.2: five-year trailing fits, then one continuous forward account."""

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from .alternatives import alternatives
from .engine import run
from .optimize import underwater
from .performance import bootstrap_sharpe, risk_metrics
from .report import audit, periods, save_result, summarize
from .selection import Config

BASE = "quality_vol8_open_cash"
GOALS = dict(cagr=0.20, sharpe=0.8, max_dd=-0.15)


def grid22():
    return {
        "_".join((mode, size, guard, asset)): Config(
            mode=mode,
            retention="wide",
            cadence="biweekly",
            allocation=size,
            guard=guard == "brake",
            reserve=asset,
        )
        for mode, size, guard, asset in product(
            ("quality", "efficient"),
            ("vol8", "vol12", "trend", "full10"),
            ("open", "brake"),
            ("cash", "short", "total"),
        )
    }


def meets(row):
    return all(np.isfinite(row[k]) and row[k] >= v for k, v in GOALS.items())


def choose(rows):
    usable = rows.loc[(rows.trades > 0) & np.isfinite(rows[list(GOALS)]).all(axis=1)]
    safe = usable[usable.max_dd >= GOALS["max_dd"]]
    for tier, group, keys in (
        ("risk", safe[safe.sharpe >= GOALS["sharpe"]], ["cagr", "sharpe", "max_dd"]),
        ("sharpe_fallback", safe, ["sharpe", "cagr", "max_dd"]),
        ("drawdown_fallback", usable, ["max_dd", "sharpe", "cagr"]),
    ):
        if not group.empty:
            winner = group.sort_values(keys + ["variant"], ascending=[False] * 3 + [True]).iloc[0]
            return winner.variant, tier
    raise ValueError("No tradable candidates")


def folds():
    return {y: (f"{y - 5}-01-01", f"{y - 1}-12-31") for y in range(2019, 2026)}


def ratios(nav, benchmark, short):
    stats = risk_metrics(nav, benchmark)
    excess = (nav.pct_change(fill_method=None) - short.pct_change(fill_method=None)).iloc[1:]
    m = excess.std()
    stats.update(
        vs_short=excess.mean() / m * np.sqrt(252) if m > 1e-14 else np.nan,
        meets=meets(stats),
        **underwater(nav),
    )
    return stats


def stress(cfg):
    return replace(
        cfg, **{k: 2 * getattr(cfg, k) for k in ("slip", "min_fee", "commission", "stamp")}
    )


def _evaluate(panel, indices, dates, cfg, *, yearly=None, detail=None, hku=None, costs=1):
    r = run(
        panel, cfg, *dates, hku=hku if detail else None, indices=indices, yearly=yearly, costs=costs
    )
    audit(r)
    d = r.daily
    if detail:
        save_result(r, detail, extended=True)
    row = summarize(r)
    row.update(ratios(d.nav, d.benchmark, indices.short.loc[d.index]))
    pnl = d["bond_pnl"].sum() if "bond_pnl" in d else 0
    return dict(
        **row,
        final_nav=d.nav.iloc[-1],
        reserve_pnl=pnl,
        equity_pnl=d.nav.iloc[-1] - cfg.cash - pnl,
        reserve_weight=(d.get("reserve", 0) / d.nav).mean(),
        cash_weight=(d.cash / d.nav).mean(),
        reserve_cost=d["bond_fees"].sum() if "bond_fees" in d else 0,
        reserve_turnover=(d.get("bond_turnover", 0) / d.nav).mean() * 252,
        braked_days=int((d.multiplier < 1).sum()) if "multiplier" in d else 0,
    ), d.nav


def _fit(panel, indices, dates, label, grid):
    data = []
    for name, cfg in grid.items():
        info, _ = _evaluate(panel, indices, dates, cfg)
        data.append(dict(fit=label, start=dates[0], end=dates[1], variant=name, **info))
    table = pd.DataFrame(data)
    name, tier = choose(table)
    table["selected"] = table.variant == name
    table["tier"] = tier
    print("fit", label, name, tier, flush=True)
    return name, table


def _save(table, folder, filename):
    table.to_csv(folder / filename, index=False, float_format="%.10f")


def _passive(b, indices):
    total = indices.total.loc[b.index]
    return {
        "H00300": b,
        "H11001": total,
        "H11015": indices.short.loc[b.index],
        "passive_40_60": 0.4 * b / b.iloc[0] + 0.6 * total / total.iloc[0],
    }


def _selection(panel, indices, folder, grid, locked):
    if locked:
        saved = json.loads(locked.read_text())
        elected = saved["focus"]
        names = {int(k): v for k, v in saved["annual_rules"].items()}
        if (
            set(names) != set(folds())
            or elected not in grid
            or any(n not in grid for n in names.values())
        ):
            raise ValueError("Invalid frozen policy manifest")
        return elected, names
    elected, dev = _fit(panel, indices, periods()["development"], "development", grid)
    _save(dev, folder, "development.csv")
    tables = []
    names = {}
    for year, dates in folds().items():
        names[year], table = _fit(panel, indices, dates, year, grid)
        tables.append(table)
    _save(pd.concat(tables), folder, "training.csv")
    return elected, names


def _annual(nav, bench, indices, yearly):
    rows = []
    for year, name in yearly.items():
        first = nav.index.get_loc(nav.loc[str(year)].index[0])
        x = nav.iloc[max(first - 1, 0) :].loc[: str(year)]
        rows.append(
            dict(
                year=year,
                variant=name,
                start=x.index[0],
                end=x.index[-1],
                **ratios(x, bench.loc[x.index], indices.short.loc[x.index]),
            )
        )
    return pd.DataFrame(rows)


def forward(panel, indices, folder, hku=None, *, locked=None, alternative=False):
    cal = panel.benchmark.index
    if (
        cal[0] > pd.Timestamp("2010-01-04")
        or cal[-1] < pd.Timestamp("2026-09-24")
        or any(len(cal[cal.year == y]) < 220 for y in range(2010, 2026))
    ):
        raise ValueError("Insufficient coverage for fixed forward windows")
    folder.mkdir(parents=True, exist_ok=True)
    grid = alternatives() if alternative else grid22()
    focus, names = _selection(panel, indices, folder, grid, locked)
    cfg = grid[focus]
    yearly = {y: grid[name] for y, name in names.items()}
    windows = {**periods(), "walk": ("2019-01-01", "2025-12-31")}
    comparisons = []
    gates = {}
    contrasts = []
    for label, dates in windows.items():
        b = panel.benchmark.loc[slice(*dates)]
        paths = _passive(b, indices)
        stats = {n: ratios(nav, b, indices.short.loc[b.index]) for n, nav in paths.items()}
        walk = label == "walk"
        selected = yearly[2019] if walk else cfg
        for key, rule, path in (
            ("v21", grid22()[BASE], None),
            ("v22", selected, yearly if walk else None),
            (
                "no_bonds",
                replace(selected, reserve="cash"),
                {y: replace(c, reserve="cash") for y, c in yearly.items()} if walk else None,
            ),
            (
                "no_guard",
                replace(selected, guard=False),
                {y: replace(c, guard=False) for y, c in yearly.items()} if walk else None,
            ),
            (
                "double_cost",
                stress(selected),
                {y: stress(c) for y, c in yearly.items()} if walk else None,
            ),
        ):
            detail = (
                folder / label / key if label in ("all", "walk") and key in ("v21", "v22") else None
            )
            stats[key], paths[key] = _evaluate(
                panel,
                indices,
                dates,
                rule,
                yearly=path,
                detail=detail,
                hku=hku,
                costs=2 if key == "double_cost" else 1,
            )
        if walk:
            for key in ("v21", "v22"):
                labels = names if key == "v22" else dict.fromkeys(names, BASE)
                _save(_annual(paths[key], b, indices, labels), folder, f"{key}-annual.csv")
        if label in ("validation", "test", "walk", "all"):
            gates[label] = bool(stats["v22"]["meets"])
        if label in ("all", "walk"):
            draws = bootstrap_sharpe(pd.DataFrame(paths).pct_change(fill_method=None).iloc[1:])
            for key in paths:
                if key == "v22":
                    continue
                diff = draws.v22 - draws[key]
                contrasts.append(
                    dict(
                        window=label,
                        base=key,
                        delta=stats["v22"]["sharpe"] - stats[key]["sharpe"],
                        lower=diff.quantile(0.025),
                        upper=diff.quantile(0.975),
                        draws=diff.count(),
                    )
                )
        comparisons.extend(
            dict(window=label, variant=n, start=b.index[0], end=b.index[-1], sessions=len(b), **v)
            for n, v in stats.items()
        )
        print("verified", label, flush=True)
    _save(pd.DataFrame(comparisons), folder, "comparison.csv")
    _save(pd.DataFrame(contrasts), folder, "effects.csv")
    if not locked:
        # Retrospective diagnostics only; these cannot enter the election above.
        envelope = []
        for key, rule in grid.items():
            row, _ = _evaluate(panel, indices, windows["all"], rule)
            envelope.append(dict(variant=key, **row))
        _save(pd.DataFrame(envelope), folder, "envelope.csv")
    return dict(
        focus=focus,
        annual_rules=names,
        gates=gates,
        goals=GOALS,
        accepted=all(gates.values()),
        locked=bool(locked),
    )
