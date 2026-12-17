"""Stock Master v3.9：行业名额、个股逆波动和组合控波的 28 组固定账户。"""

import argparse
import json
import subprocess
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .attribution39 import diagnose
from .audit38 import verify_frozen
from .coverage36 import inventory
from .factors38 import score
from .filings import YEARS, load_year
from .forward import GOALS, stress
from .industry39 import build, industries
from .models import ranked
from .observation import SIGNAL, load_panel
from .regime import votes
from .relative39 import comparisons, defensive
from .selection import Config
from .universe import snapshots
from .v3 import FOLDS, WINDOWS, digest, measure, save, simulate, window
from .v31 import index_prices, verify_legacy
from .v32 import ORIGINS
from .v34 import save_summary
from .v37 import gates
from .v38 import august, observation, rolling

BASE = {
    f"{rule}_{path}": f"{old}_{path}"
    for rule, old in (
        ("300_E", "300_E"),
        ("800_E", "800_E"),
        ("300_four_free_equal", "300_four"),
        ("300_blend_free_equal", "300_blend"),
    )
    for path in ("attack", "switch")
}


def verify_cash(table, prior):
    metrics = ["return", *GOALS, "avg_exposure", "turnover", "avg_stocks"]
    keys = ["variant", "double"]
    current = table[table.variant.isin(BASE)].copy()
    current["variant"] = current.variant.map(BASE)
    a = current.set_index(keys).sort_index()[metrics]
    b = prior[prior.variant.isin(BASE.values())].set_index(keys).sort_index()[metrics]
    expected = pd.MultiIndex.from_product([sorted(BASE.values()), [False, True]])
    if (
        not a.index.equals(expected)
        or not a.index.equals(b.index)
        or not np.allclose(a, b, atol=1e-9, rtol=0)
    ):
        raise ValueError("v3.8 cash baseline mismatch")


def sector_history(folder, dates, codes):
    """按 universe.snapshots 同样的可得日规则覆盖已经离开成分池的旧仓。"""
    import duckdb

    with duckdb.connect(
        str(folder / "market.duckdb"),
        read_only=True,
        config={"enable_external_access": False, "threads": 3},
    ) as db:
        mapping = pd.DataFrame(
            dict(
                code=codes,
                security_id=[
                    ("CN:SSE:" if c.startswith("SH") else "CN:SZSE:") + c[2:] for c in codes
                ],
            )
        )
        db.register("requested", mapping)
        x = db.sql("""SELECT code, snap_date AS date, industry FROM industry
                    JOIN requested USING(security_id) ORDER BY 2""").df()
    x["industry"] = x.industry.str.split("-").str[0].replace("", np.nan)
    sectors = x.pivot(index="date", columns="code", values="industry")
    sectors.index = sectors.index.as_unit("ns")
    return sectors.ffill().reindex(dates, method="ffill").reindex(columns=codes).fillna("未知")


def actual(result, sectors):
    """次交易日实际持仓按信号日行业聚合，分母是含现金的账户净值。"""
    days = result.daily.index
    signals = result.plans.loc[result.plans.date < days[-1], "date"]
    dates = days[days.get_indexer(signals) + 1]
    selected = result.holdings[result.holdings.date.isin(dates)]
    held = dict(tuple(selected.groupby("date")[["code", "value"]]))
    rows = []
    for signal, date in zip(signals, dates, strict=True):
        weights = defaultdict(float)
        stocks = []
        if date in held:
            shares = held[date].set_index("code").value / result.daily.at[date, "nav"]
            labels = industries(sectors.loc[signal].reindex(shares.index))
            for label, weight in zip(labels, shares, strict=True):
                weights[label] += weight
                stocks.append(weight)
        rows.append(
            dict(
                signal=signal,
                date=date,
                stocks=len(stocks),
                industries=len(weights),
                max_stock=max(stocks, default=0),
                max_industry=max(weights.values(), default=0),
                hhi=sum(w**2 for w in weights.values()),
                exposure=sum(stocks),
            )
        )
    return rows


def account(panel, order, double, hku, *, cash):
    """分别重放连续与独立账户，以实际成交价反算税费和滑点。"""
    dates = dict(start="2020-01-01", end="2025-12-31") if cash else {}
    result = simulate(panel, order, double=double, hku=hku, **dates)
    d = result.daily
    if cash and not d.loc["2020-01", "cash"].eq(Config().cash).all():
        raise ValueError("Invalid cash start")
    symbols = panel.symbols or list(panel.bars.open.unstack().columns)
    opening = pd.DataFrame(
        panel.quotes["open"], index=panel.benchmark.index, columns=symbols, copy=False
    )
    cfg = stress(Config()) if double else Config()
    trades = []
    for f in result.orders[result.orders.status == "filled"].itertuples():
        price = opening.at[f.date, f.code]
        if not np.isfinite(price) or price <= 0:
            raise ValueError("Missing opening price")
        gross = round(np.float64(f.price) * f.quantity, 2)
        sell = f.side == "sell"
        stamp = round(gross * cfg.stamp, 2) if sell else 0
        slip = (price * f.quantity - gross) * (1 if sell else -1)
        trades.append((f.date, 1, f.fees, stamp, slip))
    costs = pd.DataFrame(trades, columns=["date", "fills", "fees", "stamp", "slip"])
    costs = costs.groupby("date").sum().reindex(d.index, fill_value=0)
    costs["commission"] = costs.fees - costs.stamp
    costs["cost"] = costs.fees + costs.slip
    result.daily = d.join(costs)
    return result


def summary(d, start, end):
    part = window(d, start, end)
    costs = part.loc[str(start) :, ["fills", "fees", "stamp", "commission", "slip", "cost"]].sum()
    return dict(**measure(d, start, end), **costs, cost_bps=costs.cost / part.nav.iloc[0] * 1e4)


def accounts(panel, orders, state, sectors, out, hku, archive):
    cash, annual, relative, realized, defense = [], [], [], [], []
    for double, label in [(False, "grid"), (True, "stress")]:
        history, independent, rows = {}, {}, []
        for name, order in orders.items():
            result = account(panel, order, double, hku, cash=False)
            d = history[name] = result.daily
            d.to_csv(out / f"{label}_{name}.csv", index_label="date")
            info = dict(variant=name, double=double)
            realized.extend(dict(**info, window="history", **r) for r in actual(result, sectors))
            for w, years in WINDOWS.items():
                rows.append(dict(variant=name, window=w, **summary(d, *years)))

            result = account(panel, order, double, hku, cash=True)
            d = independent[name] = result.daily
            suffix = "_double" if double else ""
            d.to_csv(out / f"{name}{suffix}_daily.csv", index_label="date")
            realized.extend(dict(**info, window="cash", **r) for r in actual(result, sectors))
            cash.append(dict(**info, **summary(d, 2020, 2025)))
            if not double:
                annual.extend(dict(variant=name, year=y, **summary(d, y, y)) for y in FOLDS)
            print(label, "history and cash", name, flush=True)

        table = pd.DataFrame(rows)
        verify_legacy(table, pd.read_csv(archive / f"{label}.csv"), BASE)
        save_summary(table, out, label)
        if not double:
            grid = table
        print("v3.8 reproduced", label, len(BASE), flush=True)
        for w in ("development", "validation", "test", "all"):
            relative.extend(comparisons(history, w, double))
        relative.extend(comparisons(independent, "cash", double))
        defense.extend(defensive(independent, orders, state, double))

    cash = pd.DataFrame(cash)
    verify_cash(cash, pd.read_csv(archive / "comparison.csv"))
    print("v3.8 reproduced cash, both costs", flush=True)
    save(cash, out, "comparison")
    save(annual, out, "annual")
    save(relative, out, "relative")
    save(realized, out, "actual")
    save(defense, out, "defense")
    return gates(grid, cash[~cash.double])


def prepare(frame, reports, out):
    values, fits, coverage = {}, [], []
    for pool in ("300", "800"):
        print("ranking", pool, flush=True)
        candidates, logs = ranked(frame, pool)
        if not np.isfinite(candidates.E).all():
            raise ValueError(f"Missing E scores in {pool}")
        values[pool], stats = score(candidates, reports)
        coverage.append(stats.assign(pool=pool, model="four"))
        fits.extend(dict(pool=pool, model="E", **row) for row in logs)
    save(pd.concat(coverage, ignore_index=True), out, "coverage")
    save(fits, out, "fits")
    print("ranking 1800 defense", flush=True)
    defense, logs = ranked(frame, "1800")
    save([dict(pool="1800", model="F", **r) for r in logs], out, "defense_fits")
    return values, defense


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v39"))
    parser.add_argument("--archive", type=Path, default=Path("docs/v38"))
    parser.add_argument("--hku", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a fresh output directory")
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    print("checking frozen inputs", rev, flush=True)
    audit = inventory(args.data, args.weights, args.reports, None)
    verify_frozen("inventory", audit, json.loads((args.archive / "inventory.json").read_bytes()))
    (out / "inventory.json").write_text(json.dumps(audit, indent=2) + "\n")
    hku = None
    if args.hku:
        import hikyuu as hku

    frame, panel, history = snapshots(args.data, args.weights, with_returns=True)
    calendar = panel.benchmark.index
    dates = calendar[~calendar.to_period("M").duplicated(keep="last")]
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete research calendar")
    state = votes(index_prices(args.data), dates)
    reports = pd.concat([load_year(args.reports, y) for y in YEARS], ignore_index=True)
    values, defense = prepare(frame, reports, out)
    print("building monthly signals", flush=True)
    orders = build(values, defense, state, history, out)
    if len(orders) != 28:
        raise ValueError("Expected 28 variants")
    print("gross diagnostic periods", flush=True)
    diagnose(values, orders, out)
    print("history and independent cash accounts", flush=True)
    sectors = sector_history(args.data, dates, panel.symbols)
    checks = accounts(panel, orders, state, sectors, out, hku, args.archive)
    print("2026 independent observations", flush=True)
    observation(panel, orders, out, hku)
    codes = {c for order in orders.values() for c in order[SIGNAL].codes}
    august_meta = august(load_panel(args.data, codes), orders, out, hku)
    print("rolling origins", len(ORIGINS) * len(orders), flush=True)
    rolling(panel, orders, out, hku)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    meta = dict(
        commit=rev,
        inputs=audit["inputs"],
        archive={k: digest(args.archive / k) for k in ("grid.csv", "stress.csv", "comparison.csv")},
        versions={k: version(k) for k in packages},
        policies=len(orders),
        starts_per_policy=len(ORIGINS),
        origins=len(ORIGINS) * len(orders),
        goals=GOALS,
        checks=checks,
        august=august_meta,
        blind_test=audit["blind_test"],
        rows=len(frame),
        symbols=frame.code.nunique(),
        sessions=len(calendar),
        months=len(state),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
