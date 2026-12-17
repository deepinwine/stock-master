"""Stock Master v4.0：扩池、进攻因子和年度重选的分组账户。"""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .accounts40 import BASE, accounts
from .audit38 import verify_frozen
from .coverage36 import inventory
from .factors40 import prepare
from .filings import YEARS, load_year
from .forward import GOALS
from .observation import SIGNAL, load_panel
from .quarters40 import load
from .regime import votes
from .universe import snapshots
from .v3 import digest, save, switching
from .v31 import index_prices
from .v32 import ORIGINS
from .v38 import august, observation, rolling


def quarter_digest(folder):
    pages = sorted(folder.glob("*.json"))
    text = "".join(f"{page.name}:{digest(page)}\n" for page in pages)
    return hashlib.sha256(text.encode()).hexdigest()


def followup(panel, later, orders, rules, out, hku):
    fixed = {g: plans[rules[g][2020]] for g, plans in orders.items()}
    walk = {g: switching(plans, rules[g]) for g, plans in orders.items()}
    print("2026 independent observations", flush=True)
    observation(panel, fixed, out, hku)
    meta = august(later, fixed, out, hku)
    print("rolling cash starts", len(walk) * len(ORIGINS), flush=True)
    rolling(panel, walk, out, hku)
    for name in ("observation", "august", "origins"):
        table = pd.read_csv(out / f"{name}.csv").rename(columns={"variant": "group"})
        table["variant"] = (
            "walk" if name == "origins" else table.group.map({g: r[2020] for g, r in rules.items()})
        )
        save(table, out, name)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--reports", type=Path, default=Path("data/annual"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--quarters", type=Path, default=Path("data/quarters40"))
    parser.add_argument("--archive", type=Path, default=Path("docs/v31"))
    parser.add_argument("--inventory", type=Path, default=Path("docs/v39/inventory.json"))
    parser.add_argument("--audit", type=Path, default=Path("docs/v40/audit40.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v40"))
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
    verify_frozen("inventory", audit, json.loads(args.inventory.read_bytes()))
    quarterly = quarter_digest(args.quarters)
    verify_frozen("quarters", quarterly, json.loads(args.audit.read_bytes())["quarters"]["sha256"])
    (out / "inventory.json").write_text(json.dumps(audit, indent=2) + "\n")
    quarters = load(args.quarters)
    reports = pd.concat([load_year(args.reports, y) for y in YEARS], ignore_index=True)
    print("loaded quarterly and annual reports", len(quarters), len(reports), flush=True)
    hku = None
    if args.hku:
        import hikyuu as hku

    frame, panel, history = snapshots(args.data, args.weights, with_returns=True)
    calendar = panel.benchmark.index
    dates = calendar[~calendar.to_period("M").duplicated(keep="last")]
    if not dates.to_period("M").equals(pd.period_range("2017-01", "2026-07", freq="M")):
        raise ValueError("Incomplete research calendar")
    state = votes(index_prices(args.data), dates)
    state.rename("votes").to_csv(out / "signals.csv", index_label="signal")
    print("ranking 800 and 1800, building signals", flush=True)
    orders = prepare(frame, reports, quarters, state, history, out)
    rules, checks = accounts(panel, orders, out, hku, args.archive)

    codes = {c for g, plans in orders.items() for c in plans[rules[g][2020]][SIGNAL].codes}
    # 如七月末全部为空仓，仅用共同防御名单取得八月交易日历，不改变空篮子。
    if not codes:
        codes = set(orders[BASE]["defense"][SIGNAL].codes)
    later = load_panel(args.data, codes)
    august_meta = followup(panel, later, orders, rules, out, hku)
    packages = ["numpy", "pandas", "lightgbm", "duckdb"] + (["hikyuu"] if hku else [])
    files = ["grid.csv", "stress.csv", "selection.csv", "comparison.csv", "starts.csv"]
    meta = dict(
        commit=rev,
        inputs=dict(audit["inputs"], quarters=quarterly),
        archive={k: digest(args.archive / k) for k in files},
        versions={k: version(k) for k in packages},
        groups=len(orders),
        policies=sum(map(len, orders.values())),
        starts_per_group=len(ORIGINS),
        origins=len(ORIGINS) * len(orders),
        quarterly_rows=len(quarters),
        goals=GOALS,
        rules=rules,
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
