"""Command-line interface for research runs. All output paths are local."""

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .alternatives import alternatives
from .capital import INDICES, read_indices
from .data import build, from_csv, snapshot
from .engine import allocation, run
from .experiment import ALTERNATE, FOCUS, grid, research
from .forward import forward, grid22
from .optimize import candidates, optimize
from .performance import BLOCK, REPLICATES, SEED
from .report import audit, save_result, study, variants
from .selection import MODES_ALT, Config, select


def demo():
    rng = np.random.default_rng(618)
    cal = pd.bdate_range("2022-01-03", periods=520)
    idx = 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.009, len(cal))))
    stocks = {}
    for i in range(40):
        c = 20 * np.exp(np.cumsum(rng.normal(0.0008, 0.018, len(cal))))
        prev = np.r_[c[0], c[:-1]]
        v = rng.lognormal(13, 0.5, len(cal))
        stocks[f"XY{i:06}"] = pd.DataFrame(
            dict(
                open=prev,
                close=c,
                preclose=prev,
                high=np.maximum(c, prev) * 1.005,
                low=np.minimum(c, prev) * 0.995,
                volume=v,
                amount=v * c,
                turn=v / 1e6,
                st=False,
                trading=True,
                industry=f"G{i % 6}",
            ),
            index=cal,
        )
    return (
        pd.DataFrame({"index": idx, "benchmark": idx}, index=cal),
        stocks,
        {d: set(stocks) for d in cal},
    )


def scan(panel, date, cfg):
    if date not in panel.frames or panel.limits[date] is None:
        raise ValueError("Insufficient history, membership or market coverage")
    cap, weight = allocation(panel, date, cfg)
    frame = panel.frames[date].sort_values(cfg.rank_field, ascending=False, kind="stable").copy()
    picks = select(frame, [], cap, cfg)
    frame["candidate"] = frame.index.map(picks).fillna("")
    frame["rank"] = range(1, len(frame) + 1)
    frame["date"] = date
    frame["cap"] = cap
    if cfg.allocation != "legacy":
        frame["target_weight"] = weight * frame.index.isin(picks)
    return frame


def provenance(args, members, config):
    dates = sorted(members)
    digest = hashlib.sha256()
    for day in dates:
        digest.update((str(day.date()) + " " + ",".join(sorted(members[day])) + "\n").encode())
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    return dict(
        command=args.command,
        source=args.source,
        git=git,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        hikyuu=version("hikyuu") if args.hku else None,
        fallback=args.fallback,
        membership_sha256=digest.hexdigest(),
        sessions=len(dates),
        first=str(dates[0].date()),
        last=str(dates[-1].date()),
        symbols=len(set().union(*members.values())),
        config=asdict(config),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stock Master research: backtest, daily ranking or fixed experiments"
    )
    choices = variants() | grid() | candidates() | grid22() | alternatives()
    parser.add_argument(
        "command",
        choices=["backtest", "scan", "study", "research", "optimize", "forward", "compare"],
    )
    parser.add_argument("--source", choices=["demo", "snapshot", "csv"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--bonds", type=Path, help="Directory containing H11001.json and H11015.json"
    )
    parser.add_argument("--locked", type=Path, help="Reuse a forward manifest without fitting")
    parser.add_argument(
        "--fallback", action="store_true", help="Supplement absent weekly snapshots from Qlib"
    )
    parser.add_argument(
        "--hku", action="store_true", help="Use Hikyuu MA and verify TradeManager fills"
    )
    parser.add_argument("--date", help="Scan session YYYY-MM-DD")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--variant", choices=choices, default="full")
    parser.add_argument("--config", type=Path, help="JSON overrides for a single run")
    args = parser.parse_args(argv)
    if args.fallback and args.source != "snapshot":
        parser.error("--fallback requires --source snapshot")
    if args.locked and args.command not in ("forward", "compare"):
        parser.error("--locked is only available for forward or compare")
    if args.command in ("forward", "compare") and args.source == "demo":
        parser.error("forward and compare require full calendar coverage")
    if args.command in ("study", "research", "optimize", "forward", "compare") and (
        args.config or args.variant != "full" or args.start or args.end
    ):
        parser.error(
            "study, research, optimize, forward and compare use fixed variants and windows"
        )
    if args.date and args.command != "scan" or args.command == "scan" and (args.start or args.end):
        parser.error("Use --date with scan, --start and --end with backtest")
    cfg = choices[FOCUS if args.command == "research" else args.variant]
    if args.config:
        cfg = Config(**(asdict(cfg) | json.loads(args.config.read_text())))
    hku = None
    if args.hku:
        import hikyuu as hku
    if args.source == "snapshot":
        idx, stocks, members = snapshot(args.data, args.fallback)
    elif args.source == "csv":
        idx, stocks, members = from_csv(args.data)
    else:
        idx, stocks, members = demo()
    date = pd.Timestamp(args.date or idx.index[-1]) if args.command == "scan" else None
    alternative = args.command == "compare" or cfg.mode in MODES_ALT
    panel = build(idx, stocks, members, hku, scan_on=date, alternative=alternative)
    out = args.out or Path("outputs") / args.source / args.command
    out.mkdir(parents=True, exist_ok=True)
    manifest = provenance(args, members, cfg)
    indices = None
    if args.command in ("forward", "compare") or (
        cfg.reserve != "cash" and args.command == "backtest"
    ):
        bonds = args.bonds or args.data
        indices = read_indices(bonds, idx.index)
        manifest["index_sha256"] = {
            k: hashlib.sha256((bonds / f"{k}.json").read_bytes()).hexdigest()
            for k in INDICES.values()
        }
    if args.command == "scan":
        s = scan(panel, date, cfg)
        s.to_csv(out / "scan.csv", index_label="code")
        print(s[["date", "state", cfg.rank_field, "rank", "candidate"]].head(15))
        manifest["date"] = str(date.date())
    elif args.command in ("forward", "compare"):
        summary = forward(panel, indices, out, hku, locked=args.locked, alternative=alternative)
        manifest.update(
            **summary,
            config=asdict(choices[summary["focus"]]),
            bootstrap=dict(block=BLOCK, replicates=REPLICATES, seed=SEED),
        )
        print(summary)
    elif args.command == "optimize":
        summary = optimize(panel, out, hku, synthetic=args.source == "demo")
        manifest.update(
            **summary,
            config=asdict(choices[summary["focus"]]),
            bootstrap=dict(block=BLOCK, replicates=REPLICATES, seed=SEED),
        )
        print(summary)
    elif args.command == "research":
        comparison = research(panel, out, hku)
        manifest.update(
            focus=FOCUS,
            alternate=ALTERNATE,
            research_rules={
                "rank_field": cfg.rank_field,
                "absolute_score_thresholds": False,
                "effective_band": cfg.rebalance_band,
                "risk_free": 0,
                "annual_days": 252,
            },
            bootstrap=dict(block=BLOCK, replicates=REPLICATES, seed=SEED),
        )
        print(
            comparison.query("window=='all'")[
                ["variant", "return", "cagr", "sharpe", "max_dd", "turnover", "avg_days"]
            ].to_string(index=False)
        )
    elif args.command == "study":
        comparison = study(panel, out, hku)
        print(comparison.query("variant in ['full','H00300']").to_string(index=False))
    else:
        r = run(panel, cfg, args.start, args.end, hku, indices=indices)
        audit(r)
        save_result(r, out, extended=cfg.research)
        manifest.update(start=str(r.daily.index[0].date()), end=str(r.daily.index[-1].date()))
        print((out / "metrics.csv").read_text())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
