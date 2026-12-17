"""Paired comparisons on the original account at every original entry signal."""

import pandas as pd

from .counterfactual import _metrics, _same_prefix
from .forward import stress
from .selection import Config
from .v3 import simulate


def episodes(ref, trial):
    days = sorted(ref)
    if set(ref) != set(trial):
        raise ValueError("Unaligned opportunities")
    result = []
    for i, s in enumerate(days[1:], 1):
        if ref[days[i - 1]] != "defense" or ref[s] != "attack":
            continue
        j = next((k for k in range(i + 1, len(days)) if ref[days[k]] == "defense"), len(days))
        delay = next((k - i for k in range(i, j) if trial[days[k]] != "defense"), None)
        result.append(
            dict(
                signal=s,
                month=days[i + 1] if i + 1 < len(days) else None,
                end=days[j] if j < len(days) else None,
                delay=delay,
                skipped=delay is None if j < len(days) else None,
                initial_stage=trial[s],
            )
        )
    return result


def common(panel, sides, ref, routes, original, *, hku=None, double=False):
    """From an identical switch account, change targets through the first weak close."""
    symbols = panel.symbols or list(panel.bars["open"].unstack().columns)
    opening = pd.DataFrame(
        panel.quotes["open"], index=panel.benchmark.index, columns=symbols, copy=False
    )
    cfg = stress(Config()) if double else Config()
    days = sorted(ref)
    if not pd.DatetimeIndex(days).isin(original.daily.index).all():
        raise ValueError("Incomplete opportunity window")
    original_plan = {d: sides[ref[d]][d] for d in days}
    rows = []
    cache = {}
    for name, trial in routes.items():
        for event in episodes(ref, trial):
            s = event["signal"]
            stop = event["end"] or event["month"]
            info = dict(variant=name, double=double, **event)
            if stop is None:
                for window in ("month", "episode"):
                    rows.append(dict(**info, window=window, complete=False))
                continue
            span = [d for d in days if s <= d < stop]

            def branch(stages, span=span, s=s, stop=stop):
                key = (s, stop, tuple(stages))
                if key not in cache:
                    changes = {d: sides[k][d] for d, k in zip(span, stages, strict=True)}
                    other = simulate(
                        panel,
                        {**original_plan, **changes},
                        start=original.daily.index[0],
                        end=stop,
                        hku=hku,
                        double=double,
                    )
                    _same_prefix(original, other, s)
                    cache[key] = other
                return cache[key]

            defense = branch(["defense"] * len(span))
            candidate = branch([trial[d] for d in span])
            for window, end in [("month", event["month"]), ("episode", event["end"])]:
                if end is None:
                    rows.append(dict(**info, window=window, complete=False))
                    continue
                row = dict(
                    **info,
                    window=window,
                    complete=True,
                    through=end,
                    initial_nav=original.daily.at[s, "nav"],
                )
                for prefix, r in [
                    ("immediate", original),
                    ("defense", defense),
                    ("candidate", candidate),
                ]:
                    metrics = _metrics(opening, r, s, end, cfg)
                    row.update({prefix + "_" + k: v for k, v in metrics.items()})
                if window == "month":
                    wrong = row["immediate_return"] < row["defense_return"]
                row.update(
                    wrong=wrong,
                    gain_pnl=row["candidate_pnl"] - row["immediate_pnl"],
                    gain_return=row["candidate_return"] - row["immediate_return"],
                )
                rows.append(row)
    return rows
