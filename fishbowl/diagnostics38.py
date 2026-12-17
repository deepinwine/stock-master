"""按信号月固定名次，按开盘收益兑现日分期。这里只诊断毛收益。"""

import numpy as np
import pandas as pd

from .factors38 import FACTORS, MODELS
from .universe import END
from .v3 import WINDOWS, save


def size_bands(values):
    """只从三个不重叠的历史池取切点，流通市值并列时按代码升序。"""
    cols = ["date", "code", "float_cap"]
    x = pd.concat([values[p][cols] for p in ("300", "500", "1000")], ignore_index=True)
    if x.duplicated(["date", "code"]).any():
        raise ValueError("Overlapping size universes")
    x = x.sort_values(["date", "float_cap", "code"])
    valid = x.float_cap.gt(0) & np.isfinite(x.float_cap)
    groups = x.loc[valid].groupby("date")
    third = groups.cumcount() * 3 // groups.code.transform("size")
    x["band"] = third.map({0: "small", 1: "middle", 2: "large"}).reindex(
        x.index, fill_value="missing"
    )
    return x[["date", "code", "band"]]


def _rank_ic(scores, labels, keys):
    """在有限标签的配对样本上重排双方，常数截面不记为零相关。"""
    ranked = scores.where(labels.notna(), axis=0).groupby(keys).rank()
    actual = labels.groupby(keys).rank()
    u = ranked - ranked.groupby(keys).transform("mean")
    v = actual - actual.groupby(keys).transform("mean")
    cross = u.mul(v, axis=0).groupby(keys).sum()
    norm = (u * u).groupby(keys).sum().mul((v * v).groupby(keys).sum(), axis=0)
    return cross / np.sqrt(norm.where(norm > 0))


def _band(table, name, mask, labels, keys):
    count = mask.groupby(keys).sum()
    returns = labels.where(mask).groupby(keys).agg(["count", "mean"])
    table[name + "_slots"] = count
    table[name + "_labels"] = returns["count"]
    table[name + "_missing"] = count - returns["count"]
    table[name] = returns["mean"]


def diagnostics(x, *, by_size=False):
    x = x.sort_values("code")
    keys = [x.date, x.band] if by_size else [x.date]
    cols = [*MODELS, *("p_" + factor for factor in FACTORS)]
    scores = x[cols]
    positions = scores.groupby(keys).rank(method="first", ascending=False)
    fifth = (x.groupby(keys).code.transform("size") + 4) // 5

    settled = (x.realized > x.date) & (x.realized <= pd.Timestamp(END))
    labels = x.target.where(settled & np.isfinite(x.target))
    stats = labels.groupby(keys).agg(candidates="size", labels="count", equal="mean")
    stats["missing"] = stats.candidates - stats.labels
    stats["realized"] = x.realized.where(settled).groupby(keys).max()
    if not by_size:
        ic = _rank_ic(scores, labels, keys)
        paired = positions[list(MODELS)].le(10).mul(labels.notna(), axis=0)
        stats["paired"] = paired.groupby(keys).sum().eq(10).all(axis=1)

    parts = []
    for col in cols:
        table = stats.copy()
        rank = positions[col]
        table["model"] = col.removeprefix("p_")
        if by_size:
            _band(table, "fifth", rank <= fifth, labels, keys)
            table["fifth_excess"] = (table.fifth - table.equal).where(table.fifth_missing.eq(0))
        else:
            table["rank_ic"] = ic[col]
            _band(table, "ten", rank <= 10, labels, keys)
            _band(table, "tail", (rank > 10) & (rank <= fifth), labels, keys)
            complete = table.ten_labels.eq(10)
            table["ten_excess"] = (table.ten - table.equal).where(complete)
            table["spread"] = (table.ten - table["tail"]).where(complete)
        parts.append(table.reset_index())
    return pd.concat(parts, ignore_index=True)


def periods(monthly):
    """按兑现年分期；三套排序共用前十均完整的月份，另保留各自的有效样本。"""
    by_size = "band" in monthly
    dimensions = ["pool", "model", "window"]
    metrics = {"fifth": "fifth_excess"} if by_size else {"ten": "ten_excess", "spread": "spread"}
    sums = ["candidates", "labels", "missing"]
    if by_size:
        dimensions.append("band")
        sums.extend(["fifth_slots", "fifth_labels", "fifth_missing"])
    else:
        dimensions.append("sample")
        sums.extend(
            ["ten_slots", "ten_labels", "ten_missing", "tail_slots", "tail_labels", "tail_missing"]
        )
        paired = monthly.paired & monthly.model.isin(MODELS)
        monthly = pd.concat(
            [monthly.assign(sample="own"), monthly.loc[paired].assign(sample="paired")]
        )
    year = monthly.realized.dt.year
    data = pd.concat(
        [
            monthly.loc[year.between(a, b)].assign(window=name)
            for name, (a, b) in WINDOWS.items()
            if name != "later"
        ],
        ignore_index=True,
    )
    agg = {name: (name, "sum") for name in sums}
    agg["months"] = ("date", "size")
    if not by_size:
        agg["rank_ic"] = ("rank_ic", "mean")
        agg["ic_months"] = ("rank_ic", "count")
    for prefix, column in metrics.items():
        win = prefix + "_win_rate"
        data[win] = data[column].gt(0).astype(float).where(data[column].notna())
        agg[win] = (win, "mean")
        agg[column] = (column, "mean")
        agg[prefix + "_months"] = (column, "count")
    result = data.groupby(dimensions, as_index=False).agg(**agg)
    result["coverage"] = result.labels / result.candidates
    return result


def diagnose(values, out):
    bands = size_bands(values)
    detailed, stratified = [], []
    for pool, x in values.items():
        detailed.append(diagnostics(x).assign(pool=pool))
        tagged = x.merge(bands, how="left", on=["date", "code"], validate="one_to_one")
        if tagged.band.isna().any():
            raise ValueError("Missing size assignment")
        stratified.append(diagnostics(tagged, by_size=True).assign(pool=pool))
    for rows, detail, summary in [
        (detailed, "diagnostics", "diagnostic_periods"),
        (stratified, "size_diagnostics", "size_periods"),
    ]:
        monthly = pd.concat(rows, ignore_index=True)
        save(monthly, out, detail)
        save(periods(monthly), out, summary)
