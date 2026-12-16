"""Independent cross-sectional stock ranking; no trend entry or MA exit."""

from itertools import product

import pandas as pd

from .selection import MODES_ALT, Config


def alternatives():
    return {
        f"{mode}_{size}_{overlay}": Config(
            mode=mode,
            allocation=size,
            cadence="biweekly",
            retention="wide",
            guard=overlay == "managed",
            reserve="total" if overlay == "managed" else "cash",
        )
        for mode, size, overlay in product(
            MODES_ALT, ("vol8", "vol12", "full10"), ("cash", "managed")
        )
    }


def inputs(a, index):
    if "turn" not in a:
        raise ValueError("Alternative methods require historical turn")
    x = a.loc[a.trading & (a.volume > 0)]
    r = x.close / x.preclose - 1
    c = (1 + r).cumprod()
    m = index.pct_change(fill_method=None).reindex(x.index)
    return pd.DataFrame(
        dict(
            beta=r.rolling(60).cov(m) / m.rolling(60).var().where(lambda v: v > 1e-14),
            sd20=r.rolling(20).std(),
            turn20=x.turn.where(x.turn >= 0).rolling(20).mean(),
            ret5=c.pct_change(5, fill_method=None),
            high52=c / c.rolling(252).max(),
        )
    )


def ranks(frame):
    x = frame.copy()
    industry = x.industry.where(x.industry.ne(""))
    x["sector60"] = x.ret60.groupby([x.index.get_level_values("date"), industry]).transform(
        "median"
    )
    q = (
        x[["turn20", "sd20", "beta", "ret20", "sector60", "ret5"]]
        .groupby(level="date")
        .rank(pct=True)
    )
    x["defensive"] = 1 - (q.turn20 + q.sd20 + q.beta) / 3
    x["reversal"] = 1 - (q.turn20 + q.sd20 + q.ret20) / 3
    x["sector"] = (q.sector60 + 2 - q.ret5 - q.turn20) / 3
    return x
