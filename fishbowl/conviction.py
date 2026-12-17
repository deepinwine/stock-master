"""Monthly ex-post diagnostics for the actual ten-stock shortlist."""

import numpy as np
import pandas as pd

from .models import top_fifth


def diagnostics(x, cutoff, *, methods=None):
    known = (x.realized > x.date) & (x.realized <= cutoff) & np.isfinite(x.target)
    hits = top_fifth(x.loc[known])
    rows = []
    for date, group in x.groupby("date"):
        n = (len(group) + 4) // 5
        if n <= 10:
            raise ValueError("Not enough candidates to split the top fifth")
        for model in ("E", "prob") if methods is None else methods:
            ordered = group.sort_values([model, "code"], ascending=[False, True])
            for band, part in [
                ("ten", ordered[:10]),
                ("fifth", ordered[:n]),
                ("tail", ordered[10:n]),
                ("rest", ordered[n:]),
            ]:
                valid = part.loc[known.loc[part.index]]
                losses = {}
                if methods is not None:
                    losses = dict(
                        downside=(-valid.target).clip(lower=0).mean(),
                        negative=valid.target.lt(0).mean(),
                    )
                rows.append(
                    dict(
                        date=date,
                        model=model,
                        band=band,
                        slots=len(part),
                        labels=len(valid),
                        latest=valid.realized.max(),
                        gross=valid.target.mean(),
                        hit=hits.loc[valid.index].mean(),
                        **losses,
                    )
                )
    return pd.DataFrame(rows)
