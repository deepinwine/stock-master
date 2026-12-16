import pandas as pd
import pytest
from test_engine import sample

from fishbowl.engine import Basket, Panel
from fishbowl.v31 import verify_legacy
from fishbowl.v32 import BASELINES, ORIGINS, fresh


def test_v31_includes_original_switch():
    original = pd.read_csv("docs/v31/grid.csv")
    table = original[original.variant.isin(["attack", "defense", "switch"])].copy()
    verify_legacy(table, original, BASELINES)
    table.loc[table.variant == "switch", "max_dd"] -= 0.0001
    with pytest.raises(ValueError, match="switch"):
        verify_legacy(table, original, BASELINES)


def test_fresh_account_observes_first_month_then_runs_exactly_36_months():
    assert len(ORIGINS) == 37
    assert str(ORIGINS[0]) == "2020-01" and str(ORIGINS[-1] + 35) == "2025-12"
    p, d, c = sample()
    days = pd.bdate_range("2019-12-01", "2026-01-31")
    bars = p.bars.loc[d[0]].reindex([c[0]] * len(days))
    bars.index = pd.MultiIndex.from_product([days, c[:1]], names=["date", "code"])
    panel = Panel(bars, {}, {}, pd.Series(100.0, index=days))
    month_ends = days[~days.to_period("M").duplicated(keep="last")]
    orders = dict.fromkeys(month_ends, Basket(c[:1], 1, 1.0, False))
    for start in [ORIGINS[0], ORIGINS[7], ORIGINS[-1]]:
        daily = fresh(panel, orders, start, None)
        assert daily.index.equals(
            days[(days >= start.start_time) & (days <= (start + 35).end_time)]
        )
        assert daily.loc[str(start), "cash"].eq(1e6).all()
        assert daily.loc[str(start + 1), "holdings"].eq(1).all()
    del orders[month_ends[2]]
    with pytest.raises(ValueError, match="month"):
        fresh(panel, orders, ORIGINS[0], None)
