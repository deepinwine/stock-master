import numpy as np
import pandas as pd
import pytest


def panel():
    k = np.arange(60)
    return pd.DataFrame(
        dict(
            date=pd.Timestamp("2019-11-29"),
            code=k,
            realized=pd.Timestamp("2020-01-02"),
            target=[np.nan, -0.8, -0.08, 0.04] + [0.0] * 56,
            E=-k,
            ret=-k / 100,
            loss=k / 100,
            dual=-k / 50,
            ret_fin=0.0,
            loss_fin=0.0,
            dual_fin=0.0,
        )
    )


def test_missing_labels_do_not_replace_top_names_or_count_as_non_losses():
    from fishbowl.conviction import diagnostics
    from fishbowl.dual import METHODS

    x = panel()
    x.loc[1, "realized"] = pd.Timestamp("2020-04-01")
    d = diagnostics(x, pd.Timestamp("2020-02-01"), methods=METHODS)
    assert len(d) == 20
    t = d.loc[d.band == "ten"]
    assert t.labels.eq(8).all() and t.gross.eq(-0.005).all()
    np.testing.assert_allclose(t.downside, 0.01)
    assert t.negative.eq(0.125).all()
    assert d.loc[d.band == "tail", "labels"].eq(2).all()
    early = diagnostics(x, pd.Timestamp("2019-12-31"), methods=METHODS)
    assert early[["gross", "downside", "negative"]].isna().all().all()


def test_error_metrics_include_all_stocks_and_respect_cutoff():
    from fishbowl.dual import errors

    x = panel()
    x.loc[1, "realized"] = pd.Timestamp("2020-04-01")
    d = errors(x, pd.Timestamp("2020-02-01")).set_index("model")
    assert d.labels.eq(58).all() and len(d) == 4
    assert d.at["ret_fin", "mae"] == pytest.approx(0.12 / 58)
    assert d.at["loss_fin", "mae"] == pytest.approx(0.08 / 58)
    assert d.at["ret", "mae"] > d.at["ret_fin", "mae"]
    assert errors(x, pd.Timestamp("2019-12-31")).mae.isna().all()


def test_periods_by_realization_and_paired_months_only():
    from fishbowl.dual import periods

    rows = []
    for day, ten, tail in [
        ("2019-01-02", 0.05, 0.02),
        ("2020-01-02", 0.03, 0.09),
        ("2020-02-03", 0.07, np.nan),
        ("2023-01-03", 0.11, 0.05),
        ("2026-01-05", 0.15, 0.01),
    ]:
        end = pd.Timestamp(day)
        for band, gross in [("ten", ten), ("tail", tail)]:
            rows.append(
                dict(
                    model="E", date=end - pd.Timedelta(days=34), latest=end, band=band, gross=gross
                )
            )
    p = periods(pd.DataFrame(rows))
    assert p.months.tolist() == [1, 1, 1] and p.wins.tolist() == [1, 0, 1]
    np.testing.assert_allclose(p.spread, [0.03, -0.06, 0.06])
    assert p.start.tolist() == [2017, 2020, 2023]
