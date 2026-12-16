import pytest
from test_engine import sample

from fishbowl.engine import Basket
from fishbowl.v3 import simulate


def basket(ranks, *, n=2, hold=True, buffer=False, side="attack"):
    return Basket(
        list(ranks[:n]),
        n,
        1.0,
        False,
        candidates=tuple(ranks),
        min_days=40 if hold else 0,
        buffer=buffer,
        sleeve=side,
    )


def test_boundary_priority_and_exits():
    b = basket("ABCDE", buffer=True)
    assert b.targets({"D": 39, "C": 80}, set(), False) == ["C", "D"]
    assert b.targets({"D": 40, "C": 80}, set(), False) == ["A", "C"]
    assert b.targets({"D": 39, "C": 80}, {"C"}, False) == ["A", "D"]
    assert b.targets({"D": 39, "C": 80}, {"A"}, True) == ["B"]
    assert b.targets({"X": 1, "D": 40}, set(), False) == ["A", "B"]
    assert basket("ABCDE").targets({"C": 40}, set(), False) == ["A", "B"]
    assert basket("ABCDE", hold=False, buffer=True).targets({"E": 1}, set(), False) == ["A", "B"]
    assert basket("ABCDE", n=1, buffer=True).targets({"A": 90, "D": 1}, set(), False) == ["D"]


@pytest.mark.parametrize("ranks", [("B", "A"), ("A", "A"), ()])
def test_protected_basket_needs_consistent_ranking(ranks):
    with pytest.raises(ValueError, match="ranking"):
        Basket(["A"], 1, 1.0, False, candidates=ranks, min_days=40)


@pytest.mark.parametrize(
    "blocked,switched,kept", [(False, False, True), (True, False, False), (False, True, False)]
)
def test_retains_only_actual_fills_on_same_side(blocked, switched, kept):
    p, days, c = sample()
    p.bars.loc[(days[1], c[0]), "can_buy"] = not blocked
    signals = {
        days[0]: basket(c[:2], n=1),
        days[2]: basket(c[1::-1], n=1, side="defense" if switched else "attack"),
    }
    result = simulate(p, signals)
    assert result.holdings.iloc[-1].code == c[0 if kept else 1]
    assert bool(result.daily.turnover.iloc[3] == 0) == kept
