"""Optional v2.2 reserve proxy. Rebalance instructions precede closing returns."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

INDICES = {"short": "H11015", "total": "H11001"}


def brake(nav, peak):
    if nav <= peak * 0.87:
        return 0.25
    if nav <= peak * 0.90:
        return 0.5
    return 0.75 if nav <= peak * 0.94 else 1.0


def aligned(frame, dates, code):
    dates_in = pd.to_datetime(frame.tradeDate, format="%Y%m%d")
    if not frame.indexCode.eq(code).all() or not dates_in.is_unique:
        raise ValueError(f"Unexpected or duplicate index: {code}")
    prices = pd.Series(frame.close.to_numpy(float), index=dates_in).reindex(dates)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"Invalid or incomplete reserve index: {code}")
    return prices


def read_indices(folder, dates):
    return pd.DataFrame(
        {
            name: aligned(
                pd.DataFrame(json.loads((folder / f"{code}.json").read_text())["data"]), dates, code
            )
            for name, code in INDICES.items()
        }
    )


@dataclass
class Reserve:
    value: float = 0
    fee: float = 0
    turnover: float = 0
    carry: float = 0
    asset: str = "cash"

    def settle(self, cash, nav, asset, change, elapsed, redeem, costs):
        """Mark yesterday's units, then pay for a calendar redemption or invest spare cash."""
        self.carry = round(self.value * 0.003 * costs * elapsed / 365.25, 2)
        self.value = round(self.value * (1 + change) - self.carry, 2)
        self.turnover = self.fee = 0
        if redeem or asset != self.asset and self.value:
            self.turnover = self.value
            self.fee = round(self.turnover * 0.0002 * costs, 2)
            cash = round(cash + self.value - self.fee, 2)
            self.value = 0
            self.asset = "cash"
        elif asset != "cash":
            self.turnover = max(0, round(cash - 0.05 * nav, 2))
            self.fee = round(self.turnover * 0.0002 * costs, 2)
            self.value = round(self.value + self.turnover - self.fee, 2)
            self.asset = asset
            cash = round(cash - self.turnover, 2)
        return cash
