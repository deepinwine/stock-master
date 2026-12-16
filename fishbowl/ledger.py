"""Mirror fills in an isolated Hikyuu TradeManager, without brokerage access."""


class Ledger:
    def __init__(self, hku, day, cash):
        self.h = hku
        self.stocks = {}
        self.tm = hku.crtTM(self.date(day), cash, hku.TC_Zero())
        self.tm.set_param("precision", 2)

    def date(self, day):
        return self.h.Datetime(int(day.strftime("%Y%m%d")))

    def transfer(self, day, before, after):
        """Mirror external reserve purchases/redemptions, not equity profits."""
        amount = round(after - before, 2)
        if amount:
            adjust = self.tm.checkin if amount > 0 else self.tm.checkout
            adjust(self.date(day), abs(amount))
        if abs(self.tm.current_cash - after) >= 0.005:
            raise RuntimeError(f"Reserve transfer mismatch {day}")

    def book(self, day, code, price, delta, fee, action=False, *, gross=None):
        date = self.date(day)
        if code not in self.stocks:
            s = self.h.Stock(code[:2], code[2:], code)
            s.valid = True
            s.type = self.h.constant.STOCKTYPE_A
            s.min_trade_number = 1
            s.max_trade_number = 100000000
            s.set_krecord_list([self.h.KRecord(date, price, price, price, price, 0.0, 0.0)])
            self.stocks[code] = s
        s = self.stocks[code]
        if action:
            if delta:
                change = self.tm.checkin_stock if delta > 0 else self.tm.checkout_stock
                if not change(date, s, price, abs(delta)):
                    raise RuntimeError(f"Share reconciliation failed {day} {code}")
            if fee > 0:
                self.tm.checkin(date, fee)
        else:
            trade = self.tm.buy if delta > 0 else self.tm.sell
            # Odd lots can land at half a cent. Hikyuu rounds half up while
            # NumPy uses ties to even. Mirror the engine's settled consideration
            # only at that boundary; the order log keeps the quoted price.
            if gross is not None and self.h.roundEx(price * abs(delta), 2) != gross:
                if abs(price * abs(delta) - gross) > 0.00500001:
                    raise ValueError("Gross amount differs by more than half a cent")
                price = gross / abs(delta)
            trade(date, s, price, abs(delta))
            if fee > 0:
                self.tm.checkout(date, fee)

    def verify(self, day, code, quantity, cash):
        actual = self.tm.get_hold_num(self.date(day), self.stocks[code])
        if actual != quantity or abs(self.tm.current_cash - cash) >= 0.005:
            raise RuntimeError(
                f"Hikyuu mismatch {day} {code}: {actual} vs {quantity}, cash {self.tm.current_cash} vs {cash}"
            )
