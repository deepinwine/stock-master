"""Read day KData through an initialized Hikyuu StockManager."""


def from_hikyuu(sm, query, index, members, status):
    """Return build() inputs. Require dated status; never substitute today's flags."""
    import hikyuu as h

    if query.ktype != h.Query.DAY or query.recover_type != h.Query.NO_RECOVER:
        raise ValueError("Expected unadjusted DAY query")

    def groups():
        for code in sorted(set().union(*members.values())):
            meta = status[code].reindex(index.index)
            stock = sm[code]
            if stock.is_null():
                raise ValueError(f"No stock record for {code}")
            kdata = stock.get_kdata(query)
            if not len(kdata):
                raise ValueError(f"Empty KData for {code}")
            bars = kdata.to_df().set_index("datetime").reindex(index.index)
            active = bars.volume.gt(0)
            if meta.loc[active, ["trading", "st", "preclose"]].isna().any().any():
                raise ValueError(f"Missing status for {code}")
            if not meta.trading.eq(1).equals(active):
                raise ValueError(f"KData and trading status disagree for {code}")
            yield code, bars.join(meta)

    return index, groups(), members
