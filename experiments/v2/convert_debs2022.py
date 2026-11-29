"""DEBS 2022 Grand Challenge trading data (one trading day) -> trade-tick stream.

The file holds quote updates in arrival order; a row carries the symbol's last trade (price "Last", time "Trading
time"), repeated on every update until the next trade.  A trade is a row with a positive last price and a trading
time other than 00:00:00.000 whose (trading time, price) differs from the symbol's previous trade; every trade is
one event.  For every symbol the type is the direction of the price change against its previous trade: U (up), D
(down), F (unchanged); the first trade of a symbol is F.  ts = trading time in milliseconds since midnight (events
sorted by it, stable).  key = symbol, value = last-trade price.

usage: python3 -I convert_debs2022.py <debs2022-gc-trading-day-*.csv> <out.bin>
"""
import os
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402


def ms_of(t):  # "HH:MM:SS.mmm"
    h, m, s = t.split(":")
    return (int(h) * 3600 + int(m) * 60) * 1000 + int(round(float(s) * 1000))


def main():
    src, out = sys.argv[1], sys.argv[2]
    ts, syms, prices = array("Q"), array("I"), array("d")
    ids, prev = {}, {}
    header = None
    rows = repeats = 0
    with open(src, newline="") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\r\n").split(",")
            if header is None:
                header = [h.strip() for h in p]
                i_last, i_time = header.index("Last"), header.index("Trading time")
                continue
            if len(p) <= i_time or not p[i_last] or not p[i_time] or p[i_time] == "00:00:00.000":
                continue
            try:
                price = float(p[i_last])
                t = ms_of(p[i_time])
            except ValueError:
                continue
            if price <= 0:
                continue
            rows += 1
            k = ids.get(p[0])
            if k is None:
                k = ids[p[0]] = len(ids)
            if prev.get(k) == (t, price):
                repeats += 1
                continue
            prev[k] = (t, price)
            ts.append(t)
            syms.append(k)
            prices.append(price)
    ts = np.frombuffer(ts, dtype=np.uint64)
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    syms = np.frombuffer(syms, dtype=np.uint32)[order]
    prices = np.frombuffer(prices, dtype=np.float64)[order]
    types = np.empty(len(ts), dtype=np.uint8)
    last = {}
    U, D, F = ord("U"), ord("D"), ord("F")
    for i in range(len(ts)):
        s = int(syms[i])
        p = prices[i]
        q = last.get(s)
        types[i] = F if q is None or p == q else (U if p > q else D)
        last[s] = p
    abxs.write(out, ts, types, syms, prices.astype(np.float32),
               meta={"dataset": "DEBS 2022 GC trading data, 2021-11-08 (trade ticks)", "ts_unit": "ms", "key": "symbol",
                     "value": "last-trade price", "types": {"U": "up tick", "D": "down tick", "F": "unchanged"},
                     "symbols": len(ids), "rows_with_trade": rows, "repeated_rows": repeats})
    print("wrote", out, len(ts), "ticks", len(ids), "symbols", rows, "rows with a trade", repeats, "repeats")


if __name__ == "__main__":
    main()
