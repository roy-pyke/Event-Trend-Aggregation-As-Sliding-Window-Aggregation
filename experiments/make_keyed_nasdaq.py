"""Keyed, time-ordered NASDAQ stream: one partition per ticker, timestamps in minutes of the trading day.

The SuSe benchmark stream concatenates the tickers and numbers the events 1..N.  Here the same records and the
same event-type classification (authors' rules, reimplemented below) are kept, but every event carries its real
minute timestamp and its ticker, and events are ordered by time, so that a query can be evaluated per stock
(PARTITION BY ticker) over a window of minutes.
Output lines: TYPE TIMESTAMP_MINUTES KEY_ID
"""
import os, sys
from datetime import datetime
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(os.path.dirname(ROOT), "suse-baseline-2026-11-06", "upstream", "SuSe", "reproducibility_submission",
                   "real_world_experiments", "NASDAQ", "NASDAQ_20151102_1.txt")


def event_type(o, h, l, c, vol, p90, p10):
    if c > o * 1.005: return "A"
    if c < o * 0.995: return "B"
    if vol > p90: return "C"
    if c == h: return "D"
    if c == l: return "E"
    if abs(h - l) < 0.005 * o: return "F"
    if abs(h - l) > 0.01 * o and abs(c - o) < 0.001 * o: return "G"
    if vol < p10: return "H"
    return None


rows = [line.strip().split(",") for line in open(RAW)][1:]
vols = [int(r[7]) for r in rows]
p90, p10 = np.percentile(vols, 90), np.percentile(vols, 10)
t0 = min(datetime.strptime(r[2], "%Y%m%d%H%M") for r in rows)
keys, out, flat = {}, [], []
for i, r in enumerate(rows):
    ty = event_type(float(r[3]), float(r[4]), float(r[5]), float(r[6]), int(r[7]), p90, p10)
    if ty is None:
        continue
    flat.append(ty)
    minute = int((datetime.strptime(r[2], "%Y%m%d%H%M") - t0).total_seconds() // 60) + 1
    out.append((minute, i, ty, keys.setdefault(r[0], len(keys))))
out.sort()
with open(os.path.join(ROOT, "data", "nasdaq_keyed.stream"), "w") as f:
    for minute, _, ty, k in out:
        f.write(f"{ty} {minute} {k}\n")
# consistency with the benchmark stream used by SuSe (same records, same types, file order)
ref = open(os.path.join(ROOT, "data", "nasdaq.stream")).read().split()[0::2]
print(f"events {len(out)}, tickers {len(keys)}, minutes 1..{out[-1][0]}, same type sequence as the SuSe stream: {flat == ref}")
