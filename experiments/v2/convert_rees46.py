"""REES46 e-commerce behaviour data (multi-category store, 2019-Oct) -> event stream.

Types: view->V, cart->C, purchase->P, remove_from_cart->R.  ts = seconds since 2019-10-01 00:00:00 UTC.
key = user id, value = price.

usage: python3 -I convert_rees46.py <2019-Oct.csv.gz> <out.bin>
"""
import gzip
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402

CODE = {"view": ord("V"), "cart": ord("C"), "purchase": ord("P"), "remove_from_cart": ord("R")}


def main():
    src, out = sys.argv[1], sys.argv[2]
    base = datetime(2019, 10, 1, tzinfo=timezone.utc)
    n_est = 43_000_000
    ts = np.empty(n_est, dtype=np.uint64)
    types = np.empty(n_est, dtype=np.uint8)
    keys = np.empty(n_est, dtype=np.uint32)
    vals = np.empty(n_est, dtype=np.float32)
    i = 0
    cache_s, cache_t = None, 0
    with gzip.open(src, "rt", newline="") as f:
        header = f.readline().rstrip("\n").split(",")
        assert header[:2] == ["event_time", "event_type"] and header[7] == "user_id", header
        for line in f:
            # event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session
            p = line.split(",")
            if i == len(ts):
                for a in ("ts", "types", "keys", "vals"):
                    arr = locals()[a]
                    arr.resize(int(len(arr) * 1.2), refcheck=False)
            s = p[0]
            if s != cache_s:
                cache_s = s
                cache_t = int((datetime.strptime(s, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc) - base).total_seconds())
            ts[i] = cache_t
            types[i] = CODE[p[1]]
            keys[i] = int(p[7])
            vals[i] = float(p[6]) if p[6] else 0.0
            i += 1
    ts, types, keys, vals = ts[:i], types[:i], keys[:i], vals[:i]
    order = np.argsort(ts, kind="stable")
    ts, types, keys, vals = ts[order], types[order], keys[order], vals[order]
    _, dense = np.unique(keys, return_inverse=True)
    abxs.write(out, ts, types, dense.astype(np.uint32), vals,
               meta={"dataset": "REES46 multi-category store 2019-Oct", "ts_unit": "s", "key": "user", "value": "price",
                     "types": {"V": "view", "C": "cart", "P": "purchase", "R": "remove_from_cart"}})
    print("wrote", out, i, "events")


if __name__ == "__main__":
    main()
