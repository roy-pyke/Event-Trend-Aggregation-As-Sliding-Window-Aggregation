"""Google cluster trace 2011 (task_events, the first parts) -> event stream.

Event types (column 6 of the trace): 0 SUBMIT->S, 1 SCHEDULE->C, 2 EVICT->E, 3 FAIL->F, 4 FINISH->N, 5 KILL->K,
6 LOST->L, 7 UPDATE_PENDING->P, 8 UPDATE_RUNNING->U.  ts = trace time in milliseconds; events at time 0 (before
the trace window) and at 2^63-1 (after it) are dropped.  key = job id (or machine id with --machine);
value = normalised CPU request of the task.

usage: python3 -I convert_gcluster.py <dir with task_events-part-*.csv.gz> <out.bin> [--machine]
"""
import csv
import gzip
import os
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402

TYPES = "SCEFNKLPU"


def main():
    src, out = sys.argv[1], sys.argv[2]
    by_machine = "--machine" in sys.argv[3:]
    ts, types, keys, vals = array("Q"), bytearray(), array("I"), array("f")
    ids = {}
    files = sorted(f for f in os.listdir(src) if f.startswith("task_events-part-") and f.endswith(".csv.gz"))
    dropped = 0
    for name in files:
        with gzip.open(os.path.join(src, name), "rt", newline="") as f:
            for row in csv.reader(f):
                t = int(row[0])
                if t == 0 or t >= (1 << 63) - 1:
                    dropped += 1
                    continue
                k = row[4] if by_machine else row[2]
                if by_machine and k == "":
                    dropped += 1
                    continue
                j = ids.get(k)
                if j is None:
                    j = ids[k] = len(ids)
                ts.append(t // 1000)
                types.append(ord(TYPES[int(row[5])]))
                keys.append(j)
                vals.append(float(row[9]) if row[9] else 0.0)
    ts = np.frombuffer(ts, dtype=np.uint64)
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    types = np.frombuffer(bytes(types), dtype=np.uint8)[order]
    k = np.frombuffer(keys, dtype=np.uint32)[order]
    nk = len(ids)
    vals = np.frombuffer(vals, dtype=np.float32)[order]
    abxs.write(out, ts, types, k, vals,
               meta={"dataset": "Google cluster trace 2011, task_events parts %s-%s" % (files[0][17:22], files[-1][17:22]),
                     "ts_unit": "ms", "key": "machine" if by_machine else "job", "value": "CPU request",
                     "types": {c: n for c, n in zip(TYPES, ["SUBMIT", "SCHEDULE", "EVICT", "FAIL", "FINISH", "KILL", "LOST", "UPDATE_PENDING", "UPDATE_RUNNING"])},
                     "dropped": dropped})
    print("wrote", out, len(ts), "events", nk, "keys", "dropped", dropped)


if __name__ == "__main__":
    main()
