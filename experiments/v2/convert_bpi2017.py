"""BPI Challenge 2017 (loan applications, XES) -> event stream.

Events with lifecycle "complete"; one type letter per activity (table in the .json side file).  ts = seconds
since the first event; key = case (application); value = the event's OfferedAmount if present, else the case's
RequestedAmount.

usage: python3 -I convert_bpi2017.py <BPI_Challenge_2017.xes.gz> <out.bin>
"""
import gzip
import os
import sys
import xml.etree.ElementTree as ET
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402

ACTIVITIES = [
    "A_Create Application", "A_Submitted", "A_Concept", "A_Accepted", "A_Complete", "A_Validating", "A_Incomplete",
    "A_Pending", "A_Denied", "A_Cancelled", "O_Create Offer", "O_Created", "O_Sent (mail and online)",
    "O_Sent (online only)", "O_Returned", "O_Accepted", "O_Refused", "O_Cancelled", "W_Handle leads",
    "W_Complete application", "W_Validate application", "W_Call after offers", "W_Call incomplete files",
    "W_Assess potential fraud", "W_Personal Loan collection", "W_Shortened completion ",
]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def local(tag):
    return tag.rsplit("}", 1)[-1]


def attrs(el):
    d = {}
    for c in el:
        k = c.get("key")
        if k is not None:
            d[k] = c.get("value")
    return d


def main():
    src, out = sys.argv[1], sys.argv[2]
    code = {}
    for a, l in zip(ACTIVITIES, LETTERS):
        code[a] = l
        code[a.strip()] = l
    ts, types, cases, vals = [], bytearray(), [], []
    unknown = {}
    ncase = 0
    with gzip.open(src, "rb") as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            if local(el.tag) != "trace":
                continue
            ca = attrs(el)
            cid = ca.get("concept:name")
            req = float(ca.get("RequestedAmount", "0") or 0)
            ncase += 1
            for e in el:
                if local(e.tag) != "event":
                    continue
                a = attrs(e)
                if a.get("lifecycle:transition", "complete").lower() != "complete":
                    continue
                name = a.get("concept:name")
                l = code.get(name)
                if l is None:
                    unknown[name] = unknown.get(name, 0) + 1
                    continue
                t = datetime.fromisoformat(a["time:timestamp"]).timestamp()
                ts.append(t)
                types.append(ord(l))
                cases.append(cid)
                v = a.get("OfferedAmount")
                vals.append(float(v) if v else req)
            el.clear()
    ts = np.array(ts)
    order = np.argsort(ts, kind="stable")
    t0 = ts[order[0]]
    tsi = np.round(ts[order] - t0).astype(np.uint64)
    types = np.frombuffer(bytes(types), dtype=np.uint8)[order]
    keys, nk = abxs.dense_ids([cases[i] for i in order])
    vals = np.array(vals, dtype=np.float32)[order]
    abxs.write(out, tsi, types, keys, vals,
               meta={"dataset": "BPI Challenge 2017 (lifecycle complete)", "ts_unit": "s", "key": "case",
                     "value": "OfferedAmount or RequestedAmount", "types": {l: a.strip() for a, l in zip(ACTIVITIES, LETTERS)},
                     "first_event": datetime.fromtimestamp(t0).isoformat(), "cases": ncase, "unknown_activities": unknown})
    print("wrote", out, len(tsi), "events", nk, "cases; unknown", unknown)


if __name__ == "__main__":
    main()
