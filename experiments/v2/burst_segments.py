"""Segments of RowStack-RT on the bursty stream over time (results/v2/burst_seg.json).

usage: python3 -I experiments/v2/burst_segments.py

The burst experiment (run2.py burst) records only the largest number of segments of a run.  The number of segments
depends only on the sequence of pushes and pops, so this script replays that sequence without arithmetic: the
window driver of src/abax/drivers.hpp (WindowQuery, window semantics, slide 1, tau = 10^4: before an event with
timestamp t, the events with timestamp at most t - 1 - tau are popped, oldest first; relevant events are pushed) and
the freeze rule of RowStackRT in src/abax/engines.hpp (after every operation, the back part becomes a segment if it
holds more events than the segments together).  It reproduces the recorded maxima (plots2.py asserts this) and
reports when they occur and how many segments remain after the first windows.  Deterministic, about 15 s.
"""
import json
import math
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402
from run2 import BURST_REGEXES, DATA, RES  # noqa: E402

TAU = 10000


def replay(ts_all, types, regex, limit):
    ts = ts_all[:limit].astype(np.int64)
    letters = np.frombuffer("".join(sorted({c for c in regex if c.isalpha()})).encode(), dtype=np.uint8)
    rel = np.isin(types[:limit], letters)
    t0, t_last = int(ts[0]), int(ts[-1])
    segs, win = deque(), deque()    # segs: events per segment (the oldest: those still in the window)
    st = {"back": 0, "front": 0}
    out = {"regex": regex, "events": int(limit), "relevant": int(rel.sum()), "max_segments": 0, "t_at_max": None}
    after = {j: 0 for j in (1, 2, 3)}       # largest number of segments from t0 + j tau on
    wmin = {1: None, 2: None}               # window event counts from t0 + j tau on
    wmax = {1: 0, 2: 0}

    def freeze(t):
        if st["back"] > st["front"]:
            segs.append(st["back"])
            st["front"] += st["back"]
            st["back"] = 0
            if len(segs) > out["max_segments"]:
                out["max_segments"], out["t_at_max"] = len(segs), t - t0

    def pop_until(lim, t):
        while win and win[0] <= lim:
            win.popleft()
            segs[0] -= 1
            st["front"] -= 1
            if segs[0] == 0:
                segs.popleft()
            freeze(t)

    def observe(t):
        h, c = len(segs), len(win)
        for j in after:
            if t - t0 >= j * TAU and h > after[j]:
                after[j] = h
        for j in wmin:
            if t - t0 >= j * TAU:
                wmin[j] = c if wmin[j] is None else min(wmin[j], c)
                wmax[j] = max(wmax[j], c)

    for t, r in zip(ts.tolist(), rel.tolist()):
        pop_until(t - 1 - TAU, t)           # boundaries T < t: pop events with ts + tau <= T
        observe(t)
        if r:
            win.append(t)
            st["back"] += 1
            freeze(t)
            observe(t)
    pop_until(t_last - TAU, t_last)         # finish(): the boundaries up to the last timestamp
    out.update({f"max_segments_from_{j}tau": after[j] for j in after})
    for j in wmin:
        out[f"window_min_from_{j}tau"], out[f"window_max_from_{j}tau"] = wmin[j], wmax[j]
        ratio = wmax[j] / (wmin[j] + 1)
        # Theorem on RowStack-RT: 2^(h-3) < m1/(m0+1), so h is the largest integer below 3 + log2(ratio)
        out[f"thm_bound_from_{j}tau"] = math.ceil(3 + math.log2(ratio)) - 1
    return out


def main():
    ts, types, _, _ = abxs.read(os.path.join(DATA, "mmpp.bin"))
    res = []
    for rx in BURST_REGEXES:
        lim = 8000000 if len(rx) < 20 else 3000000      # as run2.py burst()
        r = replay(ts, types, rx, lim)
        print(json.dumps(r), flush=True)
        res.append(r)
    with open(os.path.join(RES, "burst_seg.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
