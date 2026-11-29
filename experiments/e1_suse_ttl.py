"""E1c: SuSe on the authors' NASDAQ grid with time-to-live = time window (tau) instead of the stream length.

    python3 experiments/e1_suse_ttl.py                 # all 18 configurations -> results/e1_suse_ttl.json
    python3 experiments/e1_suse_ttl.py --config 'A(B|G)*A:100:100' --out /tmp/check.json

The authors' scripts set --time-to-live to the stream length, so SuSe's summary is never purged and its estimate
refers to all matches seen so far.  Here --time-to-live equals the window, so the summary holds only events of the
current window.  Same grid, seeds and evaluation timestamps as e1_suse_runs.py; SuSe strategy, 512-bit build.

The exact answer at an evaluation timestamp t follows SuSe's convention: the observation is taken before the event
at t is processed, and the previous event (time t') has purged everything older than t' - tau; the window is the
events with timestamps in [t' - tau, t'].  It is computed with the Python reference implementation (proto/).

Runs are sequential (timings).  Results are written after every configuration, and configurations already in the
output file are skipped, so an interrupted campaign resumes.  On a Mac laptop the script stops before a
configuration when running on battery below 35 % (ABAX_NO_POWER_CHECK=1 skips the check).
Cost on the paper's machine: about two to three hours, almost all in the large summaries (|S| >= 250, tau >= 250).
"""
import argparse
import bisect
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "proto"))
import e1_suse_runs as E                  # noqa: E402
from run import check_power               # noqa: E402
from regex_nfa import to_dfa              # noqa: E402
from algebra import dp_row, final_sum     # noqa: E402


def load_stream():
    tok = open(E.STREAM).read().split()
    return tok[0::2], [int(x) for x in tok[1::2]]


def exact_counts(query, tau, timestamps, types, ts):
    aut = to_dfa(query, "".join(sorted(set(types))))
    out = []
    for t in timestamps:
        j = bisect.bisect_left(ts, t)
        lo = bisect.bisect_left(ts, ts[j - 1] - tau)
        out.append(final_sum(aut, dp_row(aut, types[lo:j])))
    return out


def max_relevant(query, tau, timestamps, types, ts):
    """Largest number of events of the query's types in the window at the evaluation timestamps."""
    rel, best = set(c for c in query if c.isalpha()), 0
    for t in timestamps:
        j = bisect.bisect_left(ts, t)
        lo = bisect.bisect_left(ts, ts[j - 1] - tau)
        best = max(best, sum(1 for c in types[lo:j] if c in rel))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", help="QUERY:TW:S (repeatable); default: the full grid")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e1_suse_ttl.json"))
    args = ap.parse_args()
    seeds = E.authors_seeds()
    jobs = [(q, tw, s, seeds[k]) for q in E.QUERIES for k, (tw, s) in enumerate((tw, s) for tw in E.TWS for s in E.SSS)]
    if args.config:
        wanted = {tuple(c.rsplit(":", 2)) for c in args.config}
        jobs = [j for j in jobs if (j[0], str(j[1]), str(j[2])) in wanted]
    done = json.load(open(args.out)) if os.path.exists(args.out) else []
    have = {(r["query"], r["tau"], r["summary"]) for r in done}
    types, ts = load_stream()
    for r in done:                         # field added after the first campaign
        r.setdefault("max_relevant", max_relevant(r["query"], r["tau"], r["suse"]["observed_timestamps"], types, ts))
    for q, tw, s, seed in jobs:
        if (q, tw, s) in have:
            continue
        check_power()
        E.TTL = tw                         # run_strategy passes E.TTL as --time-to-live
        evt = E.eval_timestamps(s, seed)
        rep = E.run_strategy("summary_selector_wide", q, "suse", s, tw, evt, seed)
        truth = exact_counts(q, tw, rep["observed_timestamps"], types, ts)
        thr = rep["processed_events"] / (rep["runtime_ns"] / 1e9)
        nz = [(int(a), b) for a, b in zip(rep["observed_matches"], truth) if b > 0]
        print(f"{q:14s} tau={tw:3d} |S|={s:3d}  SuSe {thr:9,.0f} ev/s, exact at {sum(a == b for a, b in nz)}/{len(nz)} "
              f"non-zero timestamps  ({rep['wall_s']:.0f} s)  {time.strftime('%H:%M')}", flush=True)
        done.append({"query": q, "tau": tw, "summary": s, "seed": seed, "ttl": tw, "suse": rep,
                     "max_relevant": max_relevant(q, tw, rep["observed_timestamps"], types, ts),
                     "truth": [str(x) for x in truth]})
        json.dump(done, open(args.out, "w"), indent=1)
    json.dump(done, open(args.out, "w"), indent=1)
    print(f"{len(done)} configurations in {args.out}")


if __name__ == "__main__":
    main()
