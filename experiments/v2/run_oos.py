#!/usr/bin/env python3
"""Out-of-sample check of the partitioned selector (Abax-Opt for partitioned queries, engine optk), offline.

For every setting of realk (run2.py), optk is asked only for its choice (choose_only=1: per-key statistics, the
state-creation probe and the cost model; no run) with its statistics read from part of the stream:
  full        the default prefix rule (three windows, clamped to 1e6..4e6 relevant events): a re-run of the
              in-sample choice, which also shows how stable the choice is under the probe's timing noise;
  first_half  the same rule, but no event of the second half is read (stats_to=0.5); it changes the statistics
              only where the default prefix reaches past the middle of the stream (BPI 2017);
  middle      the same rule started at the middle of the stream (stats_from=0.5): statistics from a segment
              disjoint from the default prefix.
The choices are scored offline against the measured rates of the plans in results/v2/realk.json (plots2.py).
The binary is bench_v2 built from the current sources (bench/bench_v2.cpp: arguments stats_from and stats_to;
without them it is the build2 binary).  Usage: ABAX_BUILD=<dir with bench_v2> python3 -I experiments/v2/run_oos.py
Results: results/v2/oosk.json (resumes per record).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run2  # noqa: E402

VARIANTS = {"full": {}, "first_half": {"stats_to": 0.5}, "middle": {"stats_from": 0.5}}


def main():
    run2.check_power()
    st = run2.Store("oosk", ["dataset", "regex", "tau_s", "slide_s", "variant"])
    for ds, cfg in run2.REAL.items():
        path, u = run2.stream(cfg["file"]), cfg["unit"]
        if not cfg["keyed"] or not os.path.exists(path):
            continue
        for rx in cfg["keyed"]:
            for tau, sl in cfg["prior"] + cfg["large"]:
                for v, extra in VARIANTS.items():
                    if st.has(dataset=ds, regex=rx, tau_s=tau, slide_s=sl, variant=v):
                        continue
                    kw = dict(mode="window", stream=path, regex=rx, tau=run2.ticks(tau, u), slide=run2.ticks(sl, u), engine="optk", budget=10,
                              keyed=1, calib=run2.CALIB, choose_only=1, **extra)
                    r = run2.once(**kw)
                    rec = {**r, **dict(dataset=ds, regex=rx, tau_s=tau, slide_s=sl, variant=v, k=math.ceil(tau / sl),
                                       setting="prior" if (tau, sl) in cfg["prior"] else "large")}
                    st.add(rec)
                    ks = r.get("kstats", {})
                    print(f"[oosk] {ds} {rx} tau={tau}s slide={sl}s {v}: {r.get('chosen')} scanned={ks.get('scanned')} E={ks.get('events')} "
                          f"overhead={r.get('overhead_s', 0):.3f}s", flush=True)


if __name__ == "__main__":
    main()
