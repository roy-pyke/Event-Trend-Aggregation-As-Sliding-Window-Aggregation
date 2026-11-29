"""v2 experiment orchestrator.  usage: python3 -I experiments/v2/run2.py <experiment> [...]

Every experiment writes results/v2/<name>.json (records are appended as they finish, so an interrupted run resumes
where it stopped).  Timed runs use the binaries in build2/ (never rebuilt while experiments run), one process per
measurement, sequentially.  A measurement is repeated REPS times (separate processes) unless one run takes longer
than LONG seconds; the stored record is the run with the median time, "runs" lists all throughputs.  Throughput
is the steady state of bench_v2: measured from the first event at which one full window has passed; slow plans
are stopped after a processing budget of steady-state time (budget=SECONDS), and a plan whose first window does
not fill within fill_cap seconds is stopped and flagged "unfilled" (its rate then overstates the steady state).
Before each experiment the power source is checked: experiments only run on AC power (ABAX_NO_POWER_CHECK=1 skips).
"""
import json
import shutil
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.environ.get("ABAX_BUILD", os.path.join(ROOT, "build2"))
RES = os.environ.get("ABAX_RES", os.path.join(ROOT, "results", "v2"))  # ABAX_RES: elsewhere (dry runs)
DATA = os.path.join(ROOT, "data", "v2")
REPS, LONG = int(os.environ.get("ABAX_REPS", 3)), 8.0
CALIB = os.path.join(ROOT, "results", "v2", "calib.txt")
UNITS = os.path.join(RES, "calib_units.txt")
DRY = bool(os.environ.get("ABAX_DRY"))  # smoke test of the experiment code: tiny budgets and prefixes
PLANS = ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "inverse"]
NUMS = ["xfloat", "bigint", "u128"]


# --------------------------------------------------------------------------------------------- helpers
def check_power():
    if os.environ.get("ABAX_NO_POWER_CHECK"):
        return
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if "AC Power" not in out:
        sys.exit("not on AC power: refusing to run timed experiments")


def once(tool="bench_v2", timeout=None, **kw):
    if DRY:
        kw["limit"] = min(int(kw.get("limit", 10**12)), 60000)
        if tool == "bench_v2":
            kw["budget"] = min(float(kw.get("budget", 1e9)), 0.05)
    cmd = [os.path.join(B, tool)] + [f"{k}={v}" for k, v in kw.items()]
    check_power()  # before and after every measurement: one that overlaps a switch to battery is discarded (the process
    try:           # exits before the record is stored; experiments/v2/jobrunner.sh retries on AC, resuming per record)
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        check_power()
        return {"timeout": True, **{k: str(v) for k, v in kw.items()}}
    check_power()
    if out.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip()}")
    return json.loads(out.stdout)


def median_latency(runs):
    lats = [r["latency"] for r in runs if isinstance(r.get("latency"), dict)]
    if not lats:
        return None
    def med(path):
        vals = []
        for l in lats:
            v = l
            for p in path:
                v = v[p]
            vals.append(v)
        vals.sort()
        return vals[len(vals) // 2]
    first = lats[0]
    if "p50" in first:
        return {k: med([k]) for k in first}
    return {op: {k: med([op, k]) for k in first[op]} for op in first}


def call(tool="bench_v2", reps=None, timeout=None, **kw):
    """A timed measurement, repeated; returns the run with the median time."""
    first = once(tool, timeout=timeout, **kw)
    if first.get("timeout") or not first.get("applicable", True) or "seconds" not in first:
        return first
    n = reps or (REPS if first["seconds"] < LONG and not first.get("truncated") else 1)
    runs = [first]
    while len(runs) < n:
        r = once(tool, timeout=timeout, **kw)
        if r.get("timeout"):
            break
        runs.append(r)
    return summarise(runs)


def summarise(runs):
    """The run with the median time, with the rates of all runs and, for latency runs, the median percentiles."""
    runs = sorted(runs, key=lambda r: 1.0 / max(1e-12, r.get("throughput", 0.0)))
    med = dict(runs[(len(runs) - 1) // 2])
    med["runs"] = [r["throughput"] for r in runs]
    if isinstance(med.get("latency"), dict):
        med["latency"] = median_latency(runs)
        med["latency_runs"] = [r.get("latency") for r in runs]  # per run (2026-11-22): min over runs of a maximum
    return med


def ns_per_relevant(r):
    """Measured time per relevant event in the steady state (over the whole run where no window filled)."""
    if r.get("steady_events"):
        ev, sec = r["steady_events"], r["steady_seconds"]
    else:
        ev, sec = r["processed"], r["seconds"]
    rel = r["relevant"] * ev / max(1, r["events"])
    return 1e9 * sec / max(1.0, rel)


def load(name):
    path = os.path.join(RES, name + ".json")
    return json.load(open(path)) if os.path.exists(path) else []


def save(name, data):
    os.makedirs(RES, exist_ok=True)
    tmp = os.path.join(RES, name + ".json.tmp")
    json.dump(data, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(RES, name + ".json"))


class Store:
    """Append-only result list with resume: a record is identified by its key fields."""

    def __init__(self, name, keys):
        self.name, self.keys = name, keys
        self.data = load(name)
        self.seen = {self.key(r) for r in self.data}

    def key(self, r):
        return tuple(str(r.get(k)) for k in self.keys)

    def has(self, **kw):
        return tuple(str(kw.get(k)) for k in self.keys) in self.seen

    def add(self, rec):
        self.data.append(rec)
        self.seen.add(self.key(rec))
        save(self.name, self.data)


def stream(name):
    return os.path.join(DATA, name)


def ensure_streams():
    gen = [sys.executable, "-I", os.path.join(ROOT, "experiments", "v2", "gen_streams.py")]
    want = {
        "cal_uniform.bin": ["uniform", stream("cal_uniform.bin"), "3000000", "1", "ABCDEFGH", "11"],
        "eval_uniform.bin": ["uniform", stream("eval_uniform.bin"), "3000000", "1", "ABCDEFGH", "12"],
        "mmpp.bin": ["mmpp", stream("mmpp.bin"), "20000000", "0.5", "50", "10000", "1000", "ABCDEFGHIJKLMNOP", "3"],
    }
    for f, args in want.items():
        if not os.path.exists(stream(f)):
            subprocess.run(gen + args, check=True)


def write_units_file():
    os.makedirs(RES, exist_ok=True)
    with open(UNITS, "w") as f:
        f.write("# alpha = 0, beta = 1: predictions are operation counts per relevant event\n")
        for p in PLANS:
            for n in NUMS:
                f.write(f"{p}/{n} 0 1\n")


def units_of(mode, rx, strm, tau, slide, exact, limit):
    """Operation counts per relevant event of every plan (the optimizer's model, with unit constants)."""
    r = once(mode=mode, stream=strm, regex=rx, tau=tau, slide=slide, engine="predict", exact=int(exact), calib=UNITS, limit=limit)
    return {k: v for k, v in r["predictions"].items() if v >= 0}, r["stats"]


# --------------------------------------------------------------------------------------------- calibration
CAL_REGEXES = ["AB*C", "A(BC)*D", "ABACA", "(AB|C)+D", "A(B|C|D)*EF", "ABCDEFG", "A(B|CD)*(E|F)G*H"]


def cal():
    """Microbenchmarks on calibration workloads (synthetic stream and queries disjoint from the evaluation)."""
    check_power()
    ensure_streams()
    write_units_file()
    st = Store("cal_runs", ["mode", "regex", "tau", "slide", "plan", "num"])
    strm = stream("cal_uniform.bin")
    configs = []
    for rx in CAL_REGEXES:
        for tau in (64, 1024, 16384):
            for slide in (1, 16, 256, tau):
                if slide <= tau:
                    configs.append(("window", rx, tau, slide))
            configs.append(("span", rx, tau, 1))
    for mode, rx, tau, slide in configs:
        for exact in (False, True):
            units, stats = units_of(mode, rx, strm, tau, slide, exact, 300000)
            for key, u in units.items():
                plan, num = key.split("/")
                if st.has(mode=mode, regex=rx, tau=tau, slide=slide, plan=plan, num=num):
                    continue
                r = call(reps=1, mode=mode, stream=strm, regex=rx, tau=tau, slide=slide, engine=plan, num=num, budget=0.6, limit=3000000)
                if not r.get("applicable", True) or "seconds" not in r:
                    continue
                rec = {"mode": mode, "regex": rx, "tau": tau, "slide": slide, "plan": plan, "num": num, "units": u,
                       "ns": ns_per_relevant(r), "stats": stats, "throughput": r["throughput"], "processed": r["processed"]}
                st.add(rec)
                print(f"[cal] {mode} {rx} tau={tau} s={slide} {plan}/{num}: units {u:.4g} -> {rec['ns']:.4g} ns", flush=True)
    fit_calibration()


def _nnls_weighted(X, y):
    """min sum ((X c - y) / y)^2 subject to c >= 0, by dropping the most negative coefficient and refitting."""
    import numpy as np
    X, y = np.asarray(X, float), np.asarray(y, float)
    active = list(range(X.shape[1]))
    while True:
        c = np.zeros(X.shape[1])
        if active:
            sol, *_ = np.linalg.lstsq(X[:, active] / y[:, None], np.ones(len(y)), rcond=None)
            c[active] = sol
        neg = [a for a in active if c[a] < 0]
        if not neg:
            return c
        active.remove(min(neg, key=lambda a: c[a]))


def fit_calibration():
    """alpha, beta (and gamma for bigint) per plan/num by least squares on the relative error, all >= 0.
    Fixed-width types: t = alpha + beta u.  bigint: t = alpha + u (beta + gamma L/64), L = bits of the window counts
    (the workload probe), u = operation counts per relevant event (the model with unit constants)."""
    runs = load("cal_runs")
    groups = {}
    for r in runs:
        L = (r.get("stats") or {}).get("log2_count", 0) or 0
        groups.setdefault(r["plan"] + "/" + r["num"], []).append((r["units"], max(0.0, L) / 64.0, r["ns"]))
    lines = ["# fitted by experiments/v2/run2.py fit_calibration from results/v2/cal_runs.json",
             "# plan/num alpha_ns beta_ns_per_unit [gamma_ns_per_unit_per_limb, bigint only]"]
    quality = {}
    for key, pts in sorted(groups.items()):
        big = key.endswith("/bigint")
        X = [[1.0, u, u * l] if big else [1.0, u] for u, l, y in pts]
        y = [y for u, l, y in pts]
        c = _nnls_weighted(X, y)
        pred = [sum(a * b for a, b in zip(row, c)) for row in X]
        errs = sorted(abs(p - t) / t for p, t in zip(pred, y))
        quality[key] = {"alpha": c[0], "beta": c[1], "gamma": c[2] if big else 0.0, "points": len(pts), "median_rel_err": errs[len(errs) // 2],
                        "p90_rel_err": errs[int(0.9 * len(errs))], "max_rel_err": errs[-1]}
        lines.append(f"{key} {c[0]:.6g} {c[1]:.6g}" + (f" {c[2]:.6g}" if big else ""))
    open(CALIB, "w").write("\n".join(lines) + "\n")
    save("calib_quality", quality)
    for k, q in quality.items():
        print(f"[fit] {k}: alpha {q['alpha']:.3g} ns, beta {q['beta']:.3g} ns/unit, gamma {q['gamma']:.3g}, {q['points']} points, "
              f"median rel. err {q['median_rel_err']:.2f}, p90 {q['p90_rel_err']:.2f}", flush=True)


def reunits():
    """Recompute the model's operation counts of every calibration run with the current binary (no timing)."""
    ensure_streams()
    write_units_file()
    runs = load("cal_runs")
    strm = stream("cal_uniform.bin")
    cache = {}
    for r in runs:
        exact = r["num"] != "xfloat"
        key = (r["mode"], r["regex"], r["tau"], r["slide"], exact)
        if key not in cache:
            cache[key] = units_of(r["mode"], r["regex"], strm, r["tau"], r["slide"], exact, 300000)  # as in cal()
        units, stats = cache[key]
        u = units.get(r["plan"] + "/" + r["num"])
        if u is not None:
            r["units"], r["stats"] = u, stats
    save("cal_runs", runs)
    print(f"[reunits] {len(cache)} workloads, {len(runs)} runs", flush=True)


# --------------------------------------------------------------------------------------------- selector grid
SEL_REGEXES = ["A(B|C)*D", "ABCD", "AB+C+D", "(A|B)C(D|E)*F", "A(B|C)*DE(F|G)*H"]


def sel():
    """Every plan and Abax-Opt on an evaluation grid disjoint from the calibration (queries, stream, settings)."""
    check_power()
    ensure_streams()
    st = Store("sel", ["stream", "mode", "regex", "tau", "slide", "exact", "engine", "num"])
    grid = []
    for strm in ("eval_uniform.bin", "citibike_2023_07.bin"):
        for rx in (SEL_REGEXES if strm == "eval_uniform.bin" else ["E(H|K)*E", "(E|B|F)+CEHF"]):
            taus = (100, 1000, 10000, 100000) if strm == "eval_uniform.bin" else (600000, 3600000, 21600000)
            for tau in taus:
                for slide in sorted({1 if strm == "eval_uniform.bin" else 1000, max(1, tau // 100), max(1, tau // 10), max(1, tau // 2)}):
                    grid.append((strm, "window", rx, tau, slide))
                grid.append((strm, "span", rx, tau, 1))
    for strm, mode, rx, tau, slide in grid:
        for exact in (False, True):
            if exact and strm != "eval_uniform.bin":
                continue
            nums = ["bigint", "u128"] if exact else ["xfloat"]
            for engine in PLANS + ["opt"]:
                for num in (nums if engine != "opt" else ["auto"]):
                    if engine == "inverse" and not exact:
                        continue
                    if st.has(stream=strm, mode=mode, regex=rx, tau=tau, slide=slide, exact=exact, engine=engine, num=num):
                        continue
                    kw = dict(mode=mode, stream=stream(strm), regex=rx, tau=tau, slide=slide, engine=engine, budget=1.5, limit=4000000)
                    if engine == "opt":
                        kw.update(exact=int(exact), calib=CALIB)
                    else:
                        kw.update(num=num)
                    r = call(**kw)
                    rec = {"stream": strm, "mode": mode, "regex": rx, "tau": tau, "slide": slide, "exact": exact, "engine": engine, "num": num}
                    if r.get("applicable", True) and "seconds" in r:
                        rec.update(ns=ns_per_relevant(r), throughput=r["throughput"], peak_bytes=r["peak_bytes"], digest=r["digest"], truncated=r["truncated"],
                                   chosen=r.get("chosen"), predictions=r.get("predictions"), overhead_s=r.get("overhead_s"), processed=r["processed"], runs=r.get("runs"),
                                   unfilled=r.get("unfilled"), steady_events=r.get("steady_events"))
                    else:
                        rec.update(applicable=False)
                    st.add(rec)
                    print(f"[sel] {strm} {mode} {rx} tau={tau} s={slide} exact={exact} {engine}/{num}: {rec.get('ns', float('nan')):.4g} ns {rec.get('chosen') or ''}", flush=True)


# --------------------------------------------------------------------------------------------- ablation ladder
ABL_ENGINES = ["ibm_fiba", "ibm_daba", "ibm_tsl", "generic", "tselem", "rowfront", "rowstack", "rowstackrt"]


def abl():
    check_power()
    ensure_streams()
    st = Store("abl", ["workload", "engine", "num"])
    workloads = [
        ("nasdaq-span", dict(mode="span", stream=os.path.join(ROOT, "data", "nasdaq.stream"), regex="A(B|C)*D", tau=100000)),
        ("citibike-24h-1s", dict(mode="window", stream=stream("citibike_2023_07.bin"), regex="E(H|K)*E", tau=86400000, slide=1000)),
        ("uniform-n8", dict(mode="window", stream=stream("eval_uniform.bin"), regex="A(B|C)*DE(F|G)*H", tau=100000, slide=1)),
    ]
    for name, w in workloads:
        for engine in ABL_ENGINES:
            for num in (["xfloat"] if engine != "rowstack" else ["xfloat", "double", "u64", "u128", "bigint"]):
                if st.has(workload=name, engine=engine, num=num):
                    continue
                r = call(engine=engine, num=num, budget=6, **w)
                rec = {"workload": name, "engine": engine, "num": num, **{k: v for k, v in w.items() if k != "stream"}}
                if r.get("applicable", True) and "seconds" in r:
                    rec.update(throughput=r["throughput"], ns=ns_per_relevant(r), peak_bytes=r["peak_bytes"], rss_peak=r["rss_peak"], rss_stream=r["rss_stream"],
                               digest=r["digest"], truncated=r["truncated"], processed=r["processed"], states=r["states"], runs=r.get("runs"))
                st.add(rec)
                print(f"[abl] {name} {engine}/{num}: {rec.get('throughput', 0):.4g} ev/s, {rec.get('peak_bytes', 0)} B", flush=True)


# --------------------------------------------------------------------------------------------- real workloads
SEC, MIN, HOUR, DAY = 1, 60, 3600, 86400
# dataset: file, time unit in seconds, keyed queries, global queries, settings (tau, slide) in seconds, span taus
REAL = {
    "citibike": dict(file="citibike_2023_07.bin", unit=1e-3, keyed=[], glob=["E(H|K)*E", "(E|B|F)+CEHF"],
                     prior=[(HOUR, 30 * MIN), (HOUR, 6 * MIN), (HOUR, MIN)],
                     large=[(HOUR, SEC), (6 * HOUR, MIN), (6 * HOUR, SEC), (DAY, MIN), (DAY, SEC)], span=[HOUR, DAY]),
    "gcluster": dict(file="gcluster_job.bin", unit=1e-3, keyed=["SC+(F|E)", "C(E|F)C(E|F)C"], glob=["SC+(F|E)", "C(E|F)C(E|F)C"],
                     prior=[(HOUR, 30 * MIN), (HOUR, 6 * MIN), (HOUR, MIN)],
                     large=[(10 * MIN, SEC), (HOUR, SEC), (6 * HOUR, MIN), (6 * HOUR, SEC)], span=[]),
    "rees46": dict(file="rees46_2019_10.bin", unit=1.0, keyed=["V+C+P", "C(V|C)*P"], glob=[],
                   prior=[(HOUR, 30 * MIN), (HOUR, 6 * MIN), (HOUR, MIN)], large=[(HOUR, SEC), (DAY, MIN), (DAY, SEC)], span=[]),
    "debs2022": dict(file="debs2022.bin", unit=1e-3, keyed=["D+U+", "U(U|F)*D(D|F)*U"], glob=[],
                     prior=[(5 * MIN, 150), (5 * MIN, 30), (5 * MIN, 5), (5 * MIN, 5 * MIN)], large=[(5 * MIN, SEC), (HOUR, MIN), (HOUR, SEC)], span=[]),
    "bpi2017": dict(file="bpi2017.bin", unit=1.0, keyed=["F(GF)+", "L(M|N)+R"], glob=[],
                    prior=[(7 * DAY, 3.5 * DAY), (7 * DAY, 0.7 * DAY), (7 * DAY, 7 * DAY / 60)], large=[(7 * DAY, MIN), (30 * DAY, HOUR), (30 * DAY, MIN)], span=[]),
}
GLOBAL_ENGINES = ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "opt"]
SPAN_ENGINES = ["perevent", "perstart", "recompute", "rowstack", "rowstackrt", "opt"]
KEYED_ENGINES = ["perwindow", "perstart", "recompute", "rowstackrt", "compact"]


def ticks(sec, unit):
    return max(1, int(round(sec / unit)))


def real_record(r, **meta):
    rec = dict(meta)
    if r.get("timeout"):
        rec["timeout"] = True
    elif not r.get("applicable", True) or "seconds" not in r:
        rec["applicable"] = False
        if r.get("skipped"):
            rec["skipped"] = r["skipped"]
            rec["predicted_bytes"] = r.get("predicted_bytes")
    else:
        for k in ("throughput", "seconds", "events", "relevant", "processed", "truncated", "peak_bytes", "rss_peak", "rss_stream", "keys", "windows", "digest",
                  "max_log2", "chosen", "predicted_ns", "overhead_s", "expired", "promotions", "lo", "hi", "processed_span", "runs", "states", "latency", "latency_runs", "op_min", "max_segments", "matmuls",
                  "throughput_all", "steady_seconds", "steady_events", "unfilled", "requested", "kstats", "predictions", "create_ns"):
            if k in r:
                rec[k] = r[k]
        rec["ns"] = ns_per_relevant(r)
    return rec


def real(only=None, budget=10):
    check_power()
    st = Store("real", ["dataset", "keyed", "mode", "regex", "tau_s", "slide_s", "engine"])
    for ds, cfg in REAL.items():
        if only and ds not in only:
            continue
        path = stream(cfg["file"])
        if not os.path.exists(path):
            print(f"[real] missing {path}", flush=True)
            continue
        u = cfg["unit"]
        jobs = []
        for rx in cfg["glob"]:
            for tau, sl in cfg["prior"] + cfg["large"]:
                for e in GLOBAL_ENGINES:
                    jobs.append((False, "window", rx, tau, sl, e))
            for tau in cfg["span"]:
                for e in SPAN_ENGINES:
                    jobs.append((False, "span", rx, tau, 0, e))
        for rx in cfg["keyed"]:
            for tau, sl in cfg["prior"] + cfg["large"]:
                for e in KEYED_ENGINES:
                    jobs.append((True, "window", rx, tau, sl, e))
        for keyed, mode, rx, tau, sl, e in jobs:
            if st.has(dataset=ds, keyed=keyed, mode=mode, regex=rx, tau_s=tau, slide_s=sl, engine=e):
                continue
            kw = dict(mode=mode, stream=path, regex=rx, tau=ticks(tau, u), slide=ticks(sl, u) if sl else 1, engine=e, budget=budget, keyed=int(keyed), calib=CALIB)
            r = call(**kw)
            rec = real_record(r, dataset=ds, keyed=keyed, mode=mode, regex=rx, tau_s=tau, slide_s=sl, engine=e, tau=kw["tau"], slide=kw["slide"],
                              k=math.ceil(tau / sl) if sl else None, setting="prior" if (tau, sl) in cfg["prior"] else "large")
            st.add(rec)
            print(f"[real] {ds} {'keyed' if keyed else 'global'} {mode} {rx} tau={tau}s slide={sl}s {e}: {rec.get('throughput', 0):.4g} ev/s "
                  f"{rec.get('peak_bytes', 0)} B {'TRUNC' if rec.get('truncated') else ''} {rec.get('chosen') or ''} {rec.get('skipped') or ''}", flush=True)


# --------------------------------------------------------------------------------------------- freshness (slide ladder)
FRESH = [
    ("citibike", False, "E(H|K)*E", HOUR), ("citibike", False, "E(H|K)*E", DAY),
    ("gcluster", True, "SC+(F|E)", HOUR), ("rees46", True, "V+C+P", HOUR), ("debs2022", True, "D+U+", 5 * MIN),
]
FRESH_SLIDES = [0.01, 0.1, 1, 10, MIN, 10 * MIN, HOUR, 6 * HOUR, DAY / 2]


def fresh(budget=8):
    check_power()
    st = Store("fresh", ["dataset", "keyed", "regex", "tau_s", "slide_s", "engine"])
    for ds, keyed, rx, tau in FRESH:
        cfg = REAL[ds]
        path, u = stream(cfg["file"]), cfg["unit"]
        if not os.path.exists(path):
            continue
        for sl in FRESH_SLIDES:
            if sl > tau / 2 or sl < u:
                continue
            for e in (KEYED_ENGINES if keyed else GLOBAL_ENGINES):
                if st.has(dataset=ds, keyed=keyed, regex=rx, tau_s=tau, slide_s=sl, engine=e):
                    continue
                kw = dict(mode="window", stream=path, regex=rx, tau=ticks(tau, u), slide=ticks(sl, u), engine=e, budget=budget, keyed=int(keyed), calib=CALIB)
                r = call(reps=1, **kw)
                rec = real_record(r, dataset=ds, keyed=keyed, regex=rx, tau_s=tau, slide_s=sl, engine=e, k=math.ceil(tau / sl))
                st.add(rec)
                print(f"[fresh] {ds} {rx} tau={tau}s slide={sl}s {e}: {rec.get('throughput', 0):.4g} ev/s", flush=True)


# --------------------------------------------------------------------------------------------- bursty windows
BURST_REGEXES = ["A(B|C)*D", "A(B|C)*DE(F|G)*H", "ABCDEFGHIJKLMNO", "ABCDEFGHIJKLMNOPABCDEFGHIJKLMNOP",
                 "ABCDEFGHIJKLMNOPABCDEFGHIJKLMNOPABCDEFGHIJKLMNOPABCDEFGHIJKLMNOP"]


def burst():
    check_power()
    ensure_streams()
    st = Store("burst", ["regex", "mode", "engine"])
    path = stream("mmpp.bin")
    for rx in BURST_REGEXES:
        lim = 8000000 if len(rx) < 20 else 3000000
        for mode, engines in (("oplat", ["rowstackrt", "rowstackrt_v1"]), ("window", ["rowstack", "rowstackrt", "rowstackrt_v1", "recompute", "perwindow"])):
            for e in engines:
                if st.has(regex=rx, mode=mode, engine=e):
                    continue
                # pop latencies run to the end of the prefix (60 s budget; 20 s stopped both runs at n = 65 on 2026-11-20), five runs.
                # The stream and the engine are deterministic, so the j-th pop is the same operation in every run and scheduling
                # noise only adds to its time: per pop, the smallest of the five times (2026-11-22 evening; the smallest per-run
                # maximum, used in the morning, still depends on one run being quiet throughout).
                kw = dict(mode=mode, stream=path, regex=rx, tau=10000, slide=1, engine=e, limit=lim, budget=60 if mode == "oplat" else 20)
                if mode == "oplat":
                    r = oplat_min_of_runs(kw, 5)
                else:
                    r = call(**kw)
                rec = real_record(r, regex=rx, mode=mode, engine=e, tau=10000, slide=1, limit=lim)
                st.add(rec)
                print(f"[burst] n={r.get('states')} {mode} {e}: {rec.get('throughput', 0):.4g} ev/s seg={rec.get('max_segments')} mm={rec.get('matmuls')}", flush=True)


def oplat_min_of_runs(kw, reps):
    """reps oplat runs in separate processes; adds "op_min": per operation (push, pop, query) the smallest time over the
    runs, summarised by its maximum and 99th percentile (pops also from 2 tau after the first event on: late_*)."""
    import numpy as np
    import tempfile
    tmp = tempfile.mkdtemp(prefix="optimes_")
    runs, arrs, lates = [], [], []
    try:
        for j in range(reps):
            f = os.path.join(tmp, f"{j}.bin")
            r = once(optimes=f, **kw)
            if r.get("timeout") or "seconds" not in r:
                raise RuntimeError(f"oplat run failed: {r}")
            runs.append(r)
            with open(f, "rb") as fh:
                b = fh.read()
            pos, ops = 8, []
            lates.append(int(np.frombuffer(b[:8], dtype=np.uint64)[0]))
            for _ in range(3):
                n = int(np.frombuffer(b[pos:pos + 8], dtype=np.uint64)[0])
                ops.append(np.frombuffer(b[pos + 8:pos + 8 + 4 * n], dtype=np.uint32))
                pos += 8 + 4 * n
            arrs.append(ops)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if len(set(lates)) != 1 or any(len({len(a[i]) for a in arrs}) != 1 for i in range(3)):
        raise RuntimeError(f"oplat runs differ in their operations: {[[len(x) for x in a] for a in arrs]} {lates}")
    fl = lates[0]
    out = {"runs": reps}
    for i, op in enumerate(("push", "pop", "query")):
        mn = np.min(np.stack([a[i] for a in arrs]), axis=0)
        out[op] = {"n": int(len(mn)), "max": int(mn.max()), "argmax": int(mn.argmax()), "p99": int(np.quantile(mn, 0.99, method="lower"))}
        if op == "pop" and fl < len(mn):
            out["pop_late"] = {"n": int(len(mn) - fl), "first": fl, "max": int(mn[fl:].max()), "argmax": int(fl + mn[fl:].argmax()),
                               "p99": int(np.quantile(mn[fl:], 0.99, method="lower"))}
    med = summarise(runs)
    med["op_min"] = out
    return med


# --------------------------------------------------------------------------------------------- key scaling
KEY_COUNTS = [10**3, 10**4, 10**5, 10**6, 10**7]


def keys():
    check_power()
    gen = [sys.executable, "-I", os.path.join(ROOT, "experiments", "v2", "gen_streams.py")]
    st = Store("keys", ["K", "k", "engine"])
    N, tau = (200_000 if DRY else 20_000_000), 2_000_000
    for K in KEY_COUNTS:
        path = os.path.join(RES, f"keys_{K}.bin") if DRY else stream(f"keys_{K}.bin")
        side = os.path.splitext(path)[0] + ".json"  # written after the events: its presence marks a complete stream
        if not (os.path.exists(path) and os.path.exists(side)):
            subprocess.run(gen + ["keyed", path, str(N), str(K), "1", "0", "ABCD", "5"], check=True, capture_output=True)
        for k in (10, 1000):
            for e in ["perwindow", "recompute", "rowstackrt", "compact"]:
                if st.has(K=K, k=k, engine=e):
                    continue
                r = call(reps=1, mode="window", stream=path, regex="A(B|C)*D", tau=tau, slide=tau // k, engine=e, keyed=1, budget=40, calib=CALIB)
                rec = real_record(r, K=K, k=k, engine=e, tau=tau, slide=tau // k, events=N)
                st.add(rec)
                print(f"[keys] K={K} k={k} {e}: {rec.get('throughput', 0):.4g} ev/s {rec.get('peak_bytes', 0)} B rss={rec.get('rss_peak', 0)} {rec.get('skipped') or ''}", flush=True)
        os.remove(path)  # 340 MB each; regenerated (same seed) if needed
        if os.path.exists(side):
            os.remove(side)


# --------------------------------------------------------------------------------------------- out-of-order
def ooo():
    check_power()
    st = Store("ooo", ["stream", "tau", "delay", "param", "late_pct", "mode", "q"])
    syn = "synthetic:3000000:ABCD:0:7"
    runs = []
    for delay, params in (("exp", [10, 100, 1000]), ("pareto", [1.5, 2.5])):
        for p in params:
            for late in (10, 50):
                runs.append((syn, 10000, delay, p, late))
    runs.append((stream("citibike_2023_07.bin"), 3600000, "value", 60000, 100))
    runs.append((stream("citibike_2023_07.bin"), 86400000, "value", 60000, 100))
    for strm, tau, delay, p, late in runs:
        base = dict(regex="A(B|C)*D" if strm == syn else "E(H|K)*E", stream=strm, tau=tau, delay=delay, late_pct=late, truth=1, sample=64, unique=1,
                    span=128 if strm == syn else 60000)
        if delay == "exp":
            base["mean"] = p
        elif delay == "pareto":
            base.update(xm=10, alpha=p)
        else:
            base["value_scale"] = p
        modes = [("inorder", None), ("ooo", None), ("fiba", None)] + [("kslack", q) for q in (0.9, 0.99, 0.999)] + [("ooo_at_K", q) for q in (0.9, 0.99, 0.999)]
        Ks = {}
        for mode, q in modes:
            if st.has(stream=strm, tau=tau, delay=delay, param=p, late_pct=late, mode=mode, q=q):
                continue
            kw = dict(base)
            if mode == "kslack":
                kw.update(mode="kslack", kslack_q=q)
            elif mode == "ooo_at_K":
                prev = [x for x in st.data if x["stream"] == strm and x["tau"] == tau and x["delay"] == delay and x["param"] == p and x["late_pct"] == late and x["mode"] == "kslack" and x["q"] == q]
                if not prev:
                    continue
                kw.update(mode="ooo", ooo_delay=prev[0]["K"])
            else:
                kw.update(mode=mode)
            r = call(tool="bench_ooo", reps=3, **kw)
            rec = {"stream": strm, "tau": tau, "delay": delay, "param": p, "late_pct": late, "mode": mode, "q": q, **{k: v for k, v in r.items() if k not in ("bench",)}}
            st.add(rec)
            print(f"[ooo] {os.path.basename(strm)} {delay}={p} late={late}% {mode} q={q}: {r.get('throughput', 0):.4g} ev/s dropped={r.get('dropped')} "
                  f"exact={r.get('frac_exact', 0):.3f} bits={r.get('bits_mean', 0):.3g} K={r.get('K')}", flush=True)


# --------------------------------------------------------------------------------------------- SUM / AVG
def sumavg():
    check_power()
    st = Store("sum", ["regex", "tau", "slide", "engine", "weighted"])
    path = stream("citibike_2023_07.bin")
    for rx in ("E(H|K)*E", "(E|B|F)+CEHF"):
        for tau, sl in ((HOUR, MIN), (HOUR, SEC), (DAY, SEC)):
            for e in ("perwindow", "recompute", "rowstackrt"):
                for w in (0, 1):
                    if st.has(regex=rx, tau=tau, slide=sl, engine=e, weighted=w):
                        continue
                    r = call(mode="window", stream=path, regex=rx, tau=ticks(tau, 1e-3), slide=ticks(sl, 1e-3), engine=e, weighted=w, budget=10)
                    rec = real_record(r, regex=rx, tau=tau, slide=sl, engine=e, weighted=w)
                    rec["last"] = r.get("last")
                    st.add(rec)
                    print(f"[sum] {rx} tau={tau} s={sl} {e} weighted={w}: {rec.get('throughput', 0):.4g} ev/s", flush=True)


# --------------------------------------------------------------------------------------------- match semantics
SEM_STREAM = "synthetic:4000000:ABCDEFGH:0:1"   # the stream of the first harness's e13 (results/e13_semantics.json)
SEM_CASES = [("A!BC", "any"), ("A(!BC)*D", "any"), ("A![BC]D!AE", "any"), ("A(B|C)*D", "next"), ("AB+C", "contiguous")]


def sem():
    """Table tab:semantics re-measured with bench_v2 (2026-11-22): steady-state rate after the first full window,
    10 s budget, instead of the first harness's whole-run rate.  Window semantics, slide 1 (one result per event);
    per-start counters up to tau = 10^5 as in e13 (filling 10^6 takes minutes)."""
    check_power()
    st = Store("sem", ["regex", "policy", "tau", "engine"])
    for q, pol in SEM_CASES:
        for tau in (100, 1_000, 10_000, 100_000, 1_000_000):
            for e in ("rowstackrt", "perstart"):
                if (e == "perstart" and tau > 100_000) or st.has(regex=q, policy=pol, tau=tau, engine=e):
                    continue
                r = call(mode="window", stream=SEM_STREAM, regex=q, policy=pol, tau=tau, slide=1, engine=e, num="xfloat", budget=10)
                rec = real_record(r, regex=q, policy=pol, tau=tau, engine=e)
                rec["last"] = r.get("last")
                st.add(rec)
                print(f"[sem] {q} {pol} tau={tau} {e}: {rec.get('throughput', 0):.4g} ev/s, events {rec.get('processed')}/{rec.get('events')}, "
                      f"truncated {rec.get('truncated')}, unfilled {rec.get('unfilled')}", flush=True)


# --------------------------------------------------------------------------------------------- alerts: fine vs coarse slides
def alerts():
    """Per-symbol threshold alerts and top-10 rankings on DEBS'22: 5-minute windows sliding every second (reference)
    against coarser slides down to the tumbling window the challenge used."""
    check_power()
    import numpy as np
    path = stream("debs2022.bin")
    out = []
    tmp = os.path.join(RES, "_alerts")
    os.makedirs(tmp, exist_ok=True)
    tau = 5 * 60 * 1000
    dumps = {}
    for sl in (1000, 10000, 60000, 300000):
        f = os.path.join(tmp, f"dump_{sl}.bin")
        if not os.path.exists(f):  # written under another name and renamed when complete (an interrupted run redoes it)
            once(mode="window", stream=path, regex="D+U+", tau=tau, slide=sl, engine="rowstackrt", keyed=1, dump=f + ".part")
            os.replace(f + ".part", f)
        raw = np.fromfile(f, dtype=np.dtype([("T", "<u8"), ("key", "<u4"), ("l", "<f8")]))
        dumps[sl] = raw
    ref = dumps[1000]
    finite = np.isfinite(ref["l"])
    for qtl in (0.99, 0.999):
        theta = float(np.quantile(ref["l"][finite], qtl))
        # reference episodes per key: maximal runs of consecutive 1-second boundaries with count >= theta
        hot = ref[finite & (ref["l"] >= theta)]
        order = np.lexsort((hot["T"], hot["key"]))
        hot = hot[order]
        eps = []
        for i in range(len(hot)):
            if i == 0 or hot["key"][i] != hot["key"][i - 1] or hot["T"][i] != hot["T"][i - 1] + 1000:
                eps.append([int(hot["key"][i]), int(hot["T"][i]), int(hot["T"][i])])
            else:
                eps[-1][2] = int(hot["T"][i])
        for sl, d in dumps.items():
            got = d[np.isfinite(d["l"]) & (d["l"] >= theta)]
            by_key = {}
            for k, T in zip(got["key"], got["T"]):
                by_key.setdefault(int(k), []).append(int(T))
            for k in by_key:
                by_key[k].sort()
            missed, delays = 0, []
            import bisect
            for k, a, b in eps:
                lst = by_key.get(k, [])
                j = bisect.bisect_left(lst, a)
                if j < len(lst) and lst[j] <= b:
                    delays.append(lst[j] - a)
                else:
                    missed += 1
            out.append({"theta_quantile": qtl, "theta_log2": theta, "slide_ms": sl, "episodes": len(eps), "missed": missed, "miss_rate": missed / max(1, len(eps)),
                        "delay_mean_ms": float(np.mean(delays)) if delays else None, "delay_p90_ms": float(np.quantile(delays, 0.9)) if delays else None})
            print(f"[alerts] q={qtl} slide={sl}ms: {len(eps)} episodes, missed {missed} ({missed / max(1, len(eps)):.1%}), mean delay {out[-1]['delay_mean_ms']}", flush=True)
    # top-10 precision: at reference boundaries (every 10 s) the 10 symbols with the largest counts
    Tref = np.unique(ref["T"])[::10]
    for sl, d in dumps.items():
        precs = []
        bounds = np.unique(d["T"])
        for t in Tref:
            r = ref[ref["T"] == t]
            if len(r) < 10:
                continue
            top_ref = set(r["key"][np.argsort(-r["l"])[:10]].tolist())
            j = np.searchsorted(bounds, t, side="right") - 1
            if j < 0:
                continue
            c = d[d["T"] == bounds[j]]
            top_c = set(c["key"][np.argsort(-c["l"])[:10]].tolist())
            precs.append(len(top_ref & top_c) / 10)
        out.append({"metric": "precision@10", "slide_ms": sl, "mean": float(np.mean(precs)) if precs else None, "points": len(precs)})
        print(f"[alerts] precision@10 slide={sl}ms: {out[-1]['mean']}", flush=True)
    save("alerts", out)


# --------------------------------------------------------------------------------------------- multi-query
MULTI_REGEXES = ["E(H|K)*E", "(E|B|F)+CEHF", "C(D|E)*C", "A(B|C)*D", "I+J", "K(J|I)*K", "D(E|F)+G", "H(I|J)*H", "AB+C", "E(F|G)*H", "(C|D)E+F",
                 "J(K|A)*B", "GH+I", "B(C|D)*E", "F(G|H)+I", "(A|K)J*E"]


def multi():
    check_power()
    st = Store("multi", ["Q", "engine", "shared", "slide"])
    path = stream("citibike_2023_07.bin")
    for sl in (SEC, MIN):
        for Q in (1, 2, 4, 8, 16):
            for e, sh in (("perwindow", 0), ("recompute", 1), ("rowstack", 0), ("rowstack", 1), ("rowstackrt", 0), ("rowstackrt", 1)):
                if st.has(Q=Q, engine=e, shared=sh, slide=sl):
                    continue
                r = call(mode="multi", stream=path, regexes=";".join(MULTI_REGEXES[:Q]), tau=ticks(HOUR, 1e-3), slide=ticks(sl, 1e-3), engine=e, shared=sh, budget=10)
                rec = real_record(r, Q=Q, engine=e, shared=sh, slide=sl)
                st.add(rec)
                print(f"[multi] Q={Q} slide={sl} {e} shared={sh}: {rec.get('throughput', 0):.4g} ev/s {rec.get('peak_bytes', 0)} B", flush=True)


# --------------------------------------------------------------------------------------------- multicore
def cores():
    check_power()
    st = Store("cores", ["dataset", "threads", "engine"])
    for ds, rx, tau, sl in (("gcluster", "SC+(F|E)", HOUR, SEC), ("rees46", "V+C+P", HOUR, SEC)):
        cfg = REAL[ds]
        for T in (1, 2, 4, 6, 8, 12):
            for e in ("perwindow", "rowstack", "rowstackrt", "compact", "optk"):
                if st.has(dataset=ds, threads=T, engine=e):
                    continue
                r = call(mode="window", stream=stream(cfg["file"]), regex=rx, tau=ticks(tau, cfg["unit"]), slide=ticks(sl, cfg["unit"]), engine=e, keyed=1, threads=T, budget=30, calib=CALIB)
                rec = real_record(r, dataset=ds, threads=T, engine=e, regex=rx, tau_s=tau, slide_s=sl)
                st.add(rec)
                print(f"[cores] {ds} T={T} {e}: {rec.get('throughput', 0):.4g} ev/s", flush=True)


# --------------------------------------------------------------------------------------------- latency (run last)
def lat():
    check_power()
    st = Store("lat", ["workload", "engine"])
    for name, kw in (("citibike-24h-1s", dict(mode="window", stream=stream("citibike_2023_07.bin"), regex="E(H|K)*E", tau=86400000, slide=1000)),
                     ("citibike-span-1h", dict(mode="span", stream=stream("citibike_2023_07.bin"), regex="E(H|K)*E", tau=3600000)),
                     ("mmpp-n3", dict(mode="window", stream=stream("mmpp.bin"), regex="A(B|C)*D", tau=10000, slide=1, limit=8000000))):
        for e in ("perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "rowstackrt_v1", "inverse"):
            if st.has(workload=name, engine=e):
                continue
            num = "bigint" if e == "inverse" else "xfloat"
            if kw["mode"] == "span" and e == "perwindow":
                continue
            r = call(reps=3, engine=e, num=num, latency=1, budget=10, **kw)
            rec = real_record(r, workload=name, engine=e, num=num)
            st.add(rec)
            print(f"[lat] {name} {e}: {rec.get('latency')}", flush=True)


# --------------------------------------------------------------------------------------------- SuSe at equal memory
def once_rss(tool, **kw):
    """One run under /usr/bin/time -l: (JSON result, peak resident set size in bytes)."""
    cmd = ["/usr/bin/time", "-l", os.path.join(B, tool)] + [f"{k}={v}" for k, v in kw.items()]
    check_power()
    out = subprocess.run(cmd, capture_output=True, text=True)
    check_power()
    if out.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip()[-2000:]}")
    m = re.search(r"(\d+)\s+maximum resident set size", out.stderr)
    return json.loads(out.stdout), (int(m.group(1)) if m else None)


def suse_mem():
    """Memory against error.  SuSe (authors' code, arbitrary-precision counters, as in v1 E10) keeps a counter vector
    per event of the time window besides its |S| summary entries; the exact engine buffers the window; the magnitude
    histogram keeps O(eps^-1 log m) rows.  Peak RSS of each process (all read the same prefix: SuSe from stdin, ours
    from a file holding only the prefix), engine state where measured, and the error at the evaluation timestamps.
    Citi Bike in SuSe's row order (their benchmark stream), query Q0, time-to-live = stream length."""
    check_power()
    st = Store("suse_mem", ["tau", "engine", "param"])
    suse_bin = os.path.join(ROOT, "baselines", "suse_unbounded", "build", "summary_selector_unbounded")
    strm, probs = os.path.join(ROOT, "data", "citibike.stream"), os.path.join(ROOT, "data", "citibike.probs")
    n, q = (3_000 if DRY else 40_000), "E(H|K)*E"
    eval_ts = [int(n * (i + 1) / 20) for i in range(20)]
    data = " ".join(open(strm).read().split()[: 2 * n])
    prefix = os.path.join(RES, "_suse_prefix.stream")
    open(prefix, "w").write(data + "\n")
    l10 = math.log10(2)
    for tau in ((500,) if DRY else (1000, 4000, 16000)):
        ev = ",".join(map(str, eval_ts))
        ex, ex_rss = once_rss("bench_span", regex=q, stream=prefix, tau=tau, eval=ev, engine="rowstackrt", num="xfloat", stats="exact")
        truth = dict(zip(eval_ts, ex["obs_log2"]))
        if not st.has(tau=tau, engine="exact", param=None):
            st.add({"tau": tau, "engine": "exact", "param": None, "bytes": ex["peak_bytes"], "rss": ex_rss, "max_window": ex["max_window"], "throughput": ex["throughput"],
                    "err_log10_median": 0.0, "certified": True, "truth_final_log10": ex["total_log2"] * l10})
        if not st.has(tau=tau, engine="exact_bigint", param=None):
            eb, eb_rss = once_rss("bench_span", regex=q, stream=prefix, tau=tau, eval=ev, engine="inverse", num="bigint", stats="exact")
            st.add({"tau": tau, "engine": "exact_bigint", "param": None, "bytes": eb["peak_bytes"], "rss": eb_rss, "throughput": eb["throughput"], "err_log10_median": 0.0, "certified": True})
        for S in (100, 500, 2000):
            if st.has(tau=tau, engine="suse", param=S):
                continue
            rep = os.path.join(RES, f"_suse_{os.getpid()}.json")
            cmd = ["/usr/bin/time", "-l", suse_bin, f"--query={q}", "--strategy=suse", f"--probabilities-file={probs}", f"--summary-size={S}", f"--time-window-size={tau}",
                   "--evaluation-timestamps=" + ev, f"--report={rep}", "--seed=1"]
            t0 = time.time()
            check_power()
            pr = subprocess.run(cmd, input=data, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
            wall = time.time() - t0
            check_power()
            m = re.search(r"(\d+)\s+maximum resident set size", pr.stderr)
            sr = json.load(open(rep))
            os.remove(rep)
            gaps = sorted(truth[t] * l10 - (math.log10(int(v)) if int(v) > 0 else 0.0) for t, v in zip(sr["observed_timestamps"], sr["observed_matches"]) if truth.get(t, -1) > 0)
            st.add({"tau": tau, "engine": "suse", "param": S, "rss": int(m.group(1)) if m else None, "throughput": sr["processed_events"] / (sr["runtime_ns"] / 1e9),
                    "wall_s": wall, "err_log10_median": gaps[len(gaps) // 2] if gaps else None, "err_log10_max": gaps[-1] if gaps else None, "certified": False})
            print(f"[suse_mem] tau={tau} |S|={S}: rss={st.data[-1]['rss']} B, median gap {st.data[-1]['err_log10_median']} orders", flush=True)
        for eps in (0.2, 0.05, 0.01, 0.001):
            if st.has(tau=tau, engine="vsh", param=eps):
                continue
            v, v_rss = once_rss("bench_span", regex=q, stream=prefix, tau=tau, eval=ev, engine="vsh", mode="power", eps=eps, num="xfloat", stats="exact")
            errs = sorted(abs(tr - lo) * l10 for lo, tr in zip(v["obs_log2"], ex["obs_log2"]) if tr > 0)
            widths = sorted((hi - lo) * l10 for lo, hi in zip(v["obs_log2"], v["obs_hi_log2"]))
            brk = all(lo <= tr * (1 + 1e-9) + 1e-9 and tr <= hi * (1 + 1e-9) + 1e-9 for lo, hi, tr in zip(v["obs_log2"], v["obs_hi_log2"], ex["obs_log2"]))
            st.add({"tau": tau, "engine": "vsh", "param": eps, "bytes": v["peak_bytes"], "rss": v_rss, "throughput": v["throughput"], "err_log10_median": errs[len(errs) // 2] if errs else None,
                    "err_log10_max": errs[-1] if errs else None, "width_log10_max": widths[-1] if widths else None, "certified": brk})
    os.remove(prefix)
    print("[suse_mem] done", flush=True)


# --------------------------------------------------------------------------------------------- window size and slide (steady state)
SCAL_REGEXES = ["ABCD", "A(B|C)*D"]
SCAL_TAUS = [100, 1000, 10000, 100000, 1000000]
SCAL_KS = [1, 2, 5, 10, 20, 30, 60, 100, 300, 1000, 3000, 10000, 30000, 100000]
SCAL_W = 100000
# (engine, num, exact); inverse/u128 is reported not applicable by bench_v2 where eviction needs halvings (self-loops)
SCAL_SPAN = [("perstart", "xfloat", 0), ("perevent", "xfloat", 0), ("recompute", "xfloat", 0), ("generic", "xfloat", 0), ("rowstack", "xfloat", 0),
             ("rowstackrt", "xfloat", 0), ("inverse", "bigint", 1), ("inverse", "u128", 1), ("opt", "auto", 0), ("opt", "auto", 1)]
SCAL_WINDOW = [("perwindow", "xfloat", 0), ("perstart", "xfloat", 0), ("recompute", "xfloat", 0), ("rowstack", "xfloat", 0), ("rowstackrt", "xfloat", 0),
               ("inverse", "bigint", 1), ("inverse", "u128", 1), ("opt", "auto", 0), ("opt", "auto", 1)]


def scal(budget=3):
    """Window size and slide on the evaluation stream (uniform, 8 symbols, disjoint from the calibration stream), every plan
    and Abax-Opt (float and exact), in the steady state like every other v2 experiment.  Part "size": span semantics,
    tau = 10^2..10^6 (v1 fig_window).  Part "slide": window semantics, tau = 10^5, k = tau/slide = 1..10^5 (v1 fig_slide);
    the dense grid for k <= 100 locates the crossover between per-window counters and RowStack-RT.  Plans whose first
    window does not fill within fill_cap are kept, flagged "unfilled" by bench_v2."""
    check_power()
    ensure_streams()
    st = Store("scal", ["part", "regex", "tau", "slide", "engine", "num", "exact"])
    path = stream("eval_uniform.bin")
    jobs = []
    for rx in SCAL_REGEXES:
        for tau in SCAL_TAUS:
            jobs += [("size", "span", rx, tau, 1, e, num, ex) for e, num, ex in SCAL_SPAN]
        for k in SCAL_KS:
            jobs += [("slide", "window", rx, SCAL_W, SCAL_W // k, e, num, ex) for e, num, ex in SCAL_WINDOW]
    for part, mode, rx, tau, sl, e, num, ex in jobs:
        if st.has(part=part, regex=rx, tau=tau, slide=sl, engine=e, num=num, exact=ex):
            continue
        kw = dict(mode=mode, stream=path, regex=rx, tau=tau, slide=sl, engine=e, budget=budget)
        kw.update(dict(exact=ex, calib=CALIB) if e == "opt" else dict(num=num))
        # timeout: bench_v2 checks fill_cap every 4,096 events, which per-event counters (quadratic in the window) take
        # hours to reach from tau = 10^5 on; such a run is recorded as "timeout" (did not fill its first window in 5 min)
        r = call(timeout=300, **kw)
        rec = real_record(r, part=part, mode=mode, regex=rx, tau=tau, slide=sl, k=(tau // sl) if mode == "window" else None, engine=e, num=num, exact=ex)
        st.add(rec)
        print(f"[scal] {part} {rx} tau={tau} s={sl} {e}/{num}{'/exact' if ex and e == 'opt' else ''}: {rec.get('throughput', 0):.4g} ev/s "
              f"{rec.get('peak_bytes', 0)} B {'UNFILLED' if rec.get('unfilled') else ''} {'n/a' if rec.get('applicable') is False else ''} {rec.get('chosen') or ''}", flush=True)


# --------------------------------------------------------------------------------------------- partitioned queries, final binary
# The keyed parts of real, fresh and keys once more, with every keyed plan of the final binary: RowStack added, and
# Abax-Opt for partitioned queries (engine optk: per-query selection from per-key statistics, see bench_v2.cpp).
# All plans of a setting are measured with the same binary; the first measurement (keyed records of real, fresh and
# keys, earlier binary, without optk) is kept as a reproducibility check.
KEYED_ENGINES2 = ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "compact", "optk"]


def realk(budget=10):
    check_power()
    st = Store("realk", ["dataset", "regex", "tau_s", "slide_s", "engine"])
    for ds, cfg in REAL.items():
        path = stream(cfg["file"])
        if not cfg["keyed"] or not os.path.exists(path):
            continue
        u = cfg["unit"]
        for rx in cfg["keyed"]:
            for tau, sl in cfg["prior"] + cfg["large"]:
                for e in KEYED_ENGINES2:
                    if st.has(dataset=ds, regex=rx, tau_s=tau, slide_s=sl, engine=e):
                        continue
                    kw = dict(mode="window", stream=path, regex=rx, tau=ticks(tau, u), slide=ticks(sl, u), engine=e, budget=budget, keyed=1, calib=CALIB)
                    r = call(**kw)
                    rec = real_record(r, dataset=ds, keyed=True, mode="window", regex=rx, tau_s=tau, slide_s=sl, engine=e, tau=kw["tau"], slide=kw["slide"],
                                      k=math.ceil(tau / sl), setting="prior" if (tau, sl) in cfg["prior"] else "large")
                    st.add(rec)
                    print(f"[realk] {ds} {rx} tau={tau}s slide={sl}s {e}: {rec.get('throughput', 0):.4g} ev/s {rec.get('peak_bytes', 0)} B "
                          f"{'TRUNC' if rec.get('truncated') else ''} {rec.get('chosen') or ''} {rec.get('skipped') or ''}", flush=True)


def freshk(budget=8):
    check_power()
    st = Store("freshk", ["dataset", "regex", "tau_s", "slide_s", "engine"])
    for ds, keyed, rx, tau in FRESH:
        cfg = REAL[ds]
        path, u = stream(cfg["file"]), cfg["unit"]
        if not keyed or not os.path.exists(path):
            continue
        for sl in FRESH_SLIDES:
            if sl > tau / 2 or sl < u:
                continue
            for e in KEYED_ENGINES2:
                if st.has(dataset=ds, regex=rx, tau_s=tau, slide_s=sl, engine=e):
                    continue
                kw = dict(mode="window", stream=path, regex=rx, tau=ticks(tau, u), slide=ticks(sl, u), engine=e, budget=budget, keyed=1, calib=CALIB)
                r = call(reps=1, **kw)
                rec = real_record(r, dataset=ds, keyed=True, regex=rx, tau_s=tau, slide_s=sl, engine=e, k=math.ceil(tau / sl))
                st.add(rec)
                print(f"[freshk] {ds} {rx} tau={tau}s slide={sl}s {e}: {rec.get('throughput', 0):.4g} ev/s {rec.get('chosen') or ''}", flush=True)


def keysk():
    check_power()
    gen = [sys.executable, "-I", os.path.join(ROOT, "experiments", "v2", "gen_streams.py")]
    st = Store("keysk", ["K", "k", "engine"])
    N, tau = (200_000 if DRY else 20_000_000), 2_000_000
    for K in KEY_COUNTS:
        todo = [(k, e) for k in (10, 1000) for e in KEYED_ENGINES2 if not st.has(K=K, k=k, engine=e)]
        if not todo:
            continue
        path = os.path.join(RES, f"keys_{K}.bin") if DRY else stream(f"keys_{K}.bin")
        side = os.path.splitext(path)[0] + ".json"  # written after the events: its presence marks a complete stream
        if not (os.path.exists(path) and os.path.exists(side)):
            subprocess.run(gen + ["keyed", path, str(N), str(K), "1", "0", "ABCD", "5"], check=True, capture_output=True)
        for k, e in todo:
            r = call(reps=1, mode="window", stream=path, regex="A(B|C)*D", tau=tau, slide=tau // k, engine=e, keyed=1, budget=40, calib=CALIB)
            rec = real_record(r, K=K, k=k, engine=e, tau=tau, slide=tau // k, events=N)
            st.add(rec)
            print(f"[keysk] K={K} k={k} {e}: {rec.get('throughput', 0):.4g} ev/s {rec.get('peak_bytes', 0)} B rss={rec.get('rss_peak', 0)} {rec.get('chosen') or ''} "
                  f"{rec.get('skipped') or ''}", flush=True)
        os.remove(path)  # 340 MB each; regenerated (same seed) if needed
        if os.path.exists(side):
            os.remove(side)


EXPERIMENTS = {"cal": cal, "reunits": reunits, "fit": fit_calibration, "sel": sel, "abl": abl, "real": real, "fresh": fresh, "burst": burst, "keys": keys, "ooo": ooo,
               "sum": sumavg, "sem": sem, "alerts": alerts, "multi": multi, "cores": cores, "lat": lat, "suse_mem": suse_mem, "scal": scal,
               "realk": realk, "freshk": freshk, "keysk": keysk}

if __name__ == "__main__":
    import traceback
    failed = []
    for name in sys.argv[1:]:
        t = time.time()
        try:
            EXPERIMENTS[name]()
            print(f"[done] {name} in {time.time() - t:.0f} s", flush=True)
        except SystemExit:
            raise
        except Exception:  # one broken experiment does not stop the queue
            traceback.print_exc()
            failed.append(name)
            print(f"[failed] {name} after {time.time() - t:.0f} s", flush=True)
    if failed:
        sys.exit("failed: " + " ".join(failed))
