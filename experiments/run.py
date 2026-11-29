"""Experiment orchestrator.  usage: python3 experiments/run.py <experiment> [...]

Every experiment writes results/<name>.json.  Runs are sequential and single-threaded.  Slow baselines are run on a
prefix of the stream whose length is grown until a run takes at least MIN_SECONDS (their cost per event is
stationary once the window is full, so the measured rate does not depend on the prefix length).
Every timed measurement is repeated: REPS runs (separate processes), REPS_LONG if one run takes LONG_SECONDS or
more.  The record that is stored is the run with the median time; "runs" lists the throughput of all runs.
Before each experiment the power source is checked (macOS laptops): on battery below MIN_BATTERY percent the script
refuses to start.  Set ABAX_NO_POWER_CHECK=1 to skip the check.
"""
import json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("ABAX_BUILD", os.path.join(ROOT, "build"))
RES = os.path.join(ROOT, "results")
SUSE_BUILD = os.environ.get("SUSE_BUILD", os.path.join(ROOT, "baselines", "suse", "build"))   # scripts/setup_suse.sh
SUSE_BIN = os.path.join(SUSE_BUILD, "summary_selector_wide")   # authors' code, 512-bit counters
if not os.path.exists(SUSE_BIN):   # layout of the working copy the paper was written in
    SUSE_BIN = os.path.join(os.path.dirname(ROOT), "suse-baseline-2026-11-06", "build", "out", "summary_selector_plus_wide")
MIN_SECONDS, MAX_SECONDS, MIN_BATTERY = 1.0, 60.0, 35
REPS, REPS_LONG, LONG_SECONDS = int(os.environ.get("ABAX_REPS", 5)), int(os.environ.get("ABAX_REPS_LONG", 3)), 10.0


def battery():
    """(percent, on AC) on a Mac laptop; None where pmset is unavailable or reports no battery."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    m = re.search(r"(\d+)%", out)
    return (int(m.group(1)), "AC Power" in out) if m else None


def check_power():
    b = battery()
    if b is None or os.environ.get("ABAX_NO_POWER_CHECK"):
        return
    pct, ac = b
    print(f"[power] {pct}% {'AC' if ac else 'battery'}", flush=True)
    if not ac and pct < MIN_BATTERY:
        sys.exit(f"battery at {pct}% and not charging: refusing to run experiments")


def once(tool, timeout=None, **kw):
    cmd = [os.path.join(B, tool)] + [f"{k}={v}" for k, v in kw.items()]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"timeout": True, **kw}
    if out.returncode:
        raise RuntimeError(f"{cmd}: {out.stderr}")
    return json.loads(out.stdout)


def median_latency(runs):
    """Per-percentile median over the runs of a latency measurement."""
    lats = [r["latency"] for r in runs if r.get("latency")]
    if not lats:
        return None
    return {k: sorted(l[k] for l in lats)[len(lats) // 2] for k in lats[0]}


def repeated(first, tool, timeout=None, **kw):
    """Repeat a measurement whose first run is `first`; return the run with the median time, with all rates in "runs"."""
    if first.get("timeout") or not first.get("applicable", True) or "seconds" not in first:
        return first
    n = REPS if first["seconds"] < LONG_SECONDS else REPS_LONG
    runs = [first]
    while len(runs) < n:
        r = once(tool, timeout=timeout, **kw)
        if r.get("timeout"):
            break
        runs.append(r)
    runs.sort(key=lambda r: r["seconds"])
    med = dict(runs[(len(runs) - 1) // 2])
    med["runs"] = [r["throughput"] for r in runs]
    if med.get("latency"):
        med["latency"] = median_latency(runs)
    return med


def call(tool, timeout=None, **kw):
    """A timed benchmark run, repeated (see the module docstring).  stats=exact is requested once, untimed."""
    exact = kw.pop("stats", None)
    r = repeated(once(tool, timeout=timeout, **kw), tool, timeout=timeout, **kw)
    if exact and "seconds" in r:
        x = once(tool, timeout=timeout, stats=exact, **kw)
        r.update(peak_bytes=x["peak_bytes"], max_window=x.get("max_window", r.get("max_window")), stats=exact)
    return r


def adaptive(tool, total, start, **kw):
    """Run on growing prefixes until the run is long enough to time reliably."""
    limit = min(total, start)
    while True:
        r = once(tool, timeout=MAX_SECONDS * 4, limit=limit, **kw)
        if r.get("timeout") or not r.get("applicable", True):
            return r
        if r["seconds"] >= MIN_SECONDS or limit >= total:
            return repeated(r, tool, timeout=MAX_SECONDS * 4, limit=limit, **kw)
        grow = 4 if r["seconds"] > 0.05 else 16
        limit = min(total, limit * grow)


# ONLY=engine1,engine2 re-runs just these engines and merges the new records into the existing result file
# (used after a change to one engine, so that the slow baselines do not have to be repeated).
ONLY = set(filter(None, os.environ.get("ONLY", "").split(",")))
KEY_FIELDS = ("exp", "query", "kind", "length", "tau", "w", "slide", "engine", "num", "beta")


def wanted(engine):
    return not ONLY or engine in ONLY


def save(name, data):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name + ".json")
    if ONLY and os.path.exists(path):
        key = lambda r: tuple(r.get(k) for k in KEY_FIELDS)
        fresh = {key(r): r for r in data}
        merged = [fresh.pop(key(r), r) for r in json.load(open(path))]
        data = merged + list(fresh.values())
    json.dump(data, open(path, "w"), indent=1)
    print(f"[saved] results/{name}.json ({len(data)} records)", flush=True)


def brief(r):
    if r.get("timeout"):
        return "timeout"
    if not r.get("applicable", True):
        return "n/a"
    return f"{r['throughput']:.3g} ev/s ({r['events']} ev, {r['seconds']:.2f}s, {r['peak_bytes']} B)"


# --------------------------------------------------------------------------------------------- E2: window size
def e2_window_size():
    """Span semantics, throughput and memory versus the time window tau (synthetic stream, 8 symbols, uniform)."""
    N = 4_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    engines = [("rowstackrt", "xfloat"), ("rowstack", "xfloat"), ("inverse", "bigint"), ("inverse", "u128"), ("generic", "xfloat"),
               ("perstart", "xfloat"), ("perevent", "xfloat"), ("recompute", "xfloat")]
    slow_cap = {"perevent": 2_000, "perstart": 1_000_000, "recompute": 1_000_000, "generic": 10**9}
    out = []
    for q in ["ABCD", "A(B|C)*D"]:
        for tau in [100, 1_000, 10_000, 100_000, 1_000_000]:
            for eng, num in engines:
                if tau > slow_cap.get(eng, 10**9) or not wanted(eng):
                    continue
                if eng == "inverse" and num == "bigint" and q == "A(B|C)*D" and tau > 100_000:
                    pass  # still run: exact arithmetic on ~tau/2-bit numbers
                r = adaptive("bench_span", N, max(8 * tau, 50_000), regex=q, stream=stream, tau=tau, engine=eng, num=num)
                r.update(exp="e2", query=q, tau=tau, engine=eng, num=num)
                out.append(r)
                print(f"e2 {q:10s} tau={tau:8d} {eng:11s}/{num:6s} {brief(r)}", flush=True)
            save("e2_window_size", out)
    return out


# --------------------------------------------------------------------------------------------- E3: slide
def e3_slide():
    """Window semantics (WITHIN w SLIDE s): throughput versus the number k = w/s of overlapping windows."""
    N = 4_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    w = 100_000
    engines = [("rowstackrt", "xfloat"), ("inverse", "bigint"), ("inverse", "u128"), ("perwindow", "xfloat"), ("recompute", "xfloat"), ("perstart", "xfloat")]
    out = []
    for q in ["ABCD", "A(B|C)*D"]:
        for slide in [100_000, 10_000, 1_000, 100, 10, 1]:
            for eng, num in engines:
                if not wanted(eng):
                    continue
                r = adaptive("bench_window", N, 4 * w, regex=q, stream=stream, w=w, slide=slide, engine=eng, num=num)
                r.update(exp="e3", query=q, w=w, slide=slide, k=w // slide, engine=eng, num=num)
                out.append(r)
                print(f"e3 {q:10s} k={w // slide:6d} {eng:11s}/{num:6s} {brief(r)}", flush=True)
            save("e3_slide", out)
    return out


# --------------------------------------------------------------------------------------------- E4: automaton size
def e4_states():
    """Throughput and memory versus the number of automaton states (sequence patterns of growing length)."""
    N = 2_000_000
    alphabet = "ABCDEFGHIJKLMNOP"
    stream = f"synthetic:{N}:{alphabet}:0:1"
    tau = 20_000
    out = []
    for L in [2, 3, 4, 6, 8, 12, 16]:
        seqq = alphabet[:L]                                    # ABC...      (finite language, L+1 states)
        kq = alphabet[0] + "".join(f"{c}+" for c in alphabet[1:L - 1]) + alphabet[L - 1] if L > 2 else alphabet[:2]  # AB+C+...Z
        for label, q in (("sequence", seqq), ("kleene", kq)):
            for eng, num in [("rowstackrt", "xfloat"), ("rowstack", "xfloat"), ("inverse", "u128"), ("inverse", "bigint"), ("generic", "xfloat"), ("perstart", "xfloat")]:
                if (eng == "inverse" and ((num == "u128") != (label == "sequence"))) or not wanted(eng):
                    continue
                r = adaptive("bench_span", N, 200_000, regex=q, stream=stream, tau=tau, engine=eng, num=num)
                r.update(exp="e4", kind=label, length=L, query=q, tau=tau, engine=eng, num=num)
                out.append(r)
                print(f"e4 {label:8s} L={L:2d} {eng:11s}/{num:6s} {brief(r)}", flush=True)
        save("e4_states", out)
    return out


# --------------------------------------------------------------------------------------------- E5: numerics
def e5_numeric():
    out = []
    runs = [("A(B|C)*D", "synthetic:400000:ABCDEFGH:0:1", 100), ("A(B|C)*D", "synthetic:400000:ABCDEFGH:0:1", 10_000),
            ("ABCD", "synthetic:400000:ABCDEFGH:0:1", 10_000), ("ABCDEFGH", "synthetic:400000:ABCDEFGH:0:1", 100_000),
            ("D(E|C)*F", os.path.join(ROOT, "data", "nasdaq.stream"), 500), ("A(B|G)*A", os.path.join(ROOT, "data", "nasdaq.stream"), 10_000),
            ("E(H|K)*E", os.path.join(ROOT, "data", "citibike.stream"), 5_000)]
    for q, s, tau in runs:
        r = call("bench_numeric", regex=q, stream=s, tau=tau, samples=80, **({"limit": 400_000} if "citibike" in s else {}))
        r.update(exp="e5", stream=os.path.basename(s))
        out.append(r)
        print(f"e5 {q:10s} tau={tau:7d} " + "; ".join(f"{e['name']}: max {e['max_err']}" for e in r["engines"]), flush=True)
    save("e5_numeric", out)
    return out


# --------------------------------------------------------------------------------------------- E6: latency
def e6_latency():
    N = 4_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    out = []
    for q in ["ABCD", "A(B|C)*D"]:
        for tau in [10_000, 1_000_000]:
            for eng, num, extra in [("rowstack", "xfloat", {}), ("rowstackrt", "xfloat", {}), ("generic", "xfloat", {}),
                                    ("inverse", "u128", {}), ("inverse", "bigint", {}), ("perstart", "xfloat", {})]:
                if (eng == "perstart" and tau > 10_000) or not wanted(eng):
                    continue
                lim = N if eng != "perstart" else 400_000
                r = call("bench_span", timeout=600, regex=q, stream=stream, tau=tau, engine=eng, num=num, latency=1, limit=lim, **extra)
                r.update(exp="e6", query=q, tau=tau, engine=eng, num=num)
                out.append(r)
                print(f"e6 {q:10s} tau={tau:8d} {eng:11s}/{num:6s} {r.get('latency') if r.get('applicable', True) else 'n/a'}", flush=True)
            save("e6_latency", out)
    return out


# --------------------------------------------------------------------------------------------- E7 / E9: buffer-free
def e7_vsh_ratio():
    """Finite-language queries: exact (buffered) versus the vector smooth histogram with the ratio relation."""
    N = 20_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    out = []
    for q in ["ABC", "AB", "(A|B)C(D|E)"]:
        for tau in [1_000, 10_000, 100_000, 1_000_000, 10_000_000]:
            ex = call("bench_span", regex=q, stream=stream, tau=tau, engine="inverse", num="u128", full=1)
            ex.update(exp="e7", query=q, tau=tau, engine="inverse", num="u128")
            out.append(ex)
            print(f"e7 {q:12s} tau={tau:9d} exact      {brief(ex)}", flush=True)
            for beta in [0.1, 0.01, 0.001]:
                r = call("bench_span", regex=q, stream=stream, tau=tau, engine="vsh", mode="ratio", num="u128", beta=beta, full=1)
                lo, hi, tr = int(r["total"]), int(r["total_hi"]), int(ex["total"])
                r.update(exp="e7", query=q, tau=tau, engine="vsh", beta=beta, truth=str(tr), width=hi / lo - 1 if lo else None,
                         err_lower=(tr - lo) / tr if tr else 0.0, err_mid=abs((lo + hi) / 2 - tr) / tr if tr else 0.0, bracket=bool(lo <= tr <= hi))
                out.append(r)
                print(f"e7 {q:12s} tau={tau:9d} beta={beta:<6} {brief(r)} held={r['max_window']} width={r['width']:.2e} err_mid={r['err_mid']:.2e} bracket={r['bracket']}", flush=True)
            save("e7_smooth", out)
    return out


def e9_vsh_power():
    """Kleene queries: exact (buffered, floats) versus the vector smooth histogram with the power relation."""
    N = 20_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    out = []
    for q in ["A(B|C)*D", "AB+C+D"]:
        for tau in [1_000, 10_000, 100_000, 1_000_000, 10_000_000]:
            ex = call("bench_span", regex=q, stream=stream, tau=tau, engine="rowstackrt", num="xfloat")
            ex.update(exp="e9", query=q, tau=tau, engine="rowstackrt", num="xfloat")
            out.append(ex)
            print(f"e9 {q:10s} tau={tau:9d} exact      {brief(ex)} log2={ex['total_log2']:.3f}", flush=True)
            for eps in [0.1, 0.01]:
                r = call("bench_span", regex=q, stream=stream, tau=tau, engine="vsh", mode="power", num="xfloat", eps=eps)
                lo, hi, tr = r["total_log2"], r["total_hi_log2"], ex["total_log2"]
                r.update(exp="e9", query=q, tau=tau, engine="vsh", eps=eps, truth_log2=tr, width=1 - lo / hi, err_lower=(tr - lo) / tr,
                         bracket=bool(lo <= tr * (1 + 1e-9) and tr <= hi * (1 + 1e-9)))
                out.append(r)
                print(f"e9 {q:10s} tau={tau:9d} eps={eps:<5} {brief(r)} held={r['max_window']} exponent width={r['width']:.2e} err_lower={r['err_lower']:.2e} bracket={r['bracket']}", flush=True)
            save("e9_magnitude", out)
    return out


# --------------------------------------------------------------------------------------------- E1b: Citi Bike
def suse(query, stream, probs, summary, tau, eval_ts, strategy="suse", limit=None):
    rep = os.path.join(RES, f"_suse_tmp_{os.getpid()}.json")
    cmd = [SUSE_BIN, f"--query={query}", f"--strategy={strategy}", f"--probabilities-file={probs}", f"--summary-size={summary}",
           f"--time-window-size={tau}", "--evaluation-timestamps=" + ",".join(map(str, eval_ts)), f"--report={rep}", "--seed=1"]
    data = open(stream).read()
    if limit:
        data = " ".join(data.split()[: 2 * limit])
    t0 = time.time()
    subprocess.run(cmd, input=data, text=True, stdout=subprocess.DEVNULL, check=True)
    r = json.load(open(rep))
    os.remove(rep)
    r["wall_s"] = time.time() - t0
    return r


def e1b_citibike():
    """SuSe (authors' code, 512-bit counters) versus the exact answer on Citi Bike, authors' queries and parameters."""
    import math
    stream, probs = os.path.join(ROOT, "data", "citibike.stream"), os.path.join(ROOT, "data", "citibike.probs")
    n = 3_776_256
    cfgs = [("E(H|K)*E", s, t) for t in (100, 250, 500) for s in (250, 500)] + [("(E|B|F)+CEHF", 500, t) for t in (100, 250, 500)]
    eval_ts = [int(n * (i + 1) / 401) for i in range(400)]
    out = []
    for q, s, tau in cfgs:
        check_power()
        sr = suse(q, stream, probs, s, tau, eval_ts)
        ex = call("bench_span", regex=q, stream=stream, tau=tau, engine="inverse", num="bigint", full=1, stats="exact", eval=",".join(map(str, eval_ts)))
        if not ex["applicable"]:
            ex = call("bench_span", regex=q, stream=stream, tau=tau, engine="rowstackrt", num="bigint", full=1, stats="exact", eval=",".join(map(str, eval_ts)))
        xf = call("bench_span", regex=q, stream=stream, tau=tau, engine="rowstackrt", num="xfloat", stats="exact")
        truth = [int(x) for x in ex["obs"]]
        obs = [int(x) for x in sr["observed_matches"]]
        ts_obs = sr["observed_timestamps"]
        tmap = dict(zip(eval_ts, truth))
        rec = []
        for t, o in zip(ts_obs, obs):
            tr = tmap[t]
            if tr > 0:
                rec.append(math.log10(o) - math.log10(tr) if o > 0 else float("-inf"))
        rec.sort()
        row = {"exp": "e1b", "query": q, "summary": s, "tau": tau, "truth_final": ex["total"], "exact_engine": ex["engine"], "exact_throughput": ex["throughput"],
               "exact_peak_bytes": ex["peak_bytes"], "xf_throughput": xf["throughput"], "max_window": ex["max_window"],
               "suse_throughput": sr["processed_events"] / (sr["runtime_ns"] / 1e9), "suse_avg_latency_ns": sr["average_latency_ns"], "suse_max_latency_ns": sr["max_latency_ns"],
               "suse_final": str(sr["final_matches"]), "suse_median_log10_recall": rec[len(rec) // 2] if rec else None, "suse_best_log10_recall": rec[-1] if rec else None,
               "suse_exceeds_truth": sum(1 for t, o in zip(ts_obs, obs) if o > tmap[t]), "points": len(rec)}
        out.append(row)
        print(f"e1b {q:14s} |S|={s} tau={tau}: truth 1e{math.log10(int(ex['total'])):.1f}; ours {ex['throughput']:.3g} ev/s exact; SuSe {row['suse_throughput']:.3g} ev/s, "
              f"median recall 1e{row['suse_median_log10_recall']}, exceeds={row['suse_exceeds_truth']}", flush=True)
        save("e1b_citibike", out)
    return out


# --------------------------------------------------------------------------------------------- SuSe exact mode
def e2b_suse_exact():
    """Authors' StateSummary without summary selection (unbounded summary = exact), throughput versus tau."""
    stream = os.path.join(RES, "_synthetic_e2b.stream")
    import random
    rng = random.Random(1)
    n = 40_000
    with open(stream, "w") as f:
        f.write(" ".join(f"{rng.choice('ABCDEFGH')} {i + 1}" for i in range(n)))
    probs = os.path.join(RES, "_synthetic_e2b.probs")
    open(probs, "w").write(" ".join(f"{c} 0.125" for c in "ABCDEFGH"))
    out = []
    for q in ["ABCD", "A(B|C)*D"]:
        for tau, lim in [(100, 40_000), (300, 20_000), (1_000, 8_000), (3_000, 6_000)]:
            check_power()
            r = suse(q, stream, probs, lim + 10, tau, [lim], strategy="fifo", limit=lim)
            ours = call("bench_span", regex=q, stream=stream, tau=tau, engine="inverse", num="bigint", full=1, limit=lim)
            row = {"exp": "e2b", "query": q, "tau": tau, "events": lim, "suse_throughput": r["processed_events"] / (r["runtime_ns"] / 1e9),
                   "suse_avg_latency_ns": r["average_latency_ns"], "suse_final": str(r["final_matches"]), "ours_final": ours["total"], "agree": str(r["final_matches"]) == ours["total"]}
            out.append(row)
            print(f"e2b {q:10s} tau={tau:5d} SuSe exact mode {row['suse_throughput']:.3g} ev/s on {lim} events; agree with ours: {row['agree']}", flush=True)
            save("e2b_suse_exact", out)
    return out


# --------------------------------------------------------------------------------------------- E8: partitions
def e8_keyed():
    """PARTITION BY ticker on the time-ordered NASDAQ day (2,892 tickers, minute timestamps), span semantics."""
    stream = os.path.join(ROOT, "data", "nasdaq_keyed.stream")
    out = []
    for q in ["D(E|C)*F", "A(B|G)*A"]:
        for tau in [15, 60, 240, 480]:
            for eng, num in [("rowstackrt", "xfloat"), ("inverse", "bigint"), ("generic", "xfloat"), ("perstart", "xfloat"), ("perevent", "xfloat"), ("recompute", "xfloat")]:
                if not wanted(eng):
                    continue
                r = call("bench_keyed", regex=q, stream=stream, tau=tau, engine=eng, num=num, )
                r.update(exp="e8", query=q, tau=tau, engine=eng, num=num)
                out.append(r)
                print(f"e8 {q:10s} tau={tau:4d} {eng:11s}/{num:6s} {r['throughput']:.3g} ev/s, {r['peak_bytes'] / r['keys']:.0f} B/key, log2(total)={r['total_log2']:.3f}", flush=True)
    save("e8_keyed", out)
    return out


# --------------------------------------------------------------------------------------------- E10: summary regime
SUSE_UNBOUNDED = os.path.join(SUSE_BUILD, "summary_selector_unbounded")   # authors' code, arbitrary-precision counters
if not os.path.exists(SUSE_UNBOUNDED):
    SUSE_UNBOUNDED = os.path.join(ROOT, "baselines", "suse_unbounded", "build", "summary_selector_unbounded")


def e10_summary_regime():
    """Windows much larger than the summary (the regime SuSe is designed for): SuSe with arbitrary-precision counters
    versus the exact engine and the magnitude histogram, Citi Bike prefix, authors' query, |S| = 500."""
    import math
    stream, probs = os.path.join(ROOT, "data", "citibike.stream"), os.path.join(ROOT, "data", "citibike.probs")
    n, q, S = 60_000, "E(H|K)*E", 500
    eval_ts = [int(n * (i + 1) / 20) for i in range(20)]
    data = " ".join(open(stream).read().split()[: 2 * n])
    out = []
    for tau in [1_000, 2_500, 5_000, 10_000]:
        check_power()
        rep = os.path.join(RES, f"_suse_tmp_{os.getpid()}.json")
        cmd = [SUSE_UNBOUNDED, f"--query={q}", "--strategy=suse", f"--probabilities-file={probs}", f"--summary-size={S}", f"--time-window-size={tau}",
               "--evaluation-timestamps=" + ",".join(map(str, eval_ts)), f"--report={rep}", "--seed=1"]
        t0 = time.time()
        subprocess.run(cmd, input=data, text=True, stdout=subprocess.DEVNULL, check=True)
        wall = time.time() - t0
        sr = json.load(open(rep)); os.remove(rep)
        kw = dict(regex=q, stream=stream, limit=n, tau=tau, eval=",".join(map(str, eval_ts)), stats="exact")
        ex = call("bench_span", engine="rowstackrt", num="xfloat", **kw)
        l10 = math.log10(2)
        truth = dict(zip(eval_ts, ex["obs_log2"]))
        suse_obs = {t: (math.log10(int(v)) if int(v) > 0 else float("-inf")) for t, v in zip(sr["observed_timestamps"], sr["observed_matches"])}
        gaps = sorted(truth[t] * l10 - suse_obs[t] for t in suse_obs if truth[t] > 0)
        row = {"exp": "e10", "query": q, "summary": S, "tau": tau, "events": n, "window": ex["max_window"], "truth_final_log10": ex["total_log2"] * l10,
               "exact_bytes": ex["peak_bytes"], "exact_throughput": ex["throughput"],
               "suse_final_log10": math.log10(int(sr["final_matches"])) if int(sr["final_matches"]) > 0 else None,
               "suse_throughput": sr["processed_events"] / (sr["runtime_ns"] / 1e9), "suse_wall_s": wall,
               "suse_median_gap_log10": gaps[len(gaps) // 2] if gaps else None, "suse_exceeds": sum(1 for t in suse_obs if suse_obs[t] > truth[t] * l10 + 1e-6)}
        for eps in (0.05, 0.01):
            v = call("bench_span", engine="vsh", mode="power", eps=eps, num="xfloat", **kw)
            brk = all(lo <= tr * (1 + 1e-9) + 1e-9 and tr <= hi * (1 + 1e-9) + 1e-9 for lo, hi, tr in zip(v["obs_log2"], v["obs_hi_log2"], ex["obs_log2"]))
            row[f"vsh_{eps}"] = {"lo_log10": v["total_log2"] * l10, "hi_log10": v["total_hi_log2"] * l10, "bytes": v["peak_bytes"], "held": v["max_window"],
                                 "throughput": v["throughput"], "bracket_all": brk}
        out.append(row)
        print(f"e10 tau={tau:6d} window={row['window']:5d} truth=1e{row['truth_final_log10']:.1f} | SuSe 1e{row['suse_final_log10']:.1f} at {row['suse_throughput']:.0f} ev/s "
              f"(median gap {row['suse_median_gap_log10']:.1f} orders) | VSH eps=0.01 [1e{row['vsh_0.01']['lo_log10']:.1f}, 1e{row['vsh_0.01']['hi_log10']:.1f}] {row['vsh_0.01']['bytes']} B "
              f"{row['vsh_0.01']['throughput']:.3g} ev/s bracket={row['vsh_0.01']['bracket_all']} | exact {row['exact_bytes']} B", flush=True)
        save("e10_summary_regime", out)
    return out


# --------------------------------------------------------------------------------------------- E11: out-of-order
def e11_ooo():
    N = 4_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    out = []
    for q in ["A(B|C)*D", "ABCD"]:
        base = dict(regex=q, stream=stream, tau=100_000)
        r = call("bench_ooo", mode="inorder", **base); r.update(exp="e11", query=q); out.append(r)
        print(f"e11 {q:9s} inorder                         {r['throughput']:.3g} ev/s", flush=True)
        for late_pct in [0, 1, 10, 50]:
            for max_late in [100, 1_000, 10_000]:
                if late_pct == 0 and max_late != 1_000:
                    continue
                r = call("bench_ooo", mode="ooo", late_pct=late_pct, max_late=max_late, **base); r.update(exp="e11", query=q); out.append(r)
                print(f"e11 {q:9s} ooo    late={late_pct:2d}% max_late={max_late:5d} {r['throughput']:.3g} ev/s repairs={r['late_repairs']} final={r['last_log2']:.6f}", flush=True)
                if late_pct in (10,):
                    k = call("bench_ooo", mode="kslack", late_pct=late_pct, max_late=max_late, **base); k.update(exp="e11", query=q); out.append(k)
                    print(f"e11 {q:9s} kslack late={late_pct:2d}% max_late={max_late:5d} {k['throughput']:.3g} ev/s final={k['last_log2']:.6f}", flush=True)
        save("e11_ooo", out)
    return out


def e12_sample():
    out = []
    for q in ["A(B|C)*D", "ABCD"]:
        for w in [1_000, 10_000, 100_000, 1_000_000]:
            r = call("bench_sample", regex=q, stream="synthetic:4000000:ABCDEFGH:0:1", window=w, samples=20)
            r.update(exp="e12", query=q)
            out.append(r)
            print(f"e12 {q:9s} window={w:8d} {r['seconds_per_sample'] * 1e3:.3f} ms per sample, mean match length {r['mean_match_length']:.0f}", flush=True)
    save("e12_sample", out)
    return out


def e13_semantics():
    """Regular semantics beyond skip-till-any-match (window semantics, one result per event): negation, where the
    per-start strategy of A-Seq is the baseline, and skip-till-next-match / contiguity for completeness."""
    N = 4_000_000
    stream = f"synthetic:{N}:ABCDEFGH:0:1"
    cases = [("A!BC", "any"), ("A(!BC)*D", "any"), ("A![BC]D!AE", "any"), ("A(B|C)*D", "next"), ("AB+C", "contiguous")]
    out = []
    for q, pol in cases:
        for w in [100, 1_000, 10_000, 100_000, 1_000_000]:
            for eng in ["rowstackrt", "perstart"]:
                if eng == "perstart" and w > 100_000:
                    continue
                r = adaptive("bench_window", N, max(8 * w, 50_000), regex=q, policy=pol, stream=stream, w=w, slide=1, engine=eng, num="xfloat")
                r.update(exp="e13", query=q, policy=pol, w=w, engine=eng)
                out.append(r)
                print(f"e13 {q:12s} {pol:10s} w={w:8d} {eng:10s} {brief(r)} n={r.get('states')}", flush=True)
        save("e13_semantics", out)
    # all engines must agree on the prefix they share
    for q, pol in cases:
        a = once("bench_window", regex=q, policy=pol, stream=stream, w=1_000, slide=1, engine="rowstackrt", num="bigint", limit=200_000)
        b = once("bench_window", regex=q, policy=pol, stream=stream, w=1_000, slide=1, engine="perstart", num="bigint", limit=200_000)
        c = once("bench_window", regex=q, policy=pol, stream=stream, w=1_000, slide=1, engine="recompute", num="bigint", limit=200_000)
        assert a["digest"] == b["digest"] == c["digest"] and a["last"] == b["last"] == c["last"], (q, pol)
        print(f"e13 {q:12s} {pol:10s} row-stack-rt, per-start and recompute agree (digest {a['digest']})", flush=True)
    return out


def e1b_refresh():
    """Re-measure only our engines for the Citi Bike head-to-head (the SuSe runs are kept)."""
    stream = os.path.join(ROOT, "data", "citibike.stream")
    path = os.path.join(RES, "e1b_citibike.json")
    rows = json.load(open(path))
    for r in rows:
        ex = call("bench_span", regex=r["query"], stream=stream, tau=r["tau"], engine=r["exact_engine"], num="bigint", full=1, stats="exact")
        xf = call("bench_span", regex=r["query"], stream=stream, tau=r["tau"], engine="rowstackrt", num="xfloat", stats="exact")
        assert ex["total"] == r["truth_final"], "exact result changed"
        r.update(exact_throughput=ex["throughput"], exact_runs=ex["runs"], exact_peak_bytes=ex["peak_bytes"], xf_throughput=xf["throughput"], xf_runs=xf["runs"],
                 max_window=ex["max_window"])
        print(f"e1b-refresh {r['query']:14s} |S|={r['summary']} tau={r['tau']}: exact {ex['throughput']:.3g} ev/s, float {xf['throughput']:.3g} ev/s (truth unchanged)", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    return rows




def e1_refresh():
    """Re-measure only our engines for the NASDAQ head-to-head (the recorded SuSe runs and the accuracy are kept)."""
    stream = os.path.join(ROOT, "data", "nasdaq.stream")
    path = os.path.join(RES, "e1_suse_nasdaq.json")
    rows = json.load(open(path))
    for r in rows:
        ex = call("bench_span", regex=r["query"], stream=stream, tau=r["tau"], engine=r["exact_engine"], num="bigint", full=1, stats="exact")
        xf = call("bench_span", regex=r["query"], stream=stream, tau=r["tau"], engine="rowstackrt", num="xfloat", stats="exact")
        assert ex["total"] == r["truth_final"], "exact result changed"
        r.update(exact_throughput=ex["throughput"], exact_runs=ex["runs"], exact_peak_bytes=ex["peak_bytes"], xf_throughput=xf["throughput"], xf_runs=xf["runs"],
                 xf_peak_bytes=xf["peak_bytes"], max_window=ex["max_window"])
        print(f"e1-refresh {r['query']:14s} |S|={r['summary']} tau={r['tau']}: exact {ex['throughput']:.3g} ev/s, float {xf['throughput']:.3g} ev/s (truth unchanged)", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    return rows


def e1_points():
    """Number of evaluation timestamps with a non-zero true count per NASDAQ configuration (the medians of the
    head-to-head are taken over these); the recorded SuSe runs provide the timestamps."""
    stream = os.path.join(ROOT, "data", "nasdaq.stream")
    path = os.path.join(RES, "e1_suse_nasdaq.json")
    rows = json.load(open(path))
    grid = {(c["query"], c["tw"], c["s"]): c for c in json.load(open(os.path.join(RES, "suse_runs", "nasdaq_grid.json")))}
    wide = {(c["query"], c["tw"], c["s"]): c for c in json.load(open(os.path.join(RES, "suse_runs", "nasdaq_suse_wide.json")))}
    for r in rows:
        k = (r["query"], r["tau"], r["summary"])
        rep = wide[k]["reports"]["suse"] if k in wide and "suse" in wide[k]["reports"] else grid[k]["reports"]["suse"]
        ts = rep["observed_timestamps"]
        ex = once("bench_span", regex=r["query"], stream=stream, tau=r["tau"], engine=r["exact_engine"], num="bigint", full=1, eval=",".join(map(str, ts)))
        assert ex["total"] == r["truth_final"] and len(ex["obs"]) == len(ts)
        r["timestamps"], r["points"] = len(ts), sum(1 for x in ex["obs"] if int(x) > 0)
        print(f"e1-points {r['query']:14s} |S|={r['summary']} tau={r['tau']}: {r['points']} of {r['timestamps']} timestamps with a non-zero count", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    return rows


BENCH_QUERIES = [("nasdaq", "A(B|G)*A"), ("nasdaq", "A*G(A|B)*G*A"), ("citibike", "E(H|K)*E"), ("citibike", "(E|B|F)+CEHF")]
BENCH_EVENTS = {"nasdaq": 458_326, "citibike": 3_776_256}


def e1p_prior_on_benchmarks():
    """The window strategies of prior work, implemented on our substrate, on the SuSe benchmarks (span semantics,
    authors' queries and windows): how much of the speed-up over the authors' code is the implementation."""
    out = []
    for ds, q in BENCH_QUERIES:
        stream = os.path.join(ROOT, "data", ds + ".stream")
        for tau in [100, 250, 500]:
            for eng, num in [("perstart", "xfloat"), ("perevent", "xfloat"), ("recompute", "xfloat")]:
                if not wanted(eng):
                    continue
                r = adaptive("bench_span", BENCH_EVENTS[ds], 400_000, regex=q, stream=stream, tau=tau, engine=eng, num=num)
                r.update(exp="e1p", dataset=ds, query=q, tau=tau, engine=eng, num=num)
                out.append(r)
                print(f"e1p {ds:8s} {q:14s} tau={tau:4d} {eng:10s}/{num:6s} {brief(r)}", flush=True)
        save("e1p_prior_on_benchmarks", out)
    return out


def e1w_window_on_nasdaq():
    """Window semantics with one result per time unit on NASDAQ (authors' queries and windows): the task that a
    SuSe summary with time-to-live = tau approximates (the matches inside the current window)."""
    stream = os.path.join(ROOT, "data", "nasdaq.stream")
    out = []
    for q in ["A(B|G)*A", "A*G(A|B)*G*A"]:
        for tau in [100, 250, 500]:
            ex = call("bench_window", regex=q, stream=stream, w=tau, slide=1, engine="inverse", num="bigint")
            if not ex["applicable"]:
                ex = call("bench_window", regex=q, stream=stream, w=tau, slide=1, engine="rowstackrt", num="bigint")
            xf = call("bench_window", regex=q, stream=stream, w=tau, slide=1, engine="rowstackrt", num="xfloat")
            for r in (ex, xf):
                r.update(exp="e1w", query=q, tau=tau)
                out.append(r)
            print(f"e1w {q:14s} tau={tau:4d} exact ({ex['engine']}) {brief(ex)}; float {brief(xf)}", flush=True)
    save("e1w_window_on_nasdaq", out)
    return out


def e10_refresh():
    """Re-measure only our engines for E10 (exact peak memory and window size); the SuSe runs are kept."""
    import math
    stream = os.path.join(ROOT, "data", "citibike.stream")
    path = os.path.join(RES, "e10_summary_regime.json")
    rows = json.load(open(path))
    l10 = math.log10(2)
    for r in rows:
        n, q, tau = r["events"], r["query"], r["tau"]
        eval_ts = [int(n * (i + 1) / 20) for i in range(20)]
        kw = dict(regex=q, stream=stream, limit=n, tau=tau, eval=",".join(map(str, eval_ts)), stats="exact")
        ex = call("bench_span", engine="rowstackrt", num="xfloat", **kw)
        assert abs(ex["total_log2"] * l10 - r["truth_final_log10"]) < 1e-9, "exact result changed"
        r.update(window=ex["max_window"], exact_bytes=ex["peak_bytes"], exact_throughput=ex["throughput"])
        for eps in (0.05, 0.01):
            v = call("bench_span", engine="vsh", mode="power", eps=eps, num="xfloat", **kw)
            brk = all(lo <= tr * (1 + 1e-9) + 1e-9 and tr <= hi * (1 + 1e-9) + 1e-9 for lo, hi, tr in zip(v["obs_log2"], v["obs_hi_log2"], ex["obs_log2"]))
            r[f"vsh_{eps}"] = {"lo_log10": v["total_log2"] * l10, "hi_log10": v["total_hi_log2"] * l10, "bytes": v["peak_bytes"], "held": v["max_window"],
                               "throughput": v["throughput"], "bracket_all": brk}
        print(f"e10-refresh tau={tau:6d} window={r['window']} exact {r['exact_bytes']} B; VSH eps=0.01 {r['vsh_0.01']['bytes']} B, held {r['vsh_0.01']['held']}", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    return rows


STATS_STREAMS = {"e2_window_size": ("synthetic:4000000:ABCDEFGH:0:1", 4_000_000), "e4_states": ("synthetic:2000000:ABCDEFGHIJKLMNOP:0:1", 2_000_000),
                 "e7_smooth": ("synthetic:20000000:ABCDEFGH:0:1", 20_000_000), "e9_magnitude": ("synthetic:20000000:ABCDEFGH:0:1", 20_000_000)}


def stats_refresh():
    """Exact peak memory and window size for E2, E4, E7 and E9: inside the timed loop bench_span samples them every
    4,096 events (every 256 for the histogram); this re-runs every recorded configuration with stats=exact, whose
    untimed replay measures them after every event, and replaces peak_bytes and max_window. Timings are kept."""
    for name, (stream, N) in STATS_STREAMS.items():
        path = os.path.join(RES, name + ".json")
        rows = json.load(open(path))
        for r in rows:
            if r.get("timeout") or not r.get("applicable", True) or "seconds" not in r or r.get("stats") == "exact":
                continue
            kw = dict(regex=r["query"], stream=stream, tau=r["tau"], engine=r["engine"], num=r["num"], stats="exact")
            if r["events"] < N:
                kw["limit"] = r["events"]
            if r["engine"] == "vsh":
                kw.update(mode="ratio", beta=r["beta"]) if "beta" in r else kw.update(mode="power", eps=r["eps"])
            x = once("bench_span", **kw)
            assert x["events"] == r["events"] and x["total_log2"] == r["total_log2"], f"result changed: {name} {kw}"
            print(f"stats {name:15s} {r['query']:12s} tau={r['tau']:>8} {r['engine']:10s}/{r['num']:6s} "
                  f"peak {r['peak_bytes']:>10} -> {x['peak_bytes']:>10}  window {r['max_window']:>8} -> {x['max_window']:>8}", flush=True)
            r.update(peak_bytes=x["peak_bytes"], max_window=x["max_window"], stats="exact")
            json.dump(rows, open(path, "w"), indent=1)
    return None

EXPERIMENTS = {"e1_refresh": e1_refresh, "e1_points": e1_points, "e1p": e1p_prior_on_benchmarks, "e1w": e1w_window_on_nasdaq, "e8": e8_keyed, "e9": e9_vsh_power, "e10": e10_summary_regime, "e11": e11_ooo, "e12": e12_sample, "e13": e13_semantics, "e1b_refresh": e1b_refresh, "e10_refresh": e10_refresh, "stats_refresh": stats_refresh, "e2": e2_window_size, "e3": e3_slide, "e4": e4_states, "e5": e5_numeric, "e6": e6_latency, "e7": e7_vsh_ratio, "e1b": e1b_citibike, "e2b": e2b_suse_exact}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        check_power()
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"[done] {name} in {time.time() - t0:.0f}s", flush=True)
