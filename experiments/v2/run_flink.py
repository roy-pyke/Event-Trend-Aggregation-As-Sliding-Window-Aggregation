"""Flink end-to-end experiment.  usage: python3 -I experiments/v2/run_flink.py [verify] [grid]   (default: both)

Why: deployments cut large windows with fine slides down to coarse slides because per-window processing cost grows
with k = tau/slide (Flink's sliding window assigner puts every event into k windows).  This experiment measures it
inside Apache Flink 1.14.2 (local MiniCluster, parallelism 1, JDK 11) on Citi Bike 2023-07 (time-ordered, ms) with the
global query E(H|K)*E WITHIN tau SLIDE slide, one answer per window (paper2/problem.tex def:window):
  flink-perwindow     Flink's SlidingEventTimeWindows (windowAll) + AggregateFunction over the per-window vector of
                      automaton-state counts (per-window counters, GRETA/COGRA-style, in Flink's WindowOperator);
  flink-perwindow-pf  the same per-window algorithm (drivers.hpp PerWindowQuery) as a KeyedProcessFunction on the
                      operator footing of flink-abax: separates the per-window algorithm (k-cost) from the
                      WindowOperator's per-window state/timer overhead (a deployment cost, not part of the algorithm);
  flink-abax          Abax's algorithm (WindowQuery + RowStack of src/abax, ported to Java) as one KeyedProcessFunction;
  cpp-perwindow / cpp-rowstack / cpp-rowstackrt  build2/bench_v2 mode=window (num=xfloat) on the same settings, for reference.
All Flink jobs share the pipeline (in-memory source, forMonotonousTimestamps, filter of irrelevant types, one
partition, checksum sink; two busy task threads: source chain | operator chain), the number type (XF: double mantissa
+ 64-bit exponent, as bench_v2 num=xfloat) and the configuration (object reuse, generic types disabled = no Kryo, heap
state backend, chaining); see experiments/v2/flink/STATUS.md.  Throughput is steady state as in bench_v2 (clock starts
at first_ts + tau + slide, once the operator has caught up with the source; budget BUDGET s; fill_cap 30 s); every
Flink run first runs a WARMUP s warm-up job in the same JVM (JIT).
Each measurement: REPS separate processes, the median (by throughput) is stored with all runs.
Part "verify" (first): on the first VERIFY_LIMIT events and every setting, all engines must give the same answer for
every window (per-window dumps, relative tolerance 1e-12 on the log2 count; reference cpp-rowstackrt) and the same
digest; records part=verify with status agree / DISAGREE / TIMEOUT.  A setting is measured by "grid" only after a
verify record with agree=true; a rerun re-verifies every setting without one.  After each setting, the digests of the
complete (not truncated) full-stream grid runs are cross-checked (record part=grid-check, full_stream_agree).
Exit status: 1 on a disagreement or when a setting could not be verified (timeout); the other settings are measured.
Results: <RES>/flink.json with RES = $ABAX_RES or results/v2 (resume per record).  Power: AC only (as run2.py).
Test: ABAX_DRY=1 ABAX_NO_POWER_CHECK=1 ABAX_RES=<scratch> ABAX_FLINK_ONLY=3600000:60000 python3 -I experiments/v2/run_flink.py
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FL = os.path.join(HERE, "flink")
B = os.environ.get("ABAX_BUILD", os.path.join(ROOT, "build2"))
DRY = bool(os.environ.get("ABAX_DRY"))
if DRY and not os.environ.get("ABAX_RES"):
    sys.exit("ABAX_DRY needs ABAX_RES (a scratch directory): dry-run records must never reach results/v2")
RES = os.environ.get("ABAX_RES", os.path.join(ROOT, "results", "v2"))
JAVA_HOME = "/Library/Java/JavaVirtualMachines/microsoft-11.jdk/Contents/Home"
JAR = os.path.join(ROOT, "baselines", "flink", "lib", "beispiel-1.0-SNAPSHOT.jar")
CLASSES = os.path.join(FL, "classes")
JVM = ["-Xms4g", "-Xmx4g", "-Dlog4j.configurationFile=" + os.path.join(FL, "log4j2-warn.properties")]
STREAM = os.path.join(ROOT, "data", "v2", "citibike_2023_07.bin")
REGEX = "E(H|K)*E"
SEC, MIN, HOUR, DAY = 1000, 60000, 3600000, 86400000
SETTINGS = [(HOUR, s) for s in (30 * MIN, 10 * MIN, 6 * MIN, MIN, 10 * SEC, SEC)] + [(DAY, HOUR), (DAY, MIN)]
ENGINES = ["flink-perwindow", "flink-perwindow-pf", "flink-abax", "cpp-perwindow", "cpp-rowstack", "cpp-rowstackrt"]
LABELS = {"flink-perwindow": "per-window (GRETA/COGRA-style), Flink sliding windows (built-in WindowOperator)",
          "flink-perwindow-pf": "per-window counters in a ProcessFunction (GRETA/COGRA-style), Flink",
          "flink-abax": "Abax in Flink (RowStack, ProcessFunction)",
          "cpp-perwindow": "per-window (GRETA/COGRA-style), C++", "cpp-rowstack": "Abax RowStack, C++ (same algorithm as flink-abax)",
          "cpp-rowstackrt": "Abax RowStack-RT, C++"}
REF = "cpp-rowstackrt"  # verify reference (bench_v2 reports every boundary)
REPS = int(os.environ.get("ABAX_REPS", 3))
BUDGET, WARMUP, FILL_CAP = (1.0, 1.0, 10.0) if DRY else (20.0, 5.0, 30.0)
LIMIT = 200000 if DRY else None
VERIFY_LIMIT = 200000
TIMEOUT = 60 + WARMUP + FILL_CAP + BUDGET + 120  # JVM + 2 MiniClusters + warm-up + fill + budget + drains, generous
KEYS = ["part", "engine", "regex", "tau", "slide", "limit", "run_budget"]


def check_power():
    if os.environ.get("ABAX_NO_POWER_CHECK"):
        return
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if "AC Power" not in out:
        sys.exit("not on AC power: refusing to run timed experiments")


def load(name):
    path = os.path.join(RES, name + ".json")
    return json.load(open(path)) if os.path.exists(path) else []


def save(name, data):
    os.makedirs(RES, exist_ok=True)
    tmp = os.path.join(RES, name + ".json.tmp")
    json.dump(data, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(RES, name + ".json"))


class Store:
    """Result list with resume: a record is identified by its key fields (as run2.py Store); get() returns the latest
    record with a key (a failed verify is kept, and a later successful one is appended after it)."""

    def __init__(self, name, keys):
        self.name, self.keys = name, keys
        self.data = load(name)

    def key(self, r):
        return tuple(str(r.get(k)) for k in self.keys)

    def get(self, **kw):
        k = tuple(str(kw.get(x)) for x in self.keys)
        for r in reversed(self.data):
            if self.key(r) == k:
                return r
        return None

    def has(self, **kw):
        return self.get(**kw) is not None

    def add(self, rec):
        self.data.append(rec)
        save(self.name, self.data)

    def put(self, rec):  # replace the records with this key
        k = self.key(rec)
        self.data = [r for r in self.data if self.key(r) != k] + [rec]
        save(self.name, self.data)


# --------------------------------------------------------------------------------------------- build (untimed)
def automaton_file(rx):
    exe = os.path.join(FL, "export_automaton")
    src = os.path.join(FL, "export_automaton.cpp")
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        subprocess.run(["c++", "-O2", "-std=c++20", "-I" + os.path.join(ROOT, "src"), "-o", exe, src], check=True)
    d = os.path.join(FL, "automata")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "".join(c if c.isalnum() else "_" for c in rx) + ".txt")
    out = subprocess.run([exe, rx], capture_output=True, text=True, check=True).stdout
    if not os.path.exists(path) or open(path).read() != out:
        open(path, "w").write(out)
    return path


def build_java():
    srcs = sorted(os.path.join(FL, "src", f) for f in os.listdir(os.path.join(FL, "src")) if f.endswith(".java"))
    stamp = os.path.join(CLASSES, "FlinkBench.class")
    if os.path.exists(stamp) and all(os.path.getmtime(s) <= os.path.getmtime(stamp) for s in srcs):
        return
    os.makedirs(CLASSES, exist_ok=True)
    subprocess.run([os.path.join(JAVA_HOME, "bin", "javac"), "--release", "11", "-cp", JAR, "-d", CLASSES] + srcs, check=True)


# --------------------------------------------------------------------------------------------- measurements
def once(engine, tau, slide, aut, limit=None, budget=BUDGET, warmup=WARMUP, fill_cap=FILL_CAP, dump=None):
    if engine.startswith("flink-"):
        cmd = [os.path.join(JAVA_HOME, "bin", "java")] + JVM + ["-cp", CLASSES + ":" + JAR, "FlinkBench", "engine=" + engine[6:], "automaton=" + aut,
                                                                "stream=" + STREAM, f"tau={tau}", f"slide={slide}", f"budget={budget}", f"warmup={warmup}", f"fill_cap={fill_cap}"]
    else:
        cmd = [os.path.join(B, "bench_v2"), "mode=window", "stream=" + STREAM, "regex=" + REGEX, f"tau={tau}", f"slide={slide}", "engine=" + engine[4:],
               "num=xfloat", f"budget={budget}", f"fill_cap={fill_cap}"]
    if limit:
        cmd.append(f"limit={limit}")
    if dump:
        cmd.append("dump=" + dump)
    check_power()  # before and after every measurement: a run that overlaps a switch to battery is discarded
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        check_power()
        return {"timeout": True}
    check_power()
    if out.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip()[-2000:]}")
    line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
    return json.loads(line)


KEEP = ("throughput", "throughput_all", "seconds", "steady_seconds", "steady_events", "events", "relevant", "processed", "truncated", "unfilled", "windows",
        "windows_checked", "windows_nonzero", "digest", "max_log2", "last_ts", "peak_heap", "peak_bytes", "rss_peak", "gc_ms", "warmup_seconds", "load_seconds",
        "job_seconds", "inflight_at_clock_start", "start_drain_seconds", "cpu_seconds", "cores_used", "steady_cpu_seconds", "steady_cores_used",
        "steady_source_thread_cpu_seconds", "steady_operator_thread_cpu_seconds",
        "flink_version", "jvm", "jvm_args", "max_heap", "config", "states", "parallelism", "num", "budget", "fill_cap", "warmup", "processed_span")


def measure(engine, tau, slide, aut):
    runs = []
    for _ in range(REPS):
        r = once(engine, tau, slide, aut, limit=LIMIT)
        if r.get("timeout"):
            break
        runs.append(r)
    if not runs:
        return {"timeout": True}
    runs.sort(key=lambda r: 1.0 / max(1e-12, r.get("throughput", 0.0)))
    med = runs[(len(runs) - 1) // 2]
    rec = {k: med[k] for k in KEEP if k in med}
    rec["runs"] = [r["throughput"] for r in runs]
    rec["runs_steady_seconds"] = [r.get("steady_seconds") for r in runs]
    rec["runs_inflight_at_clock_start"] = [r.get("inflight_at_clock_start") for r in runs]
    rec["reps"] = len(runs)
    if len(runs) < REPS:
        rec["timeout"] = True  # a later repetition timed out
    return rec


def rel_spread(ds):
    lo, hi = min(ds), max(ds)
    return (hi - lo) / max(1.0, abs(hi))


def digests_agree(res):
    """Flink prints the digest exactly (%.17g), bench_v2 with 9 significant digits (%.9g): 1e-12 among the Flink
    engines, 1e-8 (one unit in the 9th digit) across all engines."""
    fl = [v["digest"] for e, v in res.items() if e.startswith("flink-")]
    return (len(fl) < 2 or rel_spread(fl) <= 1e-12) and rel_spread([v["digest"] for v in res.values()]) <= 1e-8


def compare_dumps(ref, other):
    out = subprocess.run([sys.executable, "-I", os.path.join(FL, "compare_dumps.py"), ref, other, "1e-12"], capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError(f"compare_dumps {ref} {other}: {out.stderr.strip()[-2000:]}")
    return json.loads(lines[-1])


def verify_key(tau, slide):
    return dict(part="verify", engine="all", regex=REGEX, tau=tau, slide=slide, limit=VERIFY_LIMIT, run_budget=None)


def verify(aut):
    """Same answer for every window on a prefix (per-window dumps, rel 1e-12) and the same digest (bench_v2 account()).
    Returns (disagree, timeout) lists of settings; a setting with a stored agree=true record is skipped."""
    st = Store("flink", KEYS)
    disagree, timeout = [], []
    for tau, slide in settings():
        old = st.get(**verify_key(tau, slide))
        if old and old.get("agree") is True:
            continue
        res, cmp = {}, {}
        with tempfile.TemporaryDirectory(prefix="flink-verify-") as tmp:
            for e in ENGINES:
                r = once(e, tau, slide, aut, limit=VERIFY_LIMIT, budget=1e9, warmup=0, fill_cap=1e9, dump=os.path.join(tmp, e + ".bin"))
                res[e] = {k: r.get(k) for k in ("digest", "max_log2", "windows", "windows_checked", "windows_nonzero", "processed", "truncated", "timeout")}
            timed_out = [e for e, v in res.items() if v.get("timeout")]
            complete = not timed_out and all(v.get("truncated") is False for v in res.values())
            if complete:
                for e in ENGINES:
                    if e != REF:
                        cmp[e] = compare_dumps(os.path.join(tmp, REF + ".bin"), os.path.join(tmp, e + ".bin"))
        if timed_out:
            status, agree = "TIMEOUT", None
        elif not complete:
            status, agree = "INCOMPLETE", None
        else:
            agree = digests_agree(res) and all(c["mismatches"] == 0 for c in cmp.values())
            status = "agree" if agree else "DISAGREE"
        st.add(dict(verify_key(tau, slide), k=-(-tau // slide), status=status, agree=agree, complete=complete, timed_out=timed_out,
                    reference=REF, per_window=cmp, engines=res))
        worst = max((c["max_rel_diff"] for c in cmp.values()), default=None)
        print(f"flink verify {REGEX} tau={tau} slide={slide}: {status} digest={res[REF].get('digest')} windows={res[REF].get('windows')} "
              f"max_rel_diff={worst}" + (f" timed out: {','.join(timed_out)}" if timed_out else ""), flush=True)
        if status == "DISAGREE":
            disagree.append((tau, slide))
            break  # a wrong answer is a bug: stop before measuring anything
        if agree is None:
            timeout.append((tau, slide))
    return disagree, timeout


def grid_check(st, tau, slide):
    """Full-stream cross-check: the complete (not truncated) grid runs of a setting must give the same digest and, for
    the engines that report every boundary, the same number of windows."""
    recs = {e: st.get(part="grid", engine=e, regex=REGEX, tau=tau, slide=slide, limit=LIMIT, run_budget=BUDGET) for e in ENGINES}
    full = {e: r for e, r in recs.items() if r and not r.get("timeout") and r.get("truncated") is False and r.get("digest") is not None}
    agree = None
    if len(full) >= 2:
        nwin = {e: (r.get("windows") if e.startswith("cpp-") else r.get("windows_checked")) for e, r in full.items() if e != "flink-perwindow"}
        agree = digests_agree(full) and len(set(nwin.values())) <= 1
    st.put(dict(part="grid-check", engine="all", regex=REGEX, tau=tau, slide=slide, limit=LIMIT, run_budget=BUDGET, full_stream_agree=agree,
                compared=sorted(full), digests={e: r["digest"] for e, r in full.items()},
                windows={e: (r.get("windows"), r.get("windows_checked")) for e, r in full.items()}))
    if agree is not None:
        print(f"flink grid-check tau={tau} slide={slide}: full-stream {'agree' if agree else 'DISAGREE'} ({', '.join(sorted(full))})", flush=True)
    return agree


def grid(aut):
    """Returns (unverified, disagree) lists of settings."""
    st = Store("flink", KEYS)
    unverified, disagree = [], []
    for tau, slide in settings():
        v = st.get(**verify_key(tau, slide))
        if not v or v.get("agree") is not True:
            print(f"flink grid tau={tau} slide={slide}: SKIPPED, not verified ({v.get('status') if v else 'no verify record'})", flush=True)
            unverified.append((tau, slide))
            continue
        for e in ENGINES:
            if st.has(part="grid", engine=e, regex=REGEX, tau=tau, slide=slide, limit=LIMIT, run_budget=BUDGET):
                continue
            rec = dict(part="grid", engine=e, label=LABELS[e], regex=REGEX, stream="citibike_2023_07", tau=tau, slide=slide, k=-(-tau // slide))
            rec.update(measure(e, tau, slide, aut))
            rec.update(limit=LIMIT, run_budget=BUDGET)  # store key (after the engine's own fields)
            st.add(rec)
            print(f"flink {e:18s} {REGEX} tau={tau} slide={slide} k={rec['k']}: "
                  + ("TIMEOUT" if rec.get("timeout") and "throughput" not in rec else f"{rec['throughput'] / 1e6:.3f} M ev/s steady {rec.get('steady_seconds', 0):.1f}s"
                     + (" truncated" if rec.get("truncated") else "") + (" unfilled" if rec.get("unfilled") else "")), flush=True)
        if grid_check(st, tau, slide) is False:
            disagree.append((tau, slide))
    return unverified, disagree


def settings():
    only = os.environ.get("ABAX_FLINK_ONLY")  # e.g. "3600000:60000,86400000:3600000" (tests)
    if not only:
        return SETTINGS
    return [tuple(int(x) for x in s.split(":")) for s in only.split(",")]


def main():
    parts = sys.argv[1:] or ["verify", "grid"]
    check_power()
    build_java()
    aut = automaton_file(REGEX)
    problems = []
    for p in parts:
        if p == "verify":
            disagree, timeout = verify(aut)
            if disagree:
                sys.exit(f"flink verify: engines DISAGREE at (tau, slide) = {disagree}: not measuring")
            if timeout:
                problems.append(f"verify timed out / incomplete at {timeout} (these settings are not measured; rerun to retry)")
        elif p == "grid":
            unverified, disagree = grid(aut)
            if unverified:
                problems.append(f"grid skipped unverified settings {unverified}")
            if disagree:
                problems.append(f"full-stream digests DISAGREE at {disagree}")
        else:
            sys.exit(f"unknown part {p}: verify | grid")
    if problems:
        sys.exit("flink: " + "; ".join(problems))


if __name__ == "__main__":
    main()
