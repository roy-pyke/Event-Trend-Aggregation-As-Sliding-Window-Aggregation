"""Enumeration baselines (FlinkCEP, CORE) against Abax's counting engines.  usage: python3 -I experiments/v2/run_enum.py [verify] [grid]

What it measures and why: complex-event-recognition engines such as FlinkCEP and CORE produce matches one by one, so
counting the skip-till-any-match matches of a Kleene pattern costs at least the number of matches, which grows
exponentially with the window contents.  FlinkCEP's cost is driven even more by its partial matches (computation
states kept in the shared buffer, visited for every event): its time per event grows super-linearly with their number,
so it stops well before CORE.  Every record therefore carries the number of live partial matches of its setting (max and
sum over the events, pm_*; see partials()).  Abax counts matches by sliding-window aggregation over the matrix monoid
at a cost that does not depend on the number of matches.  This experiment runs the real enumerators on the paper's span
semantics (paper2/problem.tex def:span: matches whose first and last events are at most tau apart; the quantity
compared is the total number of such matches over a stream prefix, which is what bench_v2 mode=span reports as
"last"), with tau growing until the enumerators exceed a timeout, and the counting engines on the same settings.

Workloads
  citibike  data/v2/citibike_2023_07.bin (time-ordered, ms), the first LIMIT events, E(H|K)*E, tau from 1 s upwards.
  suse_seq  the stream family of the SuSe package's FlinkCEP/CORE comparison (stream_size_N: N/4 events of each of A, B,
            C, D in blocks, timestamps 1..N), SEQ(A,B,C,D) WITHIN 100000, N = 4 ... 8192 (dense where the enumerators
            stop); the number of matches is (N/4)^4.
  (SuSe's data/citibike.stream is not used: their FlinkCEP/CORE comparison did not use it.)

Engines (one process per run, sequentially, each under /usr/bin/time -l for the peak RSS)
  flinkcep    experiments/v2/enum/src/EnumCep.java on the Flink 1.14.2 fat jar (see the class comment: event time,
              followedByAny + oneOrMore().allowCombinations(), within(tau + 1 ms) = span <= tau, NO_SKIP, a counting
              PatternProcessFunction; object reuse, no Kryo, heap state, parallelism 1; a JIT warm-up job on a fixed tiny
              synthetic stream that always completes; at the deadline the meters are read and the JVM halts, no cancel).
  core        CORE-FAT-1.0-SNAPSHOT.jar from the SuSe package (main class edu.puc.core.Main, CSV stream as in the package)
              through experiments/v2/enum/src/CoreRunner.java (adds the in-JVM wall time and the deadline), with -o only
              (not the package's -f -l: see CORE_ARGS_NOTE), on SELECT * FROM S WHERE <pattern> WITHIN tau+1 [timestamp]
              CONSUME BY NONE (CORE's WITHIN is exclusive; X* expanded into the OR of the alternatives without X and with
              X+; the types of a set element relabelled to one CORE type, see core_labels).  CORE enumerates every match
              (MatchCallback iterates the complex events of each trigger and counts them).
              Only the pattern's (relabelled) types are declared, so CORE's CSV reader drops the other lines before the
              engine (the counterpart of FlinkCEP's filter and bench_v2's skipping of irrelevant events).
  core-ingest CORE on the same CSV with a query on a declared type that never occurs: its CSV ingestion and evaluation
              cost without matches (one record per stream prefix, for reading CORE's times).
  opt         build2/bench_v2 mode=span engine=opt num=xfloat: Abax-Opt (plan selection, then the chosen plan; the
              configuration the other experiments call Abax; field "chosen").
  rowstackrt  build2/bench_v2 mode=span engine=rowstackrt num=xfloat (Abax RowStack-RT, a fixed plan).
  inverse     build2/bench_v2 mode=span engine=inverse num=bigint (exact counts: the reference for every agreement check).

Every record: wall_s (process, JVM start included), proc_s (engine-internal: bench_v2 "seconds"; FlinkCEP first event to the close of
the counting function or the deadline; CORE main()), events/processed, throughput = processed / proc_s, matches (exact decimal where available),
matches_log2 (None for 0), timeout/oom flags, peak_rss (bytes), the exact reference count and the agreement flag, the
partial-match statistics of the setting, and the run configuration (dry, bg, timeout_s, heap, reps, build).  Within a
sweep, once an enumerator times out or runs out of memory, the larger settings are recorded as skipped (their match
counts only grow).  A failed run is retried once; a failure is recorded with "error" and is re-run on resume.  Runs shorter than LONG seconds are repeated REPS times (separate processes; the median by proc_s is stored,
"runs" lists all).  Records go to <RES>/enum.json (RES = $ABAX_RES or results/v2) and resume by key.  AC power is
checked before and after every measurement (ABAX_NO_POWER_CHECK=1 skips).
Environment: ABAX_BUILD (bench_v2 directory, default build2), ABAX_DRY=1 (tiny smoke test), ABAX_BG=1 (run every
process under taskpolicy -b, for tests while timed experiments run), ABAX_ENUM_TIMEOUT (seconds, default 300),
ABAX_ENUM_HEAP (JVM -Xmx, default 8g), ABAX_ENUM_WORK (generated inputs, default experiments/v2/enum/work).  ABAX_DRY
and ABAX_BG require ABAX_RES (so test records never land in results/v2), and a store whose records were written with a
different dry/bg/timeout setting is refused.
"""
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.environ.get("ABAX_BUILD", os.path.join(ROOT, "build2"))
RES = os.environ.get("ABAX_RES", os.path.join(ROOT, "results", "v2"))
DATA = os.path.join(ROOT, "data", "v2")
ENUM = os.path.join(ROOT, "experiments", "v2", "enum")
WORK = os.environ.get("ABAX_ENUM_WORK", os.path.join(ENUM, "work"))
CLASSES = os.path.join(ENUM, "classes")
JAVA_HOME = "/Library/Java/JavaVirtualMachines/microsoft-11.jdk/Contents/Home"
FLINK_JAR = os.path.join(ROOT, "baselines", "flink", "lib", "beispiel-1.0-SNAPSHOT.jar")
CORE_JAR = ("../suse-baseline-2026-11-06/upstream/SuSe/reproducibility_submission/"
            "efficiency/flink_core_rematch/CORE-adjusted-for-repro/CORE/CORE-FAT-1.0-SNAPSHOT.jar")
DRY = bool(os.environ.get("ABAX_DRY"))
BG = bool(os.environ.get("ABAX_BG"))
REPS, LONG = int(os.environ.get("ABAX_REPS", 3)), 8.0
TIMEOUT = float(os.environ.get("ABAX_ENUM_TIMEOUT", 20 if DRY else 300))
HEAP = os.environ.get("ABAX_ENUM_HEAP", "2g" if DRY else "8g")
JVM = ["-Xms1g" if not DRY else "-Xms256m", "-Xmx" + HEAP, "-XX:+ExitOnOutOfMemoryError",
       "-Dlog4j.configurationFile=" + os.path.join(ENUM, "log4j2-warn.properties")]
CALIB = os.path.join(ROOT, "results", "v2", "calib.txt")  # Abax-Opt's cost model (read only, as run2.py)
FLINK_SLACK = 240  # EnumCep halts itself at TIMEOUT after its first event; caps: start-up 60 s (x2 jobs), warm-up 60 s
KEYS = ["part", "engine", "stream", "pattern", "tau", "limit"]
LABELS = {
    "flinkcep": "FlinkCEP 1.14.2 (enumeration)",
    "core": "CORE (enumeration; SuSe artifact jar)",
    "core-ingest": "CORE, CSV ingestion only (no matches)",
    "opt": "Abax-Opt (plan selection; xfloat)",
    "rowstackrt": "Abax RowStack-RT (xfloat)",
    "inverse": "Abax inverse (bigint, exact)",
}
ENGINES = ("inverse", "opt", "rowstackrt", "flinkcep", "core")
CONFIG = {"dry": DRY, "bg": BG, "timeout_s": TIMEOUT, "heap": HEAP, "reps": REPS, "build": B}

CITI = os.path.join(DATA, "citibike_2023_07.bin")
CITI_LIMIT = 2000 if DRY else 100000
# dense between 5 s and 25 s, where FlinkCEP's partial matches explode (max live: 2048 at 10 s, 32768 at 15 s, 262144
# at 20 s, 8.4e6 at 25 s) and it stops; CORE stops around 40-45 s
CITI_TAUS = [1000, 2000, 5000] if DRY else [1000, 2000, 5000, 7500, 10000, 11000, 12000, 13000, 14000, 15000, 17500, 20000, 22500, 25000,
                                            30000, 35000, 40000, 45000, 60000, 120000, 300000, 600000, 3600000]
# dense where FlinkCEP stops (N about 64-160) and where CORE stops (N about 512-1024)
SUSE_SIZES = [4, 8, 16, 32] if DRY else [4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192]
SUSE_TAU = 100000  # the SuSe package's WITHIN 100000 [timestamp]: the window covers the whole stream


# --------------------------------------------------------------------------------------------- helpers (as run2.py)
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
    json.dump(data, open(tmp, "w"), indent=1, allow_nan=False)
    os.replace(tmp, os.path.join(RES, name + ".json"))


def retryable(r):
    """A failed run (or a setting skipped because of a failure) is measured again on resume."""
    return bool(r.get("error")) or (bool(r.get("skipped")) and str(r.get("reason", "")).startswith("error"))


class Store:
    """Result list with resume: a record is identified by its key fields; a retryable record is replaced when re-run."""

    def __init__(self, name, keys):
        self.name, self.keys = name, keys
        self.data = load(name)
        for k, v in CONFIG.items():
            if k in ("dry", "bg", "timeout_s"):
                other = {str(r[k]) for r in self.data if k in r} - {str(v)}
                if other:
                    sys.exit(f"{RES}/{name}.json holds records with {k}={sorted(other)}, this run has {k}={v}: use another ABAX_RES")
        self.seen = {self.key(r) for r in self.data if not retryable(r)}

    def key(self, r):
        return tuple(str(r.get(k)) for k in self.keys)

    def has(self, **kw):
        return tuple(str(kw.get(k)) for k in self.keys) in self.seen

    def get(self, **kw):
        k = tuple(str(kw.get(x)) for x in self.keys)
        for r in self.data:
            if self.key(r) == k:
                return r
        return None

    def add(self, rec):
        k = self.key(rec)
        self.data = [r for r in self.data if self.key(r) != k]
        self.data.append(rec)
        self.seen.add(self.key(rec))
        save(self.name, self.data)


def run_proc(cmd, cwd=None, hard_timeout=None):
    """One process under /usr/bin/time -l: (returncode or None if killed, stdout, stderr, wall seconds, peak RSS bytes)."""
    full = (["taskpolicy", "-b"] if BG else []) + ["/usr/bin/time", "-l"] + cmd
    check_power()  # before and after every measurement, as in run2.py
    t0 = time.monotonic()
    p = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=hard_timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        # kill the measured process only (the child of /usr/bin/time; taskpolicy execs), so that /usr/bin/time still
        # prints the peak RSS; the whole group only if that does not end it
        kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
        for k in kids:
            try:
                os.kill(int(k), signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            out, err = p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
        rc = None
    wall = time.monotonic() - t0
    check_power()
    m = re.search(r"(\d+)\s+maximum resident set size", err)
    rss = int(m.group(1)) if m else None
    t = re.search(r"^(Command terminated abnormally\.\n)?\s*[\d.]+ real\s", err, re.M)  # /usr/bin/time's report: not the program's
    return rc, out, (err[:t.start()] if t else err), wall, rss


def log2_of(s):
    """log2 of a decimal count string (exact for any length), None if not a plain integer."""
    if s is None or not re.fullmatch(r"\d+", str(s)):
        return None
    v = int(s)
    if v == 0:
        return None
    if v.bit_length() <= 1000:
        return math.log2(v)
    sh = v.bit_length() - 64
    return sh + math.log2(v >> sh)


# --------------------------------------------------------------------------------------------- patterns
def elements(spec):
    """'E (HK)* E' -> [('E', ''), ('HK', '*'), ('E', '')]"""
    out = []
    for tok in spec.split():
        mod = tok[-1] if tok[-1] in "*+" else ""
        body = tok[:-1] if mod else tok
        out.append((body.strip("()"), mod))
    return out


def regex_of(spec):
    parts = []
    for types, mod in elements(spec):
        t = types if len(types) == 1 else "(" + "|".join(types) + ")"
        parts.append(t + mod)
    return "".join(parts)


def core_labels(spec):
    """Event-type relabelling for CORE's input: the types of a set element (e.g. H and K of (H|K)*) become one CORE event
    type (eventHK).  Needed because CORE's Kleene closure over a disjunction, (eventH OR eventK)+, enumerates only
    single-event iterations in this build (E H H H E: 3 matches instead of 7, while eventH+ gives 7; E H K E: 2 instead
    of 3), whereas the closure over one event type is complete.  The relabelling leaves the set of matches unchanged
    (it requires the sets of the pattern to be disjoint) and only shrinks CORE's automaton."""
    lab = {}
    for types, _ in elements(spec):
        for t in types:
            if lab.get(t, types) != types:
                raise ValueError(f"type {t} occurs in two different elements of {spec}: no relabelling for CORE")
            lab[t] = types
    return lab


def ceql_of(spec):
    """CEQL condition over the relabelled types (core_labels): sequences with ';', X+ as iteration; X* expands into
    the OR of the alternatives without X and with X+ (CEQL has no optional iteration).  The alternatives match
    disjoint sets of events (they differ in the number of events of the starred types), so no match is counted twice."""
    el = elements(spec)
    stars = [i for i, (_, m) in enumerate(el) if m == "*"]
    alts = []
    for mask in range(1 << len(stars)):
        seq = []
        for i, (types, mod) in enumerate(el):
            if mod == "*" and not (mask >> stars.index(i)) & 1:
                continue
            seq.append("event" + types + ("+" if mod in ("*", "+") else ""))
        alts.append("( " + " ; ".join(seq) + " )")
    return alts[0] if len(alts) == 1 else "( " + " OR ".join(alts) + " )"


def big_log2(v):
    return None if not v else log2_of(str(v))


def partials(spec, ts, ty, tau):
    """Live partial matches that each event of the pattern's types is matched against (FlinkCEP's computation states:
    prefixes of a match that can still be extended, first event at most tau before the current one; counted before the
    event is applied), as max and sum over the stream prefix.  The sum is the number of (event, partial match) visits,
    a lower bound on FlinkCEP's work.  Closed forms:
      E X* E       (single first/last type, starred set X): per live start E, 2^(number of X events since it);
      plain SEQ    (no modifiers, all spans <= tau): partial matches of every proper prefix, by a counting DP.
    Other patterns: None."""
    el = elements(spec)
    tsl, tyl = ts.tolist(), [chr(c) for c in ty.tolist()]
    mx = tot = 0
    if len(el) == 3 and el[0] == el[2] and len(el[0][0]) == 1 and el[0][1] == "" and el[1][1] == "*" and el[0][0] not in el[1][0]:
        first, mid = el[0][0], set(el[1][0])
        starts, h, live, head = [], 0, 0, 0  # starts: (ts, X count at the start); live = sum over live starts of 2^(h - h_s)
        for t, c in zip(tsl, tyl):
            if c != first and c not in mid:
                continue
            while head < len(starts) and t - starts[head][0] > tau:  # FlinkCEP's within(tau + 1): keeps spans <= tau
                live -= 1 << (h - starts[head][1])
                head += 1
            mx = max(mx, live)
            tot += live
            if c in mid:
                h += 1
                live <<= 1
            else:
                starts.append((t, h))
                live += 1
    elif all(m == "" for _, m in el) and (not tsl or tsl[-1] - tsl[0] <= tau):
        cnt = [0] * (len(el) - 1)
        types = set("".join(t for t, _ in el))
        for c in tyl:
            if c not in types:
                continue
            live = sum(cnt)
            mx = max(mx, live)
            tot += live
            for j in range(len(el) - 2, -1, -1):
                if c in el[j][0]:
                    cnt[j] += 1 if j == 0 else cnt[j - 1]
    else:
        return {}
    return {"pm_max": str(mx) if mx < 10 ** 18 else None, "pm_max_log2": big_log2(mx), "pm_sum_log2": big_log2(tot),
            "pm_def": "live partial matches (span <= tau) each relevant event is matched against: max and sum over the prefix"}


# --------------------------------------------------------------------------------------------- inputs
def read_abxs(path, limit):
    with open(path, "rb") as f:
        assert f.read(4) == b"ABXS"
        ver, n, flags, _ = np.frombuffer(f.read(20), dtype=np.dtype([("v", "<u4"), ("n", "<u8"), ("f", "<u4"), ("r", "<u4")]))[0]
        assert ver == 1
        m = min(int(n), int(limit))
        ts = np.frombuffer(f.read(8 * m), dtype="<u8").copy()
        f.seek(24 + 8 * int(n))
        ty = np.frombuffer(f.read(m), dtype=np.uint8).copy()
    return ts, ty


def write_abxs(path, ts, ty):
    with open(path, "wb") as f:
        f.write(b"ABXS")
        f.write(np.array([1], "<u4").tobytes() + np.array([len(ts)], "<u8").tobytes() + np.array([0, 0], "<u4").tobytes())
        f.write(np.ascontiguousarray(ts, "<u8").tobytes())
        f.write(np.ascontiguousarray(ty, np.uint8).tobytes())


def write_core_inputs(d, ts, ty, base, labels):
    """CORE's CSV format as in the SuSe package (eventtype_identifier;date;id;eventtype;timestamp) and the declarations;
    the identifier is the relabelled type (core_labels), the eventtype column keeps the original type, WITHIN uses the
    timestamp attribute.  The date column is constant: CORE's CSV reader (StreamReader.readFromCSVParser) sleeps for
    the date difference to the previous event (a real-time replay), or 30 ms after every event with -f; with a
    constant date and without -f it sleeps 0 ms.  Only the pattern's relabelled types (and eventZ, the never occurring
    type of the core-ingest query) are declared: CORE's CSV reader still reads every line but drops lines of undeclared
    types before the engine (CSVParser.getEventFromCSVLine returns null, StreamReader skips it), as FlinkCEP's filter
    and bench_v2 drop the irrelevant events."""
    os.makedirs(d, exist_ok=True)
    date = str(np.datetime64(base, "s")).replace("T", " ")
    names = [chr(c) for c in ty]
    with open(os.path.join(d, "stream.csv"), "w") as f:
        f.write("eventtype_identifier;date;id;eventtype;timestamp\n")
        f.writelines(f"event{labels.get(t, t)};{date};{i + 1};{t};{s}\n" for i, (t, s) in enumerate(zip(names, ts.tolist())))
    types = sorted(set(labels.values()) | {"Z"})  # eventZ never occurs: the core-ingest query
    with open(os.path.join(d, "description.txt"), "w") as f:
        for t in types:
            f.write(f"DECLARE EVENT event{t}(id string, eventtype string, timestamp long)\n")
        f.write("\nDECLARE STREAM S(" + ", ".join("event" + t for t in types) + ")\n")
    with open(os.path.join(d, "stream_data.txt"), "w") as f:
        f.write("S:CSV:./stream.csv\n")


def prepare(stream, limit, spec):
    """Inputs for one stream prefix: ABXS path for bench_v2/FlinkCEP, CORE directory, the events, and the positions of
    the events of the pattern's types (to map CORE's per-event records to stream positions)."""
    lab = core_labels(spec)
    d = os.path.join(WORK, f"{stream}_{limit}_" + "".join(sorted(set(lab.values()))))
    done = os.path.join(d, ".ok2")  # format 2: only the pattern's types declared
    if stream == "citibike":
        abxs = CITI
    else:
        abxs = os.path.join(d, "stream.bin")
    if not os.path.exists(done):
        os.makedirs(d, exist_ok=True)
        if stream == "citibike":
            ts, ty = read_abxs(CITI, limit)
            base = "2023-07-01T00:00:00"
        elif stream == "suse_seq":
            n = limit
            assert n % 4 == 0
            ts = np.arange(1, n + 1, dtype=np.uint64)
            ty = np.repeat(np.frombuffer(b"ABCD", np.uint8), n // 4)
            base = "2024-02-08T15:45:29"  # the package's stream_size_N files start at 15:45:30 with timestamp 1
            write_abxs(abxs, ts, ty)
        elif stream == "boundary":  # spans exactly tau=10 and equal timestamps; 5 matches with span <= 10, 1 with < 10
            ts = np.array([0, 3, 10, 11, 11, 21], np.uint64)
            ty = np.frombuffer(b"EHEEKE", np.uint8)
            base = "2023-07-01T00:00:00"
            write_abxs(abxs, ts, ty)
        else:
            raise ValueError(stream)
        write_core_inputs(d, ts, ty, base, lab)
        open(done, "w").close()
    ts, ty = read_abxs(abxs, limit)
    rel = np.nonzero(np.isin(ty, np.frombuffer("".join(lab).encode(), np.uint8)))[0]
    return {"abxs": abxs, "dir": d, "ts": ts, "ty": ty, "events": len(ts), "relpos": rel}


def build_java():
    srcs = sorted(os.path.join(ENUM, "src", f) for f in os.listdir(os.path.join(ENUM, "src")) if f.endswith(".java"))
    stamp = os.path.join(CLASSES, "EnumCep.class")
    if os.path.exists(stamp) and all(os.path.getmtime(s) <= os.path.getmtime(stamp) for s in srcs):
        return
    os.makedirs(CLASSES, exist_ok=True)
    subprocess.run((["taskpolicy", "-b"] if BG else []) + [os.path.join(JAVA_HOME, "bin", "javac"), "--release", "11", "-cp", FLINK_JAR, "-d", CLASSES] + srcs,
                   check=True)


# --------------------------------------------------------------------------------------------- engines
def run_bench(engine, num, abxs, spec, tau, limit):
    # fill_cap/budget: never stop early (bench_v2 would otherwise stop a span run whose window has not filled after 30 s
    # and report the prefix total; suse_seq's window never fills)
    cmd = [os.path.join(B, "bench_v2"), "mode=span", "stream=" + abxs, "regex=" + regex_of(spec), f"tau={tau}", "engine=" + engine,
           f"limit={limit}", "fill_cap=1e9", "budget=1e18"]
    cmd += ["exact=0", "calib=" + CALIB] if engine == "opt" else ["num=" + num]  # opt picks plan and number type (as run2.py)
    rc, out, err, wall, rss = run_proc(cmd, hard_timeout=TIMEOUT + 60)
    if rc is None:
        return {"timeout": True, "oom": False, "wall_s": wall, "peak_rss": rss, "matches": None, "num": num}
    if rc:
        return {"error": f"bench_v2 failed ({rc}): {err.strip()[-2000:]}", "wall_s": wall, "peak_rss": rss, "matches": None, "num": num}
    r = json.loads(out)
    if r.get("truncated") or r.get("unfilled"):
        return {"error": "bench_v2 run truncated (stopped before the end of the prefix)", "wall_s": wall, "peak_rss": rss, "matches": None,
                "num": num, "bench_out": out.strip()[-2000:]}
    exact = num in ("bigint", "u128", "u64") and "..." not in r["last"]
    try:
        zero = float(r["last"]) == 0.0
    except ValueError:  # abbreviated bigint "...(N digits)"
        zero = False
    return {"timeout": False, "oom": False, "wall_s": wall, "peak_rss": rss, "proc_s": r["seconds"], "events": r["events"],
            "relevant": r["relevant"], "processed": r["processed"], "matches": r["last"] if exact else None, "matches_str": r["last"],
            "matches_log2": None if zero else r["max_log2"], "throughput": r["processed"] / r["seconds"] if r["seconds"] > 0 else None,
            "throughput_steady": r.get("throughput"), "num": num, "chosen": r.get("chosen"),
            "bench": {k: r.get(k) for k in ("peak_bytes", "rss_stream", "rss_peak", "steady_seconds", "steady_events", "unfilled", "truncated",
                                            "applicable", "chosen", "predicted_ns")}}


def progress_of(err, prefix="PROGRESS "):
    last = None
    for line in err.splitlines():
        if line.startswith(prefix):
            try:
                last = json.loads(line[len(prefix):])
            except ValueError:
                pass
    return last


def run_flinkcep(abxs, spec, tau, limit, verify=False):
    """One EnumCep process.  Always returns a record: finished, timeout (EnumCep's own deadline, or the driver's hard
    kill as a backstop), oom (exit 3 of -XX:+ExitOnOutOfMemoryError, which prints to stdout and runs no hooks), or
    error; wall_s and peak_rss are kept in all of them."""
    tmp = os.path.join(WORK, "flink_tmp")  # Flink's temp dirs (blob store etc.): EnumCep halts the JVM, so remove them here
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cmd = [os.path.join(JAVA_HOME, "bin", "java")] + JVM + ["-Djava.io.tmpdir=" + tmp, "-cp", CLASSES + ":" + FLINK_JAR, "EnumCep", "stream=" + abxs,
                                                           f"limit={limit}", "pattern=" + spec, f"tau={tau}", f"timeout={TIMEOUT}",
                                                           "verify=" + ("1" if verify else "0")]
    if DRY:
        cmd += ["warmup_events=2000"]
    rc, out, err, wall, rss = run_proc(cmd, hard_timeout=TIMEOUT + FLINK_SLACK)
    shutil.rmtree(tmp, ignore_errors=True)
    line = next((l for l in out.splitlines() if l.startswith("{")), None)
    r = json.loads(line) if line else {}
    oom = rc == 3 or "OutOfMemoryError" in out + err
    if rc == 0 and r and "error" not in r:
        r.update(wall_s=wall, peak_rss=rss, oom=False)
        if r["timeout"]:  # meters read at the deadline: the count so far is not the answer
            r.update(matches=None, matches_so_far=str(r["matches"]))
        else:
            r.update(matches=str(r["matches"]), matches_log2=log2_of(r["matches"]))
        return r
    pr = progress_of(err) or {}
    rec = {"timeout": rc is None, "oom": oom, "wall_s": wall, "peak_rss": rss, "rc": rc, "processed": pr.get("processed"), "matches": None,
           "matches_so_far": None if pr.get("matches") is None else str(pr["matches"]), "proc_s": pr.get("proc"), "phase": pr.get("phase"),
           "proc_s_from": "last PROGRESS line (lower bound)", "stderr_tail": err.strip()[-600:]}
    if not oom and rc is not None:
        rec["error"] = f"flinkcep failed ({rc}): {r.get('error', '')} {err.strip()[-2000:]}"
    return rec


def core_query(d, spec, tau, tag):
    q = os.path.join(d, f"query_{tag}.txt")
    with open(q, "w") as f:
        # CORE's WITHIN w keeps spans < w (measured: on the boundary stream WITHIN 10 gives 1 match, WITHIN 11 gives 5):
        # WITHIN tau + 1 keeps exactly the spans <= tau of def:span (integer timestamps)
        f.write(f"SELECT * FROM S\nWHERE {spec}\nWITHIN {tau + 1} [timestamp]\nCONSUME BY NONE\n")
    qd = os.path.join(d, f"query_data_{tag}.txt")
    with open(qd, "w") as f:
        f.write(f"FILE:./description.txt\nFILE:./query_{tag}.txt\n")
    return f"./query_data_{tag}.txt"


CORE_ARGS_NOTE = ("The SuSe package runs CORE with -f -o -l.  In this jar -f makes the CSV reader sleep 30 ms after every event "
                  "(StreamReader.readFromCSVParser: Thread.sleep(30) when BaseEngine.fastRun), and -l writes time and memory metrics "
                  "for every event (about 0.5 ms per event measured on 2,000 Citi Bike events).  We run with -o only and a constant "
                  "date column, so the reader's replay sleep is 0 ms; the per-event match counts are printed without -l as well.")


CORE_REC = re.compile(r"^([0-9][0-9.eE+-]*),(\d+)$", re.M)


def run_core(inp, ceql, tau, tag):
    """One CoreRunner process.  Always returns a record (finished, timeout, oom = exit 3 or OutOfMemoryError, or error),
    with wall_s and peak_rss.  stdout: one line "enumeration_seconds,cumulative_matches" per event that reaches CORE's
    engine (CoreRunner ends every record with a newline; a record cut off by the deadline has no count and is dropped).
    processed is the stream position after the last recorded event (events of undeclared types are dropped by CORE's
    reader before the engine), or the whole prefix when CORE finished."""
    d = inp["dir"]
    qd = core_query(d, ceql, tau, tag)
    cmd = [os.path.join(JAVA_HOME, "bin", "java")] + JVM + ["-cp", CLASSES + ":" + CORE_JAR, "CoreRunner", str(TIMEOUT),
                                                           "-q", qd, "-s", "./stream_data.txt", "-o"]
    rc, out, err, wall, rss = run_proc(cmd, cwd=d, hard_timeout=TIMEOUT + 120)
    shutil.rmtree(os.path.join(d, "files"), ignore_errors=True)  # CORE's output/measure directories, if any
    m = re.search(r"CORERUNNER (\{.*\})", err)
    info = json.loads(m.group(1)) if m else {}
    oom = rc == 3 or "OutOfMemoryError" in out + err
    timeout = rc is None or bool(info.get("timeout"))
    recs = CORE_REC.findall(out)
    k = len(recs)
    cnt = recs[-1][1] if recs else "0"
    complete = rc == 0 and not timeout and not oom
    rel = inp["relpos"]
    processed = inp["events"] if complete else (int(rel[min(k, len(rel)) - 1]) + 1 if k else 0)
    proc_s = info.get("main_s")
    r = {"timeout": timeout, "oom": oom, "wall_s": wall, "peak_rss": rss, "rc": rc, "proc_s": proc_s, "processed": processed,
         "records": k, "peak_heap": info.get("peak_heap"), "jvm": info.get("jvm"),
         "core_args": "-q QUERY -s STREAMS -o (SuSe package: -f -o -l; see CORE_ARGS_NOTE)", "ceql": ceql, "core_within": tau + 1}
    if recs:
        r["core_enum_s"] = float(recs[-1][0])  # CORE's own cumulative enumeration time
        if r["core_enum_s"] > 0:
            r["core_matches_per_s"] = int(cnt) / r["core_enum_s"]
    if proc_s is None:  # no shutdown hook (out of memory): the last progress line
        pr = progress_of(err, "CORERUNNER_PROGRESS ") or {}
        r.update(proc_s=pr.get("t"), proc_s_from="last CORERUNNER_PROGRESS line (lower bound)")
    if rc not in (0, 124, None) and not oom:
        r.update(error=f"core failed ({rc}): {err.strip()[-2000:]}", matches=None)
        return r
    if timeout or oom:
        r.update(matches=None, matches_so_far=cnt)
    else:
        r.update(matches=cnt, matches_log2=log2_of(cnt))
    if r["proc_s"]:
        r["throughput"] = processed / r["proc_s"]
    return r


# --------------------------------------------------------------------------------------------- experiment
def measure(fn, reps=None):
    """REPS separate runs unless one takes LONG seconds, times out, runs out of memory or fails; a failed first run is
    retried once.  Returns the median run by proc_s (over the runs without error) with all runs."""
    reps = 1 if DRY else (reps or REPS)
    runs = [fn()]
    if runs[0].get("error"):
        print(f"  ** retrying after: {runs[0]['error'][-300:]}", flush=True)
        runs.append(fn())
    while len([r for r in runs if not r.get("error")]) < reps and not any(runs[-1].get(k) for k in ("timeout", "oom", "error")) \
            and (runs[-1].get("proc_s") or 0) < LONG:
        runs.append(fn())
    ok = [r for r in runs if r.get("proc_s") is not None and not r.get("error")]
    best = sorted(ok, key=lambda r: r["proc_s"])[len(ok) // 2] if ok else runs[-1]
    rec = dict(best)
    rec["runs"] = [{k: r.get(k) for k in ("proc_s", "wall_s", "peak_rss", "matches", "timeout", "oom", "error")} for r in runs]
    return rec


def agree(rec, ref):
    """Agreement with the exact count (inverse/bigint) of the same setting: exact where both counts are exact, else
    on log2 (bench_v2 prints log2 with 9 significant digits, hence the tolerance)."""
    if ref is None or ref.get("error") or (ref.get("matches") is None and ref.get("matches_log2") is None and ref.get("matches_str") is None):
        return None
    if rec.get("matches") is not None and ref.get("matches") is not None:
        return rec["matches"] == ref["matches"]
    if ref.get("matches") == "0":
        try:
            return float(rec.get("matches_str") or "nan") == 0.0
        except ValueError:
            return None
    a = rec.get("matches_log2") if rec.get("matches_log2") is not None else log2_of(rec.get("matches"))
    b = log2_of(ref.get("matches")) if ref.get("matches") is not None else ref.get("matches_log2")
    if a is None or b is None:
        return None
    return abs(a - b) <= 2e-8 * max(1.0, abs(b))


PM_CACHE = {}


def sweep(st, part, stream, spec, settings, verify=False, reps=None):
    """settings: list of (tau, limit) in increasing difficulty.  Enumerators that time out or run out of memory are not
    run on later settings of the sweep (recorded as skipped).  On resume, only timeouts/oom of earlier settings of the
    current list count (a setting added below an old timeout is measured); failed runs are measured again."""
    ceql = ceql_of(spec)
    idx = {(str(t), str(l)): i for i, (t, l) in enumerate(settings)}
    dead = {}  # engine -> (index of the setting that stopped it, reason)
    for r in st.data:  # resume: earlier timeouts / out-of-memory exits of this sweep
        if r.get("part") == part and r.get("stream") == stream and r.get("pattern") == spec and (r.get("timeout") or r.get("oom")) \
                and not r.get("skipped") and (str(r.get("tau")), str(r.get("limit"))) in idx:
            i = idx[(str(r["tau"]), str(r["limit"]))]
            if r["engine"] not in dead or i < dead[r["engine"]][0]:
                dead[r["engine"]] = (i, f"{'timeout' if r.get('timeout') else 'oom'} at tau={r['tau']} limit={r['limit']}")
    for i, (tau, limit) in enumerate(settings):
        inp = prepare(stream, limit, spec)
        if not st.has(part=part, engine="core-ingest", stream=stream, pattern=spec, tau=None, limit=limit) and part == "grid":
            r = measure(lambda: run_core(inp, "eventZ ; eventZ", tau, "ingest"), reps)
            st.add({"part": part, "engine": "core-ingest", "label": LABELS["core-ingest"], "stream": stream, "pattern": spec, "tau": None,
                    "limit": limit, "regex": regex_of(spec), "unit": "ms" if stream == "citibike" else "events (timestamps 1..N)", **CONFIG, **r})
            print(f"enum {part} {stream:9s} N={limit:<7} core-ingest  {r.get('proc_s') or 0:9.3f} s", flush=True)
        pm = None
        for engine in ENGINES:
            key = dict(part=part, engine=engine, stream=stream, pattern=spec, tau=tau, limit=limit)
            if st.has(**key):
                continue
            if pm is None:
                pk = (stream, limit, spec, tau)
                if pk not in PM_CACHE:
                    PM_CACHE[pk] = partials(spec, inp["ts"], inp["ty"], tau)
                pm = PM_CACHE[pk]
            base = {**key, "label": LABELS[engine], "regex": regex_of(spec), "unit": "ms" if stream == "citibike" else "events (timestamps 1..N)",
                    **CONFIG, **pm}
            if engine in dead and dead[engine][0] < i:
                st.add({**base, "skipped": True, "reason": dead[engine][1]})
                print(f"enum {part} {stream:9s} tau={tau:<8} N={limit:<7} {engine:10s} skipped ({dead[engine][1]})", flush=True)
                continue
            if engine == "inverse":
                r = measure(lambda: run_bench("inverse", "bigint", inp["abxs"], spec, tau, limit), reps)
            elif engine == "opt":
                r = measure(lambda: run_bench("opt", "xfloat", inp["abxs"], spec, tau, limit), reps)
            elif engine == "rowstackrt":
                r = measure(lambda: run_bench("rowstackrt", "xfloat", inp["abxs"], spec, tau, limit), reps)
            elif engine == "flinkcep":
                r = measure(lambda: run_flinkcep(inp["abxs"], spec, tau, limit, verify), reps)
            else:
                r = measure(lambda: run_core(inp, ceql, tau, str(tau)), reps)
            if r.get("error"):
                print(f"  ** ERROR {engine}: {r['error'][-400:]}", flush=True)
            ref = st.get(part=part, engine="inverse", stream=stream, pattern=spec, tau=tau, limit=limit)
            rec = {**base, **r, "exact": ref.get("matches") if ref else None}
            rec["agrees"] = agree(rec, ref) if engine != "inverse" else (None if r.get("error") else True)
            st.add(rec)
            if rec.get("timeout") or rec.get("oom"):
                dead[engine] = (i, f"{'timeout' if rec.get('timeout') else 'oom'} at tau={tau} limit={limit}")
            elif rec.get("error"):  # not run further in this sweep; re-run on resume
                dead[engine] = (i, f"error at tau={tau} limit={limit}")
            flag = " TIMEOUT" if rec.get("timeout") else " OOM" if rec.get("oom") else " ERROR" if rec.get("error") else ""
            m = rec.get("matches") or rec.get("matches_str") or f"(so far {rec.get('matches_so_far')})"
            print(f"enum {part} {stream:9s} tau={tau:<8} N={limit:<7} {engine:10s} {rec.get('proc_s') or 0:9.3f} s  processed={rec.get('processed')}"
                  f"  matches={m}  agrees={rec['agrees']}{flag}", flush=True)
            if rec["agrees"] is False:
                print(f"  ** DISAGREEMENT: {engine} {rec.get('matches')} vs exact {rec['exact']}", flush=True)


def verify():
    """Correctness on the smallest settings: exact agreement of FlinkCEP, CORE and inverse/bigint (rowstackrt/xfloat
    within rounding), FlinkCEP's matches checked for duplicates (as sets of positions) and for span <= tau, and a
    boundary stream with spans of exactly tau and equal timestamps (5 matches with span <= 10, 1 with span < 10)."""
    st = Store("enum", KEYS)
    sweep(st, "verify", "boundary", "E (HK)* E", [(10, 6)], verify=True, reps=1)
    sweep(st, "verify", "citibike", "E (HK)* E", [(t, 2000 if DRY else 20000) for t in (1000, 5000, 10000)], verify=True, reps=1)
    sweep(st, "verify", "suse_seq", "A B C D", [(SUSE_TAU, n) for n in (4, 8, 16, 32)], verify=True, reps=1)
    bad = [r for r in st.data if r.get("part") == "verify" and r.get("agrees") is False]
    dup = [r for r in st.data if r.get("part") == "verify" and r.get("engine") == "flinkcep" and r.get("distinct") not in (None, -1)
           and str(r.get("distinct")) != str(r.get("matches"))]
    span = [r for r in st.data if r.get("part") == "verify" and r.get("engine") == "flinkcep" and (r.get("max_span") or -1) > r["tau"]]
    print(f"verify: {len(bad)} disagreements, {len(dup)} runs with duplicate matches, {len(span)} runs with a span > tau", flush=True)


def grid():
    st = Store("enum", KEYS)
    sweep(st, "grid", "citibike", "E (HK)* E", [(t, CITI_LIMIT) for t in CITI_TAUS])
    sweep(st, "grid", "suse_seq", "A B C D", [(SUSE_TAU, n) for n in SUSE_SIZES])


PARTS = {"verify": verify, "grid": grid}

if __name__ == "__main__":
    if (DRY or BG) and not os.environ.get("ABAX_RES"):
        sys.exit("ABAX_DRY / ABAX_BG are for tests: set ABAX_RES to a scratch directory")
    os.makedirs(WORK, exist_ok=True)
    build_java()
    for p in sys.argv[1:] or ["verify", "grid"]:
        PARTS[p]()
