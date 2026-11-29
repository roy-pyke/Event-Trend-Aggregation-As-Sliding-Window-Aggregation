"""Re-measure the vector smooth histogram (VSH) after the pruning rule of the v2 paper (Repair A, histogram.hpp:
the boundary beyond the horizon takes no part in pruning; it and its successor are both kept).

Only the VSH records change; the exact baselines, SuSe runs and stream statistics are kept as they are.
  v1 E7 (results/e7_smooth.json), v1 E9 (results/e9_magnitude.json): every record with engine "vsh", same arguments
      and repetitions as experiments/run.py, derived fields recomputed against the stored exact record;
  v1 E10 (results/e10_summary_regime.json): the "vsh_<eps>" entries of every row (the exact run is repeated for the
      per-timestamp truth, as e10_refresh does);
  v2 suse_mem (results/v2/suse_mem.json): the VSH records are removed once (marker file) and run2.suse_mem re-runs
      exactly the missing records.
Each re-measured record carries "rule": "repairA"; the script resumes per record.  Binary: build2/bench_span (v2 build,
rebuilt with the new rule).  Usage: python3 -I experiments/v2/rerun_vsh.py
"""
import importlib.util, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ABAX_BUILD", os.path.join(ROOT, "build2"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load_module("v1run", os.path.join(ROOT, "experiments", "run.py"))
run2 = load_module("run2", os.path.join(ROOT, "experiments", "v2", "run2.py"))
check_power = run2.check_power


def measure(**kw):
    check_power()
    r = v1.call("bench_span", **kw)
    check_power()
    return r


def save(path, data):
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def e7_e9():
    for name, exact_engine in (("e7_smooth", "inverse"), ("e9_magnitude", "rowstackrt")):
        path = os.path.join(ROOT, "results", name + ".json")
        recs = json.load(open(path))
        exact = {(r["query"], r["tau"]): r for r in recs if r.get("engine") == exact_engine}
        for i, old in enumerate(recs):
            if old.get("engine") != "vsh" or old.get("rule") == "repairA":
                continue
            q, tau = old["query"], old["tau"]
            stream = "synthetic:20000000:ABCDEFGH:0:1"
            ex = exact[(q, tau)]
            if name == "e7_smooth":
                beta = old["beta"]
                r = measure(regex=q, stream=stream, tau=tau, engine="vsh", mode="ratio", num="u128", beta=beta, full=1, stats="exact")
                lo, hi, tr = int(r["total"]), int(r["total_hi"]), int(ex["total"])
                r.update(exp="e7", query=q, tau=tau, engine="vsh", beta=beta, truth=str(tr), width=hi / lo - 1 if lo else None,
                         err_lower=(tr - lo) / tr if tr else 0.0, err_mid=abs((lo + hi) / 2 - tr) / tr if tr else 0.0, bracket=bool(lo <= tr <= hi))
                tag = f"beta={beta}"
            else:
                eps = old["eps"]
                r = measure(regex=q, stream=stream, tau=tau, engine="vsh", mode="power", num="xfloat", eps=eps, stats="exact")
                lo, hi, tr = r["total_log2"], r["total_hi_log2"], ex["total_log2"]
                r.update(exp="e9", query=q, tau=tau, engine="vsh", eps=eps, truth_log2=tr, width=1 - lo / hi, err_lower=(tr - lo) / tr,
                         bracket=bool(lo <= tr * (1 + 1e-9) and tr <= hi * (1 + 1e-9)))
                tag = f"eps={eps}"
            # (2026-11-22) no longer copies the old record's "stats" label: bench_span reports its own ("exact" here)
            r["rule"] = "repairA"
            r["previous"] = {k: old.get(k) for k in ("peak_bytes", "max_window", "width", "throughput", "bracket")}
            recs[i] = r
            save(path, recs)
            print(f"[rerun_vsh] {name} {q} tau={tau} {tag}: bytes {old.get('peak_bytes')} -> {r['peak_bytes']}, held {old.get('max_window')} -> {r['max_window']}, "
                  f"width {old.get('width')} -> {r['width']}, bracket {r['bracket']}", flush=True)


def e10():
    path = os.path.join(ROOT, "results", "e10_summary_regime.json")
    rows = json.load(open(path))
    stream = os.path.join(ROOT, "data", "citibike.stream")
    l10 = math.log10(2)
    for row in rows:
        if row.get("vsh_rule") == "repairA":
            continue
        n, q, tau = row["events"], row["query"], row["tau"]
        eval_ts = [int(n * (i + 1) / 20) for i in range(20)]
        kw = dict(regex=q, stream=stream, limit=n, tau=tau, eval=",".join(map(str, eval_ts)), stats="exact")
        ex = measure(engine="rowstackrt", num="xfloat", **kw)
        assert abs(ex["total_log2"] * l10 - row["truth_final_log10"]) < 1e-9, "exact result changed"
        prev = {}
        for eps in (0.05, 0.01):
            v = measure(engine="vsh", mode="power", eps=eps, num="xfloat", **kw)
            brk = all(lo <= tr * (1 + 1e-9) + 1e-9 and tr <= hi * (1 + 1e-9) + 1e-9 for lo, hi, tr in zip(v["obs_log2"], v["obs_hi_log2"], ex["obs_log2"]))
            prev[f"vsh_{eps}"] = row[f"vsh_{eps}"]
            row[f"vsh_{eps}"] = {"lo_log10": v["total_log2"] * l10, "hi_log10": v["total_hi_log2"] * l10, "bytes": v["peak_bytes"], "held": v["max_window"],
                                 "throughput": v["throughput"], "bracket_all": brk}
        row["vsh_rule"] = "repairA"
        row["vsh_previous"] = prev
        save(path, rows)
        print(f"[rerun_vsh] e10 tau={tau}: VSH eps=0.01 bytes {prev['vsh_0.01']['bytes']} -> {row['vsh_0.01']['bytes']}, "
              f"held {prev['vsh_0.01']['held']} -> {row['vsh_0.01']['held']}, bracket {row['vsh_0.01']['bracket_all']}", flush=True)


def suse_mem():
    path = os.path.join(run2.RES, "suse_mem.json")
    marker = os.path.join(run2.RES, "suse_mem.vsh_reset")
    if not os.path.exists(marker):
        recs = json.load(open(path))
        old = [r for r in recs if r.get("engine") == "vsh"]
        for r in old:  # the previous values stay in the queue log for the before/after comparison
            print(f"[rerun_vsh] suse_mem previous: tau={r['tau']} eps={r['param']} bytes={r.get('bytes')} rss={r.get('rss')} err_median={r.get('err_log10_median')} "
                  f"width_max={r.get('width_log10_max')} certified={r.get('certified')}", flush=True)
        save(path, [r for r in recs if r.get("engine") != "vsh"])
        open(marker, "w").write("VSH records removed for the re-measurement with Repair A\n")
        print(f"[rerun_vsh] suse_mem: removed {len(old)} VSH records", flush=True)
    run2.suse_mem()


def exact_stats():
    """2026-11-22: e7_e9() above timed the VSH runs without stats=exact, so peak_bytes and max_window of those records
    were the sampled values while the records kept the label "exact" of the v1 records.  This pass adds the untimed
    exact replay that experiments/run.py's call() performs for stats=exact (same binary build2/bench_span, unchanged
    since those runs): it checks that the bounds are identical, replaces peak_bytes and max_window, and keeps the
    sampled values in "sampled_stats".  Resumes per record ("stats_pass")."""
    for name in ("e7_smooth", "e9_magnitude"):
        path = os.path.join(ROOT, "results", name + ".json")
        recs = json.load(open(path))
        for i, r in enumerate(recs):
            if r.get("engine") != "vsh" or r.get("stats_pass"):
                continue
            kw = dict(regex=r["query"], stream="synthetic:20000000:ABCDEFGH:0:1", tau=r["tau"], engine="vsh")
            if name == "e7_smooth":
                kw.update(mode="ratio", num="u128", beta=r["beta"], full=1)
                same = lambda x: (x["total"], x["total_hi"]) == (r["total"], r["total_hi"])
            else:
                kw.update(mode="power", num="xfloat", eps=r["eps"])
                same = lambda x: (x["total_log2"], x["total_hi_log2"]) == (r["total_log2"], r["total_hi_log2"])
            x = v1.once("bench_span", stats="exact", **kw)
            if x.get("stats") != "exact" or not same(x):
                raise RuntimeError(f"{name} {kw}: exact replay differs from the timed record ({x.get('stats')})")
            sampled = {"peak_bytes": r["peak_bytes"], "max_window": r["max_window"]}
            r.update(peak_bytes=x["peak_bytes"], max_window=x["max_window"], stats="exact", stats_pass="2026-11-22", sampled_stats=sampled)
            recs[i] = r
            save(path, recs)
            print(f"[rerun_vsh] exact {name} {r['query']} tau={r['tau']} {('beta=' + str(r.get('beta'))) if name == 'e7_smooth' else ('eps=' + str(r.get('eps')))}: "
                  f"bytes {sampled['peak_bytes']} -> {x['peak_bytes']}, held {sampled['max_window']} -> {x['max_window']}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["exact"]:   # python3 -I experiments/v2/rerun_vsh.py exact
        exact_stats()
        print("[rerun_vsh] exact done", flush=True)
        sys.exit(0)
    check_power()
    e7_e9()
    e10()
    suse_mem()
    print("[rerun_vsh] done", flush=True)
