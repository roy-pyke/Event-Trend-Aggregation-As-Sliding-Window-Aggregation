"""E1: head-to-head with SuSe (SIGMOD'25) on the authors' NASDAQ grid.

The SuSe / FIFO / Random runs are the ones recorded in ../suse-baseline-2026-11-06/runs/results (authors' code,
this machine).  For every configuration we compute the exact answer (the paper's x_opt: aggregate over the whole
stream) at the same evaluation timestamps and report SuSe's absolute recall and the processing rates.
"""
import json, math, os, subprocess, sys, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUSE = os.path.join(os.path.dirname(ROOT), "suse-baseline-2026-11-06", "runs", "results")
BIN = os.path.join(ROOT, "build", "bench_span")
STREAM = os.path.join(ROOT, "data", "nasdaq.stream")


def ours(query, tau, eval_ts, engine, num, extra=()):
    cmd = [BIN, f"regex={query}", f"stream={STREAM}", f"tau={tau}", f"engine={engine}", f"num={num}", "full=1",
           "eval=" + ",".join(map(str, eval_ts)), *extra]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def log10(x):
    x = int(x)
    return math.log10(x) if x > 0 else float("-inf")


def main():
    grid = json.load(open(os.path.join(SUSE, "nasdaq_grid.json")))
    wide = {(r["query"], r["tw"], r["s"]): r for r in json.load(open(os.path.join(SUSE, "nasdaq_suse_wide.json")))}
    out = []
    for cfg in grid:
        q, tau, s = cfg["query"], cfg["tw"], cfg["s"]
        reps = dict(cfg["reports"])
        w = wide.get((q, tau, s))
        if w and "suse" in w["reports"]:
            reps["suse"] = w["reports"]["suse"]          # 512-bit counters: no wrap-around
        ts = reps["suse"]["observed_timestamps"]
        exact = ours(q, tau, ts, "inverse", "bigint", ["repeat=3"])
        if not exact["applicable"]:
            exact = ours(q, tau, ts, "rowstackrt", "bigint")
        xf = ours(q, tau, ts, "rowstackrt", "xfloat", ["repeat=3"])
        truth = [int(x) for x in exact["obs"]]
        assert len(truth) == len(ts)
        row = {"query": q, "tau": tau, "summary": s, "truth_final": exact["total"], "truth_final_log10": log10(exact["total"]),
               "exact_engine": exact["engine"], "exact_throughput": exact["throughput"], "exact_peak_bytes": exact["peak_bytes"],
               "xf_throughput": xf["throughput"], "xf_peak_bytes": xf["peak_bytes"], "max_window": exact["max_window"],
               "xf_max_rel_err": max(abs(a - b) * math.log(2) for a, b in zip(xf["obs_log2"], exact["obs_log2"])) if truth else 0.0}
        for name in ("suse", "fifo", "random"):
            r = reps[name]
            obs = [int(x) for x in r["observed_matches"]]
            # absolute recall at each evaluation timestamp where the truth is non-zero
            rec = [log10(o) - log10(t) if o > 0 else float("-inf") for o, t in zip(obs, truth) if t > 0]
            finite = [x for x in rec if x != float("-inf")]
            row[name] = {"throughput": r["processed_events"] / (r["runtime_ns"] / 1e9), "avg_latency_ns": r["average_latency_ns"],
                         "max_latency_ns": r["max_latency_ns"], "final": str(r["final_matches"]),
                         "median_log10_recall": statistics.median(rec) if rec else None,
                         "best_log10_recall": max(rec) if rec else None,
                         "zero_fraction": (len(rec) - len(finite)) / len(rec) if rec else None,
                         "exceeds_truth": sum(1 for o, t in zip(obs, truth) if o > t)}
        out.append(row)
        print(f"{q:14s} tau={tau:3d} |S|={s:3d} truth=1e{row['truth_final_log10']:.1f} ours: {row['exact_throughput']/1e6:6.1f}M ev/s exact, "
              f"{row['xf_throughput']/1e6:6.1f}M ev/s xfloat (err {row['xf_max_rel_err']:.1e}), {row['exact_peak_bytes']} B | "
              f"SuSe: {row['suse']['throughput']:9.0f} ev/s, median recall 1e{row['suse']['median_log10_recall']:.1f}, best 1e{row['suse']['best_log10_recall']:.1f}"
              f" | FIFO: {row['fifo']['throughput']:7.0f} ev/s, median recall 1e{row['fifo']['median_log10_recall']}", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "e1_suse_nasdaq.json"), "w"), indent=1)


main()
