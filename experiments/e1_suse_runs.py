"""E1, SuSe side: run the SuSe authors' code on their NASDAQ grid (Fig. 13a of the SuSe paper) and record the reports.

    python3 experiments/e1_suse_runs.py                        # all 18 configurations -> results/suse_runs/*.json
    python3 experiments/e1_suse_runs.py --config 'A(B|G)*A:100:100' --out /tmp/check   # a subset, elsewhere

Grid: 2 queries x time window tw in {100, 250, 500} x summary size s in {100, 250, 500}; 400 evaluation timestamps
drawn by the authors' generator with the authors' seeds (from their evaluation_script.sh).  Every configuration
runs the strategies suse, fifo and random with the published 128-bit build (nasdaq_grid.json) and suse once more
with 512-bit counters (nasdaq_suse_wide.json), because the 128-bit counters wrap around on this benchmark.
experiments/e1_suse_nasdaq.py then computes the exact answers at the same timestamps and compares.

Needs scripts/setup_suse.sh (sources + binaries) and data/nasdaq.stream (scripts/prepare_data.py).
Runs are sequential by default (WORKERS=1): parallel workers distort the timings (six workers inflated SuSe's
runtimes by about 2.7x on the paper's machine). WORKERS>1 is fine when only the reports (accuracy) matter.
Cost: about 24.5 CPU-hours for the full grid on the paper's machine, almost all of it in the fifo and random
strategies (up to 1.5 hours for one run); suse alone takes seconds to a minute per configuration.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUSE = os.environ.get("SUSE_DIR", os.path.join(ROOT, "third_party", "SuSe"))
BUILD = os.environ.get("SUSE_BUILD", os.path.join(ROOT, "baselines", "suse", "build"))
EXP = os.path.join(SUSE, "reproducibility_submission", "real_world_experiments", "NASDAQ")
STREAM, PROBS = os.path.join(ROOT, "data", "nasdaq.stream"), os.path.join(ROOT, "data", "nasdaq.probs")
QUERIES = ["A(B|G)*A", "A*G(A|B)*G*A"]
TWS, SSS = [100, 250, 500], [100, 250, 500]
N = TTL = 462028          # the authors' scripts draw timestamps up to 462,028 (the stream has 458,326 events)
NEVAL = 400


def ratio(a, b):
    """The authors' append_to_report.py ratio, with its zero conventions."""
    a, b = int(a), int(b)
    if a > 0 and b > 0:
        return a / b
    if a == 0 and b > 0:
        return 1 / b
    if a > 0 and b == 0:
        return a / 1
    return 0


def authors_seeds():
    txt = open(os.path.join(EXP, "evaluation_script.sh")).read()
    return [int(x) for x in re.search(r"SEEDS=\(([^)]*)\)", txt).group(1).split()]


def eval_timestamps(s, seed):
    """The authors' timestamp generator, run in isolation (python -I, scratch copy)."""
    d = tempfile.mkdtemp(prefix="suse_gen_")
    try:
        gen = shutil.copy(os.path.join(EXP, "evaluation_timestamp_generator.py"), d)
        return subprocess.run([sys.executable, "-I", gen, f"--summary_size={s}", f"--stream_size={N}",
                               f"--number_of_evaluation_timestamps={NEVAL}", "--distribution_name=uniform",
                               f"--random_seed={seed}"], capture_output=True, text=True, check=True, cwd=d).stdout.strip()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_strategy(binary, query, strategy, s, tw, ts, seed):
    fd, rep = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    cmd = [os.path.join(BUILD, binary), f"--query={query}", f"--strategy={strategy}", f"--probabilities-file={PROBS}",
           f"--summary-size={s}", f"--time-window-size={tw}", f"--time-to-live={TTL}",
           f"--evaluation-timestamps={ts}", f"--report={rep}", f"--seed={seed}"]
    t0 = time.time()
    with open(STREAM) as f:
        subprocess.run(cmd, stdin=f, stdout=subprocess.DEVNULL, check=True)
    r = json.load(open(rep))
    os.remove(rep)
    r["wall_s"] = time.time() - t0
    return r


def compare(reports, ref="suse"):
    out = {}
    for name, r in reports.items():
        if name != ref:
            per_ts = [ratio(a, b) for a, b in zip(reports[ref]["observed_matches"], r["observed_matches"])]
            out[f"RRI {ref}/{name}"] = sum(per_ts) / len(per_ts) if per_ts else float("nan")
            out[f"Total {ref}/{name}"] = ratio(reports[ref]["final_matches"], r["final_matches"])
    return out


def one(query, tw, s, seed, strategies=("suse", "fifo", "random")):
    ts = eval_timestamps(s, seed)
    grid = {name: run_strategy("summary_selector", query, name, s, tw, ts, seed) for name in strategies}
    wide = {"suse": run_strategy("summary_selector_wide", query, "suse", s, tw, ts, seed)}
    head = {"query": query, "tw": tw, "s": s, "seed": seed}
    print(f"{query:14s} tw={tw:3d} s={s:3d}  suse(512-bit) final={wide['suse']['final_matches']}", flush=True)
    return {**head, "reports": grid, **(compare(grid) if "suse" in grid else {})}, {**head, "reports": wide}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", help="QUERY:TW:S (repeatable); default: the full grid")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "suse_runs"))
    ap.add_argument("--strategies", default="suse,fifo,random",
                    help="strategies of the 128-bit grid run (fifo and random are the slow ones)")
    args = ap.parse_args()
    seeds = authors_seeds()
    jobs = []
    for q in QUERIES:
        for k, (tw, s) in enumerate((tw, s) for tw in TWS for s in SSS):
            jobs.append((q, tw, s, seeds[k]))          # the authors assign seeds in this order, per query
    if args.config:
        wanted = {tuple(c.rsplit(":", 2)) for c in args.config}
        jobs = [j for j in jobs if (j[0], str(j[1]), str(j[2])) in wanted]
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 1))) as ex:
        res = list(ex.map(lambda j: one(*j, strategies=tuple(args.strategies.split(","))), jobs))
    os.makedirs(args.out, exist_ok=True)
    json.dump([g for g, _ in res], open(os.path.join(args.out, "nasdaq_grid.json"), "w"), indent=1)
    json.dump([w for _, w in res], open(os.path.join(args.out, "nasdaq_suse_wide.json"), "w"), indent=1)
    print(f"wrote {len(res)} configurations to {args.out}")


if __name__ == "__main__":
    main()
