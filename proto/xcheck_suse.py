"""Cross-check: our exact span-semantics count vs. the SuSe authors' binary run with an unbounded summary."""
import json, os, subprocess, sys, tempfile, time
from algebra import span_counts, dp_row, final_sum
from regex_nfa import to_dfa, to_nfa

SUSE = "../suse-baseline-2026-11-06"
BIN = os.path.join(SUSE, "build/out/summary_selector_plus_wide")   # authors' code, 512-bit counters
STREAM = os.path.join(SUSE, "runs/data/nasdaq.stream")

def load(n):
    tok = open(STREAM).read().split()
    return [(tok[i], int(tok[i + 1])) for i in range(0, 2 * n, 2)]

def suse_truth(query, events, tau, eval_ts):
    with tempfile.TemporaryDirectory() as d:
        rep = os.path.join(d, "r.json")
        inp = " ".join(f"{c} {t}" for c, t in events)
        cmd = [BIN, f"--query={query}", "--strategy=fifo", f"--summary-size={len(events) + 10}",
               f"--time-window-size={tau}", f"--report={rep}",
               "--evaluation-timestamps=" + ",".join(map(str, eval_ts))]
        t0 = time.time()
        subprocess.run(cmd, input=inp, text=True, capture_output=True, check=True)
        dt = time.time() - t0
        r = json.loads(open(rep).read())
        return r, dt

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    events = load(n)
    eval_ts = [events[i][1] for i in range(len(events) // 10, len(events), len(events) // 10)]
    for query in ["A(B|G)*A", "A*G(A|B)*G*A", "ABC", "DEC", "D(E|C)*F", "C+F"]:
        for tau in [100, 500]:
            r, dt = suse_truth(query, events, tau, eval_ts)
            res = {}
            for name, aut in (("nfa", to_nfa(query)), ("dfa", to_dfa(query))):
                t0 = time.time()
                obs, last = {}, 0
                prev = 0
                for ts, tot in span_counts(aut, events, tau):
                    if ts in eval_ts:
                        obs[ts] = prev          # SuSe observes *before* processing the event with that timestamp
                    prev = tot
                res[name] = (prev, [obs[t] for t in sorted(obs)], time.time() - t0)
            suse_obs = [int(x) for x in r["observed_matches"]]
            ok_nfa = res["nfa"][0] == int(r["final_matches"]) and res["nfa"][1] == suse_obs
            ok_dfa = res["dfa"][0] == int(r["final_matches"]) and res["dfa"][1] == suse_obs
            print(f"{query:14s} tau={tau:4d} suse_final={float(int(r['final_matches'])):.4e} detected={float(int(r['detected_matches'])):.4e} "
                  f"nfa_match={ok_nfa} dfa_match={ok_dfa}  suse_time={dt:.2f}s ours_py={res['dfa'][2]:.2f}s")

main()
