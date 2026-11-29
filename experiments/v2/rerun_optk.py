"""Re-run the keyed Abax-Opt (engine optk) after the per-start fix of the keyed selector (bench_v2.cpp keyed_stats:
live START events counted per event, not start_frac * m per window).

Only the optk records of realk, freshk and keysk change; the fixed plans are kept as they are (their code did not
change).  The optk records are removed once (marker file results/v2/optk_v2.reset; their previous choice and rate go
to the queue log for the before/after comparison) and run2's realk, freshk and keysk then re-run exactly the missing
records.  Binary: build2/bench_v2, rebuilt by the queue line before this script.  Usage: python3 -I experiments/v2/rerun_optk.py
"""
import importlib.util, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("run2", os.path.join(ROOT, "experiments", "v2", "run2.py"))
run2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run2)

STORES = ("realk", "freshk", "keysk")


def reset():
    marker = os.path.join(run2.RES, "optk_v2.reset")
    if os.path.exists(marker):
        return
    for name in STORES:
        path = os.path.join(run2.RES, name + ".json")
        recs = json.load(open(path))
        old = [r for r in recs if r.get("engine") == "optk"]
        for r in old:
            where = " ".join(f"{k}={r.get(k)}" for k in ("dataset", "regex", "tau_s", "slide_s", "K", "k") if k in r)
            print(f"[rerun_optk] {name} previous: {where} chosen={r.get('chosen')} throughput={r.get('throughput')}", flush=True)
        tmp = path + ".tmp"
        json.dump([r for r in recs if r.get("engine") != "optk"], open(tmp, "w"), indent=1)
        os.replace(tmp, path)
        print(f"[rerun_optk] {name}: removed {len(old)} optk records", flush=True)
    open(marker, "w").write("optk records removed for the re-run with the per-start fix of the keyed selector\n")


if __name__ == "__main__":
    run2.check_power()
    reset()
    for name in STORES:
        run2.EXPERIMENTS[name]()
    print("[rerun_optk] done", flush=True)
