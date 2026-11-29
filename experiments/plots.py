"""Figures, tables and number macros for the paper, generated from results/*.json.

Design notes (static figures for print):
  * one colour + one marker + one line style per engine, fixed across all figures (identity is never colour alone);
  * colours are the validated categorical palette of the data-viz guideline (CVD-checked with its validator);
  * log-log axes, a single y-axis per panel, recessive grid, legend always present.
"""
import json, math, os, statistics, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd6"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.3, "lines.markersize": 4.2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})

# entity -> (label, colour, marker, linestyle); "ours" solid, prior strategies dashed/dotted
STYLE = {
    ("rowstackrt", "xfloat"): ("Abax RowStack-RT (float)", "#2a78d6", "o", "-"),
    ("rowstack", "xfloat"): ("Abax RowStack (float)", "#1baf7a", "s", "-"),
    ("inverse", "bigint"): ("Abax Inverse (exact, big int.)", "#6250d6", "D", "-"),
    ("inverse", "u128"): ("Abax Inverse (exact, 128 bit)", "#6250d6", "d", ":"),
    ("generic", "xfloat"): ("Generic two-stacks", "#eda100", "^", "-."),
    ("perstart", "xfloat"): ("Per-start counters (A-Seq-style)", "#eb6834", "v", "--"),
    ("perevent", "xfloat"): ("Per-event counters (SuSe-style)", "#e34948", "X", "--"),
    ("perwindow", "xfloat"): ("Per-window counters (GRETA/COGRA-style)", "#e87ba4", "P", "--"),
    ("recompute", "xfloat"): ("Recompute", "#008300", "+", ":"),
    ("suse", ""): ("SuSe (authors' code)", "#e34948", "*", "--"),
}
ORDER = list(STYLE)
# labels for single-column figures: the legend must not be wider than the axes, or the whole figure is scaled down
SHORT = {
    ("rowstackrt", "xfloat"): "RowStack-RT (float)", ("rowstack", "xfloat"): "RowStack (float)",
    ("inverse", "bigint"): "Inverse (big integers)", ("inverse", "u128"): "Inverse (128 bit)",
    ("generic", "xfloat"): "Generic two-stacks", ("perstart", "xfloat"): "Per-start (A-Seq-style)",
    ("perevent", "xfloat"): "Per-event (SuSe-style)", ("perwindow", "xfloat"): "Per-window (GRETA/COGRA-style)",
    ("recompute", "xfloat"): "Recompute",
}


def load(name):
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def ok(r):
    return not r.get("timeout") and r.get("applicable", True)


def series(recs, xkey, ykey, **filt):
    out = {}
    for r in recs:
        if any(r.get(k) != v for k, v in filt.items()) or not ok(r):
            continue
        out.setdefault((r["engine"], r.get("num", "")), []).append((r[xkey], r[ykey]))
    return {k: sorted(v) for k, v in out.items()}


def draw(ax, ser, keys=None, short=False):
    for key in ORDER:
        if key not in ser or (keys and key not in keys):
            continue
        label, col, mk, ls = STYLE[key]
        if short:
            label = SHORT[key]
        xs, ys = zip(*ser[key])
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, label=label, markerfacecolor=col if mk not in "+x" else None, markeredgewidth=0.9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major")
    ax.tick_params(length=2.5, width=0.5)


def legend_below(fig, axes, ncol, narrow=False):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    kw = dict(columnspacing=0.6, handlelength=1.9, handletextpad=0.4) if narrow else dict(columnspacing=1.1, handlelength=2.6)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", name)


MACROS = {}


def macro(name, value):
    MACROS[name] = value


def sci(x, digits=1):
    """LaTeX scientific notation."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits}f}\\cdot 10^{{{e}}}"


def human(x):
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if x >= div:
            v = x / div
            return f"{v:.0f}{unit}" if v >= 100 else f"{v:.1f}{unit}"
    return f"{x:.0f}"


# ------------------------------------------------------------------------------------------------ E2
def fig_window():
    recs = load("e2_window_size")
    if not recs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 2.45), sharex=True)
    titles = {"ABCD": "sequence query $ABCD$", "A(B|C)*D": "Kleene query $A(B|C)^{*}D$"}
    for j, q in enumerate(["ABCD", "A(B|C)*D"]):
        draw(axes[0][j], series(recs, "tau", "throughput", query=q))
        draw(axes[1][j], series(recs, "tau", "peak_bytes", query=q))
        axes[0][j].set_title(titles[q])
        axes[1][j].set_xlabel(r"time window $\tau$ (events)")
    axes[0][0].set_ylabel("events/s")
    axes[1][0].set_ylabel("bytes")
    for j in range(2):   # the panels are low: fix the decades that carry a label
        axes[0][j].set_yticks([1e4, 1e6, 1e8]); axes[1][j].set_yticks([1e4, 1e6, 1e8])
    fig.subplots_adjust(bottom=0.404, wspace=0.22, hspace=0.14)  # legend keeps its absolute height
    legend_below(fig, axes.ravel(), 3)
    save(fig, "fig_window")
    for q, tag in (("ABCD", "Seq"), ("A(B|C)*D", "Kleene")):
        s = series(recs, "tau", "throughput", query=q)
        rt = dict(s[("rowstackrt", "xfloat")])
        macro(f"winRtMin{tag}", human(min(rt.values()))); macro(f"winRtMax{tag}", human(max(rt.values())))
        ps = dict(s.get(("perstart", "xfloat"), []))
        if ps:
            t = max(ps)
            macro(f"winPerstartAt{tag}", human(ps[t])); macro(f"winPerstartTau{tag}", f"10^{{{round(math.log10(t))}}}")
            macro(f"winSpeedupPerstart{tag}", f"{rt[t] / ps[t]:.0f}")
        mem = series(recs, "tau", "peak_bytes", query=q)
        g, r = dict(mem[("generic", "xfloat")]), dict(mem[("rowstackrt", "xfloat")])
        t = max(g)
        macro(f"winMemGeneric{tag}", f"{g[t] / 2**20:.0f}"); macro(f"winMemRt{tag}", f"{r[t] / 2**20:.1f}")
        iv = dict(s.get(("inverse", "bigint"), []))
        if iv:
            macro(f"winInvBigMin{tag}", human(min(iv.values()))); macro(f"winInvBigMax{tag}", human(max(iv.values())))


# ------------------------------------------------------------------------------------------------ E3
def fig_slide():
    recs = load("e3_slide")
    if not recs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True)
    titles = {"ABCD": "$ABCD$", "A(B|C)*D": "$A(B|C)^{*}D$"}
    for j, q in enumerate(["ABCD", "A(B|C)*D"]):
        draw(axes[j], series(recs, "k", "throughput", query=q), short=True)
        axes[j].set_title(titles[q]); axes[j].set_xlabel(r"windows per event $k$")
        axes[j].set_xticks([1, 100, 10000])
    axes[0].set_ylabel("throughput (events/s)")
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.493, wspace=0.08)
    legend_below(fig, axes, 2, narrow=True)
    save(fig, "fig_slide")
    for q, tag in (("ABCD", "Seq"), ("A(B|C)*D", "Kleene")):
        s = series(recs, "k", "throughput", query=q)
        rt, pw = dict(s[("rowstackrt", "xfloat")]), dict(s[("perwindow", "xfloat")])
        macro(f"slidePwKOne{tag}", human(pw[1])); macro(f"slideRtKOne{tag}", human(rt[1]))
        kmax = max(pw)
        macro(f"slidePwKMax{tag}", human(pw[kmax])); macro(f"slideRtKMax{tag}", human(rt[kmax])); macro(f"slideKMax{tag}", f"10^{{{round(math.log10(kmax))}}}")
        cross = min((k for k in sorted(pw) if rt.get(k, 0) > pw[k]), default=None)
        macro(f"slideCross{tag}", str(cross))
        iv = dict(s.get(("inverse", "u128"), s.get(("inverse", "bigint"), [])))
        macro(f"slideInvKOne{tag}", human(iv[1])); macro(f"slideInvKMax{tag}", human(iv[kmax]))
        macro(f"slideCrossInv{tag}", str(min((k for k in sorted(pw) if iv.get(k, 0) > pw[k]), default=None)))


# ------------------------------------------------------------------------------------------------ E4
def fig_states():
    recs = load("e4_states")
    if not recs:
        return
    for r in recs:
        r["n"] = r["states"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    keys = [("rowstackrt", "xfloat"), ("rowstack", "xfloat"), ("inverse", "u128"), ("inverse", "bigint"), ("generic", "xfloat"), ("perstart", "xfloat")]
    draw(axes[0], series(recs, "n", "throughput", kind="sequence"), keys)
    draw(axes[1], series(recs, "n", "throughput", kind="kleene"), keys)
    draw(axes[2], series(recs, "n", "peak_bytes", kind="kleene"), keys)
    axes[0].set_title("sequence $E_1 E_2 \\cdots E_\\ell$"); axes[1].set_title("Kleene $E_1 E_2^{+} \\cdots E_{\\ell-1}^{+} E_\\ell$"); axes[2].set_title("memory (Kleene)")
    for ax in axes:
        ax.set_xlabel("automaton states $n$")
        ax.set_xticks([3, 5, 9, 17]); ax.set_xticklabels(["3", "5", "9", "17"]); ax.minorticks_off()
    axes[0].set_ylabel("throughput (events/s)"); axes[2].set_ylabel("peak memory (bytes)")
    fig.subplots_adjust(bottom=0.36, wspace=0.3)
    legend_below(fig, axes, 3)
    save(fig, "fig_states")
    s = series(recs, "n", "throughput", kind="kleene")
    rt, g = dict(s[("rowstackrt", "xfloat")]), dict(s[("generic", "xfloat")])
    n = max(rt)
    macro("statesMax", str(n)); macro("statesRtAtMax", human(rt[n])); macro("statesGenericAtMax", human(g[n])); macro("statesRatioAtMax", f"{rt[n] / g[n]:.1f}")
    m = series(recs, "n", "peak_bytes", kind="kleene")
    macro("statesMemRatioAtMax", f"{dict(m[('generic', 'xfloat')])[n] / dict(m[('rowstackrt', 'xfloat')])[n]:.0f}")


# ------------------------------------------------------------------------------------------------ E1
def f1(x):
    """One decimal, without the negative zero that a value such as -5e-8 would print as."""
    t = f"{x:.1f}"
    return "0.0" if t == "-0.0" else t


def fig_recall():
    recs = load("e1_suse_nasdaq")
    if not recs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    floor = -44
    for j, q in enumerate(["A(B|G)*A", "A*G(A|B)*G*A"]):
        ax = axes[j]
        rows = [r for r in recs if r["query"] == q]
        xs = list(range(len(rows)))
        ax.axhline(0, color="#2a78d6", linewidth=1.3)
        ax.text(len(rows) - 0.55, 1.2, "Abax: exact", color=INK, ha="right", va="bottom", fontsize=6.8)
        for name, label, col, mk, dx in (("suse", "SuSe summary", "#e34948", "*", 0.0), ("fifo", "FIFO summary", "#eda100", "^", -0.22), ("random", "Random summary", "#008300", "s", 0.22)):
            ys = [r[name]["median_log10_recall"] for r in rows]
            fin = [(x + dx, y) for x, y in zip(xs, ys) if y is not None and y != float("-inf")]
            zero = [x + dx for x, y in zip(xs, ys) if y == float("-inf")]
            if fin:
                ax.plot(*zip(*fin), linestyle="none", marker=mk, color=col, label=label, markersize=5.5 if mk == "*" else 4.0)
            if zero:
                ax.plot(zero, [floor + 1.5] * len(zero), linestyle="none", marker=mk, color=col, markerfacecolor="none", markersize=4.0, label=label.split()[0] + ": no match")
        ax.set_xticks(xs); ax.set_xticklabels([f"{r['tau']}\n{r['summary']}" for r in rows], fontsize=6.3)
        ax.set_xlabel(r"time window $\tau$ / summary size $|S|$")
        ax.set_title({"A(B|G)*A": "NASDAQ, $A(B|G)^{*}A$", "A*G(A|B)*G*A": "NASDAQ, $A^{*}G(A|B)^{*}G^{*}A$"}[q])
        ax.set_ylim(floor, 4); ax.grid(True, axis="y"); ax.tick_params(length=2.5, width=0.5)
    axes[0].set_ylabel(r"$\log_{10}$(reported / true)")
    fig.subplots_adjust(bottom=0.43, wspace=0.06)
    legend_below(fig, axes, 5)
    save(fig, "fig_recall")
    sp = [r["exact_throughput"] / r["suse"]["throughput"] for r in recs]
    med = [r["suse"]["median_log10_recall"] for r in recs]
    macro("suseSpeedupMin", f"{min(sp):,.0f}".replace(",", "{,}")); macro("suseSpeedupMax", f"{max(sp):,.0f}".replace(",", "{,}"))
    macro("suseRecallWorst", f"{min(med):.0f}"); macro("suseRecallBest", f1(max(med)))
    macro("suseRecallBelowFive", str(sum(1 for m in med if m <= -5))); macro("suseConfigs", str(len(recs)))
    macro("suseThrMin", human(min(r["suse"]["throughput"] for r in recs))); macro("suseThrMax", human(max(r["suse"]["throughput"] for r in recs)))
    macro("oursNasdaqExactMin", human(min(r["exact_throughput"] for r in recs))); macro("oursNasdaqExactMax", human(max(r["exact_throughput"] for r in recs)))
    macro("oursNasdaqBytes", f"{max(r['exact_peak_bytes'] for r in recs) / 1024:.1f}")
    macro("fifoThrMin", human(min(r["fifo"]["throughput"] for r in recs))); macro("fifoThrMax", human(max(r["fifo"]["throughput"] for r in recs)))
    macro("fifoZeroConfigs", str(sum(1 for r in recs if r["fifo"]["median_log10_recall"] == float("-inf"))))
    if all("points" in r for r in recs):   # evaluation timestamps with a non-zero true count, per configuration
        macro("recallPointsMin", str(min(r["points"] for r in recs))); macro("recallPointsMax", str(max(r["points"] for r in recs)))


def table_suse():
    """LaTeX table: head-to-head on the SuSe benchmarks (NASDAQ and Citi Bike)."""
    nas, cb = load("e1_suse_nasdaq"), load("e1b_citibike")
    if not nas:
        return
    lines = []
    def fmt_q(q):
        return "$" + q.replace("*", "^{*}").replace("+", "^{+}").replace("|", "{\\mid}") + "$"
    groups = {}
    for r in nas:
        groups.setdefault(("NASDAQ", r["query"], r["tau"]), []).append(
            (r["summary"], r["suse"]["throughput"], r["suse"]["median_log10_recall"], r["exact_throughput"], r["xf_throughput"], r["truth_final_log10"], r["exact_peak_bytes"]))
    for r in cb or []:
        groups.setdefault(("Citi Bike", r["query"], r["tau"]), []).append(
            (r["summary"], r["suse_throughput"], r["suse_median_log10_recall"], r["exact_throughput"], r["xf_throughput"], math.log10(int(r["truth_final"])), r["exact_peak_bytes"]))
    last = None
    fast = {}  # speed-up of exact Abax over the fastest SuSe configuration (summary size) of each query and window
    prior = {({"nasdaq": "NASDAQ", "citibike": "Citi Bike"}[r["dataset"]], r["query"], r["tau"], r["engine"]): r["throughput"]
             for r in load("e1p_prior_on_benchmarks") or []}
    ps_ratio, ps_suse, ps_thr, pe_thr = [], [], [], []
    for (ds, q, tau), rows in groups.items():
        rows.sort()
        thr = [x[1] for x in rows]; rec = [x[2] for x in rows]
        ex = statistics.mean(x[3] for x in rows); xf = statistics.mean(x[4] for x in rows)
        head = f"{ds} & {fmt_q(q)}" if (ds, q) != last else " & "
        last = (ds, q)
        fast.setdefault(ds, []).append(min(ex / t for t in thr))
        rec_s = "/".join("$-\\infty$" if x == float("-inf") else f"${f1(x)}$" for x in rec)
        ps = prior.get((ds, q, tau, "perstart"))
        if ps:
            ps_ratio.append(ex / ps); ps_suse.append(ps / max(thr)); ps_thr.append(ps); pe_thr.append(prior[(ds, q, tau, "perevent")])
        lines.append(f"{head} & {tau} & $10^{{{rows[0][5]:.0f}}}$ & {'/'.join(human(t) for t in thr)} & {rec_s} & {human(ps) if ps else '--'} & {human(ex)} & {human(xf)} & {min(ex / t for t in thr):,.0f}$\\times$ \\\\".replace(",", "{,}"))
    open(os.path.join(ROOT, "paper", "table_suse.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_suse.tex")
    if ps_ratio:  # the strategies of prior work on our substrate, on the same benchmarks
        macro("benchPsThrMin", human(min(ps_thr))); macro("benchPsThrMax", human(max(ps_thr)))
        macro("benchPeThrMin", human(min(pe_thr))); macro("benchPeThrMax", human(max(pe_thr)))
        macro("benchPsRatioMin", f"{min(ps_ratio):.1f}"); macro("benchPsRatioMax", f"{max(ps_ratio):.1f}")
        macro("benchPsOverSuseMin", f"{min(ps_suse):,.0f}".replace(",", "{,}")); macro("benchPsOverSuseMax", f"{max(ps_suse):,.0f}".replace(",", "{,}"))
    for ds, tag in (("NASDAQ", "suse"), ("Citi Bike", "cb")):
        if ds in fast:
            macro(f"{tag}FastSpeedupMin", f"{min(fast[ds]):,.0f}".replace(",", "{,}"))
            macro(f"{tag}FastSpeedupMax", f"{max(fast[ds]):,.0f}".replace(",", "{,}"))
    if cb:
        sp = [r["exact_throughput"] / r["suse_throughput"] for r in cb]
        macro("cbSpeedupMin", f"{min(sp):,.0f}".replace(",", "{,}")); macro("cbSpeedupMax", f"{max(sp):,.0f}".replace(",", "{,}"))
        med = [r["suse_median_log10_recall"] for r in cb if r["suse_median_log10_recall"] is not None]
        macro("cbRecallWorst", f"{min(med):.0f}"); macro("cbRecallBest", f1(max(med)))
        macro("cbExceeds", str(sum(r["suse_exceeds_truth"] for r in cb)))
        macro("cbThrMin", human(min(r["suse_throughput"] for r in cb))); macro("cbThrMax", human(max(r["suse_throughput"] for r in cb)))
        macro("cbExactMin", human(min(r["exact_throughput"] for r in cb))); macro("cbExactMax", human(max(r["exact_throughput"] for r in cb)))


# ------------------------------------------------------------------------------------------------ E6
def fig_latency():
    recs = load("e6_latency")
    if not recs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True)
    pcts = [("p50", "50"), ("p99", "99"), ("p999", "99.9"), ("p9999", "99.99"), ("max", "max")]
    for j, tau in enumerate([10_000, 1_000_000]):
        ax = axes[j]
        for key in ORDER:
            r = next((r for r in recs if (r["engine"], r["num"]) == key and r["tau"] == tau and r["query"] == "A(B|C)*D" and ok(r) and r.get("latency")), None)
            if not r:
                continue
            _, col, mk, ls = STYLE[key]
            ax.plot(range(len(pcts)), [max(41, r["latency"][p]) for p, _ in pcts], color=col, marker=mk, linestyle=ls, label=SHORT[key], markeredgewidth=0.9)  # 41 ns = clock resolution
        ax.set_yscale("log"); ax.grid(True, which="major"); ax.tick_params(length=2.5, width=0.5)
        ax.set_xticks(range(len(pcts))); ax.set_xticklabels([l for _, l in pcts])
        ax.set_title(rf"$\tau = 10^{{{round(math.log10(tau))}}}$"); ax.set_xlabel("percentile")
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_ylabel("latency per event (ns)")
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.493, wspace=0.06)
    legend_below(fig, axes, 2, narrow=True)
    save(fig, "fig_latency")
    def lat(eng, num, tau, p, q="A(B|C)*D"):
        r = next((r for r in recs if r["engine"] == eng and r["num"] == num and r["tau"] == tau and r["query"] == q and ok(r)), None)
        return r["latency"][p] if r and r.get("latency") else None
    def show(v):
        return f"{v / 1e6:.1f}\\,ms" if v >= 1e6 else (f"{v / 1e3:.1f}\\,$\\mu$s" if v >= 1e3 else f"{v}\\,ns")
    for eng, num, tag in (("rowstack", "xfloat", "Rs"), ("rowstackrt", "xfloat", "Rt"), ("generic", "xfloat", "Gen"), ("inverse", "bigint", "Inv"), ("inverse", "u128", "InvWord")):
        q = "ABCD" if num == "u128" else "A(B|C)*D"   # machine integers: the sequence query (no halving in Z/2^k)
        for p, name in (("max", "Max"), ("p9999", "Tail"), ("p99", "NinetyNine")):
            v = lat(eng, num, 1_000_000, p, q)
            if v is not None:
                macro(f"lat{tag}{name}", show(v))
            v = lat(eng, num, 10_000, p, q)
            if v is not None:
                macro(f"lat{tag}{name}Small", show(v))


# ------------------------------------------------------------------------------------------------ E7
def fig_vsh():
    fin, kle = load("e7_smooth"), load("e9_magnitude")
    if not fin or not kle:
        return
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.8))
    GREY = "#52514e"
    ratio = {0.1: ("#eda100", "^"), 0.01: ("#2a78d6", "o"), 0.001: ("#6250d6", "D")}
    power = {0.1: ("#eb6834", "v"), 0.01: ("#1baf7a", "s")}
    qf, qk = "ABC", "A(B|C)*D"
    exf = sorted((r["tau"], r) for r in fin if r["query"] == qf and r["engine"] == "inverse")
    exk = sorted((r["tau"], r) for r in kle if r["query"] == qk and r["engine"] == "rowstackrt")
    axes[0].plot([t for t, _ in exf], [r["peak_bytes"] for _, r in exf], color=GREY, marker="x", linestyle="--", label="exact (event buffer)")
    axes[1].plot([t for t, _ in exk], [r["peak_bytes"] for _, r in exk], color=GREY, marker="x", linestyle="--", label="exact (event buffer)")
    floor = 1e-5
    for beta, (col, mk) in ratio.items():
        rs = sorted((r["tau"], r) for r in fin if r["query"] == qf and r["engine"] == "vsh" and r["beta"] == beta)
        lab = rf"ratio, $\beta = {beta}$"
        axes[0].plot([t for t, _ in rs], [r["peak_bytes"] for _, r in rs], color=col, marker=mk, label=lab)
        pos = [(t, r["width"]) for t, r in rs if r["width"] > 0]
        zero = [t for t, r in rs if r["width"] == 0]
        axes[2].plot(*zip(*pos), color=col, marker=mk, label=lab)
        if zero:
            axes[2].plot(zero, [floor * 1.6] * len(zero), linestyle="none", color=col, marker=mk, markerfacecolor="none")
    for eps, (col, mk) in power.items():
        rs = sorted((r["tau"], r) for r in kle if r["query"] == qk and r["engine"] == "vsh" and r["eps"] == eps)
        lab = rf"power, $\varepsilon = {eps}$"
        axes[1].plot([t for t, _ in rs], [r["peak_bytes"] for _, r in rs], color=col, marker=mk, linestyle="-.", label=lab)
        axes[2].plot([t for t, _ in rs], [r["width"] for _, r in rs], color=col, marker=mk, linestyle="-.", label=lab)
    for (data, q, eng, key, val, col, mk, ls) in ((fin, qf, "inverse", None, None, GREY, "x", "--"), (fin, qf, "vsh", "beta", 0.01, *ratio[0.01], "-"),
                                                  (kle, qk, "rowstackrt", None, None, GREY, "+", ":"), (kle, qk, "vsh", "eps", 0.01, *power[0.01], "-.")):
        rs = sorted((r["tau"], r["throughput"]) for r in data if r["query"] == q and r["engine"] == eng and (key is None or r[key] == val))
        axes[3].plot(*zip(*rs), color=col, marker=mk, linestyle=ls)
    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major"); ax.tick_params(length=2.5, width=0.5)
        ax.set_xlabel(r"window $\tau$ (events)"); ax.set_xticks([1e3, 1e5, 1e7])
    axes[2].set_ylim(floor, 0.5)
    axes[3].set_ylim(5e6, 3e8); axes[3].minorticks_off()
    axes[0].set_title("memory, $ABC$"); axes[0].set_ylabel("bytes")
    axes[1].set_title("memory, $A(B|C)^{*}D$")
    axes[2].set_title("interval width")
    axes[3].set_title("throughput (events/s)")
    fig.subplots_adjust(bottom=0.433, wspace=0.42)
    legend_below(fig, axes[:3], 3)
    save(fig, "fig_vsh")
    big = max(r["tau"] for r in fin)
    e = next(r for r in fin if r["query"] == qf and r["engine"] == "inverse" and r["tau"] == big)
    v = next(r for r in fin if r["query"] == qf and r["engine"] == "vsh" and r["tau"] == big and r["beta"] == 0.01)
    macro("vshTauMax", f"10^{{{round(math.log10(big))}}}"); macro("vshExactMB", f"{e['peak_bytes'] / 2**20:.0f}"); macro("vshKB", f"{v['peak_bytes'] / 1024:.0f}")
    macro("vshBuckets", f"{v['max_window']:,}".replace(",", "{,}")); macro("vshWidth", sci(v["width"])); macro("vshErrMid", sci(v["err_mid"]))
    macro("vshMemRatio", f"{e['peak_bytes'] / v['peak_bytes']:,.0f}".replace(",", "{,}"))
    macro("vshAllBracket", "all" if all(r["bracket"] for r in fin + kle if r["engine"] == "vsh") else "NOT all")
    macro("vshRuns", str(sum(1 for r in fin + kle if r["engine"] == "vsh")))
    macro("vshThr", human(v["throughput"])); macro("vshExactThr", human(e["throughput"]))
    worst = 4 * v["states"] * (1 + 3 * math.log(big * 3 / 8) / 0.01)
    macro("vshBoundRatio", f"{worst / v['max_window']:.0f}")
    cross = min(r["tau"] for r in fin if r["query"] == qf and r["engine"] == "vsh" and r["beta"] == 0.01 and
                r["peak_bytes"] < next(x for x in fin if x["query"] == qf and x["engine"] == "inverse" and x["tau"] == r["tau"])["peak_bytes"])
    macro("vshCross", f"10^{{{round(math.log10(cross))}}}")
    # magnitude (Kleene)
    ek = next(r for r in kle if r["query"] == qk and r["engine"] == "rowstackrt" and r["tau"] == big)
    for eps, tag in ((0.01, "Fine"), (0.1, "Coarse")):
        m = next(r for r in kle if r["query"] == qk and r["engine"] == "vsh" and r["tau"] == big and r["eps"] == eps)
        macro(f"mag{tag}KB", f"{m['peak_bytes'] / 1024:.0f}"); macro(f"mag{tag}Held", f"{m['max_window']:,}".replace(",", "{,}"))
        macro(f"mag{tag}Ratio", f"{ek['peak_bytes'] / m['peak_bytes']:,.0f}".replace(",", "{,}")); macro(f"mag{tag}Thr", human(m["throughput"]))
        macro(f"mag{tag}Width", f"{100 * m['width']:.2f}"); macro(f"mag{tag}ErrLower", f"{100 * m['err_lower']:.3f}")
    macro("magExactMB", f"{ek['peak_bytes'] / 2**20:.0f}"); macro("magExactThr", human(ek["throughput"]))
    macro("magDigits", f"{ek['total_log2'] * math.log10(2):,.0f}".replace(",", "{,}"))
    mfine = next(r for r in kle if r["query"] == qk and r["engine"] == "vsh" and r["tau"] == big and r["eps"] == 0.01)
    macro("magBoundRatio", f"{4 * mfine['states'] * (math.log(big / 2) / 0.01 + 2) / mfine['max_window']:.0f}")


def table_regime():
    recs = load("e10_summary_regime")
    if not recs:
        return
    lines = []
    for r in recs:
        v = r["vsh_0.01"]
        lines.append(f"{r['tau']:,} & {r['window']:,} & $10^{{{r['truth_final_log10']:.0f}}}$ & $10^{{{r['suse_final_log10']:.0f}}}$ & {human(r['suse_throughput'])} & "
                     f"$[10^{{{v['lo_log10']:.1f}}}, 10^{{{v['hi_log10']:.1f}}}]$ & {v['bytes'] / 1024:.0f} & {human(v['throughput'])} & {r['exact_bytes'] / 1024:.0f} & {human(r['exact_throughput'])} \\\\".replace(",", "{,}"))
    open(os.path.join(ROOT, "paper", "table_regime.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_regime.tex")
    gap = lambda r: round(r["truth_final_log10"]) - round(r["suse_final_log10"])   # of the exponents as printed in the table
    over = [r for r in recs if r["window"] > r["summary"]]   # windows that hold more relevant events than the summary
    macro("regGapMin", f"{min(map(gap, over)):.0f}"); macro("regGapMax", f"{max(map(gap, over)):.0f}")
    macro("regGapFit", "/".join(f"{gap(r):.0f}" for r in recs if r["window"] <= r["summary"]))
    macro("regSuseThrMin", human(min(r["suse_throughput"] for r in recs))); macro("regSuseThrMax", human(max(r["suse_throughput"] for r in recs)))
    macro("regVshKBMax", f"{max(r['vsh_0.01']['bytes'] for r in recs) / 1024:.0f}")
    macro("regAllBracket", "all" if all(r[k]["bracket_all"] for r in recs for k in ("vsh_0.01", "vsh_0.05")) else "NOT all")
    macro("regSuseExceeds", str(sum(r["suse_exceeds"] for r in recs)))
    macro("regEvents", f"{recs[0]['events']:,}".replace(",", "{,}")); macro("regSummary", str(recs[0]["summary"]))
    macro("regWidthMax", f"{max(r['vsh_0.01']['hi_log10'] - r['vsh_0.01']['lo_log10'] for r in recs):.1f}")
    macro("regCoarseKBMax", f"{max(r['vsh_0.05']['bytes'] for r in recs) / 1024:.0f}")
    macro("regCoarseWidthMax", f"{max(r['vsh_0.05']['hi_log10'] - r['vsh_0.05']['lo_log10'] for r in recs):.1f}")


def table_semantics():
    recs = load("e13_semantics")
    if not recs:
        return
    tex = {"A!BC": r"$A\,{!}B\,C$", "A(!BC)*D": r"$A\,({!}B\,C)^{*}D$", "A![BC]D!AE": r"$A\,{!}[BC]\,D\,{!}A\,E$", "A(B|C)*D": r"$A(B|C)^{*}D$", "AB+C": r"$AB^{+}C$"}
    pol = {"any": "negation", "next": "next-match", "contiguous": "contiguous"}
    d = {(r["query"], r["engine"], r["w"]): r for r in recs}
    lines = []
    for q in dict.fromkeys(r["query"] for r in recs):
        p_ = next(r["policy"] for r in recs if r["query"] == q)
        cells = [tex[q], pol[p_], str(d[(q, "rowstackrt", 100)]["states"])]
        cells += [human(d[(q, "rowstackrt", w)]["throughput"]) for w in (100, 10_000, 1_000_000)]
        cells += [human(d[(q, "perstart", w)]["throughput"]) for w in (100, 10_000, 100_000)]
        lines.append(" & ".join(cells) + r" \\")
    open(os.path.join(ROOT, "paper", "table_semantics.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_semantics.tex")
    neg = [q for q in dict.fromkeys(r["query"] for r in recs) if next(r["policy"] for r in recs if r["query"] == q) == "any"]
    ours = [d[(q, "rowstackrt", w)]["throughput"] for q in neg for w in (100, 1_000, 10_000, 100_000, 1_000_000)]
    macro("negOursMin", human(min(ours))); macro("negOursMax", human(max(ours)))
    sp = [d[(q, "rowstackrt", 100_000)]["throughput"] / d[(q, "perstart", 100_000)]["throughput"] for q in neg]
    macro("negSpeedMin", f"{min(sp):,.0f}".replace(",", "{,}")); macro("negSpeedMax", f"{max(sp):,.0f}".replace(",", "{,}"))
    macro("negStartHundredK", human(max(d[(q, "perstart", 100_000)]["throughput"] for q in neg)))


def fig_ooo():
    recs = load("e11_ooo")
    if not recs:
        return
    q = "A(B|C)*D"
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.2))
    pcts = [0, 1, 10, 50]
    cols = {100: ("#2a78d6", "o"), 1000: ("#6250d6", "D"), 10000: ("#1baf7a", "s")}
    base = next(r for r in recs if r["query"] == q and r["mode"] == "inorder")
    ax.axhline(base["throughput"], color="#52514e", linestyle="--", linewidth=1.0, label="in-order engine")
    zero = next(r for r in recs if r["query"] == q and r["mode"] == "ooo" and r["late_pct"] == 0)
    for ml, (col, mk) in cols.items():
        pts = [(0, zero["throughput"])] + [(i, r["throughput"]) for i, p in enumerate(pcts) if p for r in recs
                                            if r["query"] == q and r["mode"] == "ooo" and r["late_pct"] == p and r["max_late"] == ml]
        ax.plot(*zip(*pts), color=col, marker=mk, label=f"lateness $\\leq$ {ml:,}")
    ks = sorted((r["max_late"], r["throughput"]) for r in recs if r["query"] == q and r["mode"] == "kslack")
    ax.plot([2] * len(ks), [t for _, t in ks], linestyle="none", marker="x", color="#e34948", label="reorder buffer (delayed)")
    ax.set_xticks(range(len(pcts))); ax.set_xticklabels([f"{p}%" for p in pcts]); ax.set_xlabel("share of late events")
    ax.set_ylabel("throughput (events/s)"); ax.set_ylim(0, None); ax.grid(True, axis="y"); ax.tick_params(length=2.5, width=0.5)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(6, 6), useMathText=True)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.43)
    legend_below(fig, [ax], 2, narrow=True)
    save(fig, "fig_ooo")
    d = {(r["mode"], r["late_pct"], r["max_late"]): r for r in recs if r["query"] == q}
    macro("oooInorder", human(base["throughput"])); macro("oooZero", human(zero["throughput"]))
    macro("oooTenMin", human(min(d[("ooo", 10, ml)]["throughput"] for ml in cols))); macro("oooTenMax", human(max(d[("ooo", 10, ml)]["throughput"] for ml in cols)))
    macro("oooOneMin", human(min(d[("ooo", 1, ml)]["throughput"] for ml in cols))); macro("oooOneMax", human(max(d[("ooo", 1, ml)]["throughput"] for ml in cols)))
    macro("oooFiftyMin", human(min(d[("ooo", 50, ml)]["throughput"] for ml in cols))); macro("oooFiftyMax", human(max(d[("ooo", 50, ml)]["throughput"] for ml in cols)))
    macro("oooKslackMin", human(min(t for _, t in ks))); macro("oooKslackMax", human(max(t for _, t in ks)))
    macro("oooSameFinal", "identical" if len({round(r["last_log2"], 6) for r in recs if r["query"] == q}) == 1 else "NOT identical")
    s = load("e12_sample")
    if s:
        big = max(r["window"] for r in s)
        k = next(r for r in s if r["query"] == q and r["window"] == big)
        macro("sampleMs", f"{k['seconds_per_sample'] * 1e3:.0f}"); macro("sampleWindow", f"10^{{{round(math.log10(big))}}}")
        macro("sampleLen", f"{k['mean_match_length']:,.0f}".replace(",", "{,}"))


# ------------------------------------------------------------------------------------------------ E5
def table_numeric():
    recs = load("e5_numeric")
    if not recs:
        return
    def f(e):
        v = e["max_err"]
        return "unbounded" if v == "inf" else ("exact" if float(v) == 0 else f"${sci(float(v))}$")
    lines = []
    for r in recs:
        eng = {e["name"]: e for e in r["engines"]}
        q = "$" + r["regex"].replace("*", "^{*}").replace("|", "{\\mid}") + "$"
        ds = {"nasdaq.stream": "NASDAQ", "citibike.stream": "Citi Bike"}.get(r["stream"], "synthetic")
        tau_s = f"{r['tau']:,}".replace(",", "{,}")
        lines.append(f"{ds} & {q} & {tau_s} & $2^{{{r['max_count_log2']:.0f}}}$ & {f(eng['rowstackrt/xfloat'])} & {f(eng['rowstackrt/double'])} & "
                     f"{f(eng['inverse/xfloat']) if 'inverse/xfloat' in eng else 'n/a'} \\\\")
    open(os.path.join(ROOT, "paper", "table_numeric.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_numeric.tex")
    worst = max(float(e["max_err"]) for r in recs for e in r["engines"] if e["name"] == "rowstackrt/xfloat")
    macro("numWorstXf", sci(worst))


def suse_exact():
    recs = load("e2b_suse_exact")
    if not recs:
        return
    macro("suseExactThrMax", human(max(r["suse_throughput"] for r in recs))); macro("suseExactThrMin", human(min(r["suse_throughput"] for r in recs)))
    fits = [r for r in recs if int(r["ours_final"]) < 2 ** 512]
    over = [r for r in recs if int(r["ours_final"]) >= 2 ** 512]
    macro("suseExactFit", str(len(fits))); macro("suseExactRuns", str(len(recs)))
    macro("suseExactAgree", "all" if all(r["agree"] for r in fits) else "NOT all")
    macro("suseExactOverflowDisagree", "all" if all(not r["agree"] for r in over) else "NOT all")
    macro("suseExactOverflowBits", str(max((int(r["ours_final"]).bit_length() for r in over), default=0)))
    macro("suseExactTauMax", f"{max(r['tau'] for r in recs):,}".replace(",", "{,}"))
    lo = [r for r in recs if r["tau"] == min(x["tau"] for x in recs)]
    hi = [r for r in recs if r["tau"] == max(x["tau"] for x in recs)]
    macro("suseExactThrLo", human(min(r["suse_throughput"] for r in lo))); macro("suseExactThrHi", human(max(r["suse_throughput"] for r in hi)))
    macro("suseExactTauMin", str(min(r["tau"] for r in recs)))


def table_keyed():
    recs = load("e8_keyed")
    if not recs:
        return
    engines = [("inverse", "bigint"), ("rowstackrt", "xfloat"), ("generic", "xfloat"), ("perstart", "xfloat"), ("perevent", "xfloat"), ("recompute", "xfloat")]
    lines = []
    for q in ("D(E|C)*F", "A(B|G)*A"):
        for tau in sorted({r["tau"] for r in recs}):
            row = {(r["engine"], r["num"]): r for r in recs if r["query"] == q and r["tau"] == tau}
            any_r = next(iter(row.values()))
            qs = "$" + q.replace("*", "^{*}").replace("|", "{\\mid}") + "$"
            lines.append(f"{qs} & {tau} & {any_r['relevant'] / any_r['keys']:.0f} & $2^{{{any_r['total_log2']:.0f}}}$ & " + " & ".join(human(row[e]["throughput"]) for e in engines) + " \\\\")
        lines.append("\\addlinespace")
    open(os.path.join(ROOT, "paper", "table_keyed.tex"), "w").write("\n".join(lines[:-1]) + "\n")
    print("wrote table_keyed.tex")
    d = {(r["query"], r["tau"], r["engine"]): r for r in recs}
    for tau in (60, 240):
        a, b, c = d[("D(E|C)*F", tau, "inverse")], d[("D(E|C)*F", tau, "perstart")], d[("D(E|C)*F", tau, "perevent")]
        macro(f"keyedSpeedStart{'A' if tau == 60 else 'B'}", f"{a['throughput'] / b['throughput']:.0f}")
        macro(f"keyedSpeedEvent{'A' if tau == 60 else 'B'}", f"{a['throughput'] / c['throughput']:.0f}")
    macro("keyedKeys", f"{d[('D(E|C)*F', 60, 'inverse')]['keys']:,}".replace(",", "{,}"))
    macro("keyedSparseSimple", human(max(d[("A(B|G)*A", 15, e)]["throughput"] for e in ("perstart", "recompute"))))
    macro("keyedSparseOurs", human(d[("A(B|G)*A", 15, "inverse")]["throughput"]))
    macro("keyedBytesInv", f"{d[('D(E|C)*F', 240, 'inverse')]['peak_bytes'] / d[('D(E|C)*F', 240, 'inverse')]['keys']:,.0f}".replace(",", "{,}"))
    macro("keyedBytesRt", f"{d[('D(E|C)*F', 240, 'rowstackrt')]['peak_bytes'] / d[('D(E|C)*F', 240, 'rowstackrt')]['keys'] / 1024:.1f}")
    same = all(abs(r["total_log2"] - d[(r["query"], r["tau"], "inverse")]["total_log2"]) < 1e-6 for r in recs)
    macro("keyedAgree", "All" if same else "NOT all")


def bench_windows():
    """How the benchmark windows of the head-to-head comparison relate to the summary sizes."""
    recs = (load("e1_suse_nasdaq") or []) + (load("e1b_citibike") or [])
    if not recs:
        return
    macro("benchMaxWindow", str(max(r["max_window"] for r in recs)))
    macro("benchConfigs", str(len(recs)))
    macro("benchWindowBelowSummary", str(sum(1 for r in recs if r["max_window"] <= r["summary"])))


def suse_frozen():
    """From which point on the count reported by the SuSe summary stays constant (512-bit runs, as used for accuracy)."""
    p = os.path.join(ROOT, "results", "suse_runs", "nasdaq_suse_wide.json")
    if not os.path.exists(p):
        return
    n_stream = 462028  # timestamps of the authors' NASDAQ stream
    frac = []
    for r in json.load(open(p)):
        obs, ts = r["reports"]["suse"]["observed_matches"], r["reports"]["suse"]["observed_timestamps"]
        i = len(obs) - 1
        while i > 0 and obs[i - 1] == obs[-1]:
            i -= 1
        frac.append(ts[i] / n_stream)
    macro("suseFrozenThird", str(sum(f <= 1 / 3 for f in frac))); macro("suseFrozenTenth", str(sum(f <= 0.1 for f in frac)))


def suse_ttl():
    """E1c: SuSe with time-to-live = tau on the NASDAQ grid: exact where the window fits the summary, and slower."""
    recs, nas = load("e1_suse_ttl"), load("e1_suse_nasdaq")
    if not recs or not nas:
        return
    base = {(r["query"], r["tau"], r["summary"]): r for r in nas}
    nonzero = exact = 0
    short, over, thr = set(), set(), {}
    for r in recs:
        k = (r["query"], r["tau"], r["summary"])
        est, tru = [int(x) for x in r["suse"]["observed_matches"]], [int(x) for x in r["truth"]]
        assert all(e <= t for e, t in zip(est, tru)), "a summary never reports more than the true count"
        pairs = [(e, t) for e, t in zip(est, tru) if t > 0]
        nonzero += len(pairs)
        exact += sum(e == t for e, t in pairs)
        if r["max_relevant"] > r["summary"]:
            over.add(k)
        if any(e < t for e, t in pairs):
            short.add(k)
        thr[k] = r["suse"]["processed_events"] / (r["suse"]["runtime_ns"] / 1e9)
    assert short <= over, "SuSe falls short only where the window holds more relevant events than the summary"
    fmt = lambda x: f"{x:,.0f}".replace(",", "{,}")
    macro("suseTtlExact", fmt(exact)); macro("suseTtlNonzero", fmt(nonzero)); macro("suseTtlConfigs", str(len(recs)))
    macro("suseTtlShort", str(len(short))); macro("suseTtlOver", str(len(over)))
    macro("suseTtlThrMin", human(min(thr.values()))); macro("suseTtlThrMax", human(max(thr.values())))
    slow = [base[k]["suse"]["throughput"] / v for k, v in thr.items()]
    macro("suseTtlSlowMin", fmt(min(slow))); macro("suseTtlSlowMax", fmt(max(slow)))
    groups = {}
    for (q, tau, s), v in thr.items():
        groups.setdefault((q, tau), []).append((s, v))
    # the same task for Abax: the matches inside the current window, one result per time unit (exact engine);
    # as in Table 3, against the fastest summary size of each query and window
    win = {(r["query"], r["tau"]): r["throughput"] for r in load("e1w_window_on_nasdaq") or [] if r["num"] == "bigint"}
    if win:
        fast = [min(win[k] / v for _, v in rows) for k, rows in groups.items()]
        macro("suseTtlFastSpeedupMin", fmt(min(fast))); macro("suseTtlFastSpeedupMax", fmt(max(fast)))
        macro("oursWindowThrMin", human(min(win.values()))); macro("oursWindowThrMax", human(max(win.values())))


def headline():
    """Headline numbers for abstract and introduction, derived from the macros above (the exact table values)."""
    num = lambda k: float(MACROS[k].replace("{,}", ""))
    fmt = lambda x: f"{x:,.0f}".replace(",", "{,}")
    # against the fastest SuSe configuration of each query and window (Table 3, last column)
    lo, hi = min(num("suseFastSpeedupMin"), num("cbFastSpeedupMin")), max(num("suseFastSpeedupMax"), num("cbFastSpeedupMax"))
    macro("headSpeedLo", fmt(lo)); macro("headSpeedHi", fmt(hi))
    macro("headRecallWorst", f"{min(num('suseRecallWorst'), num('cbRecallWorst')):.0f}")


def repetitions():
    """Run-to-run variation: relative interquartile range of the repeated throughput measurements."""
    iqrs = []
    def add(runs):
        if runs and len(runs) >= 3:
            q = statistics.quantiles(runs, n=4, method="inclusive")
            iqrs.append((q[2] - q[0]) / statistics.median(runs))
    for name in ("e1p_prior_on_benchmarks", "e1w_window_on_nasdaq", "e2_window_size", "e3_slide", "e4_states", "e7_smooth", "e8_keyed", "e9_magnitude",
                 "e11_ooo", "e13_semantics"):
        for r in load(name) or []:
            add(r.get("runs"))
    for name in ("e1_suse_nasdaq", "e1b_citibike"):
        for r in load(name) or []:
            add(r.get("exact_runs")); add(r.get("xf_runs"))
    if not iqrs:
        return
    iqrs.sort()
    macro("repsMeasurements", f"{len(iqrs):,}".replace(",", "{,}"))
    macro("repsIqrMedian", f"{100 * statistics.median(iqrs):.1f}")
    macro("repsIqrNinety", str(math.ceil(100 * iqrs[int(0.9 * (len(iqrs) - 1))])))   # rounded up: the text says "below"
    macro("repsIqrMax", str(math.ceil(100 * iqrs[-1])))


if __name__ == "__main__":
    for fn in (fig_window, fig_slide, fig_states, fig_recall, table_suse, fig_latency, fig_vsh, table_numeric, suse_exact, table_keyed, table_regime, fig_ooo, table_semantics, bench_windows, suse_frozen, suse_ttl, headline, repetitions):
        try:
            fn()
        except Exception as e:  # a missing or partial result file must not hide the other figures
            print(f"[skip] {fn.__name__}: {type(e).__name__}: {e}")
    with open(os.path.join(ROOT, "paper", "numbers.tex"), "w") as f:
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print(f"wrote numbers.tex ({len(MACROS)} macros)")
