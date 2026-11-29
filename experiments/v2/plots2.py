#!/usr/bin/env python3
"""Figures, table rows, number macros and guards of the v2 paper (paper2/main2.tex, extended2.tex).

Specification: notes/v2_blueprint.md, Sections 8, 9, 10 (P), 10.1 and 11.  Decision D1: Abax-Opt of a partitioned
query is the per-query selector `optk` (ABAX_OPT_KEYED); every keyed panel, macro and guard reads realk/freshk/keysk
(and cores), never the keyed records of real/fresh/keys (older binary, reproducibility check only).

Modes
  --stub    numbers2.tex with every macro as a red \\texttt{name} and every guard true, placeholder table rows and
            placeholder figures (only where a figure does not exist yet); reads no results.
  (default) everything the result files allow; what cannot be computed stays a stub and is listed.  Also
            regenerates, for the Repair A re-measurement of the v1 VSH records, paper2/table_regime.tex and the
            values of the v1 macros vsh*, mag*, reg*, reps* in paper2/numbers.tex with the code of
            experiments/plots.py (names unchanged; nothing is written into paper/ or results/), and redraws the v1
            figures of extended2 (fig_states, fig_recall, fig_vsh, fig_ooo; .pdf and .png) from the v1 result files
            with the v2 styles (restructure blueprint, Section 9, F6).
  --check   greps paper2/*.tex: macros used and undefined, defined and unused, guards without an else branch,
            retired macro names, missing figure and table files.  Reports, edits nothing.

Writes only paper2/numbers2.tex, paper2/figs/v2_*.pdf, paper2/table2_*.tex, paper2/claims2.json (and the v1 files
named above).  Never writes into results/.
"""
import argparse, datetime, decimal, glob, importlib.util, json, math, os, re, shutil, statistics, sys, tempfile, traceback
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.legend_handler
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(ROOT, "paper2")
FIG = os.path.join(PAPER, "figs")
DATA = os.path.join(ROOT, "data", "v2")
RES = os.path.join(ROOT, "results", "v2")

ABAX_OPT_KEYED = "optk"          # engine drawn and reported as Abax-Opt for partitioned queries (decision D1)
PRIOR = {"perwindow", "perstart", "recompute", "perevent"}
CAND = {"perwindow", "perstart", "recompute", "rowstack", "rowstackrt"}   # optk's candidate plans (compact is not one)
NEW = {"rowstack", "rowstackrt", "inverse"}
DS = {"Cb": "citibike", "Gc": "gcluster", "Re": "rees46", "De": "debs2022", "Bp": "bpi2017"}
DSFILE = {"Cb": "citibike_2023_07.json", "Gc": "gcluster_job.json", "Re": "rees46_2019_10.json", "De": "debs2022.json",
          "Bp": "bpi2017.json"}
DSNAME = {"citibike": "Citi Bike 2023-07", "gcluster": "Google cluster", "rees46": "REES46", "debs2022": "DEBS 2022",
          "bpi2017": "BPI 2017"}
KEYNAME = {"gcluster": "job", "rees46": "user", "debs2022": "ticker", "bpi2017": "case"}   # partition key of the main query
KEYLABEL = {"symbol": "ticker"}   # data-table name of a key field of data/v2/*.json (D-TICK)
MAIN = {"citibike": ("E(H|K)*E", False), "gcluster": ("SC+(F|E)", True), "rees46": ("V+C+P", True),
        "debs2022": ("D+U+", True), "bpi2017": ("F(GF)+", True)}
FRESH = [("citibike", False, "E(H|K)*E", 3600), ("citibike", False, "E(H|K)*E", 86400),
         ("gcluster", True, "SC+(F|E)", 3600), ("rees46", True, "V+C+P", 3600), ("debs2022", True, "D+U+", 300)]

# ----------------------------------------------------------------------------------------------------------- style
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#dddcd6", "#ededea"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "legend.fontsize": 6.3, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavuserif",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "lines.markersize": 3.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "axes.titlepad": 3.0, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
})
ORANGE, RED, PURPLE, GREY, BROWN = "#e8710a", "#c8102e", "#7b3fb5", "#7a7a7a", "#8c564b"
BLUE, LBLUE, GREEN, BLACK, MAGENTA, OLIVE = "#1f5fbf", "#84b6ea", "#238b45", "#111111", "#c51b7d", "#808000"
TEAL = "#138d90"
# key -> (legend label, colour, marker, linestyle, linewidth, markersize); labels as in Section 8 of the blueprint
STY = {
    "perwindow": ("per-window (GRETA/COGRA-style)", ORANGE, "v", "--", 1.1, 3.8),
    "perstart": ("per-start (A-Seq-style)", RED, "^", (0, (5, 1.3, 1.2, 1.3)), 1.1, 3.8),
    "perevent": ("per-event (SuSe-style)", PURPLE, "D", "--", 1.0, 3.0),
    "recompute": ("recompute", GREY, "p", ":", 1.2, 3.6),
    "generic": ("generic two-stacks", BROWN, "P", "-.", 1.0, 3.6),
    "rowstack": ("RowStack", BLUE, ".", (0, (3.5, 1.5)), 0.8, 4.0),
    "rowstackrt": ("RowStack-RT", BLUE, "o", "-", 1.2, 3.4),
    "rowstackrt_v1": ("RowStack-RT, matrix tail", LBLUE, "o", "-", 1.2, 3.4),
    "inverse": ("Inverse", GREEN, "s", "-", 1.1, 3.2),
    "inverse/u128": ("Inverse, 128-bit", GREEN, "s", ":", 1.1, 3.2),
    "inverse/bigint": ("Inverse, big integers", GREEN, "s", "-", 1.1, 3.2),
    "opt": ("Abax-Opt", BLACK, "*", "-", 1.7, 5.2),
    "compact": ("per-key rule", TEAL, "h", "--", 1.0, 3.8),
    "flink-perwindow": ("per-window (GRETA/COGRA-style), Flink sliding windows", MAGENTA, "v", "-", 1.2, 3.6),
    "flink-perwindow-pf": ("per-window (GRETA/COGRA-style), Flink ProcessFunction", MAGENTA, "v", "--", 1.0, 3.6),
    "flink-abax": ("Abax operator in Flink (RowStack)", BLUE, "*", (0, (3.5, 1.5)), 1.4, 5.0),
    "cpp-perwindow": ("per-window, C++ driver", ORANGE, "v", "--", 0.7, 2.6),
    "cpp-rowstackrt": ("RowStack-RT, C++ driver", BLUE, "o", "-", 0.7, 2.6),
    "cpp-rowstack": ("RowStack, C++ driver", BLUE, ".", (0, (3.5, 1.5)), 0.8, 3.4),
    "flinkcep": ("FlinkCEP (enumeration)", OLIVE, "^", "-", 1.1, 3.6),
    "core": ("CORE (enumeration)", OLIVE, "D", "--", 1.1, 3.0),
    "suse": ("SuSe (authors’ code)", RED, "+", "--", 1.0, 4.0),     # typographic apostrophe, as the caption
    "vsh": ("VSH", "#b8860b", "d", "-", 1.1, 3.8),      # vector smooth histogram (fig_state_body); a colour no plan uses
}
STY["optk"] = STY["opt"]
TEXNAME = {"perwindow": "per-window (GRETA/COGRA-style)", "perstart": "per-start (A-Seq-style)",
           "perevent": "per-event (SuSe-style)", "recompute": "recompute", "generic": "generic two-stacks",
           "rowstack": "\\rowstack", "rowstackrt": "\\rowstackrt", "rowstackrt_v1": "\\rowstackrt, matrix tail",
           "inverse": "\\inverse", "opt": "\\abaxopt", "optk": "\\abaxopt", "compact": "the per-key rule"}

# ------------------------------------------------------------------------------------------------- macro registry
MACROS = [l.split() for l in """
data dataCbEvents dataCbKeys dataGcEvents dataGcKeys dataReEvents dataReKeys dataDeEvents dataDeKeys dataBpEvents dataBpKeys dataGcEventsPerKey dataDeEventsPerKey dataReEventsPerKey dataBpEventsPerKey
meth methMeasurements methSpreadMedian methSpreadPNinety methSpreadMax methUnfilled methDigestAgree methFreshRealAgree methFreshRealAgreeMedian
cal calRuns calRegexes calErrMedMin calErrMedMax calErrPNinetyMax calQueryList calStreamEvents calStreamTypes selQueryList calMstarKFrom
sel selGridPoints selGridFloat selGridExact selMisselect selMisselectFive selRegretMedian selRegretPNinety selRegretMax selRegretMaxFloat selWithinTen selWithinTwentyFive selOverheadMsMax selCitiRegretMax selWorstSetting selWorstChosen selWorstBest selNewWithinTen selNewRegretMax selOldWithinTen selOldRegretMedian selOldRegretMax selChosenPriorShare selChosenCoreShare selChosenRtShare selFixedBestName selFixedBestRegretMax selFixedRtRegretMedian selFixedRtRegretMax selFixedPwRegretMax selFloatInvGapMax selSamePlanDiffMedian selSamePlanDiffMax selOptFasterPct selFixedWindowSettings selFixedSpanSettings
scal scalRtMinSeq scalRtMaxSeq scalRtMinKleene scalRtMaxKleene scalPsSlowSeq scalPsSlowKleene scalPsTauSeq scalPsTauKleene scalInvBigMaxKleene scalInvBigMinKleene scalGenericMemSeq scalRtMemSeq scalSlideCrossSeq scalSlideCrossKleene scalSlideCrossInvSeq scalSlidePwOverRtKTwoSeq scalSlidePwOverRtKTwoKleene scalSlideRtOverPwKMaxSeq scalSlideRtOverPwKMaxKleene scalSlideOptRegretMax
abl ablTotalSpeedMin ablTotalSpeedMax ablTotalMemMin ablTotalMemMax ablTotalRssMin ablTotalRssMax ablStepRow ablStepElem ablStepRowFront ablChunkMemMin ablChunkMemMax ablRtCostPctMin ablRtCostPctMax ablNumDoubleOverXf ablNumWordOverXf ablNumBigOverXf
real realSettings realKMax realFineSpeedCb realFineSpeedGc realFineSpeedRe realFineSpeedDe realFineSpeedBp realFineSpeedMin realFineSpeedMax realFineCoreSpeedMin realFineCoreSpeedMax realPriorPwOverCoreMin realPriorPwOverCoreMax realGlobalOptRegretMax realKeyedPwOverOptPriorMax realKeyedOptCostPct realKeyedOptMemGainMax realKeyedMstar realPwNoMem realOptThrMin realOptThrMax realResultsPerEventMax realResultsPerSecMax realSpanSpeedPsHour realSpanSpeedPsDay
realk realKeyedSettings realKeyedFilled realKeyedUnfilled realKeyedUnfilledSetting realKeyedOptMedian realKeyedOptMin realKeyedOptWithinFive realKeyedOptWithinTen realKeyedOptWithinFivePct realKeyedOptWithinTenPct realKeyedNearPct realKeyedWorstPriorSetting realKeyedWorstPriorRatio realKeyedWorstPriorPlan realKeyedWorstPriorChosen realKeyedCompactMemGainMax realKeyedOptOverCompactMemMax realKeyedSelOverheadMax
oosk oosSettings oosRerunSame oosHalfSame oosMidSame oosRerunWithinFive oosHalfWithinFive oosMidWithinFive oosMedianMin oosMin oosLossTieMaxPct oosBpiSettings oosBpiHalfSame realKeyedPrefixShareMin realKeyedPrefixShareMax
fresh freshCbInterArrival freshCbDayPwCoarse freshCbDayPwSec freshCbDayPwDrop freshCbDayCoreCoarse freshCbDayCoreSec freshCbDayCoreFlat freshCbDayOptFlat freshCbDayFineSpeed freshCbDayCross freshKneePw freshKneeCore freshKneeRatioMin freshKneeRatioMax freshKeyedSettings freshKeyedOptMedian freshKeyedOptMin
alert alertEpisodesHi alertEpisodesLo alertMissTen alertMissMin alertMissTumbling alertMissTumblingLo alertDelayMin alertDelayTumbling alertDelayPNinetyTumbling alertPrecTen alertPrecMin alertPrecTumbling alertFineSpeed alertFineThr
tail tailRtPFour tailRtMax tailRsPFour tailRsMax tailPwPFour tailPwMax tailInvPFour tailRsOverRtMax tailCbEventsDay tailCpuPwDay tailCpuRtDay tailTick
burst burstStatesBig burstStatesSmall burstSegMax burstSegSmall burstSegMaxFrom burstShortFrom burstShortEvents burstRelPctSmall burstLamLow burstLamHigh burstMeanLow burstMeanHigh burstEventsHigh burstPopMaxChainBig burstPopMaxChainBigWorst burstPopMaxMatBig burstPopMaxRatioBig burstPopMaxRatioFrom burstPopPNineNineRatioBig burstChainThrCostPctMax burstMatmulsOld burstSegAtMax burstSegLate burstSegLateBig burstSegLateBigFrom burstWinMinSmall burstWinMaxSmall burstSegThmSmall burstSegThmBig burstPopLateMaxChainBig burstPopLateMaxMatBig burstPopLateRatioBig burstPopFirstFrom
keys keysMax keysThrMin keysThrMax keysBytesPerKeySparse keysPwNoMemFrom keysRtOverOptMem keysOptOverPwThrDense keysOptOverBestSparse keysPwOverOptThrDenseKTen keysOptOverPwThrSparseKTen keysPromotionsDense keysOptMedian keysCompactOverOptMin keysCompactOverOptMax keysOptOverCompactMemMin keysOptOverCompactMemMax keysCompactOverRecMin keysCompactOverRecMax
cores coresSpeedEightGc coresSpeedEightRe coresSpeedTwelveGc coresSpeedTwelveRe coresThrMaxGc coresThrMaxRe coresReOnePct
multi multiSharedSpeedSixteen multiSharedMemSixteen multiRtOverPwSixteen
dis disThrOooMin disThrOooMax disOooOverFibaMin disOooOverFibaMax disFibaOverOooMem disOooBitsMin disOooBitsMax disAtKExactMin disAtKExactMax disKslackExactMin disKslackExactMax disKslackDropMax disAtKDropMax disKslackOverAtKMin disKslackOverAtKMax disCbThrOoo disCbThrInorder disCbKHours disKslackOverAtKAllMin disKslackOverAtKAllMax disKslackDropAllMax disAtKDropAllMax disOooOverFibaRowsMin disOooOverFibaRowsMax
agg aggOverheadMin aggOverheadMax aggFineSpeedMin aggFineSpeedMax semNextSpreadPct semContSpreadPct semPsPrefixMin semPsPrefixMax semNegSpreadPct semNegOursMin semNegOursMax semNegSpeedMin semNegSpeedMax
mem memSuseRssMin memSuseRssMax memSuseGapMin memSuseGapMax memSuseThrMin memSuseThrMax memVshBytesMax memVshWidthMax memVshCertified memExactRssMax memExactBytesMax memExactThrMin magDigitCount
flink flinkNativeThrCoarse flinkNativeThrFine flinkNativeFailK flinkAbaxThrMin flinkAbaxThrMax flinkSpeedFine flinkCross flinkCppOverOperator flinkNativeOverAbaxCoarse flinkKMax flinkPfOverNativeMin flinkPfOverNativeMax flinkSpeedFinePf flinkPfCross flinkCppSameOverOperator
enum enumCepLastWindow enumCoreLastWindow enumAbaxOverCepMin enumAbaxOverCepMax enumMatchesAtLast enumCepFailWindow enumCoreFailWindow enumAgree enumCbCepLastTau enumCbCoreLastTau enumCbAbaxOverCepMin enumCbAbaxOverCepMax
""".strip().splitlines()]
MACRO_NAMES = [n for row in MACROS for n in row[1:]]
GUARDS = ["SelTight", "SelReal", "PwSmallK", "Cross", "RealFine", "KeyedNear", "KeyedCore", "Flat", "Alerts", "RtTail",
          "Chain", "Ooo", "Mem", "FlinkFineWin", "Cores", "Multi", "Digests"]
VAL = {}      # name -> (tex value, source comment)
GVAL = {}     # guard -> (bool, numbers dict, rule)
NOTES = []
FAILED = []   # sections that raised

# table-row files: name -> number of columns (for placeholder rows)
TABLES = {"table2_alerts": 9, "table2_abl": 7, "table2_ooo": 10, "table2_mem": 7, "table2_real_full": 16,
          "table2_calib": 7, "table2_sel_fixed": 5, "table2_abl_num": 10, "table2_ooo_full": 10,
          "table2_mem_full": 11, "table2_sum": 7, "table2_data": 7, "table2_settings": 3, "table2_flink_full": 9,
          "table2_cpu": 6, "table2_real_full_key": 16, "table2_semantics": 10}
FIGURES = ["v2_teaser", "v2_real", "v2_sel", "v2_scal", "v2_tail", "v2_scale", "v2_scale_body", "v2_flink", "v2_flink_body",
           "v2_fresh_all", "v2_sel_map", "v2_tail_all", "v2_burst", "v2_keys_all", "v2_multi", "v2_enum"]
WRITTEN = {"tables": set(), "figures": set()}


def M(name, value, src):
    assert name in MACRO_NAMES, name
    assert not re.search(r"\d", name), name
    VAL[name] = (str(value), src)


def G(name, value, numbers, rule):
    assert name in GUARDS
    GVAL[name] = (bool(value), numbers, rule)


# ------------------------------------------------------------------------------------------------------ formatting
AGG_CNT, AGG_SUM = "\\cnt", "\\sm"   # the paper's aggregate macros (small caps), language pass D-AGG


def sep(n):
    return f"{n:,.0f}".replace(",", "{,}")


def ratio(x):
    """two significant digits below 100, integer with thousands separator above"""
    if x is None or not math.isfinite(x):
        raise ValueError("ratio of None/inf")
    if abs(x) >= 99.5:
        return sep(x)
    if x == 0:
        return "0"
    v = float(f"{x:.2g}")
    d = max(0, 1 - math.floor(math.log10(abs(v))))
    return f"{v:.{d}f}"


def ratio_down(x):
    """ratio(x) rounded down instead of to nearest: for 'at least' statements"""
    if x is None or not math.isfinite(x) or x <= 0:
        raise ValueError("ratio_down of None/inf/non-positive")
    if x >= 99.5:
        return sep(math.floor(x))
    d = max(0, 1 - math.floor(math.log10(x)))
    return f"{math.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}"


def pct(x):
    """x already in percent: one decimal below 10"""
    if x is None or not math.isfinite(x):
        raise ValueError("pct of None/inf")
    if 99.5 <= x < 100:      # never round a share up to 100 unless it is 100
        return f"{math.floor(x * 10) / 10:.1f}"
    if x == 0:
        return "0"
    if 0 < x < 0.05:         # nor down to 0; one significant digit, never in exponent notation
        return f"{float(f'{x:.1g}'):.{max(1, -math.floor(math.log10(float(f'{x:.1g}'))))}f}"
    return f"{x:.1f}" if abs(x) < 9.95 else sep(x)


def up(x, d):
    """x rounded up to d decimals: for 'at most', 'up to' and 'within' statements"""
    return f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def down(x, d):
    """x rounded down to d decimals: for 'at least' and 'at worst' statements"""
    return f"{math.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}"


def pct_up(x):
    """pct(x) rounded up instead of to nearest: for 'at most', 'up to' and 'within' statements"""
    if x is None or not math.isfinite(x):
        raise ValueError("pct_up of None/inf")
    if x <= 0:
        return "0"
    if x < 0.05:
        e = math.floor(math.log10(x))
        return f"{math.ceil(x / 10 ** e - 1e-9) * 10 ** e:.{-e}f}"
    v = math.ceil(x * 10 - 1e-9) / 10
    return f"{v:.1f}" if v < 10 else sep(math.ceil(x - 1e-9))


def ratio_up(x):
    """ratio(x) rounded up instead of to nearest: for 'up to' statements"""
    if x is None or not math.isfinite(x) or x <= 0:
        raise ValueError("ratio_up of None/inf/non-positive")
    if x >= 99.5:
        return sep(math.ceil(x - 1e-9))
    d = max(0, 1 - math.floor(math.log10(x)))
    return f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def rate(x):
    for unit, div in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if x >= div * 0.9995:
            v = x / div
            return f"{v:.0f}{unit}" if v >= 99.95 else f"{v:.1f}{unit}"
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}"


def count(n):
    """counts: exact below 10^5, else three significant digits with k/M"""
    if n < 1e5:
        return sep(n)
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if n >= div:
            v = n / div
            return f"{v:.0f}{unit}" if v >= 99.95 else (f"{v:.1f}{unit}" if v >= 9.995 else f"{v:.2f}{unit}")


def nbytes(b):
    for unit, div in (("GB", 2 ** 30), ("MB", 2 ** 20), ("kB", 2 ** 10)):
        if b >= div * 0.9995 or (unit != "kB" and b >= 999.5 * div / 1024):
            v = b / div
            return f"{v:.0f}\\,{unit}" if v >= 99.5 else f"{v:.1f}\\,{unit}"
    return f"{b:.0f}\\,B"


def bits(x):
    """mean error in bits: two decimals below 10, three significant digits above (integers in full, with {,})"""
    return f"{x:.2f}" if x < 9.995 else (f"{x:.1f}" if x < 99.95 else sep(x))


def pct2(x):
    """x already in percent: two significant digits (as ratio), 0 for 0"""
    return "0" if x == 0 else ratio(x)


NUMWORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def small_count(n):
    """a count in prose: words below ten, numerals from ten up (language pass D-NUMERAL)"""
    return NUMWORD[n] if 0 <= n < 10 else sep(n)


def tns(ns):
    if ns < 1e3:
        return f"{ns:.0f}\\,ns"
    for unit, div in (("s", 1e9), ("ms", 1e6), ("\\textmu{}s", 1e3)):
        if ns >= div:
            v = ns / div
            return f"{v:.0f}\\,{unit}" if v >= 99.5 else f"{v:.1f}\\,{unit}"


def dur(s, tex=True):
    s = float(s)
    for unit, d in (("d", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3)):
        if s >= d * 0.999 or unit == "ms":
            v = s / d
            t = f"{v:.3g}"
            return f"{t}\\,{unit}" if tex else f"{t} {unit}"


def pow10(x):
    e = math.log10(x)
    if abs(e - round(e)) < 1e-9:
        return f"\\ensuremath{{10^{{{round(e)}}}}}"
    return sep(x)


def sig2(x):
    """two significant digits; from 10^4 on as m x 10^e"""
    if x < 1e4:
        return ratio(float(f"{x:.2g}"))
    return sci(x)


def sci(x):
    """Two significant digits; outside [0.01, 1000) as m x 10^e."""
    if x == 0 or 0.01 <= abs(x) < 999.5:
        return ratio(x)
    e = math.floor(math.log10(abs(x)))
    m = f"{x / 10 ** e:.1f}"
    if m.startswith("10"):
        e, m = e + 1, f"{x / 10 ** (e + 1):.1f}"
    return f"\\ensuremath{{{m}\\cdot 10^{{{e}}}}}"


def sigfix(x, p):
    """p significant digits with trailing zeros kept (5.40 next to 4.05), 0 for 0; integers in full (with {,}) where p
    digits do not reach the decimal point"""
    if x == 0:
        return "0"
    v = float(f"{x:.{p}g}")
    d = max(0, p - 1 - math.floor(math.log10(abs(v))))
    return f"{x:.{d}f}" if d else sep(x)


NUMNAME = {"bigint": "big int.", "u128": "128-bit", "u64": "64-bit wrap", "double": "double", "xfloat": "ext.\\ float",
           "auto": "auto"}
PLAN_ORDER = ["perwindow", "perstart", "perevent", "recompute", "generic", "rowstack", "rowstackrt", "inverse"]
MEMNAME = {"suse": "SuSe", "vsh": "\\vsh", "exact": "\\rowstackrt{} (ext.\\ float)", "exact_bigint": "\\inverse{} (big integers)"}   # run2.py suse_mem: exact_bigint = inverse, bigint


def digest_tex(v):
    """A result digest (number or decimal string such as '7.661966620000e+8') as m * 10^e, nine significant digits
    with trailing zeros kept (2.78028570, not 2.7802857, next to 2.37268269)."""
    if v is None or v == "":
        return "--"
    if isinstance(v, str) and ";" in v:
        return "; ".join(digest_tex(p) for p in v.split(";"))
    if isinstance(v, (int, float)):
        v = f"{v:.10e}"
    m = re.fullmatch(r"\s*([-+]?\d+(?:\.\d*)?)(?:[eE]([-+]?\d+))?\s*", str(v))
    if m:                    # nine significant digits throughout (Decimal: exponents beyond the double range)
        v = f"{decimal.Decimal(m.group(1)).scaleb(int(m.group(2) or 0)):.8e}"
    m = re.fullmatch(r"\s*([-+]?\d+(?:\.\d*)?)(?:[eE]([-+]?\d+))?\s*", str(v))
    if not m:
        return str(v)
    man, ex = m.group(1), int(m.group(2) or 0)
    return f"\\ensuremath{{{man}\\cdot 10^{{{ex}}}}}" if ex else man


def tex_regex(r, math_=True):
    s = r.replace("*", "^{*}").replace("+", "^{+}")
    return f"\\ensuremath{{{s}}}" if math_ else f"${s}$"


GEQ = "\\ensuremath{\\geq}"


def popmax(r, op="pop"):
    """Largest time of one operation (push, pop, query; pop_late: the pops from 2 tau after the first event on) of a
    burst oplat record.  Records of the 2026-11-22 evening on: per operation the smallest of its five times (op_min,
    run2.py oplat_min_of_runs; the stream and the engine are deterministic, so the j-th operation is the same in every
    run and scheduling noise only adds), then the maximum over the operations.  Older records: the smallest per-run
    maximum (latency_runs), or the median of the maxima."""
    om = r.get("op_min")
    if om:
        return om[op]["max"]
    lr = [x[op]["max"] for x in (r.get("latency_runs") or []) if x]
    return min(lr) if lr else r["latency"][op]["max"]


# ---------------------------------------------------------------------------------------------------------- records
def _fix_k(o):
    """Records of real streams (real_record in run2.py) store k = ceil(tau_s/slide_s) computed from the slide in
    seconds as a float (BPI 2017: 0.7 d = 60,479.99... s, k = 11), whereas the engine received the integer ticks
    tau and slide and used k = ceil(tau/slide) (= 10).  Use the engine's k."""
    if isinstance(o, list):
        for x in o:
            _fix_k(x)
    elif isinstance(o, dict):
        if ("slide_s" in o and isinstance(o.get("tau"), int) and isinstance(o.get("slide"), int) and o["slide"] > 0
                and isinstance(o.get("k"), int)):
            o["k"] = -(-o["tau"] // o["slide"])
        for x in o.values():
            if isinstance(x, (list, dict)):
                _fix_k(x)
    return o


def load(name, res=None):
    p = os.path.join(res or RES, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return _fix_k(json.load(f))


def valid(r):
    return r is not None and r.get("throughput") is not None


def steady(r):
    return valid(r) and not r.get("unfilled")


def thr(r):
    return r["throughput"]


def need(x, what):
    if x is None:
        raise LookupError(f"missing {what}")
    return x


def slide_key(v):
    return None if v is None else round(float(v), 6)


def ckey(r):
    return (r["dataset"], bool(r.get("keyed")), r.get("mode", "window"), r["regex"], r["tau_s"], slide_key(r.get("slide_s")))


def group(recs, keyf, engf=lambda r: r["engine"]):
    g = defaultdict(dict)
    for r in recs:
        g[keyf(r)][engf(r)] = r
    return g


def fastest(recs, engines=None, exclude=()):
    """steady record with the highest rate among the given engines; (record, steady flag)"""
    cand = [r for e, r in recs.items() if (engines is None or e in engines) and e not in exclude and valid(r)]
    st = [r for r in cand if steady(r)]
    if st:
        return max(st, key=thr), True
    if cand:
        return max(cand, key=thr), False
    return None, False


def opt_engine(keyed):
    return ABAX_OPT_KEYED if keyed else "opt"


def setting_text(ds, regex, tau_s, slide_s):
    return f"{DSNAME[ds]}, {tex_regex(regex)}, $\\tau$~=~{dur(tau_s)}, $s$~=~{dur(slide_s)}"


# ------------------------------------------------------------------------------------------------------- plotting
def proxy(key, **kw):
    lab, col, mk, ls, lw, ms = STY[key]
    d = dict(color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms,
             markerfacecolor=col if mk not in "x+." else None, markeredgewidth=0.8)
    d.update(kw)
    return Line2D([], [], **d)


def draw(ax, key, pts, label=None, marker=None, lw=None, color=None, ls=None, ms=None, zorder=3):
    """pts: list of (x, y, steady); lines join consecutive steady points only (a hollow point's rate is overstated, so
    no segment leads into it, and none spans a gap); filled markers for steady points, hollow for the others"""
    if not pts:
        return
    lab, col, mk, sty, lwd, msz = STY[key]
    col, mk, sty, lwd, msz = color or col, marker or mk, ls or sty, lw or lwd, ms or msz
    pts = sorted(pts)
    run = []
    for x, y, s in pts + [(None, None, False)]:
        if s:
            run.append((x, y))
            continue
        if len(run) > 1:
            ax.plot([p[0] for p in run], [p[1] for p in run], color=col, linestyle=sty, linewidth=lwd, zorder=zorder)
        run = []
    for st in (True, False):
        sel = [(x, y) for x, y, s in pts if s == st]
        if not sel:
            continue
        if mk in "x+.":
            ax.plot(*zip(*sel), linestyle="none", marker=mk, color=col, markersize=msz, markeredgewidth=0.9,
                    alpha=1.0 if st else 0.45, zorder=zorder + 1)
        else:
            ax.plot(*zip(*sel), linestyle="none", marker=mk, color=col, markersize=msz, markeredgewidth=0.7,
                    markerfacecolor=col if st else "white", zorder=zorder + 1)


def crosses(ax, key, xs, color=None):
    """timeout or not run: a cross on the bottom axis"""
    if not xs:
        return
    col = color or STY[key][1]
    ax.plot(xs, [0.0] * len(xs), transform=ax.get_xaxis_transform(), linestyle="none", marker="x", color=col,
            markersize=3.6, markeredgewidth=1.0, clip_on=False, zorder=6)


def style_ax(ax, xlog=True, ylog=True):
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.grid(True, which="major")
    ax.tick_params(length=2.2, width=0.5)
    ax.tick_params(which="minor", length=1.2, width=0.4)


def band(ax, lo, hi):
    ax.axvspan(lo, hi, color=BAND, zorder=0, linewidth=0)


def fit_width(fig, pad=0.03):
    """move the left/right subplot margins so that the tight bounding box is as wide as the figure (3.33 or 7.0 in):
    LaTeX then includes the PDF at its natural size and every figure has the same font size on paper"""
    W = fig.get_figwidth()
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        l, r = bb.x0 - pad, W - bb.x1 - pad
        if abs(l) < 0.005 and abs(r) < 0.005:
            break
        sp = fig.subplotpars
        nl, nr = sp.left - l / W, sp.right + r / W
        if nl <= 0.0 or nr >= 1.0 or nl >= nr - 0.2:
            break
        fig.subplots_adjust(left=nl, right=nr)


def save(fig, name, size=None, register=True, png=False):
    """size = (width, height) in PDF points: the page size of the saved PDF (margins and the top of the subplots are moved
    until it matches; used where a figure must keep the size of an earlier version).  register=False keeps the figure out
    of WRITTEN, i.e. out of claims2.json (used while the readability restructure ran; since 2026-11-21 every figure registers).
    png=True also writes figs/<name>.png at 200 dpi (the v1 figures of F6 had one next to the PDF)"""
    path = os.path.join(FIG, name + ".pdf")
    if size is None:
        fit_width(fig)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.015)
    else:
        fit_width(fig)
        W, H = fig.get_figwidth(), fig.get_figheight()
        for _ in range(20):
            fig.savefig(path, bbox_inches="tight", pad_inches=0.015)
            w, h = pdf_size(path)
            dw, dh = (size[0] - w) / 72, (size[1] - h) / 72
            if abs(dw) < 5e-7 and abs(dh) < 5e-7:
                break
            sp = fig.subplotpars
            fig.subplots_adjust(left=sp.left - dw / 2 / W, right=sp.right + dw / 2 / W, top=sp.top + dh / H)
        else:
            print(f"[size] {name}: {pdf_size(path)} pt, target {size}")
    if png:
        fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.015, dpi=200)
    plt.close(fig)
    if register:
        WRITTEN["figures"].add(name)
    print("wrote figs/" + name + ".pdf")


def fig_report(tag, name, size, fmin, width_pt, extra):
    """one line on a figure of the restructure: page size against the target, smallest font in the figure and on paper"""
    w, h = pdf_size(os.path.join(FIG, name + ".pdf"))
    print(f"[{tag}] figs/{name}.pdf {w:.3f} x {h:.3f} pt ({w / 72:.3f} x {h / 72:.3f} in), target {size[0]:.3f} x {size[1]:.3f} pt; "
          f"smallest font {fmin[0]} pt ('{fmin[1]}'), {fmin[0] * width_pt / w:.2f} pt when set at {width_pt:.1f} pt wide"
          + (f"; {extra}" if extra else ""))


def pdf_size(path):
    """page size (width, height) of a one-page PDF written by matplotlib, in PDF points"""
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", open(path, "rb").read())
    return float(m.group(1)), float(m.group(2))


TEXTWIDTH_PT = 506.295 * 72 / 72.27            # \textwidth of main2.tex (main2.log), in PDF points
COLUMNWIDTH_PT = (506.295 - 24.0) / 2 * 72 / 72.27
BODY_RC = {"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
           "legend.fontsize": 7.0}               # figures of the readability restructure: no text below 7 pt on paper


def min_font(fig):
    """(size, text) of the smallest text the renderer draws (nominal size in pt; mathtext sets exponents smaller)"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    seen, orig = [], r.draw_text
    def rec(gc, x, y, s, prop, angle, ismath=False, mtext=None):
        if str(s).strip():
            seen.append((round(prop.get_size_in_points(), 2), s))
        return orig(gc, x, y, s, prop, angle, ismath=ismath, mtext=mtext)
    r.draw_text = rec
    try:
        fig.canvas.draw()
    finally:
        del r.draw_text
    return min(seen)


def write_rows(name, lines):
    with open(os.path.join(PAPER, name + ".tex"), "w") as f:
        f.write("% generated by experiments/v2/plots2.py; rows only (\\tablerows)\n")
        f.write("\n".join(lines) + "\n")
    WRITTEN["tables"].add(name)
    print("wrote " + name + ".tex")


def legend_below(fig, handles, labels, ncol, y=0.0, **kw):
    d = dict(loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), columnspacing=1.0, handlelength=2.4,
             handletextpad=0.4, borderaxespad=0.0)
    d.update(kw)
    fig.legend(handles, labels, **d)


def legend_rows(fig, rows, **kw):
    """legends stacked from the bottom of the figure up, each centred; rows = [(handles, labels, ncol), ...] from top to
    bottom (a row can then be wider than a column of one legend).  Returns the top of the block in figure fraction."""
    y = 0.0
    for hs, ls, nc in reversed(rows):
        d = dict(loc="lower center", ncol=nc, bbox_to_anchor=(0.5, y), columnspacing=1.0, handlelength=2.4,
                 handletextpad=0.4, borderaxespad=0.0, borderpad=0.15)
        d.update(kw)
        lg = fig.legend(hs, ls, **d)
        fig.canvas.draw()
        y += lg.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
    return y


def clear_legend(fig, ytop, gap=0.015):
    """move the bottom subplot margin so that the lowest tick labels and axis labels clear a legend block below the
    axes whose top is ytop (figure fraction)"""
    for _ in range(4):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        low = min(a.get_tightbbox(r).y0 for a in fig.axes) / fig.bbox.height
        if abs(ytop + gap - low) < 1e-4:
            break
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + ytop + gap - low)


def ktick(ax, ticks=None):
    ticks = ticks or [1, 10, 100, 1000, 10 ** 4, 10 ** 5]
    lo, hi = ax.get_xlim()
    ax.set_xticks([t for t in ticks if lo <= t <= hi])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _tick(v)))


def _tick(v):
    if v <= 0:
        return "0"
    e = math.log10(v)
    if abs(e - round(e)) < 1e-9:
        return "1" if round(e) == 0 else ("10" if round(e) == 1 else f"$10^{{{round(e)}}}$")
    return f"{v:g}"


def yrate(ax, label="events/s"):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _tick(v)))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if label:
        ax.set_ylabel(label)


# ================================================================================================= sections
def sec_data():
    for d, fn in DSFILE.items():
        j = json.load(open(os.path.join(DATA, fn)))
        M(f"data{d}Events", count(j["events"]), f"data/v2/{fn}: events = {j['events']}")
        if "keys" in j:
            M(f"data{d}Keys", count(j["keys"]), f"data/v2/{fn}: keys = {j['keys']} (key: {j.get('key')})")
            if d != "Cb":
                M(f"data{d}EventsPerKey", sep(round(j["events"] / j["keys"])), f"data/v2/{fn}: events / keys, rounded")
    rows = []
    for d, fn in DSFILE.items():
        j = json.load(open(os.path.join(DATA, fn)))
        unit = j.get("ts_unit", "")
        span_s = j["span"] / (1000 if unit == "ms" else 1)
        epk = sep(round(j["events"] / j["keys"])) if j.get("keys") else "--"
        rows.append(f"{DSNAME[DS[d]]} & {sep(j['events'])} & {len(j.get('type_counts', {}))} & "
                    f"{sep(j['keys']) if j.get('keys') else '--'} ({KEYLABEL.get(j.get('key', '--'), j.get('key', '--'))}) & {epk} & {dur(span_s)} & {unit} \\\\")
    write_rows("table2_data", rows)


def all_files(res):
    names = ["cal_runs", "sel", "abl", "real", "fresh", "burst", "keys", "ooo", "sum", "multi", "suse_mem", "scal",
             "realk", "freshk", "keysk", "cores", "lat", "flink", "enum", "alerts", "sem"]
    out = {}
    for n in names:
        d = load(n, res)
        if isinstance(d, list):
            out[n] = d
    return out


DIGEST_KEYS = {
    "real": ("dataset", "keyed", "mode", "regex", "tau_s", "slide_s"), "realk": ("dataset", "keyed", "mode", "regex", "tau_s", "slide_s"),
    "fresh": ("dataset", "keyed", "regex", "tau_s", "slide_s"), "freshk": ("dataset", "keyed", "regex", "tau_s", "slide_s"),
    "keys": ("K", "k"), "keysk": ("K", "k"), "cores": ("dataset", "regex", "tau_s", "slide_s"),
    "sel": ("stream", "mode", "regex", "tau", "slide", "exact"), "scal": ("part", "mode", "regex", "tau", "slide"),
    "abl": ("workload",), "burst": ("regex", "mode", "tau", "slide", "limit"), "multi": ("Q", "slide"),
    "sum": ("regex", "tau", "slide", "weighted"), "lat": ("workload",), "flink": ("part", "tau", "slide"),
    "sem": ("regex", "policy", "tau"),
}


def digest_equal(a, b):
    """equal within a relative 1e-9 or one unit in the 9th significant digit (bench_v2 prints %.9g)"""
    if a == b:
        return True
    m = max(abs(a), abs(b))
    unit = 10 ** (math.floor(math.log10(m)) - 8) if m > 0 else 0
    return abs(a - b) <= max(1e-9 * m, unit * 1.01)


def sec_meth(files):
    nvalid = sum(1 for recs in files.values() for r in recs if valid(r))
    M("methMeasurements", sep(nvalid), "all results/v2/*.json: records with a throughput")
    spreads = []
    for recs in files.values():
        for r in recs:
            runs = r.get("runs")
            if isinstance(runs, list) and len(runs) >= 3 and all(isinstance(x, (int, float)) for x in runs):
                med = statistics.median(runs)
                if med > 0:
                    spreads.append(100 * (max(runs) - min(runs)) / med)
    spreads.sort()
    M("methSpreadMedian", pct(statistics.median(spreads)), f"(max-min)/median of {len(spreads)} runs lists with >= 3 entries, %")
    M("methSpreadPNinety", pct(spreads[int(0.9 * (len(spreads) - 1))]), "90th percentile of the same, %")
    M("methSpreadMax", pct(spreads[-1]), "maximum of the same, %")
    M("methUnfilled", sep(sum(1 for recs in files.values() for r in recs if r.get("unfilled"))),
      "all results/v2/*.json: records with unfilled true")
    # fresh vs real (and freshk vs realk) on the same configuration and engine
    worst, wk, alld = 0.0, None, []
    for fr, re_ in (("fresh", "real"), ("freshk", "realk")):
        if fr not in files or re_ not in files:
            continue
        idx = {(r["dataset"], bool(r.get("keyed")), r["regex"], r["tau_s"], slide_key(r["slide_s"]), r["engine"]): r
               for r in files[re_] if r.get("mode", "window") == "window" and steady(r)}
        if fr == "fresh":    # keyed records of fresh/real are the older binary: compare global ones only
            idx = {k: v for k, v in idx.items() if not k[1]}
        for r in files[fr]:
            if not steady(r) or (fr == "fresh" and r.get("keyed")):
                continue
            k = (r["dataset"], bool(r.get("keyed")), r["regex"], r["tau_s"], slide_key(r["slide_s"]), r["engine"])
            if k in idx:
                a, b = thr(r), thr(idx[k])
                d = 100 * (max(a, b) / min(a, b) - 1)
                alld.append(d)
                if d > worst:
                    worst, wk = d, k
    M("methFreshRealAgree", pct(worst), f"max(rate)/min(rate)-1 over {len(alld)} steady fresh/real (global) and freshk/realk pairs, %; worst {wk}")
    M("methFreshRealAgreeMedian", pct(statistics.median(alld)), "median of the same, %")
    # digests
    nconf, nagree, bad, wrapped = 0, 0, [], 0
    selpred = {}
    for r in files.get("sel", []):
        if r["engine"] == "opt":
            selpred[tuple(r.get(k) for k in DIGEST_KEYS["sel"])] = r.get("predictions") or {}
    for name, keys in DIGEST_KEYS.items():
        if name not in files:
            continue
        g = defaultdict(list)
        for r in files[name]:
            if name == "sel" and r.get("num") in ("u64", "u128", "double") and r["engine"] != "opt":
                p = selpred.get(tuple(r.get(k) for k in keys), {}).get(f"{r['engine']}/{r['num']}")
                if p is None or p < 0:   # not admitted by the selector (counts exceed the type): wrap-around by design
                    wrapped += 1
                    continue
            if not valid(r) or r.get("truncated") is not False or r.get("digest") is None:
                continue
            if name == "abl" and r.get("num") not in ("xfloat", "bigint"):
                continue      # fixed-width types wrap around and double overflows: cost of arithmetic only
            if name == "flink" and r.get("part") != "grid":
                continue
            g[tuple(r.get(k) for k in keys)].append(r)
        for k, rs in g.items():
            if len(rs) < 2:
                continue
            nconf += 1
            ds = [float(r["digest"]) for r in rs]
            if all(digest_equal(ds[0], x) for x in ds[1:]):
                nagree += 1
            else:
                bad.append((name, k, [(r.get("engine"), r.get("num"), r["digest"]) for r in rs]))
    M("methDigestAgree", f"all {sep(nconf)}" if nagree == nconf else f"{sep(nagree)} of {sep(nconf)}",
      "configurations (record key without engine and num) whose valid untruncated records have equal digests "
      "(rel. 1e-9 or one unit in the 9th digit; abl: xfloat and bigint only; sel: fixed-width runs only where the selector admitted "
      "them; ooo, enum excluded)")
    NOTES.append(f"digest check: {wrapped} sel records with u64/u128/double that the selector did not admit (no prediction >= 0) "
                 "are left out; their digests differ (wrap-around), none is a selector candidate")
    G("Digests", nagree == nconf, {"configurations": nconf, "agree": nagree, "disagree": bad[:10]},
      "all valid untruncated records of one configuration have equal digests")
    if bad:
        NOTES.append(f"DIGEST DISAGREEMENT in {len(bad)} configurations: {bad[:5]}")


def sec_cal():
    cal = need(load("cal_runs"), "cal_runs")
    q = need(load("calib_quality"), "calib_quality")
    M("calRuns", sep(len(cal)), "len(cal_runs.json)")
    M("calRegexes", small_count(len({r["regex"] for r in cal})), "distinct regex in cal_runs.json (a word below ten)")
    def qlist(rxs):
        rxs = [tex_regex(x) for x in rxs]
        return ", ".join(rxs[:-1]) + " and " + rxs[-1]
    crx = []
    for r in cal:
        if r["regex"] not in crx:
            crx.append(r["regex"])
    M("calQueryList", qlist(crx), "cal_runs.json: the distinct regexes, in run order (run2.py CAL_REGEXES)")
    cm, em = (json.load(open(os.path.join(DATA, f + "_uniform.json"))) for f in ("cal", "eval"))
    if (cm["events"], cm["alphabet"], cm["rate"]) != (em["events"], em["alphabet"], em["rate"]) or cm["type_counts"] == em["type_counts"]:
        raise ValueError("the calibration and evaluation streams should be two instances (seeds 11, 12) of one generator")
    ce = math.floor(math.log10(cm["events"]))
    if cm["events"] % 10 ** ce:
        raise ValueError("calStreamEvents: not a single digit times a power of ten")
    M("calStreamEvents", f"\\ensuremath{{{cm['events'] // 10 ** ce}\\cdot 10^{{{ce}}}}}", "data/v2/cal_uniform.json: events (run2.py ensure_streams: uniform, seed 11; eval_uniform: seed 12)")
    M("calStreamTypes", f"${cm['alphabet'][0]}$ to ${cm['alphabet'][-1]}$", f"data/v2/cal_uniform.json: alphabet {cm['alphabet']}")
    sl = need(load("sel"), "sel")
    srx = []
    for r in sl:
        if r["stream"] == "eval_uniform.bin" and r["regex"] not in srx:
            srx.append(r["regex"])
    M("selQueryList", qlist(srx), "sel.json eval_uniform.bin: the distinct regexes, in run order (run2.py SEL_REGEXES)")
    med = [v["median_rel_err"] for v in q.values()]
    M("calErrMedMin", pct(100 * min(med)), "calib_quality.json: min median_rel_err over plan/num, %")
    M("calErrMedMax", pct(100 * max(med)), "calib_quality.json: max median_rel_err over plan/num, %")
    M("calErrPNinetyMax", pct(100 * max(v["p90_rel_err"] for v in q.values())), "calib_quality.json: max p90_rel_err, %")
    rows = []
    for k in sorted(q, key=lambda k: (PLAN_ORDER.index(k.split("/")[0]) if k.split("/")[0] in PLAN_ORDER else 99, k)):
        v = q[k]
        p, n = k.split("/")
        rows.append(f"{TEXNAME.get(p, p)} & {NUMNAME.get(n, n)} & {sigfix(v['alpha'], 3)} & {sigfix(v['beta'], 3)} & {sigfix(v['gamma'], 3)} & {v['points']} & "
                    f"{pct(100 * v['median_rel_err'])} & {pct(100 * v['p90_rel_err'])} \\\\")
    TABLES["table2_calib"] = 8
    write_rows("table2_calib", rows)
    # Appendix E: m* is finite iff t_op^rec d - (c_rt - c_rec)/k > 0.  For A(B|C)*D (n = 3, one transition per
    # relevant type: d = d' = 1) with the ext. float coefficients, the smallest such k (key scaling uses k = 10, 1000).
    rt, rc = q["rowstackrt/xfloat"], q["recompute/xfloat"]
    n_, d_ = 3, 1.0
    c_rt = rt["alpha"] + rt["beta"] * (n_ * d_ + 3 * n_ * d_ + 2 * n_ * n_)
    c_rec = rc["alpha"] + rc["beta"]
    kf = math.floor((c_rt - c_rec) / (rc["beta"] * d_)) + 1
    if not 10 < kf <= 1000:
        raise ValueError(f"calMstarKFrom {kf}: the text says m* is infinite at k = 10 and finite at k = 1000")
    M("calMstarKFrom", str(kf), f"calib_quality.json xfloat: smallest k with finite m* for A(B|C)*D, (c_rt - c_rec)/t_rec = {(c_rt - c_rec) / rc['beta']:.2f}")


# ------------------------------------------------------------------------------------------------------------- sel
def sel_points():
    recs = need(load("sel"), "sel")
    g = defaultdict(list)
    for r in recs:
        g[(r["stream"], r["mode"], r["regex"], r["tau"], r["slide"], bool(r["exact"]))].append(r)
    pts = []
    for key, rs in g.items():
        opt = [r for r in rs if r["engine"] == "opt" and valid(r)]
        if not opt:
            continue
        opt = opt[0]
        pred = {k: v for k, v in (opt.get("predictions") or {}).items() if v is not None and v >= 0}
        cand = {f"{r['engine']}/{r['num']}": r for r in rs if r["engine"] != "opt" and steady(r)
                and f"{r['engine']}/{r['num']}" in pred}
        allrec = {f"{r['engine']}/{r['num']}": r for r in rs if r["engine"] != "opt"}
        if not cand:
            continue
        bk = min(cand, key=lambda k: cand[k]["ns"])
        best = cand[bk]["ns"]
        p = dict(key=key, opt=opt, pred=pred, cand=cand, all=allrec, best=best, bestkey=bk,
                 regret=opt["ns"] / best - 1)
        for tag, S in (("new", NEW), ("old", {"perwindow", "perstart", "recompute"})):
            ks = [k for k in pred if k.split("/")[0] in S]
            if not ks:
                p[tag] = math.inf
                continue
            ks_ = min(ks, key=lambda k: pred[k])
            r = allrec.get(ks_)
            p[tag] = r["ns"] / best - 1 if valid(r) else math.inf
        pts.append(p)
    return pts


def quant(xs, q):
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))]


def sec_sel():
    pts = sel_points()
    n = len(pts)
    reg = [max(p["regret"], 0) * 100 for p in pts]
    M("selGridPoints", sep(n), "sel.json: grid points (stream, mode, regex, tau, slide, exact) with a valid opt record")
    M("selGridFloat", sep(sum(1 for p in pts if not p["key"][5])), "sel.json: grid points with exact false")
    M("selGridExact", sep(sum(1 for p in pts if p["key"][5])), "sel.json: grid points with exact true")
    mis = [p for p in pts if p["opt"]["chosen"].split("/")[0] != p["bestkey"].split("/")[0]]
    M("selMisselect", pct(100 * len(mis) / n), "sel.json: % of grid points where the plan of opt.chosen is not the plan of the fastest candidate")
    M("selMisselectFive", pct(100 * sum(1 for p in mis if p["regret"] > 0.05) / n), "sel.json: the same with regret > 5%, % of grid points")
    M("selRegretMedian", pct(statistics.median(reg)), "sel.json: median of max(regret, 0), regret = ns(opt)/min ns(candidates) - 1, %")
    M("selRegretPNinety", pct(quant(reg, 0.9)), "sel.json: 90th percentile of max(regret, 0), %")
    M("selRegretMax", pct(max(reg)), "sel.json: max regret, %")
    M("selRegretMaxFloat", pct(max(max(p["regret"], 0) * 100 for p in pts if not p["key"][5])), "sel.json: max regret, exact false, %")
    w10 = 100 * sum(1 for x in reg if x <= 10) / n
    w25 = 100 * sum(1 for x in reg if x <= 25) / n
    M("selWithinTen", down(w10, 1), "sel.json: % of grid points with regret <= 10%")
    M("selWithinTwentyFive", pct(w25), "sel.json: % of grid points with regret <= 25%")
    M("selOverheadMsMax", up(1000 * max(p['opt'].get('overhead_s') or 0 for p in pts), 1), "sel.json: 1000 * max overhead_s of opt, ms")
    # the regret of opt compares its own run (timed after the choice) with the fastest plan's run: where opt chose that
    # plan, the regret is the run-to-run variation of one plan (the text says so)
    same = [abs(p["regret"]) * 100 for p in pts if p["opt"]["chosen"] == p["bestkey"]]
    M("selSamePlanDiffMedian", pct(statistics.median(same)), f"sel.json, the {len(same)} points where opt.chosen is the fastest candidate: median |ns(opt)/ns(that plan's run) - 1|, %")
    M("selSamePlanDiffMax", up(max(same), 1), "sel.json, the same points: max |ns(opt)/ns(that plan's run) - 1|, %")
    M("selOptFasterPct", pct(100 * sum(1 for p in pts if p["regret"] < 0) / n), "sel.json: % of grid points where ns(opt) < min ns(candidates), counted as regret 0")
    citi = [max(p["regret"], 0) * 100 for p in pts if p["key"][0].startswith("citibike")]
    M("selCitiRegretMax", pct_up(max(citi)), f"sel.json: max regret over the {len(citi)} citibike_2023_07.bin points, %")
    w = max(pts, key=lambda p: p["regret"])
    st, mode, rx, tau, slide, ex = w["key"]
    M("selWorstSetting", f"{tex_regex(rx)}, $\\tau$~=~{sep(tau)}, $s$~=~{sep(slide)}, {'span' if mode == 'span' else 'window'} semantics"
      + (", exact answers" if ex else ""), f"sel.json: argmax regret ({st}, {mode}, {rx}, tau {tau}, slide {slide}, exact {ex})")
    M("selWorstChosen", TEXNAME[w["opt"]["chosen"].split("/")[0]], f"sel.json: opt.chosen at the worst point = {w['opt']['chosen']}")
    M("selWorstBest", TEXNAME[w["bestkey"].split("/")[0]].split(" (")[0], f"sel.json: fastest candidate at the worst point = {w['bestkey']}")
    for tag, nm in (("new", "New"), ("old", "Old")):
        rs = [p[tag] for p in pts]
        fin = [x for x in rs if math.isfinite(x)]
        M(f"sel{nm}WithinTen", pct(100 * sum(1 for x in rs if x <= 0.10) / n),
          f"sel.json: % of grid points within 10% for the selector restricted to {'NEW' if tag == 'new' else 'PRIOR without perevent'} (argmin of opt.predictions)")
        M(f"sel{nm}RegretMax", ratio_down(max(fin) + 1), f"sel.json: largest finite regret + 1 of the same restricted selector, factor ({len(rs) - len(fin)} points infinite)")
    old = [max(p["old"], 0) * 100 for p in pts]
    M("selOldRegretMedian", pct(statistics.median(old)) if math.isfinite(statistics.median(old)) else "\\ensuremath{\\infty}",
      "sel.json: median regret of the prior-plans-only selector, %")
    ch = [p["opt"]["chosen"].split("/")[0] for p in pts]
    M("selChosenPriorShare", pct(100 * sum(1 for c in ch if c in PRIOR) / n), "sel.json: % of grid points where opt.chosen is a plan of prior work")
    M("selChosenCoreShare", pct(100 * sum(1 for c in ch if c in NEW) / n), "sel.json: % of grid points where opt.chosen is a new plan")
    M("selChosenRtShare", pct(100 * sum(1 for c in ch if c == "rowstackrt") / n), "sel.json: % of grid points where opt.chosen is rowstackrt")
    # fixed policies on the uniform float grid
    uf = [p for p in pts if p["key"][0] == "eval_uniform.bin" and not p["key"][5]]
    fixed = {}
    for e in ("perwindow", "perstart", "recompute", "rowstack", "rowstackrt"):
        rs = []
        for p in uf:
            c = [r for k, r in p["cand"].items() if k.split("/")[0] == e]
            rs.append(min(r["ns"] for r in c) / p["best"] - 1 if c else math.inf)
        fixed[e] = rs
    best_e = min(fixed, key=lambda e: max(fixed[e]))
    M("selFixedBestName", TEXNAME[best_e], f"sel.json, uniform float grid ({len(uf)} points): fixed policy with the smallest max regret")
    M("selFixedBestRegretMax", ratio(max(fixed[best_e]) + 1), "sel.json: its max regret + 1, factor")
    M("selFixedRtRegretMedian", pct(100 * statistics.median(fixed["rowstackrt"])), "sel.json: median regret of 'always RowStack-RT', %")
    M("selFixedRtRegretMax", ratio(max(fixed["rowstackrt"]) + 1), "sel.json: max regret + 1 of 'always RowStack-RT', factor")
    fpw = [x for x in fixed["perwindow"] if math.isfinite(x)]
    ninf = len(fixed["perwindow"]) - len(fpw)
    assert all(p["key"][1] == "span" for p, x in zip(uf, fixed["perwindow"]) if not math.isfinite(x)), "per-window: no run at a window setting"
    M("selFixedPwRegretMax", ratio(max(fpw) + 1),
      f"sel.json: max regret + 1 of 'always per-window' over the {len(fpw)} window settings, factor; no run at the {ninf} span settings, where it does not apply (the text says so)")
    M("selFixedWindowSettings", sep(len(fpw)), "sel.json, uniform float grid: window settings, the only ones of the per-window row of tab:sel-fixed")
    M("selFixedSpanSettings", sep(ninf), "sel.json, uniform float grid: span settings, where per-window counters do not apply")
    rows = []
    optu = [max(p["regret"], 0) for p in uf]
    for e, rs in [("opt", optu)] + list(fixed.items()):
        # per-window counters: statistics over the window settings only (double dagger), so that the median, p90, max and
        # 'within 10%' columns share one basis; the other rows cover all settings (dagger: no steady run somewhere)
        if e == "perwindow":
            rs = fpw
        fin = [x for x in rs if math.isfinite(x)]
        assert math.isfinite(quant(rs, 0.9)), f"tab:sel-fixed: p90 of {e} is infinite (the caption no longer defines infinity)"
        rows.append(f"{'\\abaxopt' if e == 'opt' else 'always ' + TEXNAME[e]}{'$^\\ddagger$' if e == 'perwindow' else ''} & {pct(100 * statistics.median(rs))} & "
                    f"{pct(100 * quant(rs, 0.9))} & "
                    f"{ratio(max(fin) + 1) if fin else '--'}{'' if len(fin) == len(rs) else '$^\\dagger$'} & "
                    f"{pct(100 * sum(1 for x in rs if x <= 0.1) / len(rs))} \\\\")
    write_rows("table2_sel_fixed", rows)
    recs_ = need(load("sel"), "sel")
    gap = []
    for p in pts:
        if p["key"][5]:
            continue
        u = [r for r in recs_ if (r["stream"], r["mode"], r["regex"], r["tau"], r["slide"]) == p["key"][:5] and r["exact"]
             and r["engine"] == "inverse" and r["num"] == "u128" and steady(r)]
        if u:
            gap.append(p["opt"]["ns"] / min(r["ns"] for r in u))
    M("selFloatInvGapMax", ratio(max(gap)), f"sel.json, {len(gap)} float-answer points with a steady exact u128 Inverse run (finite languages): "
      "max ns(opt, float)/ns(inverse/u128); float answers exclude Inverse")
    G("SelTight", w25 >= 90 and max(reg) <= 100, {"selWithinTwentyFive": round(w25, 2), "selRegretMax": round(max(reg), 2)},
      "selWithinTwentyFive >= 90 and selRegretMax <= 100")
    G("SelReal", max(citi) <= 50, {"selCitiRegretMax": round(max(citi), 2)}, "max regret on Citi Bike points <= 50%")
    fig_sel(pts)
    fig_sel_map(uf)


SEL_SIZE = (237.9625287109, 108.1617463235)       # page size of v2_sel.pdf before the restructure (F2: unchanged)


def fig_sel(pts):
    """CDF of the regret.  x: symlog, linear from 0 to 10 % and logarithmic above (marked on the axis and in its label);
    plain numbers with thousands separators on both axes.  The exact-grid curve is a step line that ends at its maximum."""
    with plt.rc_context(BODY_RC):
        fig, ax = plt.subplots(figsize=(3.33, 1.55))
        hi = 5e5
        def cdf(vals, tail=True, **kw):
            v = sorted(vals)
            n = len(v)
            fin = [x for x in v if math.isfinite(x)]
            xs, ys = [0], [0]
            for i, x in enumerate(fin):
                xs += [x, x]
                ys += [i / n, (i + 1) / n]
            if tail:                    # the share stays at its last value up to the right edge
                xs.append(hi)
                ys.append(len(fin) / n)
            ax.plot(xs, ys, **kw)
            return fin[-1]
        cdf([max(p["regret"], 0) * 100 for p in pts], color=BLACK, lw=1.7, label="Abax-Opt (all plans)", zorder=5)
        cdf([max(p["new"], 0) * 100 for p in pts], color=BLUE, lw=1.1, label="new plans only (Abax-core)")
        mo = cdf([max(p["old"], 0) * 100 for p in pts], color=ORANGE, lw=1.1, ls="--", label="plans of prior work only")
        assert mo < hi, mo
        cdf([max(p["regret"], 0) * 100 for p in pts if p["key"][5]], tail=False, color=BLACK, lw=0.9, ls=(0, (1, 1)),
            label="Abax-Opt, exact answers", zorder=6)
        for v in (10,):                 # the guide at 10 %: the change of scale (a 25 % guide was explained nowhere)
            ax.axvline(v, color=MUTED, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        ax.set_xscale("symlog", linthresh=10, linscale=0.9)
        ax.set_xlim(0, hi)
        xt = [0, 5, 10, 100, 1000, 10 ** 4, 10 ** 5]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:,}" for t in xt])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(True, which="major")
        ax.tick_params(length=2.2, width=0.5)
        # the change of scale at the guide for 10 %: "linear" to its left, "log" to its right, on the x axis
        for x, t, ha in ((10 / 1.25, "linear", "right"), (10 * 1.12, "log", "left")):
            ax.text(x, 0.035, t, ha=ha, va="bottom", color=MUTED, transform=ax.get_xaxis_transform())
        ax.plot([10, 10], [0, 0.17], color=MUTED, lw=0.9, transform=ax.get_xaxis_transform(), zorder=2)
        ax.set_xlabel("regret (%)")
        ax.set_ylabel("share of settings")
        ax.legend(loc="lower right", handlelength=1.6, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
        fmin = min_font(fig)
        save(fig, "v2_sel", size=SEL_SIZE)
    ex = sorted(max(p["regret"], 0) * 100 for p in pts if p["key"][5])
    fig_report("F2", "v2_sel", SEL_SIZE, fmin, COLUMNWIDTH_PT, f"exact-grid step line: {len(ex)} points, ends at its maximum {ex[-1]:.1f}% "
               f"(share 1); x axis to {hi:,.0f}%, largest finite regret drawn {mo:,.0f}%")


SEL_MAP_SIZE = (513.860625, 118.62)                # page size of v2_sel_map.pdf before the restructure (F5: unchanged)


def fig_sel_map(uf):
    """Regret of Abax-Opt and its choice on the uniform float grid, window semantics.  Bottom row: the letters on the
    left, the shade scale with its label on the right (no text overlaps; the PDF keeps its page size, which is wider than
    \\textwidth, so the fonts are scaled up to print at 7 pt or more)."""
    regs = sorted({p["key"][2] for p in uf})
    win = [p for p in uf if p["key"][1] == "window"]
    sc = SEL_MAP_SIZE[0] / TEXTWIDTH_PT              # LaTeX shrinks the figure by 1/sc
    rc = {k: round(v * sc + 0.04, 1) for k, v in BODY_RC.items()}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, len(regs), figsize=(7.2, 1.85), sharey=True)
        cmap = matplotlib.colormaps["Greys"]
        bands = [0, 1, 3, 10, 30, 100]          # regret bands of the shade scale, %; a cell takes the shade of its band

        def band_shade(j):
            lo, hi = math.log10(1 + bands[j]), math.log10(1 + bands[j + 1])
            return min(1.0, lo / 2.0) * 0.85 / 2 + min(1.0, hi / 2.0) * 0.85 / 2

        def band_of(v):                         # v in %; the last band takes everything from 30 on
            return next((j for j in range(len(bands) - 2) if v < bands[j + 1]), len(bands) - 2)
        INIT = {"perwindow": "W", "perstart": "S", "recompute": "C", "rowstack": "R", "rowstackrt": "T", "inverse": "I"}
        used = set()
        for ax, rx in zip(axes, regs):
            ps = [p for p in win if p["key"][2] == rx]
            ks = sorted({math.ceil(p["key"][3] / p["key"][4]) for p in ps})
            taus = sorted({p["key"][3] for p in ps})
            for p in ps:
                x = ks.index(math.ceil(p["key"][3] / p["key"][4]))
                y = taus.index(p["key"][3])
                r = max(p["regret"], 0)
                assert 100 * r <= bands[-1], ("regret beyond the shade scale", p["key"], r)
                c = cmap(band_shade(band_of(100 * r)))
                ax.add_patch(matplotlib.patches.Rectangle((x - 0.5, y - 0.5), 1, 1, color=c, lw=0))
                ch = p["opt"]["chosen"].split("/")[0]
                init = INIT.get(ch, "?")
                used.add(ch)
                ax.text(x, y, init, ha="center", va="center", fontsize=rc["xtick.labelsize"], color="white" if band_shade(band_of(100 * r)) > 0.6 else INK)
            ax.set_xlim(-0.5, len(ks) - 0.5)
            ax.set_ylim(-0.5, len(taus) - 0.5)
            ax.set_xticks(range(len(ks)))
            ax.set_xticklabels([_tick(k) for k in ks])
            ax.set_yticks(range(len(taus)))
            ax.set_yticklabels([_tick(t) for t in taus])
            ax.set_title(f"${rx.replace('*', '^{*}').replace('+', '^{+}')}$")
            ax.set_xlabel("$k$", labelpad=0.5)
            ax.tick_params(length=1.5, width=0.4)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0].set_ylabel(r"$\tau$ (events)")
        for ax in axes[1:]:
            ax.tick_params(axis="y", length=0)
        fig.subplots_adjust(bottom=0.40, wspace=0.06)
        # two rows below the k labels, figure artists with x in axes fraction of panel (a) (they follow the margins that
        # save() moves) and y in figure fraction: the letters; the shade scale and what an empty cell means
        names = {e: STY[e][0] for e in INIT}
        tA = matplotlib.transforms.blended_transform_factory(axes[0].transAxes, fig.transFigure)
        yB, hB = 0.012, 0.085
        # one level of parentheses, as the caption: "(W: per-window, GRETA/COGRA-style; R: RowStack)"
        flat = {e: re.sub(r" \((.*)\)$", r", \1", names[e]) for e in INIT}
        note = fig.text(0.0, yB + hB + 0.035, "letter: plan chosen by Abax-Opt ("
                        + "; ".join(f"{INIT[e]}: {flat[e]}" for e in INIT if e in used) + ")", transform=tA, ha="left", va="bottom")
        lab = fig.text(0.0, yB + hB / 2, "shade: regret of Abax-Opt (%)", transform=tA, ha="left", va="center")
        fit_width(fig)                  # margins near their final place, so that axes fractions below are close to inches
        rnd = fig.canvas.get_renderer()
        aw = axes[0].bbox.width
        x0, wseg = lab.get_window_extent(rnd).width / aw + 0.06, 0.46 * fig.dpi / aw
        for j, v in enumerate(bands[:-1]):
            shade = band_shade(j)
            fig.add_artist(matplotlib.patches.Rectangle((x0 + j * wseg, yB), wseg, hB, transform=tA, lw=0.4, edgecolor=MUTED,
                                                        facecolor=cmap(shade)))
            fig.text(x0 + (j + 0.5) * wseg, yB + hB / 2, f"{v}\u2013{bands[j + 1]}", transform=tA, ha="center", va="center",
                     color="white" if shade > 0.6 else INK)
        fig.text(x0 + 5 * wseg + 0.12, yB + hB / 2, "empty: setting not in the grid", transform=tA, ha="left", va="center")
        fig.canvas.draw()
        clear_legend(fig, (note.get_window_extent(rnd).y1 + 1.5) / fig.bbox.height)
        fmin = min_font(fig)
        save(fig, "v2_sel_map", size=SEL_MAP_SIZE)
    fig_report("F5", "v2_sel_map", SEL_MAP_SIZE, fmin, TEXTWIDTH_PT, "")


# ------------------------------------------------------------------------------------------------------------ scal
SCAL_SIZE = [("perstart", "xfloat", "perstart"), ("perevent", "xfloat", "perevent"), ("recompute", "xfloat", "recompute"),
             ("generic", "xfloat", "generic"), ("rowstack", "xfloat", "rowstack"), ("rowstackrt", "xfloat", "rowstackrt"),
             ("inverse", "u128", "inverse/u128"), ("inverse", "bigint", "inverse/bigint"), ("opt", "auto", "opt")]
SCAL_SLIDE = [("perwindow", "xfloat", "perwindow"), ("perstart", "xfloat", "perstart"), ("recompute", "xfloat", "recompute"),
              ("rowstack", "xfloat", "rowstack"), ("rowstackrt", "xfloat", "rowstackrt"), ("inverse", "u128", "inverse/u128"),
              ("inverse", "bigint", "inverse/bigint"), ("opt", "auto", "opt")]


def sec_scal():
    recs = need(load("scal"), "scal")
    def sel(part, rx, eng, num, exact=None):
        return [r for r in recs if r["part"] == part and r["regex"] == rx and r["engine"] == eng and r["num"] == num
                and (exact is None or int(r["exact"]) == exact)]
    for rx, Q in (("ABCD", "Seq"), ("A(B|C)*D", "Kleene")):
        rt = [r for r in sel("size", rx, "rowstackrt", "xfloat") if steady(r)]
        M(f"scalRtMin{Q}", rate(min(map(thr, rt))), f"scal.json part size {rx}: min rate of rowstackrt over tau")
        M(f"scalRtMax{Q}", rate(max(map(thr, rt))), f"scal.json part size {rx}: max rate of rowstackrt over tau")
        ps = [r for r in sel("size", rx, "perstart", "xfloat") if steady(r)]
        t = max(r["tau"] for r in ps)
        rtt = next(r for r in rt if r["tau"] == t)
        pst = next(r for r in ps if r["tau"] == t)
        M(f"scalPsTau{Q}", pow10(t), f"scal.json part size {rx}: largest tau with a steady perstart record")
        M(f"scalPsSlow{Q}", ratio(thr(rtt) / thr(pst)), f"scal.json part size {rx}: rate(rowstackrt)/rate(perstart) at tau {t}")
    ib = [r for r in sel("size", "A(B|C)*D", "inverse", "bigint") if steady(r)]
    M("scalInvBigMaxKleene", rate(max(map(thr, ib))), "scal.json part size A(B|C)*D: max rate of inverse/bigint")
    M("scalInvBigMinKleene", rate(min(map(thr, ib))), "scal.json part size A(B|C)*D: min rate of inverse/bigint")
    gm = next(r for r in sel("size", "ABCD", "generic", "xfloat") if r["tau"] == 10 ** 6 and valid(r))
    rm = next(r for r in sel("size", "ABCD", "rowstackrt", "xfloat") if r["tau"] == 10 ** 6 and valid(r))
    M("scalGenericMemSeq", f"{gm['peak_bytes'] / 2 ** 20:.0f}", f"scal.json part size ABCD tau 1e6: peak_bytes of generic / 2^20 (truncated {gm.get('truncated')})")
    M("scalRtMemSeq", f"{rm['peak_bytes'] / 2 ** 20:.1f}", f"scal.json part size ABCD tau 1e6: peak_bytes of rowstackrt / 2^20 (truncated {rm.get('truncated')})")
    numbers = {}
    cross_ok, pw_small = True, True
    for rx, Q in (("ABCD", "Seq"), ("A(B|C)*D", "Kleene")):
        pw = {r["k"]: r for r in sel("slide", rx, "perwindow", "xfloat") if valid(r)}
        rt = {r["k"]: r for r in sel("slide", rx, "rowstackrt", "xfloat") if valid(r)}
        ks = sorted(set(pw) | set(rt))
        def ahead(k, fast, slow):
            # fast at least as fast as slow at k; a slow side without a valid record (timeout) counts as behind
            return k in fast and (k not in slow or thr(fast[k]) >= thr(slow[k]))
        cross = None
        for i, k in enumerate(ks):
            if all(ahead(kk, rt, pw) for kk in ks[i:]):
                cross = k
                break
        M(f"scalSlideCross{Q}", sep(cross) if cross else "none", f"scal.json part slide {rx}: smallest k from which rowstackrt >= perwindow at every grid k")
        numbers[f"cross{Q}"] = cross
        cross_ok &= cross is not None and cross > ks[0]
        k2 = thr(pw[2]) / thr(rt[2])
        numbers[f"pwOverRtK2{Q}"] = round(k2, 3)
        pw_small &= k2 > 1
        M(f"scalSlidePwOverRtKTwo{Q}", ratio(k2), f"scal.json part slide {rx}: rate(perwindow)/rate(rowstackrt) at k = 2")
        km = max(ks)
        pre = GEQ if km in pw and not steady(pw[km]) else ""
        M(f"scalSlideRtOverPwKMax{Q}", (pre + ratio(thr(rt[km]) / thr(pw[km]))) if km in pw else "none",
          f"scal.json part slide {rx}: rate(rowstackrt)/rate(perwindow) at k = {km}")
        if rx == "ABCD":
            iv = {r["k"]: r for r in sel("slide", rx, "inverse", "u128") if valid(r)}
            ci = None
            for i, k in enumerate(ks):
                if all(ahead(kk, iv, pw) for kk in ks[i:]):
                    ci = k
                    break
            M("scalSlideCrossInvSeq", sep(ci) if ci else "none", "scal.json part slide ABCD: the same for inverse/u128 against perwindow")
    worst = 0
    for rx in ("ABCD", "A(B|C)*D"):
        by = defaultdict(dict)
        for r in recs:
            if r["part"] == "slide" and r["regex"] == rx and int(r["exact"]) == 0:
                by[r["k"]][r["engine"]] = r
        for k, es in by.items():
            o = es.get("opt")
            f, _ = fastest(es, exclude=("opt",))
            if steady(o) and f is not None:
                worst = max(worst, 100 * (thr(f) / thr(o) - 1))
    M("scalSlideOptRegretMax", pct(worst), "scal.json part slide, exact 0: max of rate(fastest steady plan)/rate(opt) - 1, %")
    G("PwSmallK", pw_small, {k: v for k, v in numbers.items() if k.startswith("pw")}, "per-window faster than RowStack-RT at k = 2 for both queries (scal, slide)")
    G("Cross", cross_ok, {k: v for k, v in numbers.items() if k.startswith("cross")}, "a crossover k inside the grid for both queries (scal, slide)")
    fig_scal(recs)


def fig_scal(recs):
    """main2 Figure 5: text of at least 7 pt (BODY_RC) at the page size of the version before the redraw"""
    size = (502.0741387747, 135.712)
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95))
        used = []
        for i, (part, rx, xkey, series) in enumerate((("size", "ABCD", "tau", SCAL_SIZE), ("size", "A(B|C)*D", "tau", SCAL_SIZE),
                                                      ("slide", "ABCD", "k", SCAL_SLIDE), ("slide", "A(B|C)*D", "k", SCAL_SLIDE))):
            ax = axes[i]
            for eng, num, key in series:
                rs = [r for r in recs if r["part"] == part and r["regex"] == rx and r["engine"] == eng and r["num"] == num
                      and (eng != "opt" or int(r["exact"]) == 0)]
                pts = [(r[xkey], thr(r), steady(r)) for r in rs if valid(r)]
                bad = [r[xkey] for r in rs if not valid(r) and r.get("applicable", True) is not False]
                if not pts and not bad:
                    continue
                draw(ax, key, pts)
                crosses(ax, key, bad)
                if key not in used:
                    used.append(key)
            style_ax(ax)
            if part == "slide":
                band(ax, 0.8, 60)
                ax.set_xlim(0.8, 1.3e5)
                ktick(ax, [1, 10, 100, 1000, 10 ** 4, 10 ** 5])
                ax.set_xlabel("$k$ ($\\tau = 10^5$ events)")
            else:
                ax.set_xlim(70, 1.4e6)
                ktick(ax, [100, 1000, 10 ** 4, 10 ** 5, 10 ** 6])
                ax.set_xlabel(r"window $\tau$ (events)")
            yrate(ax, "events/s" if i == 0 else None)
            sem = "span" if part == "size" else "window"
            ax.set_title(f"({'abcd'[i]}) ${rx.replace('*', '^{*}')}$, {sem}")
        used = [k for k in STY if k in used]
        handles = [proxy(k) for k in used]
        labels = [STY[k][0] for k in used]
        handles.append(Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=3.6))
        labels.append("timeout (cross on axis)")
        handles.append(Line2D([], [], linestyle="none", marker="o", color=MUTED, markerfacecolor="white", markersize=3.2))
        labels.append("hollow: window not filled")
        fig.subplots_adjust(bottom=0.40, wspace=0.30)
        legend_below(fig, handles, labels, ncol=4, columnspacing=1.0)
        fmin = min_font(fig)
        save(fig, "v2_scal", size=size)
    fig_report("L2", "v2_scal", size, fmin, TEXTWIDTH_PT, "")


# ------------------------------------------------------------------------------------------------------------- abl
ABL_ROWS = [("ibm_fiba", "FiBA"), ("ibm_daba", "DABA"), ("ibm_tsl", "TwoStacksLite"), ("generic", "generic two-stacks"),
            ("tselem", "+ near-identity matrices"), ("rowfront", "+ row front"), ("rowstack", "\\rowstack"), ("rowstackrt", "\\rowstackrt")]
ABL_W = ["nasdaq-span", "citibike-24h-1s", "uniform-n8"]


def sec_abl():
    recs = need(load("abl"), "abl")
    R = {(r["workload"], r["engine"], r["num"]): r for r in recs}
    rows = ["\\multicolumn{7}{@{}l}{\\emph{IBM library, lifted matrices}} \\\\"]
    for e, lab in ABL_ROWS:
        cells = []
        for w in ABL_W:
            r = R.get((w, e, "xfloat"))
            cells.append(f"{rate(thr(r))} & {nbytes(r['peak_bytes'])}" if valid(r) else "-- & --")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if e == "ibm_tsl":
            rows.append("\\midrule")
    write_rows("table2_abl", rows)
    sp, mem, rss, chunk, cost = [], [], [], [], []
    for w in ABL_W:
        lib = max((R[(w, e, "xfloat")] for e in ("ibm_fiba", "ibm_daba", "ibm_tsl")), key=thr)
        rt, rs, rf = R[(w, "rowstackrt", "xfloat")], R[(w, "rowstack", "xfloat")], R[(w, "rowfront", "xfloat")]
        sp.append(thr(rt) / thr(lib))
        mem.append(lib["peak_bytes"] / rt["peak_bytes"])
        rss.append((lib["rss_peak"] - lib["rss_stream"]) / (rt["rss_peak"] - rt["rss_stream"]))
        chunk.append(rf["peak_bytes"] / rs["peak_bytes"])
        cost.append(100 * (1 - thr(rt) / thr(rs)))
    src = "abl.json xfloat, over the three workloads"
    M("ablTotalSpeedMin", ratio(min(sp)), f"{src}: min rate(rowstackrt)/rate(fastest ibm_*)")
    M("ablTotalSpeedMax", ratio(max(sp)), f"{src}: max of the same")
    M("ablTotalMemMin", ratio(min(mem)), f"{src}: min peak_bytes(fastest ibm_*)/peak_bytes(rowstackrt)")
    M("ablTotalMemMax", ratio(max(mem)), f"{src}: max of the same")
    M("ablTotalRssMin", ratio(min(rss)), f"{src}: min (rss_peak-rss_stream)(fastest ibm_*)/(...)(rowstackrt)")
    M("ablTotalRssMax", ratio(max(rss)), f"{src}: max of the same")
    u = lambda e, n="xfloat": thr(R[("uniform-n8", e, n)])
    M("ablStepRow", ratio(u("generic") / u("ibm_tsl")), "abl.json uniform-n8: rate(generic)/rate(ibm_tsl)")
    M("ablStepElem", ratio(u("tselem") / u("generic")), "abl.json uniform-n8: rate(tselem)/rate(generic)")
    M("ablStepRowFront", ratio(u("rowfront") / u("tselem")), "abl.json uniform-n8: rate(rowfront)/rate(tselem)")
    M("ablChunkMemMin", ratio(min(chunk)), f"{src}: min peak_bytes(rowfront)/peak_bytes(rowstack)")
    M("ablChunkMemMax", ratio(max(chunk)), f"{src}: max of the same")
    M("ablRtCostPctMin", pct(max(0, min(cost))), f"{src}: min 100(1 - rate(rowstackrt)/rate(rowstack)), clipped at 0")
    M("ablRtCostPctMax", pct(max(cost)), f"{src}: max of the same")
    M("ablNumDoubleOverXf", ratio(u("rowstack", "double") / u("rowstack")), "abl.json uniform-n8: rate(rowstack, double)/rate(rowstack, xfloat)")
    M("ablNumWordOverXf", ratio(u("rowstack", "u64") / u("rowstack")), "abl.json uniform-n8: rate(rowstack, u64)/rate(rowstack, xfloat)")
    M("ablNumBigOverXf", ratio(u("rowstack", "bigint") / u("rowstack")), "abl.json uniform-n8: rate(rowstack, bigint)/rate(rowstack, xfloat)")
    rows = ["\\multicolumn{11}{@{}l}{\\emph{IBM library, lifted matrices}} \\\\"]    # the group row and rule of table2_abl
    keys = sorted({(e, n) for (w, e, n) in R}, key=lambda en: ([x for x, _ in ABL_ROWS].index(en[0]), en[1]))
    for e, n in keys:
        cells = []
        for w in ABL_W:
            r = R.get((w, e, n))
            dag = "$^\\ddagger$" if valid(r) and r.get("truncated") else ""
            cells.append(f"{rate(thr(r))}{dag} & {nbytes(r['peak_bytes'])} & {nbytes(r['rss_peak'] - r['rss_stream'])}" if valid(r) else "-- & -- & --")
        lab = dict(ABL_ROWS)[e]
        rows.append(f"{lab} & {NUMNAME.get(n, n)} & " + " & ".join(cells) + " \\\\")
        if e == "ibm_tsl":
            rows.append("\\midrule")
    TABLES["table2_abl_num"] = 11
    write_rows("table2_abl_num", rows)


# ------------------------------------------------------------------------------------------------------------ real
def real_groups():
    real = need(load("real"), "real")
    realk = need(load("realk"), "realk")
    glob_ = [r for r in real if not r.get("keyed")]
    return group(glob_, ckey), group(realk, ckey), real, realk


def sec_real():
    gg, gk, real, realk = real_groups()
    allg = dict(gg)
    allg.update(gk)
    M("realSettings", sep(len(allg)), f"real.json (keyed false: {len(gg)}) + realk.json ({len(gk)}): distinct (dataset, keyed, mode, regex, tau_s, slide_s)")
    M("realKMax", sep(max(r["k"] for g in allg.values() for r in g.values() if r.get("k"))), "real.json (global) + realk.json: max k")
    fine, finecore, prior_pw_rt, optthr = {}, {}, [], []
    finept, pwrt_at = {}, []     # for fig_real_body only: the finest setting per stream, the setting of each prior ratio
    for d, ds in DS.items():
        rx, keyed = MAIN[ds]
        cs = {c: es for c, es in allg.items() if c[0] == ds and c[1] == keyed and c[2] == "window" and c[3] == rx}
        large = [c for c, es in cs.items() if next(iter(es.values())).get("setting") == "large"]
        # the finest setting at which every plan of prior work that ran filled its first window (an unfilled prior
        # run, left out of the ratio, may be faster than Abax-Opt during the fill: rees46 tau 1 d, s 1 s)
        full = [c for c in large if not any(r.get("unfilled") for e, r in cs[c].items() if e in PRIOR)]
        c = max(full, key=lambda c: (next(iter(cs[c].values()))["k"], c[4]))
        es = cs[c]
        o = es[opt_engine(keyed)]
        bp, bst = fastest(es, PRIOR)
        pre = "" if bst else GEQ
        fine[d] = thr(o) / thr(bp)
        finecore[d] = thr(es["rowstackrt"]) / thr(bp)
        M(f"realFineSpeed{d}", pre + ratio(fine[d]), f"real{'k' if keyed else ''}.json {ds} {rx} tau {c[4]} s {c[5]} (large, largest k): "
          f"rate({opt_engine(keyed)})/rate({bp['engine']}, fastest prior{'' if bst else ', not steady'}); settings with an unfilled prior run skipped")
        finept[ds] = dict(macro=f"realFineSpeed{d}", c=c, k=next(iter(es.values()))["k"], opt=thr(o), prior=thr(bp),
                          prior_engine=bp["engine"], label=pre + ratio(fine[d]))
        for c2 in large:
            if steady(cs[c2].get(opt_engine(keyed))):
                optthr.append(thr(cs[c2][opt_engine(keyed)]))
        for c2, es2 in cs.items():
            if next(iter(es2.values())).get("setting") == "prior" and steady(es2.get("perwindow")) and steady(es2.get("rowstackrt")):
                prior_pw_rt.append(thr(es2["perwindow"]) / thr(es2["rowstackrt"]))
                pwrt_at.append((prior_pw_rt[-1], c2, next(iter(es2.values()))["k"]))
    M("realFineSpeedMin", ratio(min(fine.values())), "min of realFineSpeed<D> over the five datasets")
    M("realFineSpeedMax", ratio(max(fine.values())), "max of realFineSpeed<D>")
    M("realFineCoreSpeedMin", ratio(min(finecore.values())), "the same with rowstackrt in place of Abax-Opt: min")
    M("realFineCoreSpeedMax", ratio(max(finecore.values())), "the same with rowstackrt in place of Abax-Opt: max")
    M("realPriorPwOverCoreMin", ratio(min(prior_pw_rt)), "real.json/realk.json main queries, prior settings: min rate(perwindow)/rate(rowstackrt)")
    M("realPriorPwOverCoreMax", ratio(max(prior_pw_rt)), "the same: max")
    M("realOptThrMin", rate(min(optthr)), "real.json/realk.json main queries, large settings: min rate of Abax-Opt (opt or optk)")
    M("realOptThrMax", rate(max(optthr)), "the same: max")
    G("RealFine", min(fine.values()) >= 1.1, {"realFineSpeed": {d: round(v, 3) for d, v in fine.items()}}, "realFineSpeedMin >= 1.1")
    # global selector regret on every global window configuration
    worst = (0, None)
    for c, es in gg.items():
        if c[2] != "window":
            continue
        o = es.get("opt")
        f, _ = fastest(es, exclude=("opt",))
        if steady(o) and f is not None:
            reg = 100 * (thr(f) / thr(o) - 1)
            if reg > worst[0]:
                worst = (reg, c)
    M("realGlobalOptRegretMax", pct(worst[0]), f"real.json keyed false, window: max rate(fastest steady plan)/rate(opt) - 1, %; at {worst[1]}")
    # keyed (D1: realk)
    filled = {c: es for c, es in gk.items() if not any(r.get("unfilled") for r in es.values())}
    unfilled = [c for c in gk if c not in filled]
    ratios = {}
    for c, es in filled.items():
        o = es[ABAX_OPT_KEYED]
        f, _ = fastest(es, CAND)
        ratios[c] = (thr(o) / thr(f), f["engine"], o.get("chosen"))
    rv = sorted(v[0] for v in ratios.values())
    nf = len(rv)
    M("realKeyedSettings", sep(len(gk)), "realk.json: keyed settings (dataset, regex, tau_s, slide_s)")
    M("realKeyedFilled", sep(nf), "realk.json: settings without an unfilled record (regret statistics use these)")
    M("realKeyedUnfilled", sep(len(unfilled)), "realk.json: settings with an unfilled record, left out of regret statistics")
    M("realKeyedUnfilledSetting", "; ".join(setting_text(c[0], c[3], c[4], c[5]) for c in unfilled) or "none",
      "realk.json: the settings left out (" + "; ".join(f"{c} unfilled: " + ",".join(e for e, r in gk[c].items() if r.get('unfilled')) for c in unfilled) + ")")
    M("realKeyedOptMedian", f"{statistics.median(rv):.3f}", f"realk.json, {nf} filled settings: median rate({ABAX_OPT_KEYED})/rate(fastest steady candidate plan: pw, ps, rc, rs, rt)")
    M("realKeyedOptMin", down(min(rv), 3), "realk.json, filled settings: min of the same ratio")
    w5, w10 = sum(1 for x in rv if x >= 0.95), sum(1 for x in rv if x >= 0.90)
    M("realKeyedOptWithinFive", sep(w5), "realk.json: filled settings where optk reaches >= 0.95 of the fastest plan's rate")
    M("realKeyedOptWithinTen", sep(w10), "realk.json: filled settings where optk reaches >= 0.90 of the fastest plan's rate")
    M("realKeyedOptWithinFivePct", pct(100 * w5 / nf), "realk.json: the same as % of the filled settings (>= 0.95)")
    M("realKeyedOptWithinTenPct", pct(100 * w10 / nf), "realk.json: the same as % of the filled settings (>= 0.90)")
    pri = {c: v for c, v in ratios.items() if next(iter(gk[c].values())).get("setting") == "prior"}
    wc = min(pri, key=lambda c: pri[c][0])
    wr, wplan, wch = pri[wc]
    near = 100 * (1 / wr - 1)
    allpl = max(thr(fastest(gk[c], exclude=(ABAX_OPT_KEYED,))[0]) / thr(gk[c][ABAX_OPT_KEYED]) for c in pri)
    assert abs(allpl - 1 / wr) < 1e-12, "the per-key rule (compact) is the fastest plan of a prior setting: KeyedNear must use it"
    M("realKeyedNearPct", pct(near), "realk.json, filled prior settings: max rate(fastest steady plan)/rate(optk) - 1, % (guard KeyedNear; the same with compact included)")
    M("realKeyedWorstPriorSetting", setting_text(wc[0], wc[3], wc[4], wc[5]), f"realk.json: argmax of the same, {wc}")
    M("realKeyedWorstPriorRatio", ratio(1 / wr), f"realk.json: rate({wplan})/rate(optk) there")
    M("realKeyedWorstPriorPlan", TEXNAME[wplan], f"realk.json: fastest plan there = {wplan}")
    M("realKeyedWorstPriorChosen", TEXNAME[(wch or '?/').split('/')[0]], f"realk.json: plan optk chose there = {wch}")
    G("KeyedNear", near <= 25, {"realKeyedNearPct": round(near, 2), "worst": list(wc), "fastest": wplan, "chosen": wch},
      "realk, filled prior settings: rate(fastest steady plan)/rate(optk) - 1 <= 25%")
    pwo = [thr(es["perwindow"]) / thr(es[ABAX_OPT_KEYED]) for c, es in gk.items()
           if next(iter(es.values())).get("setting") == "prior" and steady(es.get("perwindow")) and steady(es.get(ABAX_OPT_KEYED))]
    M("realKeyedPwOverOptPriorMax", ratio(max(pwo)), "realk.json, prior settings (all keyed queries): max rate(perwindow)/rate(optk)")
    cost, costc = [], None
    for c, es in gk.items():
        if next(iter(es.values())).get("setting") == "large" and steady(es.get(ABAX_OPT_KEYED)) and steady(es.get("rowstackrt")):
            x = 100 * (1 - thr(es[ABAX_OPT_KEYED]) / thr(es["rowstackrt"]))
            if costc is None or x > max(cost):
                costc = c
            cost.append(x)
    M("realKeyedOptCostPct", pct(max(0, max(cost))), f"realk.json, large settings: max 100(1 - rate(optk)/rate(rowstackrt)), clipped at 0; at {costc}")
    G("KeyedCore", max(cost) <= 25, {"realKeyedOptCostPct": round(max(cost), 3), "at": list(costc)}, "realKeyedOptCostPct <= 25")
    for eng, nm in ((ABAX_OPT_KEYED, "realKeyedOptMemGainMax"), ("compact", "realKeyedCompactMemGainMax")):
        g_ = [es["rowstackrt"]["peak_bytes"] / es[eng]["peak_bytes"] for es in gk.values()
              if valid(es.get("rowstackrt")) and valid(es.get(eng)) and es["rowstackrt"].get("truncated") is False
              and es[eng].get("truncated") is False]
        M(nm, ratio(max(g_)), f"realk.json, both untruncated ({len(g_)} settings): max peak_bytes(rowstackrt)/peak_bytes({eng})")
    ok = lambda r: valid(r) and r.get("truncated") is False
    kk_ = need(load("keysk"), "keysk")
    KK = {(r["k"], r["K"], r["engine"]): r for r in kk_}
    gm = [es[ABAX_OPT_KEYED]["peak_bytes"] / es["compact"]["peak_bytes"] for es in gk.values() if ok(es.get(ABAX_OPT_KEYED)) and ok(es.get("compact"))]
    gm += [KK[(k_, x, ABAX_OPT_KEYED)]["peak_bytes"] / KK[(k_, x, "compact")]["peak_bytes"] for (k_, x, e) in KK
           if e == "compact" and ok(KK[(k_, x, e)]) and ok(KK.get((k_, x, ABAX_OPT_KEYED)))]
    M("realKeyedOptOverCompactMemMax", ratio(max(gm)), f"realk.json + keysk.json, both untruncated ({len(gm)} settings): max peak_bytes(optk)/peak_bytes(compact), i.e. against the selected plan")
    ov = [r["overhead_s"] for f_ in ("realk", "freshk", "keysk", "cores") for r in (load(f_) or [])
          if r.get("engine") == ABAX_OPT_KEYED and r.get("overhead_s") is not None]
    M("realKeyedSelOverheadMax", up(max(ov), 1), f"realk/freshk/keysk/cores.json: max overhead_s of optk (per-key statistics, state probe, selection), s; real streams only: {max(r['overhead_s'] for r in realk if r['engine'] == ABAX_OPT_KEYED):.2f}")
    his = sorted({es["compact"]["hi"] for es in gk.values() if valid(es.get("compact")) and next(iter(es.values())).get("setting") == "large"})
    M("realKeyedMstar", sep(his[0]) if len(his) == 1 else f"{sep(his[0])}--{sep(his[-1])}",
      "realk.json, large settings: hi of the compact records (promotion threshold of the per-key rule)")
    M("realPwNoMem", sep(sum(1 for r in realk if r["engine"] == "perwindow" and r.get("applicable") is False)),
      "realk.json: keyed perwindow records with applicable false (memory guard)")
    rpe = [(r["windows"] / r["processed"], r["windows"] / r["seconds"]) for r in [x for x in real if not x.get("keyed")] + list(realk)
           if r["engine"] == "rowstackrt" and valid(r) and r.get("processed")]
    M("realResultsPerEventMax", ratio(max(x for x, _ in rpe)), "real.json (global) + realk.json rowstackrt: max windows/processed")
    M("realResultsPerSecMax", rate(max(y for _, y in rpe)), "real.json (global) + realk.json rowstackrt: max windows/seconds")
    for tau, nm in ((3600, "Hour"), (86400, "Day")):
        es = next(es for c, es in gg.items() if c[:5] == ("citibike", False, "span", "E(H|K)*E", tau))
        pre = "" if steady(es["perstart"]) else GEQ
        M(f"realSpanSpeedPs{nm}", pre + ratio(thr(es["opt"]) / thr(es["perstart"])), f"real.json citibike span E(H|K)*E tau {tau}: rate(opt)/rate(perstart)")
    fig_real(allg)
    table_real_full(gg, gk)
    table_settings(allg)
    fig_real_body(allg, finept, pwrt_at)


def tau_marker(ds, tau):
    """marker of window tau on stream ds, the same in fig_real and fig_real_body (language pass D-GENX): a window drawn
    in fig_real_body keeps its marker there (circle: the window of the prior settings, square: that of the finest-slides
    comparison); every other window of the stream is a triangle"""
    body = REAL_BODY_TAUS[ds]
    return BODY_MK[body.index(tau)] if tau in body else "^"


def fig_real(allg):
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.05), sharey=True)
    used = []
    for i, ds in enumerate(["citibike", "gcluster", "rees46", "debs2022", "bpi2017"]):
        ax = axes[i]
        rx, keyed = MAIN[ds]
        cs = {c: es for c, es in allg.items() if c[0] == ds and c[1] == keyed and c[2] == "window" and c[3] == rx}
        taus = sorted({c[4] for c in cs})
        assert len({tau_marker(ds, t) for t in taus}) == len(taus), (ds, taus)    # one marker per window in a panel
        series = ["perwindow", "perstart", "recompute", "rowstackrt", opt_engine(keyed)] + (["rowstack"] if ds == "citibike" else [])
        for e in series:
            for j, tau in enumerate(taus):
                rs = [es[e] for c, es in cs.items() if c[4] == tau and e in es]
                pts = [(r["k"], thr(r), steady(r)) for r in rs if valid(r)]
                draw(ax, e, pts, marker=tau_marker(ds, tau) if e not in ("opt", "optk") else "*",
                     ms=(STY[e][5] if e in ("opt", "optk") else 3.0))
                crosses(ax, e, [r["k"] for r in rs if not valid(r)])
            k = "opt" if e in ("opt", "optk") else e
            if k not in used:
                used.append(k)
        style_ax(ax)
        lo = min(c[4] / c[5] for c in cs) * 0.7
        hi = max(next(iter(es.values()))["k"] for es in cs.values()) * 1.5
        ax.set_xlim(lo, hi)
        band(ax, lo, 60)
        ktick(ax)
        ax.set_xlabel("$k$")
        yrate(ax, "events/s" if i == 0 else None)
        short = {"citibike": "Citi Bike", "gcluster": "Google", "rees46": "REES46", "debs2022": "DEBS", "bpi2017": "BPI"}[ds]
        ax.set_title(f"({'abcde'[i]}) {short} ${rx.replace('*', '^{*}').replace('+', '^{+}')}$", fontsize=6.8)
        th = [Line2D([], [], linestyle="none", marker=tau_marker(ds, t), color=MUTED, markersize=3.0, markerfacecolor=MUTED)
              for t in taus]
        ax.legend(th, [r"$\tau$ = " + dur(t, tex=False) for t in taus], loc="lower left", fontsize=5.8, handletextpad=0.1,
                  borderaxespad=0.1, labelspacing=0.15, handlelength=1.0)
    handles = [proxy(k, marker=None) if k not in ("opt", "optk") else proxy(k) for k in used]
    labels = [STY[k][0] for k in used]
    handles += [Patch(color=BAND, lw=0), Line2D([], [], marker="o", linestyle="none", color=MUTED, markerfacecolor="white", markersize=3.0)]
    handles.append(Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=3.6))
    labels += ["$k \\leq 60$ (settings of prior work)", "hollow: window not filled", "cross: not run (memory guard)"]
    fig.subplots_adjust(bottom=0.30, wspace=0.08)
    legend_below(fig, handles, labels, ncol=5, columnspacing=0.9)
    save(fig, "v2_real")


# fig_real_body (restructure blueprint, Section 9, F1): per stream the window of the prior settings, then the window of
# the finest-slides comparison (REES46: one window, both); the marker shape is the position in this tuple (tau_marker:
# fig_real draws these windows with the same markers)
REAL_BODY_TAUS = {"citibike": (3600, 86400), "gcluster": (3600, 21600), "rees46": (3600,), "debs2022": (300, 3600),
                  "bpi2017": (604800, 2592000)}
BODY_MK = ["o", "s"]


def fig_real_body(allg, finept, pwrt_at):
    """Figure 3 of the body (fig:real): five streams, two windows each, told apart by marker shape.  Series: per-window,
    per-start, RowStack-RT, Abax-Opt; recompute (thin) and RowStack (thin, dashed) only in panels where Abax-Opt runs them
    at a drawn setting.  At the finest slide of each panel the factor rate(Abax-Opt)/rate(fastest prior plan), printed
    as \\realFineSpeed<D>.  Reads only; prints the checks (a)-(f) of F1."""
    names = ["citibike", "gcluster", "rees46", "debs2022", "bpi2017"]
    short = {"citibike": "Citi Bike", "gcluster": "Google", "rees46": "REES46", "debs2022": "DEBS", "bpi2017": "BPI"}
    pwk, nlines, runs_, series_, labels_, hollow, xs_cross = {}, {}, {}, {}, {}, 0, 0
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.05), sharey=True)
        for i, ds in enumerate(names):
            ax = axes[i]
            rx, keyed = MAIN[ds]
            oe = opt_engine(keyed)
            taus = REAL_BODY_TAUS[ds]
            cs = {c: es for c, es in allg.items() if c[0] == ds and c[1] == keyed and c[2] == "window" and c[3] == rx and c[4] in taus}
            runs = {(es[oe].get("chosen") or "").split("/")[0] for es in cs.values() if valid(es.get(oe))}
            series = ["perwindow", "perstart"] + [e for e in ("recompute", "rowstack") if e in runs] + ["rowstackrt", oe]
            runs_[ds], series_[ds], nlines[ds] = runs, series, 0
            for e in series:
                for j, tau in enumerate(taus):
                    rs = [es[e] for c, es in cs.items() if c[4] == tau and e in es]
                    pts = sorted((r["k"], thr(r), steady(r)) for r in rs if valid(r))
                    hollow += sum(1 for p in pts if not p[2])
                    run = 0
                    for p in pts + [(None, None, False)]:   # polylines as draw() joins them: runs of steady points
                        if p[2]:
                            run += 1
                            continue
                        nlines[ds] += run > 1
                        run = 0
                    star = e in ("opt", "optk")
                    draw(ax, e, pts, marker="*" if star else tau_marker(ds, tau), ms=STY[e][5] if star else 3.2,
                         lw=0.8 if e == "recompute" else None, zorder=5 if star else 3)
                    xc = [r["k"] for r in rs if not valid(r)]
                    xs_cross += len(xc)
                    crosses(ax, e, xc)
                    if e == "perwindow":
                        pwk.setdefault(ds, []).extend((tau, k, y, s) for k, y, s in pts if k <= 60)
            style_ax(ax)
            fp = finept[ds]
            assert fp["c"][4] in taus and fp["c"] in cs, (ds, fp["c"])
            kmax = max(next(iter(es.values()))["k"] for es in cs.values())
            lo, hi = min(next(iter(es.values()))["k"] for es in cs.values()) * 0.6, kmax * 40
            ax.set_xlim(lo, hi)
            band(ax, lo, 60)
            # the factor at the finest slide: a dimension line from the fastest prior plan to Abax-Opt, the factor beside it
            xb = fp["k"] * 1.9
            ax.annotate("", xy=(xb, fp["opt"]), xytext=(xb, fp["prior"]), zorder=7,
                        arrowprops=dict(arrowstyle="|-|,widthA=0.22,widthB=0.22", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
            lab = fp["label"].replace("{,}", ",").replace(GEQ, "$\\geq$")
            labels_[ds] = lab
            ax.text(xb * 1.3, math.sqrt(fp["opt"] * fp["prior"]), lab + "×", ha="left", va="center", fontsize=7.5,
                    color=INK, zorder=7)
            dec = [10 ** e for e in range(0, 8) if lo <= 10 ** e <= hi]     # a tick per decade, labels at 10, 10^3, 10^5
            ax.set_xticks(dec)
            ax.set_xticklabels([_tick(t) if round(math.log10(t)) % 2 else "" for t in dec])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("$k$")
            yrate(ax, "events/s" if i == 0 else None)
            ax.set_title(f"({'abcde'[i]}) {short[ds]} ${rx.replace('*', '^{*}').replace('+', '^{+}')}$")
            th = [Line2D([], [], linestyle="none", marker=tau_marker(ds, t), color=MUTED, markersize=3.2, markerfacecolor=MUTED)
                  for t in taus]
            ax.legend(th, [r"$\tau$ = " + dur(t, tex=False) for t in taus], loc="lower left", handletextpad=0.1,
                      borderaxespad=0.15, labelspacing=0.15, handlelength=1.0, borderpad=0.2)
        ax.set_ylim(2.5e3, 9e8)
        keys = [k for k in ("perwindow", "perstart", "recompute", "rowstack", "rowstackrt") if any(k in s for s in series_.values())]
        handles = [proxy(k, marker=None, linewidth=0.8 if k == "recompute" else STY[k][4]) for k in keys] + [proxy("opt")]
        labels = [STY[k][0] for k in keys] + [STY["opt"][0]]
        handles.append(Patch(color=BAND, lw=0))
        labels.append("$k \\leq 60$ (settings of prior work)")
        if hollow:
            handles.append(Line2D([], [], marker="o", linestyle="none", color=MUTED, markerfacecolor="white", markersize=3.2))
            labels.append("hollow: window not filled")
        if xs_cross:
            handles.append(Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=3.6))
            labels.append("cross: not run (memory guard)")
        fig.subplots_adjust(bottom=0.33, wspace=0.08)
        legend_below(fig, handles, labels, ncol=(len(handles) + 1) // 2, columnspacing=1.2)
        fmin = min_font(fig)
        save(fig, "v2_real_body", size=pdf_size(os.path.join(FIG, "v2_real.pdf")))
    w, h = pdf_size(os.path.join(FIG, "v2_real_body.pdf"))
    print(f"[F1] figs/v2_real_body.pdf {w:.3f} x {h:.3f} pt ({w / 72:.3f} x {h / 72:.3f} in); v2_real.pdf "
          + " x ".join(f"{v:.3f}" for v in pdf_size(os.path.join(FIG, "v2_real.pdf"))) + " pt")
    for ds in names:
        print(f"[F1] (a) {ds}: per-window points at k <= 60: " + ", ".join(f"tau {dur(t, False)} k {k} {rate(y)}{'' if s else ' (hollow)'}" for t, k, y, s in sorted(pwk.get(ds, []))))
    for tag, v in (("Min", min(pwrt_at)), ("Max", max(pwrt_at))):
        c, k = v[1], v[2]
        print(f"[F1] (b) realPriorPwOverCore{tag} = {VAL['realPriorPwOverCore' + tag][0]} (ratio {v[0]:.4f}): {c[0]} tau {dur(c[4], False)} k {k}; "
              f"drawn: {c[4] in REAL_BODY_TAUS[c[0]]}")
    for ds in names:
        m = finept[ds]["macro"]
        print(f"[F1] (c) {ds}: label '{labels_[ds]}x' at tau {dur(finept[ds]['c'][4], False)} k {finept[ds]['k']} "
              f"(Abax-Opt {rate(finept[ds]['opt'])} / {finept[ds]['prior_engine']} {rate(finept[ds]['prior'])}); \\{m} = {VAL[m][0]}; "
              f"equal: {labels_[ds] == VAL[m][0].replace('{,}', ',').replace(GEQ, '$\\geq$')}")
    for ds in names:
        print(f"[F1] (d) {ds}: {nlines[ds]} lines ({len(series_[ds])} series x {len(REAL_BODY_TAUS[ds])} windows); series {series_[ds]}")
    print(f"[F1] (e) smallest font: {fmin[0]} pt in the figure ('{fmin[1]}'), {fmin[0] * TEXTWIDTH_PT / w:.2f} pt at \\textwidth; "
          f"hollow points drawn: {hollow}, crosses drawn: {xs_cross}")
    for ds in names:
        miss = sorted(runs_[ds] - set(series_[ds]))
        print(f"[F1] (f) {ds}: Abax-Opt runs {sorted(runs_[ds])} at the drawn settings; not drawn: {miss or 'none'}")


def table_real_full(gg, gk):
    rows = []
    allc = sorted(list(gg.items()) + list(gk.items()), key=lambda ce: (list(DSNAME).index(ce[0][0]), ce[0][1], ce[0][2], ce[0][3], ce[0][4], -(ce[0][5] or 0)))
    def cell(es, e):
        r = es.get(e)
        if r is None:
            return ""
        if not valid(r):
            return "n.r." if r.get("applicable") is False else "t/o"
        return rate(thr(r)) + ("$^\\circ$" if not steady(r) else "")
    for c, es in allc:
        ds, keyed, mode, rx, tau, sl = c
        any_ = next(iter(es.values()))
        o = es.get(opt_engine(keyed))
        rt = es.get("rowstackrt")
        # largest count of the setting: runs over the whole stream agree; a run stopped by the budget saw only a prefix,
        # so without a whole-stream run the largest prefix count is printed as a lower bound
        full = [r["max_log2"] for r in es.values() if r.get("max_log2") and valid(r) and r.get("truncated") is False]
        part = [r["max_log2"] for r in es.values() if r.get("max_log2")]
        assert not full or max(full) - min(full) < 0.5, (c, full)
        if part and not full and mode == "window" and sl:
            # the windows at slide sl include those at every multiple of sl (same window): their counts are lower bounds too
            part += [r["max_log2"] for c2, es2 in allc if c2[:5] == c[:5] and c2[5] and c2[5] >= sl
                     and abs(c2[5] / sl - round(c2[5] / sl)) < 1e-9 for r in es2.values() if r.get("max_log2")]
        ml = max(full or part) if part else None
        mlpre = GEQ if part and not full else ""
        ch = (o.get("chosen") or "").split("/")[0] if o else ""
        rpe = sci(rt['windows'] / rt['processed']) if valid(rt) and rt.get("processed") else ""
        pwb = nbytes(es["perwindow"]["peak_bytes"]) if valid(es.get("perwindow")) else ""
        ob = nbytes(o["peak_bytes"]) if valid(o) else ""
        D = lambda x: x or "--"
        rows.append(f"{DSNAME[ds]}{' (key)' if keyed else ''} & {tex_regex(rx)}{' span' if mode == 'span' else ''} & {dur(tau)} & "
                    f"{dur(sl) if sl else '--'} & {sep(any_['k']) if any_.get('k') else '--'} & "
                    f"{(mlpre + '$2^{' + sep(ml) + '}$') if ml else '--'} & {D(cell(es, 'perwindow'))} & {D(cell(es, 'perstart'))} & "
                    f"{D(cell(es, 'recompute') or cell(es, 'perevent'))} & {D(cell(es, 'rowstack'))} & {D(cell(es, 'rowstackrt'))} & "
                    f"{D(cell(es, opt_engine(keyed)))} & {TEXNAME.get(ch, ch) if ch else '--'} & {D(rpe)} & {D(pwb)} & {D(ob)} \\\\")
    write_rows("table2_real_full", [x for x in rows if "(key)" not in x.split("&")[0]])
    write_rows("table2_real_full_key", [x for x in rows if "(key)" in x.split("&")[0]])


def table_settings(allg):
    rows = []
    for ds in DSNAME:
        out = {"prior": [], "large": []}
        for c, es in sorted(allg.items(), key=lambda ce: (ce[0][4], -(ce[0][5] or 0))):
            if c[0] != ds or c[3] != MAIN[ds][0] or c[2] != "window":
                continue
            r = next(iter(es.values()))
            star = "$^{*}$" if abs(c[4] / c[5] - round(c[4] / c[5])) < 1e-6 and r["k"] != round(c[4] / c[5]) else ""
            item = f"{dur(c[4])}/{dur(c[5])} ({sep(r['k'])}){star}"
            if item not in out[r["setting"]]:
                out[r["setting"]].append(item)
        rows.append(f"{DSNAME[ds]} & {', '.join(out['prior'])} & {', '.join(out['large'])} \\\\")
    write_rows("table2_settings", rows)


# ----------------------------------------------------------------------------------------------------------- fresh
def fresh_ladders():
    fr = need(load("fresh"), "fresh")
    frk = need(load("freshk"), "freshk")
    lad = {}
    for ds, keyed, rx, tau in FRESH:
        src = frk if keyed else fr
        rs = [r for r in src if r["dataset"] == ds and bool(r.get("keyed")) == keyed and r["regex"] == rx and r["tau_s"] == tau]
        lad[(ds, keyed, rx, tau)] = group(rs, lambda r: slide_key(r["slide_s"]))
    return lad


def knee(lad, e):
    sl = sorted(lad, reverse=True)
    coarse = lad[sl[0]].get(e)
    if not valid(coarse):
        return None
    ok = [s for s in sl if steady(lad[s].get(e)) and thr(lad[s][e]) >= thr(coarse) / 10]
    return min(ok) if ok else None


def sec_oos():
    """Out-of-sample check of the partitioned selector (experiments/v2/run_oos.py -> results/v2/oosk.json): optk's
    choice (choose_only) with its per-key statistics read from part of the stream (variants: full = the default
    prefix rule again, first_half = no event of the second half, middle = the same rule started at the middle),
    scored against the measured rates of the plans in realk.json (filled settings, as realKeyedOpt*)."""
    _, gk, _, realk = real_groups()
    oos = need(load("oosk"), "oosk")
    go = group(oos, lambda r: (r["dataset"], True, "window", r["regex"], r["tau_s"], slide_key(r["slide_s"])), lambda r: r["variant"])
    filled = {c: es for c, es in gk.items() if not any(r.get("unfilled") for r in es.values())}
    var = ("full", "first_half", "middle")
    rat, same, loss_gap, bpi = {v: [] for v in var}, {v: 0 for v in var}, [], [0, 0]
    for c, es in filled.items():
        f, _ = fastest(es, CAND)
        orig = es[ABAX_OPT_KEYED]["chosen"].split("/")[0]
        vs = go.get(c, {})
        if set(vs) != set(var):
            raise LookupError(f"oosk.json: variants {sorted(vs)} for {c}")
        for v in var:
            ch = vs[v]["chosen"].split("/")[0]
            rat[v].append(thr(es[ch]) / thr(f))
            if ch == orig:
                same[v] += 1
            elif thr(es[ch]) < thr(es[orig]):  # a change that loses: gap of the model between the two plans, same statistics
                p = vs[v]["predictions"]
                loss_gap.append(100 * (p[orig + "/xfloat"] / p[ch + "/xfloat"] - 1))
        if c[0] == "bpi2017":
            bpi[0] += 1
            bpi[1] += vs["first_half"]["chosen"].split("/")[0] == orig
    n = len(filled)
    M("oosSettings", sep(n), "oosk.json + realk.json: filled realk settings with all three variants")
    for v, nm in (("full", "Rerun"), ("first_half", "Half"), ("middle", "Mid")):
        M(f"oos{nm}Same", sep(same[v]), f"oosk.json variant {v}: settings where optk's choice equals the choice of its realk record")
        M(f"oos{nm}WithinFive", sep(sum(x >= 0.95 for x in rat[v])), f"oosk.json variant {v}: settings where the chosen plan's measured rate (realk) is >= 0.95 of the fastest candidate's")
    M("oosMedianMin", f"{min(statistics.median(rat[v]) for v in var):.2f}", "oosk.json: smallest over the three variants of the median rate(chosen plan)/rate(fastest candidate), realk rates; "
      + ", ".join(f"{v} {statistics.median(rat[v]):.4f}" for v in var))
    M("oosMin", f"{min(min(rat[v]) for v in var):.2f}", "oosk.json: smallest over the variants of the min of the same ratio; " + ", ".join(f"{v} {min(rat[v]):.3f}" for v in var))
    M("oosLossTieMaxPct", pct_up(max(loss_gap) if loss_gap else 0), f"oosk.json: changed choices that lower the rate ({len(loss_gap)}): max predicted-cost gap between the old and the new plan, %; "
      + ", ".join(f"{g:.2f}" for g in loss_gap))
    M("oosBpiSettings", sep(bpi[0]), "realk.json: filled BPI 2017 settings (the default prefix reads the whole stream there)")
    M("oosBpiHalfSame", sep(bpi[1]), "oosk.json variant first_half: BPI 2017 settings with an unchanged choice")
    share = [100 * es[ABAX_OPT_KEYED]["kstats"]["scanned"] / es[ABAX_OPT_KEYED]["events"] for c, es in filled.items() if c[0] != "bpi2017"]
    M("realKeyedPrefixShareMin", pct(min(share)), "realk.json optk records, filled, BPI 2017 excluded: min share of the stream read for the statistics, %")
    M("realKeyedPrefixShareMax", pct(max(share)), "the same: max, %")


def sec_fresh():
    lad = fresh_ladders()
    cb = lad[("citibike", False, "E(H|K)*E", 86400)]
    j = json.load(open(os.path.join(DATA, "citibike_2023_07.json")))
    ia = j["span"] / 1000 / sum(j["type_counts"][t] for t in "EHK")
    M("freshCbInterArrival", f"{ia:.1f}", "data/v2/citibike_2023_07.json: span/1000 / (E+H+K), s")
    r = lambda s, e: cb[s][e]
    M("freshCbDayPwCoarse", rate(thr(r(43200, "perwindow"))), "fresh.json citibike 24 h: rate(perwindow) at s = 43200")
    M("freshCbDayPwSec", rate(thr(r(1, "perwindow"))), "fresh.json citibike 24 h: rate(perwindow) at s = 1")
    pre = "" if steady(r(1, "perwindow")) else GEQ
    M("freshCbDayPwDrop", pre + ratio(thr(r(43200, "perwindow")) / thr(r(1, "perwindow"))), "fresh.json citibike 24 h: rate(perwindow, 43200)/rate(perwindow, 1)")
    M("freshCbDayCoreCoarse", rate(thr(r(43200, "rowstackrt"))), "fresh.json citibike 24 h: rate(rowstackrt) at s = 43200")
    M("freshCbDayCoreSec", rate(thr(r(1, "rowstackrt"))), "fresh.json citibike 24 h: rate(rowstackrt) at s = 1")
    def flat(e):
        v = [thr(cb[s][e]) for s in cb if s is not None and 1 <= s <= 43200 and steady(cb[s].get(e))]
        return max(v) / min(v)
    cf, of = flat("rowstackrt"), flat("opt")
    M("freshCbDayCoreFlat", ratio(cf), "fresh.json citibike 24 h: max/min rate of rowstackrt over slides in [1, 43200]")
    M("freshCbDayOptFlat", ratio(of), "fresh.json citibike 24 h: max/min rate of opt over slides in [1, 43200]")
    bp, bst = fastest(cb[1], PRIOR)
    M("freshCbDayFineSpeed", ("" if bst else GEQ) + ratio(thr(r(1, "opt")) / thr(bp)), f"fresh.json citibike 24 h, s = 1: rate(opt)/rate({bp['engine']}, fastest prior)")
    cross = max(s for s in cb if valid(cb[s].get("rowstackrt")) and valid(cb[s].get("perwindow")) and thr(cb[s]["rowstackrt"]) >= thr(cb[s]["perwindow"]))
    M("freshCbDayCross", dur(cross), "fresh.json citibike 24 h: largest slide at which rowstackrt >= perwindow")
    kp, kc = knee(cb, "perwindow"), knee(cb, "rowstackrt")
    M("freshKneePw", dur(kp), "fresh.json citibike 24 h: smallest slide where perwindow is steady with >= 1/10 of its rate at the coarsest slide")
    M("freshKneeCore", dur(kc), "fresh.json citibike 24 h: the same for rowstackrt")
    kr = {}
    for k, L in lad.items():
        a, b = knee(L, "perwindow"), knee(L, "rowstackrt")
        if a and b:
            kr[k] = a / b
    M("freshKneeRatioMin", ratio(min(kr.values())), f"fresh.json + freshk.json, five ladders: min knee(perwindow)/knee(rowstackrt); {[(k[0], k[3], round(v, 3)) for k, v in kr.items()]}")
    M("freshKneeRatioMax", ratio(max(kr.values())), "the same: max")
    G("Flat", cf <= 3, {"freshCbDayCoreFlat": round(cf, 3), "freshCbDayOptFlat": round(of, 3)}, "freshCbDayCoreFlat <= 3")
    rv = []
    for k, L in lad.items():
        if not k[1]:
            continue
        for s, es in L.items():
            if any(x.get("unfilled") for x in es.values()) or not valid(es.get(ABAX_OPT_KEYED)):
                continue
            f, _ = fastest(es, CAND)
            rv.append(thr(es[ABAX_OPT_KEYED]) / thr(f))
    M("freshKeyedSettings", sep(len(rv)), "freshk.json: settings without an unfilled record (15 settings, one with an unfilled recompute record left out)")
    M("freshKeyedOptMedian", f"{statistics.median(rv):.3f}", "freshk.json: median rate(optk)/rate(fastest steady candidate plan)")
    M("freshKeyedOptMin", f"{min(rv):.2f}", "freshk.json: min of the same")
    fig_teaser(cb, ia)
    fig_fresh_all(lad, ia)


SLIDE_TICKS = [(43200, "12 h"), (3600, "1 h"), (60, "1 min"), (1, "1 s"), (0.01, "10 ms")]


def fresh_panel(ax, L, tau, keyed, ia=None, series=None, kaxis=True, sticks=None, kticks=(2, 10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7),
                ksize=6.0):
    sticks = sticks or SLIDE_TICKS
    series = series or (["perwindow", "perstart", "recompute", "rowstackrt", opt_engine(keyed)])
    for e in series:
        pts = [(s, thr(es[e]), steady(es[e])) for s, es in L.items() if valid(es.get(e))]
        if e in ("opt", "optk"):
            xs = sorted(pts)
            ax.plot([p[0] for p in xs], [p[1] for p in xs], color=BLACK, lw=1.7, zorder=5)
            for s, y, st in xs:
                ch = (L[s][e].get("chosen") or "").split("/")[0]
                fc = BLACK if ch in NEW else ORANGE
                ax.plot([s], [y], marker="*", color=BLACK, markersize=5.6, markeredgewidth=0.5,
                        markerfacecolor=fc if st else "white", linestyle="none", zorder=6)
        else:
            draw(ax, e, pts, zorder=6.5 if e == "rowstackrt" else 3)
        crosses(ax, e, [s for s, es in L.items() if e in es and not valid(es[e])])
    style_ax(ax)
    sl = [s for s in L if s is not None]
    ax.set_xlim(max(sl) * 1.6, min(sl) / 1.6)
    band(ax, tau / 60, max(sl) * 1.6)
    if ia:
        ax.axvline(ia, color=MUTED, lw=0.7, ls=(0, (1, 1.2)), zorder=2)
    ax.set_xticks([t for t, _ in sticks if min(sl) / 1.6 <= t <= max(sl) * 1.6])
    ax.set_xticklabels([l for t, l in sticks if min(sl) / 1.6 <= t <= max(sl) * 1.6])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if kaxis:
        top = ax.secondary_xaxis("top", functions=(lambda s: tau / s, lambda k: tau / k))
        kt = [k for k in kticks if min(sl) / 1.6 <= tau / k <= max(sl) * 1.6]
        top.set_xticks(kt)
        top.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _tick(v)))
        top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top.tick_params(length=2.0, width=0.5, labelsize=ksize, pad=1)
        top.spines["top"].set_visible(True)
        top.spines["top"].set_linewidth(0.5)
    yrate(ax)


class HandlerTwoStars(matplotlib.legend_handler.HandlerBase):
    """legend key of Abax-Opt in the teaser: its thick black line with one black and one orange star (the star's fill
    says which plan Abax-Opt runs: black a new plan, orange per-window counters)"""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y = height / 2 - ydescent
        out = [Line2D([-xdescent, width - xdescent], [y, y], color=BLACK, lw=1.7, transform=trans)]
        for f, fc in ((0.27, BLACK), (0.73, ORANGE)):
            out.append(Line2D([f * width - xdescent], [y], linestyle="none", marker="*", markersize=5.6, color=BLACK,
                              markerfacecolor=fc, markeredgewidth=0.5, transform=trans))
        return out


TEASER_SIZE = (237.5744114916, 123.040000006)      # page size of v2_teaser.pdf before the restructure (F3: unchanged)
TEASER_ABAX = "Abax-Opt (black: new plan, orange: per-window counters)"


def fig_teaser(cb, ia):
    with plt.rc_context(BODY_RC):
        fig, ax = plt.subplots(figsize=(3.33, 1.75))
        fresh_panel(ax, cb, 86400, False, ia, ksize=7.0)
        ax.set_xlabel("slide $s$ (window $\\tau$ = 1 d; top axis: $k$)")
        ax.text(ia * 1.25, 0.04, "mean gap between\nrelevant events", transform=ax.get_xaxis_transform(), fontsize=7.0, va="bottom",
                ha="right", color=MUTED, linespacing=0.95)
        ax.text(43200 * 1.4, 0.03, "$k \\leq 60$", fontsize=7.0, color=MUTED, transform=ax.get_xaxis_transform(), va="bottom")
        ks = ["perwindow", "perstart", "recompute", "rowstackrt"]
        # one key for Abax-Opt that shows both star colours; the orange stars are the settings where it runs per-window
        # counters (fresh_panel fills a star orange when the chosen plan is not a new plan; here that is always perwindow)
        orange = sorted({(cb[s]["opt"].get("chosen") or "").split("/")[0] for s in cb if valid(cb[s].get("opt"))} - NEW)
        assert orange in ([], ["perwindow"]), f"teaser: Abax-Opt runs {orange}; the legend says per-window counters"
        fig.subplots_adjust(bottom=0.40)
        abax = Line2D([], [], color=BLACK)
        yt = legend_rows(fig, [([proxy(k) for k in ks], [STY[k][0] for k in ks], 2), ([abax], [TEASER_ABAX], 1)],
                         handler_map={abax: HandlerTwoStars()}, columnspacing=0.5, handlelength=2.6, handletextpad=0.3,
                         labelspacing=0.25, fontsize=7.0)
        clear_legend(fig, yt)
        fmin = min_font(fig)
        save(fig, "v2_teaser", size=TEASER_SIZE)
    fig_report("F3", "v2_teaser", TEASER_SIZE, fmin, COLUMNWIDTH_PT, f"legend key of Abax-Opt: '{TEASER_ABAX}'")


def fig_fresh_all(lad, ia):
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.1))
    for i, (k, L) in enumerate(lad.items()):
        ds, keyed, rx, tau = k
        series = ["perwindow", "perstart", "recompute", "rowstackrt", "compact", ABAX_OPT_KEYED] if keyed else \
                 ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "opt"]
        fresh_panel(axes[i], L, tau, keyed, ia if ds == "citibike" else None, series,
                    sticks=[(3600, "1 h"), (60, "1 min"), (1, "1 s"), (0.01, "10 ms")], kticks=(10, 1000, 10 ** 5, 10 ** 7))
        axes[i].set_title(f"({'abcde'[i]}) {DSNAME[ds].replace(' 2023-07', '')}\n${rx.replace('*', '^{*}').replace('+', '^{+}')}$"
                          f"{' by ' + KEYNAME[ds] if keyed else ''}, $\\tau$ = {dur(tau, False)}", fontsize=6.4, pad=10, linespacing=1.0)
        axes[i].set_xlabel("slide $s$")
        if i:
            axes[i].set_ylabel("")
    ks = ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "compact"]
    handles = [proxy(k) for k in ks] + [Line2D([], [], color=BLACK, lw=1.7, marker="*", markersize=5.6, markerfacecolor=BLACK),
                                        Line2D([], [], color=BLACK, lw=1.7, marker="*", markersize=5.6, markerfacecolor=ORANGE)]
    labels = [STY[k][0] for k in ks] + ["Abax-Opt (runs a new plan)", "Abax-Opt (runs a plan of prior work)"]
    fig.subplots_adjust(bottom=0.30, wspace=0.36)
    legend_below(fig, handles, labels, ncol=4)
    save(fig, "v2_fresh_all")


# ---------------------------------------------------------------------------------------------------------- alerts
def sec_alerts():
    al = need(load("alerts"), "alerts")
    th = {(r["theta_quantile"], r["slide_ms"]): r for r in al if r.get("theta_quantile") is not None}
    pr = {r["slide_ms"]: r for r in al if r.get("metric") == "precision@10"}
    frk, realk = need(load("freshk"), "freshk"), need(load("realk"), "realk")
    def rate_at(e, s):
        src = realk if s == 300 else frk
        for r in src:
            if r["dataset"] == "debs2022" and r["regex"] == "D+U+" and r["tau_s"] == 300 and slide_key(r["slide_s"]) == s and r["engine"] == e:
                return r
        return None
    rows = []
    for ms in (1000, 10000, 60000, 300000):
        a, b, p = th[(0.999, ms)], th[(0.99, ms)], pr[ms]
        pw, op = rate_at("perwindow", ms / 1000), rate_at(ABAX_OPT_KEYED, ms / 1000)
        cell = lambda r: (rate(thr(r)) + ("$^\\circ$" if not steady(r) else "")) if valid(r) else "--"
        if ms == 1000:
            rows.append(f"{dur(ms / 1000)} & {300000 // ms} & ref. & ref. & ref. & ref. & ref. & {cell(pw)} & {cell(op)} \\\\")
        else:
            rows.append(f"{dur(ms / 1000)} & {300000 // ms} & {pct(100 * a['miss_rate'])} & {pct(100 * b['miss_rate'])} & "
                        f"{a['delay_mean_ms'] / 1000:.1f} & {a['delay_p90_ms'] / 1000:.0f} & {pct(100 * p['mean'])} & {cell(pw)} & {cell(op)} \\\\")
    write_rows("table2_alerts", rows)
    s = "alerts.json"
    M("alertEpisodesHi", sep(th[(0.999, 1000)]["episodes"]), f"{s}: episodes at quantile 0.999")
    M("alertEpisodesLo", sep(th[(0.99, 1000)]["episodes"]), f"{s}: episodes at quantile 0.99")
    M("alertMissTen", pct(100 * th[(0.999, 10000)]["miss_rate"]), f"{s}: miss rate at 0.999, slide 10 s, %")
    M("alertMissMin", pct(100 * th[(0.999, 60000)]["miss_rate"]), f"{s}: miss rate at 0.999, slide 60 s, %")
    mt = 100 * th[(0.999, 300000)]["miss_rate"]
    M("alertMissTumbling", pct(mt), f"{s}: miss rate at 0.999, slide 300 s (tumbling), %")
    M("alertMissTumblingLo", pct(100 * th[(0.99, 300000)]["miss_rate"]), f"{s}: miss rate at 0.99, slide 300 s, %")
    M("alertDelayMin", f"{th[(0.999, 60000)]['delay_mean_ms'] / 1000:.1f}", f"{s}: delay_mean_ms/1000 at 0.999, slide 60 s")
    M("alertDelayTumbling", f"{th[(0.999, 300000)]['delay_mean_ms'] / 1000:.0f}", f"{s}: delay_mean_ms/1000 at 0.999, slide 300 s")
    M("alertDelayPNinetyTumbling", f"{th[(0.999, 300000)]['delay_p90_ms'] / 1000:.0f}", f"{s}: delay_p90_ms/1000 at 0.999, slide 300 s")
    M("alertPrecTen", pct(100 * pr[10000]["mean"]), f"{s}: precision@10 mean at slide 10 s, %")
    M("alertPrecMin", pct(100 * pr[60000]["mean"]), f"{s}: precision@10 mean at slide 60 s, %")
    M("alertPrecTumbling", pct(100 * pr[300000]["mean"]), f"{s}: precision@10 mean at slide 300 s, %")
    pw, op = rate_at("perwindow", 1), rate_at(ABAX_OPT_KEYED, 1)
    M("alertFineSpeed", ("" if steady(pw) else GEQ) + ratio(thr(op) / thr(pw)), "freshk.json debs2022 D+U+ tau 300 s = 1: rate(optk)/rate(perwindow)")
    M("alertFineThr", rate(thr(op)), "freshk.json debs2022 D+U+ tau 300 s = 1: rate(optk)")
    G("Alerts", mt >= 10, {"alertMissTumbling": round(mt, 2)}, "alertMissTumbling >= 10")


# ------------------------------------------------------------------------------------------------------ tail/burst
LAT_KEYS = [("p50", "50"), ("p99", "99"), ("p999", "99.9"), ("p9999", "99.99"), ("max", "max")]


def sec_tail():
    lat = need(load("lat"), "lat")
    burst = need(load("burst"), "burst")
    L = {(r["workload"], r["engine"], r["num"]): r for r in lat}
    w = "citibike-24h-1s"
    g = lambda e, n="xfloat": L[(w, e, n)]["latency"]
    rt, rs, pw, iv = g("rowstackrt"), g("rowstack"), g("perwindow"), g("inverse", "bigint")
    s = f"lat.json {w}"
    M("tailRtPFour", tns(rt["p9999"]), f"{s}: rowstackrt p99.99")
    M("tailRtMax", tns(rt["max"]), f"{s}: rowstackrt max")
    M("tailRsPFour", tns(rs["p9999"]), f"{s}: rowstack p99.99")
    M("tailRsMax", tns(rs["max"]), f"{s}: rowstack max")
    M("tailPwPFour", tns(pw["p9999"]), f"{s}: perwindow p99.99")
    M("tailPwMax", tns(pw["max"]), f"{s}: perwindow max")
    M("tailInvPFour", tns(iv["p9999"]), f"{s}: inverse/bigint p99.99")
    M("tailRsOverRtMax", ratio(rs["max"] / rt["max"]), f"{s}: max(rowstack)/max(rowstackrt)")
    G("RtTail", rt["max"] <= rs["max"] / 10, {"rt_max_ns": rt["max"], "rs_max_ns": rs["max"], "rt_p9999": rt["p9999"], "rs_p9999": rs["p9999"]},
      "max latency of RowStack-RT <= max of RowStack / 10 (Citi Bike 24 h / 1 s)")
    # CPU time per event (tab:cpu, extended version): the mean of the per-event timings of the latency runs
    cbj = json.load(open(os.path.join(DATA, "citibike_2023_07.json")))
    per_day = cbj["events"] / (cbj["span"] / 1000 / 86400)
    M("tailCbEventsDay", count(per_day), f"data/v2/citibike_2023_07.json: events / span in days = {per_day:.0f}")
    M("tailCpuPwDay", tns(pw["mean"] * per_day), f"{s}: mean time per event of perwindow ({pw['mean']} ns; run truncated: processed prefix) x events per day")
    M("tailCpuRtDay", tns(rt["mean"] * per_day), f"{s}: mean time per event of rowstackrt ({rt['mean']} ns) x events per day")
    ticks = [r["latency"][k] for r in L.values() for k, _ in LAT_KEYS if k in r.get("latency", {})]
    assert all(abs(v - round(v / TICK_NS) * TICK_NS) < 1 for v in ticks), "latency timings are not multiples of the clock tick"
    M("tailTick", tns(TICK_NS), f"steady_clock resolution of the M4 Pro, 1e9/24e6 = {TICK_NS:.2f} ns; all {len(ticks)} reported latency percentiles are multiples of it (stored as integer ns)")
    table_cpu(L, per_day)
    op = [r for r in burst if r["mode"] == "oplat"]
    big = max(r["states"] for r in op)
    M("burstStatesBig", str(big), "burst.json oplat: largest states")
    M("burstSegMax", str(max(r["max_segments"] for r in burst if r["engine"] == "rowstackrt" and r.get("max_segments"))), "burst.json: max max_segments of rowstackrt")
    # largest number of segments per automaton; the text says the row chain and the matrix tail hold the same
    segs = defaultdict(set)
    for r in burst:
        if r["engine"] in ("rowstackrt", "rowstackrt_v1") and r.get("max_segments"):
            segs[r["states"]].add(r["max_segments"])
    if any(len(v) != 1 for v in segs.values()):
        raise ValueError(f"max_segments differ between row chain and matrix tail or between modes: {dict(segs)}")
    hs = {n: min(v) for n, v in sorted(segs.items())}
    small, hmax = min(hs), max(hs.values())
    M("burstStatesSmall", str(small), "burst.json: smallest states")
    M("burstSegSmall", str(hs[small]), f"burst.json: max_segments of rowstackrt and rowstackrt_v1 (both modes) at states {small}; by states {hs}")
    ns_ = sorted(hs)
    M("burstSegMaxFrom", str(next(n for i, n in enumerate(ns_) if all(hs[m] == hmax for m in ns_[i:]))),
      f"burst.json: smallest states from which max_segments is {hmax} at every larger states")
    # segments over time: replay of the freeze rule (experiments/v2/burst_segments.py), which must reproduce the maxima
    bseg = {r["regex"]: r for r in need(load("burst_seg"), "burst_seg")}
    st_of = {r["regex"]: r["states"] for r in burst if r["engine"] == "rowstackrt"}
    for rx, r in bseg.items():
        if r["max_segments"] != hs[st_of[rx]]:
            raise ValueError(f"burst_seg.json: replayed max {r['max_segments']} != recorded {hs[st_of[rx]]} ({rx})")
        if not r["t_at_max"] < 10000:
            raise ValueError(f"burst_seg.json: the largest number of segments is not reached in the first window ({rx})")
    bs = {st_of[rx]: r for rx, r in bseg.items()}
    tm = [r["t_at_max"] for r in bs.values()]
    if max(tm) - min(tm) > 100:
        raise ValueError(f"burst_seg.json: the maxima occur at different times {tm}")
    M("burstSegAtMax", sep(round(statistics.median(tm), -2)), f"burst_seg.json: time units after the first event at which the largest number of segments is reached, rounded ({tm}; tau = 10^4)")
    late = {n: r["max_segments_from_2tau"] for n, r in sorted(bs.items())}
    lmax = max(late.values())
    big_from = next(n for i, n in enumerate(ns_) if all(late[m] < lmax for m in ns_[i:]))
    M("burstSegLate", str(lmax), f"burst_seg.json: max segments from t0 + 2 tau on, by states {late}")
    M("burstSegLateBig", str(max(late[m] for m in ns_ if m >= big_from)), f"burst_seg.json: the same from states {big_from} on")
    M("burstSegLateBigFrom", str(big_from), "burst_seg.json: smallest states from which the max segments from t0 + 2 tau on are below burstSegLate")
    M("burstWinMinSmall", sep(bs[small]["window_min_from_1tau"]), f"burst_seg.json states {small}: fewest relevant window events from t0 + tau on")
    M("burstWinMaxSmall", sep(bs[small]["window_max_from_1tau"]), f"burst_seg.json states {small}: most relevant window events from t0 + tau on")
    thm = {n: r["thm_bound_from_1tau"] for n, r in sorted(bs.items())}
    M("burstSegThmSmall", str(thm[small]), f"burst_seg.json: Theorem bound on h from the window counts from t0 + tau on (the oldest segment at t >= t0 + 2 tau was frozen after t0 + tau), by states {thm}")
    M("burstSegThmBig", str(thm[big_from]), f"burst_seg.json: the same at states {big_from} (and all larger: {thm})")
    if any(thm[m] != thm[big_from] for m in ns_ if m >= big_from) or any(thm[m] != thm[small] for m in ns_ if m < big_from):
        raise ValueError(f"burst_seg.json: theorem bounds do not split at states {big_from}: {thm}")
    if any(late[m] > thm[m] for m in ns_):
        raise ValueError(f"burst_seg.json: more segments than the theorem allows: {late} {thm}")
    evs = {n: {r["events"] for r in burst if r["states"] == n and r["engine"] in ("rowstackrt", "rowstackrt_v1")} for n in ns_}
    if any(len(v) != 1 for v in evs.values()):
        raise ValueError(f"burst runs of one automaton have different lengths: {evs}")
    short = [n for n in ns_ if min(evs[n]) < max(min(v) for v in evs.values())]
    if not short or short != ns_[ns_.index(short[0]):]:
        raise ValueError(f"burst: the shorter runs are not the largest automata: {evs}")
    M("burstShortFrom", str(short[0]), f"burst.json: smallest states whose runs are shorter ({ {n: min(v) for n, v in evs.items()} })")
    M("burstShortEvents", sci(min(evs[short[0]])), "burst.json: events of those runs")
    r0 = next(r for r in burst if r["states"] == small and r["engine"] == "rowstackrt")
    M("burstRelPctSmall", pct(100 * r0["relevant"] / r0["events"]), f"burst.json states {small}: 100 relevant/events ({r0['relevant']}/{r0['events']})")
    mm = json.load(open(os.path.join(DATA, "mmpp.json")))
    M("burstLamLow", f"{mm['lam_low']:g}", "data/v2/mmpp.json: lam_low, events per time unit between bursts")
    M("burstLamHigh", f"{mm['lam_high']:g}", "data/v2/mmpp.json: lam_high, events per time unit in a burst")
    M("burstMeanLow", sep(mm["mean_low"]), "data/v2/mmpp.json: mean_low, mean length of a quiet period (time units; exponential)")
    M("burstMeanHigh", sep(mm["mean_high"]), "data/v2/mmpp.json: mean_high, mean length of a burst (time units; exponential)")
    M("burstEventsHigh", sep(mm["lam_high"] * mm["mean_high"]), "data/v2/mmpp.json: lam_high * mean_high, expected events per burst")
    B = {(r["engine"], r["states"]): r for r in op}
    ch, mt = B[("rowstackrt", big)]["latency"]["pop"], B[("rowstackrt_v1", big)]["latency"]["pop"]
    pc, pm = popmax(B[("rowstackrt", big)]), popmax(B[("rowstackrt_v1", big)])
    M("burstPopMaxChainBig", tns(pc), f"burst.json oplat states {big}: pop max of rowstackrt (row chain): per pop the smallest of five runs, maximum over pops (popmax)")
    M("burstPopMaxChainBigWorst", tns(max(x["pop"]["max"] for x in B[("rowstackrt", big)]["latency_runs"] if x)),
      f"burst.json oplat states {big}: largest per-run pop maximum of rowstackrt (row chain), single runs")
    M("burstPopMaxMatBig", tns(pm), f"burst.json oplat states {big}: pop max of rowstackrt_v1 (matrix tail), as popmax")
    rb = pm / pc
    M("burstPopMaxRatioBig", ratio(rb), "burst.json oplat: pop max (matrix tail)/(row chain) at the largest states")
    sts = sorted({r["states"] for r in op})
    rat = {n: popmax(B[("rowstackrt_v1", n)]) / popmax(B[("rowstackrt", n)]) for n in sts}
    frm = next((n for i, n in enumerate(sts) if all(rat[m] >= 2 for m in sts[i:])), None)
    M("burstPopMaxRatioFrom", str(frm) if frm else "none", f"burst.json oplat: smallest states from which that ratio >= 2; ratios {dict((n, round(v, 2)) for n, v in rat.items())}")
    M("burstPopPNineNineRatioBig", ratio(ch["p99"] / mt["p99"]), "burst.json oplat largest states: pop p99 (row chain)/(matrix tail)")
    lc, lm = popmax(B[("rowstackrt", big)], "pop_late"), popmax(B[("rowstackrt_v1", big)], "pop_late")
    first = [n for n in sts if all(B[(e, n)].get("op_min", {}).get("pop", {}).get("argmax") == 0 for e in ("rowstackrt", "rowstackrt_v1"))]
    if not first or first != sts[sts.index(first[0]):]:
        raise ValueError(f"burst: the slowest pop is not the first pop from some n on: { {n: [B[(e, n)].get('op_min', {}).get('pop', {}).get('argmax') for e in ('rowstackrt', 'rowstackrt_v1')] for n in sts} }")
    M("burstPopFirstFrom", str(first[0]), "burst.json oplat op_min: smallest states from which the slowest pop is the first pop (argmax 0) with both tails")
    M("burstPopLateMaxChainBig", tns(lc), f"burst.json oplat states {big}: pop_late max (pops at boundaries from 2 tau after the first event on) of rowstackrt (row chain), as popmax")
    M("burstPopLateMaxMatBig", tns(lm), f"burst.json oplat states {big}: pop_late max of rowstackrt_v1 (matrix tail), as popmax")
    M("burstPopLateRatioBig", ratio(lm / lc), f"burst.json oplat states {big}: pop_late max (matrix tail)/(row chain); late ratios by states "
      f"{ {n: round(popmax(B[('rowstackrt_v1', n)], 'pop_late') / popmax(B[('rowstackrt', n)], 'pop_late'), 2) for n in sts} }")
    wn = [r for r in burst if r["mode"] == "window"]
    W = {(r["regex"], r["engine"]): r for r in wn}
    cost = [100 * (1 - thr(W[(rx, "rowstackrt")]) / thr(W[(rx, "rowstackrt_v1")])) for rx in {r["regex"] for r in wn}
            if (rx, "rowstackrt") in W and (rx, "rowstackrt_v1") in W
            and not (W[(rx, "rowstackrt")].get("truncated") or W[(rx, "rowstackrt_v1")].get("truncated"))]   # same prefix only
    M("burstChainThrCostPctMax", pct_up(max(0, max(cost))), "burst.json window: max 100(1 - rate(rowstackrt)/rate(rowstackrt_v1)) over regexes")
    M("burstMatmulsOld", sep(B[("rowstackrt_v1", big)]["matmuls"]), f"burst.json oplat states {big}: matmuls of rowstackrt_v1")
    G("Chain", rb >= 2, {"burstPopMaxRatioBig": round(rb, 3), "ratios": {str(n): round(v, 3) for n, v in rat.items()}}, "burstPopMaxRatioBig >= 2")
    fig_tail(L, B, sts)
    fig_tail_all(L)
    fig_burst(burst)


CPU_W = [("citibike-24h-1s", True), ("citibike-span-1h", True), ("mmpp-n3", False)]   # (workload, per-day column)
CPU_ROWS = [("perwindow", "xfloat"), ("perstart", "xfloat"), ("recompute", "xfloat"), ("rowstack", "xfloat"),
            ("rowstackrt", "xfloat"), ("rowstackrt_v1", "xfloat"), ("inverse", "bigint")]


def table_cpu(L, per_day):
    """tab:cpu rows: mean time per event of each latency run and, on Citi Bike, that mean times the events per day"""
    rows = []
    for e, n in CPU_ROWS:
        cells = []
        for w, day in CPU_W:
            r = L.get((w, e, n))
            if not valid(r) or not isinstance(r.get("latency"), dict):
                cells.append("--" + (" & --" if day else ""))
                continue
            dag = "$^\\ddagger$" if r.get("truncated") else ""
            mu = r["latency"]["mean"]
            cells.append(f"{tns(mu)}{dag}" + (f" & {tns(mu * per_day)}{dag}" if day else ""))
        lab = TEXNAME[e] + (", big integers" if n == "bigint" else "")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    write_rows("table2_cpu", rows)


TICK_NS = 1e9 / 24e6       # steady_clock of the M4 Pro: 24 MHz, 41.7 ns per tick


def lat_panel(ax, L, w, engines):
    for e, n, key in engines:
        r = L.get((w, e, n))
        if r is None:
            continue
        pts = [(i, max(TICK_NS, r["latency"][k]), True) for i, (k, _) in enumerate(LAT_KEYS)]
        draw(ax, key, pts)
        lo = [(i, TICK_NS) for i, (k, _) in enumerate(LAT_KEYS) if r["latency"][k] < TICK_NS]
        if lo:      # below the timer resolution: drawn at one tick, hollow
            mk_ = "o" if STY[key][2] in "x+." else STY[key][2]
            ax.plot(*zip(*lo), linestyle="none", marker=mk_, color=STY[key][1], markerfacecolor="white",
                    markersize=min(3.2, STY[key][5]), markeredgewidth=0.7, zorder=8)
    style_ax(ax, xlog=False)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    ax.set_xticks(range(len(LAT_KEYS)))
    ax.set_xticklabels([l for _, l in LAT_KEYS])
    ax.set_xlim(-0.3, len(LAT_KEYS) - 0.7)
    ax.set_xlabel("percentile")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: {1e1: "10 ns", 1e2: "100 ns", 1e3: "1 µs", 1e4: "10 µs",
                                                                                     1e5: "100 µs", 1e6: "1 ms", 1e7: "10 ms", 1e8: "100 ms"}.get(v, "")))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig_tail(L, B, sts):
    """main2 Figure 6: text of at least 7 pt (BODY_RC) at the page size of the version before the redraw"""
    size = (237.7140816195, 127.391625)
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.85), gridspec_kw=dict(width_ratios=[1.45, 1]))
        eng = [("perwindow", "xfloat", "perwindow"), ("recompute", "xfloat", "recompute"), ("rowstack", "xfloat", "rowstack"),
               ("rowstackrt", "xfloat", "rowstackrt"), ("inverse", "bigint", "inverse/bigint")]
        lat_panel(axes[0], L, "citibike-24h-1s", eng)
        axes[0].set_title("(a) per event, Citi Bike")   # 24 h / 1 s: in the caption
        axes[0].set_ylabel("time per event")
        ax = axes[1]
        for e in ("rowstackrt", "rowstackrt_v1"):
            col = STY[e][1]
            ax.plot(sts, [popmax(B[(e, n)]) for n in sts], color=col, lw=1.2, marker="o", markersize=3.0)
            ax.plot(sts, [B[(e, n)]["latency"]["pop"]["p99"] for n in sts], color=col, lw=1.0, ls=":", marker="o", markersize=1.8)
        style_ax(ax)
        ax.set_xticks(sts)
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_formatter(axes[0].yaxis.get_major_formatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("DFA states $n$")
        ax.set_title("(b) one pop, bursty stream")
        h = [proxy(k) for _, _, k in eng] + [proxy("rowstackrt_v1"), Line2D([], [], color=MUTED, lw=1.2), Line2D([], [], color=MUTED, lw=1.0, ls=":")]
        l = [STY[k][0] for _, _, k in eng] + [STY["rowstackrt_v1"][0], "(b) max", "(b) p99"]
        l[3] = "RowStack-RT, row chain"       # the default variant (caption: row chain, matrix tail)
        l[0] = l[0].replace(" (", "\n(")      # the widest name on two lines: two legend columns fit the column at 7 pt
        fig.subplots_adjust(bottom=0.47, wspace=0.38)
        legend_below(fig, h, l, ncol=2, columnspacing=1.0, labelspacing=0.2, handlelength=1.9, handletextpad=0.3)
        fmin = min_font(fig)
        save(fig, "v2_tail", size=size)
    fig_report("L2", "v2_tail", size, fmin, COLUMNWIDTH_PT, "")


def fig_tail_all(L):
    ws = sorted({w for w, _, _ in L})
    fig, axes = plt.subplots(1, len(ws), figsize=(7.0, 1.9), sharey=True)
    eng = [("perwindow", "xfloat", "perwindow"), ("perstart", "xfloat", "perstart"), ("recompute", "xfloat", "recompute"),
           ("rowstack", "xfloat", "rowstack"), ("rowstackrt", "xfloat", "rowstackrt"), ("rowstackrt_v1", "xfloat", "rowstackrt_v1"),
           ("inverse", "bigint", "inverse/bigint")]
    for i, w in enumerate(ws):
        lat_panel(axes[i], L, w, eng)
        axes[i].set_title(f"({'abc'[i]}) " + {"citibike-24h-1s": "Citi Bike, window, 1 d / 1 s", "citibike-span-1h": "Citi Bike, span, 1 h",
                                                "mmpp-n3": "bursty stream, $n$ = 3"}.get(w, w), fontsize=6.6)
    axes[0].set_ylabel("time per event")
    fig.subplots_adjust(bottom=0.34, wspace=0.1)
    labs = {"rowstackrt": "RowStack-RT, row chain"}     # the default variant, as in Figures tail and burst
    legend_below(fig, [proxy(k) for _, _, k in eng], [labs.get(k, STY[k][0]) for _, _, k in eng], ncol=4)
    save(fig, "v2_tail_all")


def fig_burst(burst):
    op = [r for r in burst if r["mode"] == "oplat"]
    sts = sorted({r["states"] for r in op})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    engs = sorted({r["engine"] for r in op}, key=lambda e: list(STY).index(e))
    for i, opn in enumerate(("push", "pop", "query")):
        ax = axes[i]
        for e in engs:
            rs = {r["states"]: r for r in op if r["engine"] == e}
            for k, ls in (("p99", ":"), ("max", "-")):
                ys = [popmax(rs[n], opn) if k == "max" else rs[n]["latency"][opn][k] for n in sts if n in rs]   # max: as popmax
                ax.plot([n for n in sts if n in rs], ys, color=STY[e][1], ls=ls, marker=STY[e][2],
                        markersize=2.6 if ls == "-" else 1.8, lw=1.0)
        style_ax(ax)
        ax.set_xticks(sts)
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"({'abc'[i]}) {opn}", fontsize=6.8)
        ax.set_xlabel("DFA states $n$")
        ax.set_ylabel("ns" if i == 0 else "")
    ax = axes[3]
    wn = [r for r in burst if r["mode"] == "window"]
    rxs = sorted({r["regex"] for r in wn}, key=len)
    for e in sorted({r["engine"] for r in wn}, key=lambda e: list(STY).index(e)):
        pts = [(next(x["states"] for x in wn if x["regex"] == rx), thr(r), steady(r) and not r.get("truncated")) for rx in rxs for r in wn if r["regex"] == rx and r["engine"] == e and valid(r)]   # hollow: truncated (caption)
        draw(ax, e, pts)
    style_ax(ax)
    ax.set_xticks(sorted({r["states"] for r in wn}))
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    yrate(ax)
    ax.set_xlabel("DFA states $n$")
    ax.set_title("(d) rate, window semantics", fontsize=6.6)
    ks = sorted({r["engine"] for r in burst}, key=lambda e: list(STY).index(e))
    fig.subplots_adjust(bottom=0.36, wspace=0.38)
    # RowStack-RT with the row chain against the matrix tail (the caption's contrast); panel ranges with an en dash
    labs = {"rowstackrt": "RowStack-RT, row chain"}
    legend_below(fig, [proxy(k) for k in ks] + [Line2D([], [], color=MUTED, lw=1.0), Line2D([], [], color=MUTED, lw=1.0, ls=":")],
                 [labs.get(k, STY[k][0]) for k in ks] + ["(a–c) max", "(a–c) p99"], ncol=4)
    save(fig, "v2_burst")


# ----------------------------------------------------------------------------------------------------- keys/cores
def sec_keys():
    kk = need(load("keysk"), "keysk")
    K = {(r["k"], r["K"], r["engine"]): r for r in kk}
    O = ABAX_OPT_KEYED
    Ks = sorted({r["K"] for r in kk})
    big = max(Ks)
    M("keysMax", pow10(big), "keysk.json: max K")
    t = [thr(K[(1000, x, O)]) for x in Ks if steady(K.get((1000, x, O)))]
    M("keysThrMin", rate(min(t)), "keysk.json k = 1000: min rate of optk over K")
    M("keysThrMax", rate(max(t)), "keysk.json k = 1000: max rate of optk over K")
    o = K[(10, big, O)]
    M("keysBytesPerKeySparse", f"{o['peak_bytes'] / o['K']:.0f}", f"keysk.json K = 1e7, k = 10: peak_bytes/K of optk, K = keys of the key space (not r['keys'], which counts key states created, re-creations after expiry included; truncated {o.get('truncated')}, chose {o.get('chosen')})")
    nm = sorted(x for x in Ks if K.get((1000, x, "perwindow"), {}).get("applicable") is False)
    M("keysPwNoMemFrom", pow10(nm[0]) if nm else "none", "keysk.json k = 1000: smallest K with perwindow applicable false (memory guard)")
    a, b = K[(1000, big, "rowstackrt")], K[(1000, big, O)]
    M("keysRtOverOptMem", ratio_down(a["peak_bytes"] / b["peak_bytes"]), f"keysk.json K = 1e7, k = 1000: peak_bytes(rowstackrt)/peak_bytes(optk), rounded down; truncated {a.get('truncated')}/{b.get('truncated')}: say 'at least'")
    pw = K[(1000, 1000, "perwindow")]
    M("keysOptOverPwThrDense", ("" if steady(pw) else GEQ) + ratio(thr(K[(1000, 1000, O)]) / thr(pw)), "keysk.json K = 1e3, k = 1000: rate(optk)/rate(perwindow)")
    others = {e: r for (k_, x, e), r in K.items() if k_ == 1000 and x == big and e != O}
    f, _ = fastest(others)
    M("keysOptOverBestSparse", ratio(thr(K[(1000, big, O)]) / thr(f)), f"keysk.json K = 1e7, k = 1000: rate(optk)/rate({f['engine']}, fastest valid other plan)")
    M("keysPwOverOptThrDenseKTen", up(max(thr(K[(10, x, "perwindow")]) / thr(K[(10, x, O)]) for x in (1000, 10000)), 2),
      "keysk.json k = 10: max over K in {1e3, 1e4} of rate(perwindow)/rate(optk)")
    M("keysOptOverPwThrSparseKTen", ratio(thr(K[(10, big, O)]) / thr(K[(10, big, "perwindow")])), "keysk.json K = 1e7, k = 10: rate(optk)/rate(perwindow)")
    M("keysPromotionsDense", sep(K[(1000, 1000, "compact")].get("promotions", 0)), "keysk.json K = 1e3, k = 1000: promotions of compact (per-key rule)")
    rv = []
    for k_ in (10, 1000):
        for x in Ks:
            es = {e: r for (a_, b_, e), r in K.items() if a_ == k_ and b_ == x}
            if any(r.get("unfilled") for r in es.values()) or not valid(es.get(O)):
                continue
            f, _ = fastest(es, CAND)
            rv.append(thr(es[O]) / thr(f))
    M("keysOptMedian", f"{statistics.median(rv):.3f}", f"keysk.json, {len(rv)} settings: median rate(optk)/rate(fastest steady candidate plan; compact excluded, see keysCompactOverOpt)")
    cv = [thr(K[(10, x, "compact")]) / thr(K[(10, x, O)]) for x in Ks if x >= 10 ** 5]
    M("keysCompactOverOptMin", ratio(min(cv)), "keysk.json k = 10, K >= 1e5: min rate(compact)/rate(optk)")
    M("keysCompactOverOptMax", ratio(max(cv)), "keysk.json k = 10, K >= 1e5: max rate(compact)/rate(optk)")
    if any(K[(10, x, "compact")].get("promotions", 0) for x in Ks if x >= 10 ** 5):
        raise ValueError("keysk.json k = 10: the per-key rule promoted keys; the text says m* is infinite there")
    mv = [K[(10, x, O)]["peak_bytes"] / K[(10, x, "compact")]["peak_bytes"] for x in Ks if x >= 10 ** 5]
    M("keysOptOverCompactMemMin", ratio(min(mv)), "keysk.json k = 10, K >= 1e5: min peak_bytes(optk)/peak_bytes(compact)")
    M("keysOptOverCompactMemMax", ratio(max(mv)), "keysk.json k = 10, K >= 1e5: max peak_bytes(optk)/peak_bytes(compact)")
    rv2 = [thr(K[(10, x, "compact")]) / thr(K[(10, x, "recompute")]) for x in Ks if x >= 10 ** 5]
    M("keysCompactOverRecMin", ratio(min(rv2)), "keysk.json k = 10, K >= 1e5: min rate(compact)/rate(recompute); compact promotes no key there")
    M("keysCompactOverRecMax", ratio(max(rv2)), "keysk.json k = 10, K >= 1e5: max rate(compact)/rate(recompute)")
    cores = need(load("cores"), "cores")
    C = {(r["dataset"], r["engine"], r["threads"]): r for r in cores}
    sp = {}
    for d, ds in (("Gc", "gcluster"), ("Re", "rees46")):
        one = thr(C[(ds, O, 1)])
        for n, nm in ((8, "Eight"), (12, "Twelve")):
            v = thr(C[(ds, O, n)]) / one
            sp[(d, n)] = v
            M(f"coresSpeed{nm}{d}", ratio(v), f"cores.json {ds}: rate(optk, {n} threads)/rate(optk, 1 thread)")
        M(f"coresThrMax{d}", rate(max(thr(r) for (a_, e, n), r in C.items() if a_ == ds and e == O and valid(r))), f"cores.json {ds}: max rate of optk")
    r1 = C[("rees46", O, 1)]
    M("coresReOnePct", f"{100 * r1['processed'] / r1['events']:.0f}", f"cores.json rees46 optk 1 thread: 100 processed/events ({r1['processed']}/{r1['events']}, truncated {r1.get('truncated')}): the one-thread rate covers this prefix")
    G("Cores", min(sp[("Gc", 8)], sp[("Re", 8)]) >= 5, {"coresSpeedEightGc": round(sp[("Gc", 8)], 3), "coresSpeedEightRe": round(sp[("Re", 8)], 3)},
      "speed-up of optk at 8 threads >= 5 on both datasets")
    mu = need(load("multi"), "multi")
    U = {(r["Q"], r["engine"], r["shared"], r["slide"]): r for r in mu}
    s1, s0 = U[(16, "rowstackrt", 1, 1)], U[(16, "rowstackrt", 0, 1)]
    ms, mm = thr(s1) / thr(s0), s0["peak_bytes"] / s1["peak_bytes"]
    M("multiSharedSpeedSixteen", ratio(ms), "multi.json Q = 16, slide 1: rate(rowstackrt shared)/rate(rowstackrt unshared)")
    M("multiSharedMemSixteen", ratio(mm), "multi.json Q = 16, slide 1: peak_bytes(unshared)/peak_bytes(shared)")
    pwm = U.get((16, "perwindow", 0, 60)) or U.get((16, "perwindow", 1, 60))
    M("multiRtOverPwSixteen", ratio(thr(U[(16, "rowstackrt", 1, 60)]) / thr(pwm)), "multi.json Q = 16, slide 60: rate(rowstackrt shared)/rate(perwindow)")
    G("Multi", ms >= 1.2 or mm >= 2, {"multiSharedSpeedSixteen": round(ms, 3), "multiSharedMemSixteen": round(mm, 3)}, "shared buffer >= 1.2 in rate or >= 2 in state at Q = 16")
    fig_scale(kk, cores)
    fig_scale(kk, cores, body=True)
    fig_keys_all(kk)
    fig_multi(mu)


KEY_SERIES = ["perwindow", "recompute", "rowstackrt", "compact", ABAX_OPT_KEYED]


def keys_panel(ax, kk, k, y="rate", series=KEY_SERIES):
    for e in series:
        rs = [r for r in kk if r["k"] == k and r["engine"] == e]
        if y == "rate":
            pts = [(r["K"], thr(r), steady(r)) for r in rs if valid(r)]
        else:
            pts = [(r["K"], r[y] / r["K"], not r.get("truncated")) for r in rs if valid(r)]   # per key of the key space
        draw(ax, e, pts)
        crosses(ax, e, [r["K"] for r in rs if not valid(r)])
    style_ax(ax)
    ax.set_xlim(600, 1.6e7)
    ktick(ax, [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7])
    ax.set_xlabel("keys")             # the number of keys is not called K (language pass D-K2)


def fig_scale(kk, cores, body=False):
    """v2_scale (extended): panels (a)-(d); v2_scale_body (main2): (a)-(c) without the cores panel, legend on the right"""
    if body:
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.42))
    else:
        fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.85))
    keys_panel(axes[0], kk, 1000)
    yrate(axes[0])
    axes[0].set_title("(a) rate, $k$ = 1,000")
    keys_panel(axes[1], kk, 10)
    yrate(axes[1], None)
    axes[1].set_title("(b) rate, $k$ = 10")
    keys_panel(axes[2], kk, 10, y="peak_bytes")
    yrate(axes[2], "peak bytes / key")
    axes[2].set_title("(c) state per key, $k$ = 10")
    ks = KEY_SERIES[:-1] + ["opt"]
    hollow = Line2D([], [], marker="o", linestyle="none", color=MUTED, markerfacecolor="white", markersize=3)
    if body:
        h = [proxy(k) for k in ks] + [hollow]
        l = [STY[k][0] for k in ks] + ["hollow: (a, b) not filled,\n(c) truncated"]
        fig.subplots_adjust(wspace=0.36)
        axes[2].legend(h, l, loc="center left", bbox_to_anchor=(1.06, 0.5), ncol=1, handlelength=2.4, handletextpad=0.4,
                       borderaxespad=0.0, labelspacing=0.45)
        save(fig, "v2_scale_body")
        return
    ax = axes[3]
    for ds, ls in (("gcluster", "-"), ("rees46", (0, (1, 1)))):
        for e in (ABAX_OPT_KEYED, "perwindow"):
            rs = sorted((r["threads"], r) for r in cores if r["dataset"] == ds and r["engine"] == e and valid(r))
            if not rs:
                continue
            one = thr(rs[0][1])
            pts = [(t, thr(r) / one, steady(r)) for t, r in rs]
            draw(ax, e, pts, ls=ls, lw=1.2)
    ax.plot([1, 12], [1, 12], color=MUTED, lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.text(0.9, 12.5, "per-window not run on\nREES46 (memory guard)", fontsize=5.8, color=MUTED, ha="left", va="top", linespacing=0.95)
    ax.set_xlim(0.8, 12.5)
    ax.set_ylim(0.8, 13)
    style_ax(ax)
    ax.set_xticks([1, 2, 4, 8, 12])
    ax.set_yticks([1, 2, 4, 8, 12])
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("threads")
    ax.set_ylabel("speed-up")
    ax.set_title("(d) cores, $\\tau$ = 1 h, $s$ = 1 s")
    h = [proxy(k) for k in ks] + [Line2D([], [], color=MUTED, lw=1.1), Line2D([], [], color=MUTED, lw=1.2, ls=(0, (1, 1))),
                                  Line2D([], [], color=MUTED, lw=0.6, ls=(0, (4, 2))), hollow]
    l = [STY[k][0] for k in ks] + ["(d) Google cluster", "(d) REES46", "(d) ideal", "hollow: (a, b) not filled, (c) truncated"]
    fig.subplots_adjust(bottom=0.34, wspace=0.40)
    legend_below(fig, h, l, ncol=5, columnspacing=0.9)
    save(fig, "v2_scale")


def fig_state_body():
    """fig:state of the body (restructure blueprint, Section 9, F4), one column, 1.3 in high with its legend.
    (a) peak bytes per key over the keys K at k = 10 (keysk.json; panel (c) of v2_scale_body).
    (b) state over the window for A(B|C)*D under span semantics: the buffered engine (rowstackrt, ext. float) against the
        histogram (vsh, power relation, eps = 0.01), results/e9_magnitude.json, the records behind \\magExactMB, \\magFineKB
        and \\magFineRatio of numbers.tex (experiments/plots.py, fig_vsh).
    Reads only; prints the checks of F4.  Fallback if (b) cannot be drawn from e9_magnitude.json: rate over K at k = 10."""
    kk = need(load("keysk"), "keysk")
    mag = load("e9_magnitude", os.path.join(ROOT, "results")) or []
    q = "A(B|C)*D"
    ex = sorted((r["tau"], r) for r in mag if r.get("query") == q and r["engine"] == "rowstackrt" and r.get("peak_bytes"))
    vs = sorted((r["tau"], r) for r in mag if r.get("query") == q and r["engine"] == "vsh" and r.get("eps") == 0.01 and r.get("peak_bytes"))
    fallback = len(ex) < 2 or len(vs) < 2 or ex[-1][0] != vs[-1][0]
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.3))
        ax = axes[0]
        keys_panel(ax, kk, 10, y="peak_bytes")
        ktick(ax, [10 ** 3, 10 ** 5, 10 ** 7])
        ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=10))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        yrate(ax, "bytes / key")
        ax.set_title("(a) state per key, $k$ = 10")
        ax = axes[1]
        if fallback:
            keys_panel(ax, kk, 10)
            ktick(ax, [10 ** 3, 10 ** 5, 10 ** 7])
            yrate(ax, "events/s")
            ax.set_title("(b) rate, $k$ = 10")
        else:
            draw(ax, "rowstackrt", [(t, r["peak_bytes"], True) for t, r in ex])
            draw(ax, "vsh", [(t, r["peak_bytes"], True) for t, r in vs])
            style_ax(ax)
            ax.set_xlim(600, 1.6e7)
            ax.set_ylim(3e3, 2e8)
            ktick(ax, [10 ** 3, 10 ** 5, 10 ** 7])
            yrate(ax, "bytes")
            ax.set_xlabel("window $\\tau$ (events)")
            ax.set_title(f"(b) state, ${q.replace('*', '^{*}')}$")
            t_, e_, v_ = ex[-1][0], ex[-1][1]["peak_bytes"], vs[-1][1]["peak_bytes"]
            ax.text(1.3e7, vs[1][1]["peak_bytes"] / 1.6, "VSH, $\\varepsilon$ = 0.01", ha="right", va="top", color=STY["vsh"][1])
            ax.annotate("", xy=(t_ * 1.45, e_), xytext=(t_ * 1.45, v_), zorder=7,
                        arrowprops=dict(arrowstyle="|-|,widthA=0.22,widthB=0.22", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
            # the factor at 10^7, left of the dimension line and nearer the histogram (the buffered line passes above)
            ax.text(t_ / 1.25, (v_ ** 3 * e_) ** 0.25, f"{e_ / v_:,.0f}\u00d7", ha="right", va="center", fontsize=7.5)
        rows = [([proxy("perwindow"), proxy("recompute")], [STY["perwindow"][0], STY["recompute"][0]], 2),
                ([proxy("rowstackrt"), proxy("compact"), proxy("opt")], [STY["rowstackrt"][0], STY["compact"][0], STY["opt"][0]], 3)]
        fig.subplots_adjust(wspace=0.55, bottom=0.42)
        legend_rows(fig, rows, handlelength=2.0, handletextpad=0.3, columnspacing=0.9)
        fmin = min_font(fig)
        save(fig, "v2_state_body", size=(237.6, 93.6))
    w, h = pdf_size(os.path.join(FIG, "v2_state_body.pdf"))
    K = {(r["k"], r["K"], r["engine"]): r for r in kk}
    o = K[(10, max(r["K"] for r in kk), ABAX_OPT_KEYED)]
    print(f"[F4] figs/v2_state_body.pdf {w:.3f} x {h:.3f} pt ({w / 72:.3f} x {h / 72:.3f} in); smallest font {fmin[0]} pt "
          f"('{fmin[1]}'), {fmin[0] * COLUMNWIDTH_PT / w:.2f} pt at \\columnwidth; panel (b) {'FALLBACK: rate over K at k = 10' if fallback else 'state over the window (e9_magnitude.json)'}")
    print(f"[F4] (a) Abax-Opt at K = {o['K']:.0e}, k = 10: {o['peak_bytes'] / o['K']:.1f} bytes/key -> '{o['peak_bytes'] / o['K']:.0f}' "
          f"(chose {o.get('chosen')}, truncated {o.get('truncated')}); \\keysBytesPerKeySparse = {VAL.get('keysBytesPerKeySparse', ('?',))[0]}")
    if not fallback:
        v1 = dict(re.findall(r"\\newcommand\{\\(mag[A-Za-z]+)\}\{(.*)\}", open(os.path.join(PAPER, "numbers.tex")).read()))
        got = {"magExactMB": f"{e_ / 2 ** 20:.0f}", "magFineKB": f"{v_ / 1024:.0f}", "magFineRatio": f"{e_ / v_:,.0f}".replace(",", "{,}")}
        print(f"[F4] (b) tau = {t_:.0e}: rowstackrt {e_} B, vsh eps 0.01 {v_} B; " + "; ".join(
            f"\\{n}: figure data {g}, numbers.tex {v1.get(n)}, equal {g == v1.get(n)}" for n, g in got.items())
            + f"; windows drawn {[t for t, _ in ex]} / {[t for t, _ in vs]}")


def fig_keys_all(kk):
    fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.85))
    ser = ["perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "compact", ABAX_OPT_KEYED]
    i = 0
    for k in (10, 1000):
        for y, lab in (("rate", "events/s"), ("peak_bytes", "peak bytes / key"), ("rss_peak", "RSS bytes / key")):
            keys_panel(axes[i], kk, k, y=y, series=ser)
            yrate(axes[i], lab)
            axes[i].set_title(f"({'abcdef'[i]}) $k$ = {k:,}", fontsize=6.6)
            i += 1
    ks = ser[:-1] + ["opt"]
    for ax in axes:
        ktick(ax, [10 ** 3, 10 ** 5, 10 ** 7])
    fig.subplots_adjust(bottom=0.36, wspace=0.75)
    legend_below(fig, [proxy(k) for k in ks] + [Line2D([], [], marker="o", linestyle="none", color=MUTED, markerfacecolor="white", markersize=3)],
                 [STY[k][0] for k in ks] + ["hollow: (a, d) not filled, other panels truncated"], ncol=4)
    save(fig, "v2_keys_all")


def fig_multi(mu):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.85))
    pairs = sorted({(r["engine"], r["shared"]) for r in mu}, key=lambda p: (list(STY).index(p[0]), p[1]))
    i = 0
    for sl in (1, 60):
        for y in ("rate", "peak_bytes"):
            ax = axes[i]
            for e, sh in pairs:
                rs = sorted((r["Q"], r) for r in mu if r["engine"] == e and r["shared"] == sh and r["slide"] == sl and valid(r))
                pts = [(q, thr(r) if y == "rate" else r["peak_bytes"], steady(r) and not r.get("truncated")) for q, r in rs]   # hollow: truncated
                draw(ax, e, pts, ls="-" if sh else ":")
            style_ax(ax)
            ax.set_xticks([1, 2, 4, 8, 16])
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            yrate(ax, "events/s" if y == "rate" else "peak bytes")    # the peak engine state, named as in Figures scale, keys
            ax.set_xlabel("queries $Q$")
            ax.set_title(f"({'abcd'[i]}) $s$ = {sl} s", fontsize=6.6)
            i += 1
    ks = sorted({e for e, _ in pairs}, key=lambda e: list(STY).index(e))
    h = [proxy(k, linestyle="-") for k in ks] + [Line2D([], [], color=MUTED, lw=1.1), Line2D([], [], color=MUTED, lw=1.1, ls=":")]
    fig.subplots_adjust(bottom=0.30, wspace=0.5)
    legend_below(fig, h, [STY[k][0] for k in ks] + ["shared buffer", "one buffer per query"], ncol=6)
    save(fig, "v2_multi")


# ------------------------------------------------------------------------------------------------------------- ooo
MODE_LABEL = {"kslack": "slack", "fiba": "FiBA", "inorder": "in-order"}   # ooo.json mode -> label in table2_ooo_full (the slack bound is lambda; K is the number of keys)


def sec_ooo():
    recs = need(load("ooo"), "ooo")
    def scen(r):
        return (r["delay"], r["param"], r["late_pct"], r["tau"])
    S = defaultdict(dict)
    for r in recs:
        S[scen(r)][(r["mode"], r["q"])] = r
    rows3 = [("exp", 100, 10, None), ("pareto", 1.5, 10, None), ("value", None, None, 3600000)]
    def pick(d, p, l, t):
        for k in S:
            if k[0] == d and (p is None or k[1] == p) and (l is None or k[2] == l) and (t is None or k[3] == t):
                return S[k]
        raise LookupError((d, p, l, t))
    labels = ["exponential, mean 100", "Pareto, shape~1.5", "Citi Bike, rides at end"]   # "shape" as in tab:ooo-full
    rows, three = [], []
    for (d, p, l, t), lab in zip(rows3, labels):
        s = pick(d, p, l, t)
        three.append(s)
        o, ak, ks, fb, io = s[("ooo", None)], s[("ooo", 0.99)], s[("kslack", 0.99)], s[("fiba", None)], s[("inorder", None)]
        rows.append(f"{lab} & {rate(thr(o))} & {bits(o['bits_mean'])} & {rate(thr(ak))} & {pct(100 * ak['frac_exact'])} & "
                    f"{rate(thr(ks))} & {pct(100 * ks['frac_exact'])} & {pct2(100 * ks['dropped'] / ks['events'])} & {rate(thr(fb))} & {rate(thr(io))} \\\\")
    write_rows("table2_ooo", rows)
    syn = [s for k, s in S.items() if k[0] != "value" and k[2] == 10]
    t = [thr(s[("ooo", None)]) for s in syn]
    M("disThrOooMin", rate(min(t)), "ooo.json synthetic, late_pct 10: min rate of ooo (immediate)")
    M("disThrOooMax", rate(max(t)), "ooo.json synthetic, late_pct 10: max rate of ooo (immediate)")
    of = [thr(s[("ooo", None)]) / thr(s[("fiba", None)]) for s in S.values()]
    M("disOooOverFibaMin", ratio(min(of)), f"ooo.json, all {len(S)} scenarios: min rate(ooo)/rate(fiba)")
    M("disOooOverFibaMax", ratio(max(of)), "ooo.json, all scenarios: max rate(ooo)/rate(fiba)")
    M("disFibaOverOooMem", ratio(min(s[("fiba", None)]["peak_bytes"] / s[("ooo", None)]["peak_bytes"] for s in S.values())),
      "ooo.json, all scenarios: min peak_bytes(fiba)/peak_bytes(ooo)")
    b = [s[("ooo", None)]["bits_mean"] for s in three]
    M("disOooBitsMin", bits(min(b)), "ooo.json, the three table rows: min bits_mean of ooo (immediate)")
    M("disOooBitsMax", bits(max(b)), "ooo.json, the three table rows: max bits_mean of ooo (immediate)")
    for mode, nm in (("ooo", "AtK"), ("kslack", "Kslack")):
        v = [100 * s[(mode, 0.99)]["frac_exact"] for s in three]
        M(f"dis{nm}ExactMin", pct(min(v)), f"ooo.json, the three rows: min 100 frac_exact of {mode} at q = 0.99")
        M(f"dis{nm}ExactMax", pct(max(v)), f"ooo.json, the three rows: max 100 frac_exact of {mode} at q = 0.99")
    M("disKslackDropMax", ratio(max(100 * s[("kslack", 0.99)]["dropped"] / s[("kslack", 0.99)]["events"] for s in three)),
      "ooo.json, the three rows: max dropped/events of kslack at q = 0.99, %, two significant digits (events later than lambda)")
    M("disAtKDropMax", ratio(max(100 * s[("ooo", 0.99)]["dropped"] / s[("ooo", 0.99)]["events"] for s in three)),
      "ooo.json, the three rows: max dropped/events of ooo delayed by lambda (q = 0.99), %, two significant digits (events older than the window start, i.e. delayed by more than tau + lambda); by row: "
      + ", ".join(f"{100 * s[('ooo', 0.99)]['dropped'] / s[('ooo', 0.99)]['events']:.4f}" for s in three))
    ka = [thr(s[("kslack", 0.99)]) / thr(s[("ooo", 0.99)]) for s in three]
    M("disKslackOverAtKMin", ratio(min(ka)), "ooo.json, the three rows: min rate(kslack 0.99)/rate(ooo delayed by lambda, 0.99)")
    M("disKslackOverAtKMax", ratio(max(ka)), "ooo.json, the three rows: max of the same")
    # the same comparisons over all scenarios of tab:ooo-full, the basis of disOooOverFiba* (Section 7.5 states all on this basis)
    kall = [thr(s[("kslack", 0.99)]) / thr(s[("ooo", 0.99)]) for s in S.values()]
    M("disKslackOverAtKAllMin", ratio(min(kall)), f"ooo.json, all {len(S)} scenarios: min rate(kslack 0.99)/rate(ooo delayed by lambda, 0.99)")
    M("disKslackOverAtKAllMax", ratio(max(kall)), f"ooo.json, all {len(S)} scenarios: max of the same")
    M("disKslackDropAllMax", ratio_up(max(100 * s[("kslack", 0.99)]["dropped"] / s[("kslack", 0.99)]["events"] for s in S.values())),
      f"ooo.json, all {len(S)} scenarios: max dropped/events of kslack at q = 0.99, %, two significant digits")
    M("disAtKDropAllMax", ratio_up(max(100 * s[("ooo", 0.99)]["dropped"] / s[("ooo", 0.99)]["events"] for s in S.values())),
      f"ooo.json, all {len(S)} scenarios: max dropped/events of ooo delayed by lambda (q = 0.99), %, two significant digits")
    of3 = [thr(s[("ooo", None)]) / thr(s[("fiba", None)]) for s in three]
    M("disOooOverFibaRowsMin", ratio(min(of3)), "ooo.json, the three rows: min rate(ooo)/rate(fiba)")
    M("disOooOverFibaRowsMax", ratio(max(of3)), "ooo.json, the three rows: max rate(ooo)/rate(fiba)")
    cb = three[2]
    M("disCbThrOoo", rate(thr(cb[("ooo", None)])), "ooo.json Citi Bike tau 1 h: rate of ooo (immediate)")
    M("disCbThrInorder", rate(thr(cb[("inorder", None)])), "ooo.json Citi Bike tau 1 h: rate of inorder")
    M("disCbKHours", f"{cb[('kslack', 0.99)]['K'] / 3.6e6:.1f}", "ooo.json Citi Bike tau 1 h: slack bound lambda (field K)/3.6e6 of kslack at q = 0.99")
    G("Ooo", min(of) >= 1, {"disOooOverFibaMin": round(min(of), 3), "disOooOverFibaMax": round(max(of), 3)}, "ooo at least as fast as fiba in every scenario")
    rows = []
    for k in sorted(S, key=lambda k: (k[0], k[1], k[2], k[3])):
        for (mode, q), r in sorted(S[k].items(), key=lambda mq: (mq[0][0], mq[0][1] or 0)):
            lab = {"exp": f"exp.\\ {sep(k[1]) if isinstance(k[1], (int, float)) else k[1]}", "pareto": f"Pareto {k[1]}", "value": f"Citi Bike $\\tau$~=~{dur(k[3] / 1000)}"}[k[0]] + (f", {k[2]}\\%" if k[0] != "value" else "")
            lam = r["K"] if mode != "ooo" or q is None else S[k][("kslack", q)]["K"]   # delayed ooo: lambda of the slack run (run2.py ooo_at_K)
            lamt = ("--" if mode in ("inorder", "fiba") or (mode == "ooo" and q is None) else (dur(lam / 1000) if k[0] == "value" else sep(lam)))
            # dropped: two significant digits, as \disKslackDropMax and tab:ooo; bits: as tab:ooo (bits())
            rows.append(f"{lab} & {MODE_LABEL.get(mode, mode)} & {q if q is not None else '--'} & {rate(thr(r))} & {lamt} & {pct2(100 * r['dropped'] / r['events'])} & "
                        f"{pct(100 * r['frac_exact'])} & {pct(100 * r['frac_1pct'])} & {bits(r['bits_mean'])} & {nbytes(r['peak_bytes'])} \\\\")
    write_rows("table2_ooo_full", rows)


# ------------------------------------------------------------------------------------------------------------- mem
def sec_mem():
    recs = need(load("suse_mem"), "suse_mem")
    taus = sorted({r["tau"] for r in recs})
    get = lambda t, e, p=None: next((r for r in recs if r["tau"] == t and r["engine"] == e and (p is None or r.get("param") == p)), None)
    rows = []
    for t in taus:
        ex, su, vs = get(t, "exact"), get(t, "suse", 500), get(t, "vsh", 0.01)
        mw = ex.get("max_window") if ex else None
        for j, (lab, r, err) in enumerate((("SuSe, $|S|$~=~500", su, f"{su['err_log10_median']:.0f}" if su else ""),
                                           ("\\vsh, $\\eps$~=~0.01", vs, f"{vs['width_log10_max']:.2g}" if vs else ""),
                                           ("\\rowstackrt", ex, "0"))):
            if r is None:
                continue
            kb = "--" if r["engine"] == "suse" else f"{r['bytes'] / 1024:.0f}"
            rows.append(f"{sep(t) if j == 0 else ''} & {sep(mw) if (j == 0 and mw) else ''} & {lab} & {r['rss'] / 2 ** 20:.1f} & {kb} & {err} & {rate(thr(r))} \\\\")
        if t != taus[-1]:
            rows.append("\\midrule")
    write_rows("table2_mem", rows)
    big = [t for t in taus if t >= 4000]
    su = [get(t, "suse", 500) for t in big]
    M("memSuseRssMin", f"{min(r['rss'] for r in su) / 2 ** 20:.1f}", "suse_mem.json suse |S| = 500, tau >= 4000: min rss/2^20, MB")
    M("memSuseRssMax", f"{max(r['rss'] for r in su) / 2 ** 20:.1f}", "the same: max, MB")
    M("memSuseGapMin", f"{min(r['err_log10_median'] for r in su):.0f}", "suse_mem.json suse |S| = 500, tau >= 4000: min err_log10_median (orders of magnitude)")
    M("memSuseGapMax", f"{max(r['err_log10_median'] for r in su):.0f}", "the same: max")
    M("memSuseThrMin", rate(min(map(thr, su))), "suse_mem.json suse |S| = 500, tau >= 4000: min rate")
    M("memSuseThrMax", rate(max(map(thr, su))), "the same: max rate")
    vs = [r for r in recs if r["engine"] == "vsh" and r.get("param") == 0.01]
    M("memVshBytesMax", f"{max(r['bytes'] for r in vs) / 1024:.0f}", "suse_mem.json vsh eps 0.01, all tau: max bytes/1024, kB (binary, as everywhere)")
    M("memVshWidthMax", f"{max(r['width_log10_max'] for r in vs):.2g}", "suse_mem.json vsh eps 0.01, all tau: max width_log10_max")
    allv = [r for r in recs if r["engine"] == "vsh"]
    M("memVshCertified", f"all {len(allv)}" if all(r.get("certified") for r in allv) else f"{sum(1 for r in allv if r.get('certified'))} of {len(allv)}",
      "suse_mem.json: vsh records with certified true")
    ex = [r for r in recs if r["engine"] == "exact"]
    M("memExactRssMax", up(max(r['rss'] for r in ex) / 2 ** 20, 1), "suse_mem.json exact, all tau: max rss/2^20, MB")
    M("memExactBytesMax", up(max(r['bytes'] for r in ex) / 1024, 0), "suse_mem.json exact, all tau: max bytes/1024, kB (binary, as everywhere)")
    M("memExactThrMin", rate(min(map(thr, ex))), "suse_mem.json exact, all tau: min rate")
    ok_rss = all(get(t, "exact")["rss"] <= get(t, "suse", 500)["rss"] for t in big)
    ok_gap = min(r["err_log10_median"] for r in su) >= 1
    ok_cert = all(r.get("certified") for r in allv)
    G("Mem", ok_rss and ok_gap and ok_cert, {"exact_rss_MB": {t: round(get(t, 'exact')['rss'] / 2 ** 20, 1) for t in big},
                                            "suse_rss_MB": {t: round(get(t, 'suse', 500)['rss'] / 2 ** 20, 1) for t in big},
                                            "suse_gap_min": min(r["err_log10_median"] for r in su), "vsh_certified": ok_cert},
      "tau >= 4000: rss(exact) <= rss(SuSe |S| = 500), SuSe median gap >= 1 order, every VSH run certified")
    rows = []   # exact engines are the reference (run2.py: error 0 by definition): 0 in both error columns
    for r in sorted(recs, key=lambda r: (r["tau"], r["engine"], r.get("param") or 0)):
        rows.append(f"{sep(r['tau'])} & {MEMNAME.get(r['engine'], r['engine'].replace('_', '\\_'))} & {sep(r['param']) if isinstance(r.get('param'), int) else (r.get('param') if r.get('param') is not None else '--')} & "
                    f"{sep(r['max_window']) if r.get('max_window') else '--'} & {r['rss'] / 2 ** 20:.1f} & "
                    f"{f'{r['bytes'] / 1024:.0f}' if r.get('bytes') is not None else '--'} & "
                    f"{sci(r['err_log10_median']) if r.get('err_log10_median') is not None else '--'} & "
                    f"{sci(r['width_log10_max']) if r.get('width_log10_max') is not None else (sci(r['err_log10_max']) if r.get('err_log10_max') is not None else ('0' if r['engine'] in ('exact', 'exact_bigint') else '--'))} & "
                    f"{'yes' if r.get('certified') else ('no' if r.get('certified') is False else '--')} & {rate(thr(r))} & "
                    f"{sep(round(r['wall_s'])) if r.get('wall_s') is not None else '--'} \\\\")
    write_rows("table2_mem_full", rows)


# ------------------------------------------------------------------------------------------------------------- agg
def table_semantics_v2():
    """Table tab:semantics (Appendix F): events per second of RowStack-RT and per-start counters per match semantics,
    from results/v2/sem.json (run2.py sem, 2026-11-22: bench_v2 steady-state rate after the first full window, 10 s
    budget, on the stream of the first harness's e13).  It replaces results/e13_semantics.json, whose whole-run rates
    included the first window (a quarter of the stream at tau = 10^6).  tau = 10^3, measured for both plans, is not shown;
    $^\\ddagger$: stopped by the budget (rate over the processed prefix, after its first full window)."""
    recs = need(load("sem"), "sem")
    tex = {"A!BC": r"$A\,{!}B\,C$", "A(!BC)*D": r"$A\,({!}B\,C)^{*}D$", "A![BC]D!AE": r"$A\,{!}[BC]\,D\,{!}A\,E$",
           "A(B|C)*D": r"$A(B|C)^{*}D$", "AB+C": r"$AB^{+}C$"}
    pol = {"any": "negation", "next": "next-match", "contiguous": "contiguity"}
    d = {(r["regex"], r["engine"], r["tau"]): r for r in recs}
    qs = list(dict.fromkeys(r["regex"] for r in recs))
    assert all(valid(r) and not r.get("unfilled") for r in recs), "sem: a run is invalid or did not fill its window"
    cell = lambda r: rate(thr(r)) + ("$^\\ddagger$" if r.get("truncated") else "")
    rows = []
    for q in qs:
        p_ = d[(q, "rowstackrt", 100)]["policy"]
        cells = [tex[q], pol[p_], str(d[(q, "rowstackrt", 100)]["states"])]
        cells += [cell(d[(q, "rowstackrt", w)]) for w in (100, 10_000, 100_000, 1_000_000)]
        cells += [cell(d[(q, "perstart", w)]) for w in (100, 10_000, 100_000)]
        rows.append(" & ".join(cells) + " \\\\")
    write_rows("table2_semantics", rows)
    ws5 = (100, 1000, 10_000, 100_000, 1_000_000)
    assert not any(d[(q, "rowstackrt", w)].get("truncated") for q in qs for w in ws5), "sem: a RowStack-RT run was truncated"
    spread = lambda q, ws: 100 * (max(thr(d[(q, "rowstackrt", w)]) for w in ws) / min(thr(d[(q, "rowstackrt", w)]) for w in ws) - 1)
    neg = [q for q in qs if d[(q, "rowstackrt", 100)]["policy"] == "any"]
    nq = [q for q in qs if d[(q, "rowstackrt", 100)]["policy"] == "next"]
    cq = [q for q in qs if d[(q, "rowstackrt", 100)]["policy"] == "contiguous"]
    M("semNextSpreadPct", pct_up(max(spread(q, ws5) for q in nq)), f"sem.json: max over next-match queries {nq} of 100(max/min - 1) of rowstackrt rates over tau {ws5}")
    M("semContSpreadPct", pct_up(max(spread(q, ws5[1:]) for q in cq)), f"sem.json: max over contiguity queries {cq} of 100(max/min - 1) of rowstackrt rates over tau {ws5[1:]}")
    M("semNegSpreadPct", pct_up(max(spread(q, ws5) for q in neg)), f"sem.json: max over negation queries {neg} of 100(max/min - 1) of rowstackrt rates over tau {ws5}")
    ours = [thr(d[(q, "rowstackrt", w)]) for q in neg for w in ws5]
    M("semNegOursMin", rate(min(ours)), "sem.json: min rowstackrt rate over the negation queries and the five windows")
    M("semNegOursMax", rate(max(ours)), "sem.json: max of the same")
    sp = [thr(d[(q, "rowstackrt", 100_000)]) / thr(d[(q, "perstart", 100_000)]) for q in neg]
    M("semNegSpeedMin", sep(round(min(sp))), f"sem.json tau 1e5: min over negation queries of rate(rowstackrt)/rate(perstart); {[round(x) for x in sp]}")
    M("semNegSpeedMax", sep(round(max(sp))), "sem.json tau 1e5: max of the same")
    tr = [d[(q, "perstart", w)] for q in qs for w in (100, 1000, 10_000, 100_000)]
    assert all(bool(r.get("truncated")) == (r["tau"] >= 10_000) for r in tr), "sem: per-start truncation is not exactly tau >= 1e4"
    pe = [r["processed"] for r in tr if r.get("truncated")]
    M("semPsPrefixMin", sci(min(pe)), "sem.json: fewest events processed by the per-start runs that the budget stopped (tau >= 1e4)")
    M("semPsPrefixMax", sci(max(pe)), "sem.json: most events of the same")


def sec_agg():
    recs = need(load("sum"), "sum")
    R = {(r["regex"], r["tau"], r["slide"], r["engine"], r["weighted"]): r for r in recs}
    cfg = sorted({(r["regex"], r["tau"], r["slide"]) for r in recs})
    ov = [thr(R[c + ("rowstackrt", 0)]) / thr(R[c + ("rowstackrt", 1)]) for c in cfg]
    M("aggOverheadMin", ratio(min(ov)), "sum.json: min over (regex, tau, slide) of rate(rowstackrt, count)/rate(rowstackrt, weighted)")
    M("aggOverheadMax", ratio(max(ov)), "sum.json: max of the same")
    fs = [thr(R[c + ("rowstackrt", 1)]) / thr(R[c + ("perwindow", 1)]) for c in cfg if c[2] == 1]
    M("aggFineSpeedMin", ratio(min(fs)), "sum.json slide 1: min rate(rowstackrt, weighted)/rate(perwindow, weighted)")
    M("aggFineSpeedMax", ratio(max(fs)), "sum.json slide 1: max of the same")
    rows = []
    for r in sorted(recs, key=lambda r: (r["regex"], r["tau"], -r["slide"], r["weighted"], list(STY).index(r["engine"]))):
        last = r.get("last")
        rows.append(f"{tex_regex(r['regex'])} & {dur(r['tau'])} & {dur(r['slide'])} & {TEXNAME[r['engine']]} & "
                    f"{AGG_SUM if r['weighted'] else AGG_CNT} & {rate(thr(r))}{'' if not r.get('truncated') else '$^\\ddagger$'} & "
                    f"{digest_tex(last)} \\\\")
    write_rows("table2_sum", rows)


# ----------------------------------------------------------------------------------------------------------- flink
FLINK_SERIES = ["flink-perwindow", "flink-perwindow-pf", "flink-abax", "cpp-perwindow", "cpp-rowstack"]


def sec_flink():
    recs = need(load("flink"), "flink")
    grid = [r for r in recs if r.get("part") == "grid"]
    for r in grid:
        for f in ("engine", "tau", "slide", "k"):
            if f not in r:
                raise KeyError(f"flink.json grid record without {f}")
    F = {(r["tau"], r["engine"], r["k"]): r for r in grid}
    tau = 3600000
    ks = sorted({r["k"] for r in grid if r["tau"] == tau})
    fl = lambda e, k: F.get((tau, e, k))
    done = lambda r: valid(r) and not r.get("timed_out")
    nat = [k for k in ks if done(fl("flink-perwindow", k))]
    M("flinkKMax", sep(max(ks)), "flink.json grid tau 1 h: largest k")
    M("flinkNativeThrCoarse", rate(thr(fl("flink-perwindow", 2))), "flink.json grid tau 1 h, k = 2: rate of flink-perwindow (WindowOperator)")
    M("flinkNativeThrFine", rate(thr(fl("flink-perwindow", max(nat)))), f"flink.json grid tau 1 h: rate of flink-perwindow at the largest completed k = {max(nat)}")
    fail = [k for k in ks if not done(fl("flink-perwindow", k))]
    M("flinkNativeFailK", sep(min(fail)) if fail else "none", "flink.json grid tau 1 h: smallest k where flink-perwindow timed out or failed")
    ab = [thr(fl("flink-abax", k)) for k in ks if done(fl("flink-abax", k))]
    M("flinkAbaxThrMin", rate(min(ab)), "flink.json grid tau 1 h: min rate of flink-abax over k")
    M("flinkAbaxThrMax", rate(max(ab)), "flink.json grid tau 1 h: max rate of flink-abax over k")
    both = [k for k in ks if done(fl("flink-abax", k)) and done(fl("flink-perwindow", k))]
    kf = max(both)
    sf = thr(fl("flink-abax", kf)) / thr(fl("flink-perwindow", kf))
    M("flinkSpeedFine", ratio(sf), f"flink.json grid tau 1 h, k = {kf}: rate(flink-abax)/rate(flink-perwindow) (flink-perwindow truncated {fl('flink-perwindow', kf).get('truncated')})")
    def cross(other):
        for i, k in enumerate(ks):
            if all(done(fl("flink-abax", kk)) and (not done(fl(other, kk)) or thr(fl("flink-abax", kk)) > thr(fl(other, kk))) for kk in ks[i:]):
                return k
        return None
    c = cross("flink-perwindow")
    M("flinkCross", sep(c) if c else "none", "flink.json grid tau 1 h: smallest k from which flink-abax is ahead of flink-perwindow at every larger k")
    cp = cross("flink-perwindow-pf")
    M("flinkPfCross", sep(cp) if cp else "none", "flink.json grid tau 1 h: the same against flink-perwindow-pf")
    M("flinkCppOverOperator", ratio(statistics.median(thr(fl("cpp-rowstackrt", k)) / thr(fl("flink-abax", k)) for k in ks)),
      "flink.json grid tau 1 h: median over k of rate(cpp-rowstackrt)/rate(flink-abax)")
    M("flinkCppSameOverOperator", ratio(statistics.median(thr(fl("cpp-rowstack", k)) / thr(fl("flink-abax", k)) for k in ks)),
      "flink.json grid tau 1 h: median over k of rate(cpp-rowstack)/rate(flink-abax) (same algorithm)")
    M("flinkNativeOverAbaxCoarse", ratio(thr(fl("flink-perwindow", 2)) / thr(fl("flink-abax", 2))), "flink.json grid tau 1 h, k = 2: rate(flink-perwindow)/rate(flink-abax)")
    po = [thr(fl("flink-perwindow-pf", k)) / thr(fl("flink-perwindow", k)) for k in ks if done(fl("flink-perwindow", k))]
    M("flinkPfOverNativeMin", ratio(min(po)), "flink.json grid tau 1 h: min over k of rate(flink-perwindow-pf)/rate(flink-perwindow) (WindowOperator overhead)")
    M("flinkPfOverNativeMax", ratio(max(po)), "flink.json grid tau 1 h: max of the same")
    M("flinkSpeedFinePf", ratio(thr(fl("flink-abax", max(ks))) / thr(fl("flink-perwindow-pf", max(ks)))), f"flink.json grid tau 1 h, k = {max(ks)}: rate(flink-abax)/rate(flink-perwindow-pf)")
    G("FlinkFineWin", sf > 1 or bool(fail), {"k": kf, "flinkSpeedFine": round(sf, 3), "native_fail": fail},
      "flink-abax faster than flink-perwindow at the largest k both complete, or flink-perwindow fails")
    rows = []
    for t in sorted({r["tau"] for r in grid}):
        for k in sorted({r["k"] for r in grid if r["tau"] == t}):
            sl = next(r["slide"] for r in grid if r["tau"] == t and r["k"] == k)
            cells = []
            for e in ["flink-perwindow", "flink-perwindow-pf", "flink-abax", "cpp-perwindow", "cpp-rowstack", "cpp-rowstackrt"]:
                r = F.get((t, e, k))
                cells.append((rate(thr(r)) + ("$^\\ddagger$" if r.get("truncated") else "")) if valid(r) else "--")
            rows.append(f"{dur(t / 1000)} & {dur(sl / 1000)} & {sep(k)} & " + " & ".join(cells) + " \\\\")
    write_rows("table2_flink_full", rows)
    return grid


def flink_panel(ax, grid):
    tau = 3600000
    for e in FLINK_SERIES:
        rs = [r for r in grid if r["tau"] == tau and r["engine"] == e]
        draw(ax, e, [(r["k"], thr(r), steady(r)) for r in rs if valid(r) and not r.get("timed_out")])
        crosses(ax, e, [r["k"] for r in rs if not valid(r) or r.get("timed_out")])
    style_ax(ax)
    ax.set_xlim(1.5, 5000)
    band(ax, 1.5, 60)
    ktick(ax, [1, 10, 100, 1000])
    yrate(ax)
    ax.set_xlabel("$k$ (Citi Bike, $\\tau$ = 1 h)")


def sec_enum(grid_flink):
    recs = need(load("enum"), "enum")
    gr = [r for r in recs if r.get("part") == "grid"]
    sq = [r for r in gr if r["stream"] == "suse_seq"]
    E = {(r["engine"], r["limit"]): r for r in sq}
    done = lambda r: r is not None and valid(r) and not r.get("timeout") and not r.get("oom") and not r.get("error") and not r.get("skipped")
    lim = sorted({r["limit"] for r in sq})
    cep = [n for n in lim if done(E.get(("flinkcep", n)))]
    cor = [n for n in lim if done(E.get(("core", n)))]
    M("enumCepLastWindow", sep(max(cep)), "enum.json grid suse_seq: largest window N (events) FlinkCEP completed")
    M("enumCoreLastWindow", sep(max(cor)), "enum.json grid suse_seq: largest window N (events) CORE completed")
    cf = [n for n in lim if E.get(("flinkcep", n)) and (E[("flinkcep", n)].get("timeout") or E[("flinkcep", n)].get("oom"))]
    of = [n for n in lim if E.get(("core", n)) and (E[("core", n)].get("timeout") or E[("core", n)].get("oom"))]
    M("enumCepFailWindow", sep(min(cf)) if cf else "none", "enum.json grid suse_seq: N at which FlinkCEP timed out (300 s) or ran out of memory")
    M("enumCoreFailWindow", sep(min(of)) if of else "none", "enum.json grid suse_seq: N at which CORE timed out (300 s) or ran out of memory")
    rr = [E[("flinkcep", n)]["proc_s"] / E[("rowstackrt", n)]["proc_s"] for n in cep if done(E.get(("rowstackrt", n)))]
    M("enumAbaxOverCepMin", sig2(min(rr)), "enum.json grid suse_seq: min over completed N of proc_s(flinkcep)/proc_s(rowstackrt), two significant digits (proc_s has 1 us resolution)")
    M("enumAbaxOverCepMax", sig2(max(rr)), "enum.json grid suse_seq: max of the same")
    m = int(E[("flinkcep", max(cep))]["matches"])
    M("enumMatchesAtLast", sep(m), f"enum.json grid suse_seq N = {max(cep)}: matches FlinkCEP enumerated")
    ag = [r for r in recs if r.get("agrees") is not None]
    M("enumAgree", f"{sum(1 for r in ag if r['agrees'])} of {len(ag)}", "enum.json: records whose count agrees with inverse/bigint (agrees true) among those with an agrees field")
    cb = [r for r in gr if r["stream"] == "citibike"]
    C = {(r["engine"], r["tau"]): r for r in cb}
    taus = sorted({r["tau"] for r in cb if r.get("tau")})
    cc = [t for t in taus if done(C.get(("flinkcep", t)))]
    co = [t for t in taus if done(C.get(("core", t)))]
    M("enumCbCepLastTau", dur(max(cc) / 1000), "enum.json grid citibike (first 1e5 events): largest tau FlinkCEP completed")
    M("enumCbCoreLastTau", dur(max(co) / 1000), "enum.json grid citibike: largest tau CORE completed")
    cr = [C[("flinkcep", t)]["proc_s"] / C[("rowstackrt", t)]["proc_s"] for t in cc if done(C.get(("rowstackrt", t)))]
    M("enumCbAbaxOverCepMin", sig2(min(cr)), "enum.json grid citibike: min over completed tau of proc_s(flinkcep)/proc_s(rowstackrt), two significant digits")
    M("enumCbAbaxOverCepMax", sig2(max(cr)), "enum.json grid citibike: max of the same")
    fig_flink(grid_flink, E, lim, done)
    fig_flink_body(grid_flink)
    fig_enum(E, lim, C, taus, done)


def enum_panel(ax, E, xs, done, eng=("flinkcep", "core", "rowstackrt")):
    for e in eng:
        key = e
        pts = [(x, thr(E[(e, x)]), True) for x in xs if done(E.get((e, x)))]
        draw(ax, key, pts)
        to = [x for x in xs if E.get((e, x)) and (E[(e, x)].get("timeout") or E[(e, x)].get("oom"))]
        if to:   # progress at the deadline: hollow marker, then a cross on the axis
            ax.plot(to, [thr(E[(e, x)]) for x in to], linestyle="none", marker=STY[key][2], color=STY[key][1],
                    markerfacecolor="white", markersize=STY[key][5])
            crosses(ax, key, to)
    style_ax(ax)
    yrate(ax, None)


def fig_flink(grid, E, lim, done):
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    flink_panel(axes[0], grid)
    axes[0].set_title("(a) Flink, counting", fontsize=6.6)
    enum_panel(axes[1], E, lim, done)
    axes[1].set_xlim(3, 1.2e4)
    ktick(axes[1], [10, 100, 1000, 10 ** 4])
    axes[1].set_xlabel("window $N$ (events)")
    axes[1].set_title("(b) enumeration, $ABCD$", fontsize=6.6)
    blank = Line2D([], [], linestyle="none")
    # column 1: (a); the header row names the per-window plan once, X-style
    h = [blank, proxy("flink-perwindow"), proxy("flink-perwindow-pf"), proxy("cpp-perwindow"), blank, proxy("flink-abax"), proxy("cpp-rowstack"),
         blank, proxy("flinkcep"), proxy("core"), proxy("rowstackrt"), Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=3.6), blank, blank]
    l = ["(a) per-window (GRETA/COGRA-style):", "Flink sliding windows", "Flink ProcessFunction", "C++ driver",
         "(a) RowStack:", "Abax operator in Flink", "C++ driver",
         "(b)", "FlinkCEP (enumerates)", "CORE (enumerates)", "RowStack-RT (counts)", "timeout (300 s)", "", ""]
    fig.subplots_adjust(bottom=0.45, wspace=0.38)
    legend_below(fig, h, l, ncol=2, columnspacing=0.6, labelspacing=0.15, handlelength=1.9, handletextpad=0.3, fontsize=6.0)
    save(fig, "v2_flink")


def fig_flink_body(grid):
    """v2_flink_body (main2): panel (a) of v2_flink alone, legend on the right; the enumeration panel is in the
    extended version (v2_flink, v2_enum)"""
    # text of at least 7 pt (BODY_RC) at the page size of the version before the redraw
    size = (237.813800826, 89.9968)
    with plt.rc_context(BODY_RC):
        fig, ax = plt.subplots(1, 1, figsize=(3.33, 1.22))
        flink_panel(ax, grid)
        blank = Line2D([], [], linestyle="none")
        h = [blank, proxy("flink-perwindow"), proxy("flink-perwindow-pf"), proxy("cpp-perwindow"),
             blank, proxy("flink-abax"), proxy("cpp-rowstack")]
        l = ["per-window (GRETA/\nCOGRA-style):", "Flink sliding windows", "Flink ProcessFunction", "C++ driver",
             "RowStack:", "Abax operator in Flink", "C++ driver"]
        ax.legend(h, l, loc="center left", bbox_to_anchor=(1.04, 0.5), ncol=1, labelspacing=0.3, handlelength=1.9,
                  handletextpad=0.3, borderaxespad=0.0)
        fmin = min_font(fig)
        save(fig, "v2_flink_body", size=size)
    fig_report("L2", "v2_flink_body", size, fmin, COLUMNWIDTH_PT, "")


def fig_enum(E, lim, C, taus, done):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9))
    eng = ("flinkcep", "core", "rowstackrt", "opt", "inverse")
    enum_panel(axes[0], E, lim, done, eng)
    axes[0].set_xlim(3, 1.2e4)
    ktick(axes[0], [10, 100, 1000, 10 ** 4])
    axes[0].set_xlabel("window $N$ (events), $ABCD$, $(N/4)^{4}$ matches")      # the query as the caption writes it
    axes[0].set_ylabel("events/s")
    axes[0].set_title("(a) SuSe package's stream family")
    enum_panel(axes[1], C, taus, done, eng)
    axes[1].set_xlim(700, 5e6)
    axes[1].set_xticks([1e3, 1e4, 6e4, 3.6e5, 3.6e6])
    axes[1].set_xticklabels(["1 s", "10 s", "1 min", "6 min", "1 h"])
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_xlabel("window $\\tau$, Citi Bike first $10^5$ events, $E(H|K)^{*}E$")
    axes[1].set_title("(b) Citi Bike 2023-07")
    # the cross and the hollow marker are two entries (the caption: cross = timeout, hollow = progress at the deadline)
    l = ["FlinkCEP (enumerates)", "CORE (enumerates)", "RowStack-RT (counts)", "Abax-Opt (counts)", "Inverse, big integers (exact count)",
         "cross: timeout (300 s)", "hollow: progress at the deadline"]
    h = [proxy(k) for k in eng] + [Line2D([], [], linestyle="none", marker="x", color=MUTED, markersize=3.6),
                                   Line2D([], [], linestyle="none", marker="o", color=MUTED, markerfacecolor="white", markersize=3.2)]
    fig.subplots_adjust(bottom=0.36, wspace=0.2)
    legend_below(fig, h, l, ncol=4)
    save(fig, "v2_enum")


# ===================================================================================== v1 figures of extended2 (F6)
# Restructure blueprint, Section 9, F6: the four figures of Appendix F that experiments/plots.py drew with the v1 palette,
# glyphs and legend names, redrawn from the same v1 result files (results/*.json, read only) with the styles of STY (one
# glyph per plan in every figure), the legend names of notes/v2_blueprint.md, Section 8, text of at least 7 pt (BODY_RC)
# and the page size of the PDF they replace.  They define no macro: the v1 macros of numbers.tex stay with
# experiments/plots.py (vsh*, mag*: v1_repair); each function prints its figure data next to those macros.
V1_SIZE = {"fig_states": (423.855, 151.872), "fig_recall": (442.8521875, 140.2), "fig_vsh": (426.2413474335, 124.528),
           "fig_ooo": (237.335, 148.418875)}      # page sizes (PDF points) of the PDFs replaced, as extended2 includes them
V1_WIDTH = {"fig_states": None, "fig_recall": None, "fig_vsh": None, "fig_ooo": COLUMNWIDTH_PT}   # None: natural size
VSH_SHADE = {0.1: "#e5bd4f", 0.01: STY["vsh"][1], 0.001: "#6b4e00"}   # accuracy beta or eps: light = coarse, dark = fine
VSH_EDGE = {0.1: "#a8800f", 0.01: STY["vsh"][1], 0.001: "#6b4e00"}    # marker edge (the light shade alone is faint)
VSH_LS = {"ratio": (0, (3.0, 1.4)), "power": "-"}                  # power solid, as VSH (eps = 0.01) in v2_state_body
OOO_SHADE = {100: "#a4b3c6", 1000: "#5d7590", 10000: "#1f2f45"}     # largest lateness: light = small, dark = large
OOO_EDGE = {100: "#6f8299", 1000: "#5d7590", 10000: "#1f2f45"}
OOO_LS = {100: "-", 1000: (0, (3.0, 1.4)), 10000: (0, (1.0, 1.3))}
OOO_MK = (4, 1, 0)        # four-pointed star: the out-of-order engine (no plan uses it)
SUM_STY = {"fifo": ("FIFO summary", "1", -0.25), "random": ("random summary", "2", 0.25)}   # (label, glyph, x offset)


def v1res(name):
    return need(load(name, os.path.join(ROOT, "results")), name)


def v1macros():
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(os.path.join(PAPER, "numbers.tex")).read()))


def human_v1(x):
    """experiments/plots.py, human(): the format of the v1 rate macros"""
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if x >= div:
            v = x / div
            return f"{v:.0f}{unit}" if v >= 100 else f"{v:.1f}{unit}"
    return f"{x:.0f}"


def v1check(tag, got):
    """one line: figure data against the v1 macros of numbers.tex"""
    have = v1macros()
    bad = [n for n, v in got.items() if have.get(n) != v]
    print(f"[F6] {tag}: figure data against numbers.tex: " + "; ".join(f"\\{n} {v}" + ("" if have.get(n) == v else f" (numbers.tex {have.get(n)})")
                                                                       for n, v in got.items()) + f"; equal: {not bad}")
    if bad:
        NOTES.append(f"F6 {tag}: figure data differ from numbers.tex in {bad}")


def break_row(ax, ytop, ysep):
    """a row below the y axis for values the scale cannot show (log of 0): the spine stops at ytop with a break mark, and a
    thin dotted line at ysep separates the row from the axis above"""
    ax.spines["left"].set_bounds(ytop, ax.get_ylim()[1])
    ax.plot([0], [ytop], transform=ax.get_yaxis_transform(), marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none",
            color=MUTED, markeredgewidth=0.7, clip_on=False, zorder=7)
    ax.axhline(ysep, color=MUTED, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)


def v1_legend(fig, rows, **kw):
    """one legend below the axes; rows = [(handles, labels), ...] of equal length, read row by row (matplotlib fills the
    columns first, so the entries are reordered); a tuple of handles is drawn side by side in one entry"""
    nc = len(rows[0][0])
    assert all(len(h) == nc and len(l) == nc for h, l in rows)
    hs = [rows[i][0][j] for j in range(nc) for i in range(len(rows))]
    ls = [rows[i][1][j] for j in range(nc) for i in range(len(rows))]
    d = dict(handlelength=2.2, handletextpad=0.4, columnspacing=1.2)
    d.update(kw)
    top = legend_rows(fig, [(hs, ls, nc)], handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None, pad=0.0)}, **d)
    clear_legend(fig, top)


def v1_save(name, fig):
    size = V1_SIZE[name]
    fmin = min_font(fig)
    save(fig, name, size=size, png=True)
    w = V1_WIDTH[name] or size[0]
    fig_report("F6", name, size, fmin, w, "included at " + ("\\columnwidth" if V1_WIDTH[name] else "natural size"))


def fig_states_v2():
    """fig:states (Appendix F): rate over the automaton states n for a sequence and a Kleene pattern, and peak bytes for
    the Kleene pattern (results/e4_states.json; tau = 2*10^4, 16 event types; experiments/plots.py, fig_states).
    RowStack, RowStack-RT and the other float plans run on ext. float; Inverse on 128-bit integers (sequence) and on big
    integers (Kleene)."""
    recs = v1res("e4_states")
    S = defaultdict(list)
    for r in recs:
        if valid(r):
            S[(r["kind"], "inverse/" + r["num"] if r["engine"] == "inverse" else r["engine"])].append(r)
    assert all(r["num"] == "xfloat" for (_, k), rs in S.items() if not k.startswith("inverse") for r in rs)
    keys = ["perstart", "generic", "rowstack", "rowstackrt", "inverse/u128", "inverse/bigint"]
    size = V1_SIZE["fig_states"]
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 3, figsize=(size[0] / 72, size[1] / 72))
        for ax, kind, y in zip(axes, ("sequence", "kleene", "kleene"), ("throughput", "throughput", "peak_bytes")):
            for k in keys:
                draw(ax, k, [(r["states"], r[y], steady(r)) for r in S.get((kind, k), [])])
            style_ax(ax)
            ax.set_xticks([3, 5, 9, 17])
            ax.set_xticklabels(["3", "5", "9", "17"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(2.7, 19)
            yrate(ax, None)
            ax.set_xlabel("DFA states $n$")           # as Figures burst and the other state axes
        axes[0].set_ylabel("events/s")
        axes[2].set_ylabel("peak bytes")
        axes[0].set_title("(a) sequence $E_1 E_2 \\cdots E_\\ell$")
        axes[1].set_title("(b) Kleene $E_1 E_2^{+} \\cdots E_{\\ell-1}^{+} E_\\ell$")
        axes[2].set_title("(c) peak engine state, pattern of (b)")
        fig.subplots_adjust(wspace=0.36, bottom=0.3)
        v1_legend(fig, [([proxy(k) for k in keys[:3]], [STY[k][0] for k in keys[:3]]),
                        ([proxy(k) for k in keys[3:]], [STY[k][0] for k in keys[3:]])])
        v1_save("fig_states", fig)
    rt = {r["states"]: r for r in S[("kleene", "rowstackrt")]}
    g = {r["states"]: r for r in S[("kleene", "generic")]}
    n = max(rt)
    v1check("fig_states", {"statesMax": str(n), "statesRtAtMax": human_v1(rt[n]["throughput"]),
                           "statesGenericAtMax": human_v1(g[n]["throughput"]),
                           "statesRatioAtMax": f"{rt[n]['throughput'] / g[n]['throughput']:.1f}",
                           "statesMemRatioAtMax": f"{g[n]['peak_bytes'] / rt[n]['peak_bytes']:.0f}"})


def fig_recall_v2():
    """fig:recall (Appendix F): log10 of the count a summary reports over the true count on NASDAQ, median over the
    evaluation timestamps with a non-zero true count (results/e1_suse_nasdaq.json; authors' code of SuSe, which also
    computes its FIFO and random summaries; experiments/plots.py, fig_recall).  The true count comes from Inverse.
    A median of 0 reported (no match in the summary) has log -infinity: drawn in the row below the break."""
    recs = v1res("e1_suse_nasdaq")
    assert {r["exact_engine"] for r in recs} == {"inverse"}
    QS = [("A(B|G)*A", "(a) NASDAQ, $A(B|G)^{*}A$"), ("A*G(A|B)*G*A", "(b) NASDAQ, $A^{*}G(A|B)^{*}G^{*}A$")]
    NEG, SEP, YTOP, YLO, YHI = -32.5, -29.6, -28.3, -34.6, 3.5
    fin = [r[s]["median_log10_recall"] for r in recs for s in ("suse", "fifo", "random")]
    assert all(v is not None for v in fin) and min(v for v in fin if v != float("-inf")) > YTOP + 0.6
    size = V1_SIZE["fig_recall"]
    zeros = defaultdict(int)
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 2, figsize=(size[0] / 72, size[1] / 72), sharey=True)
        for ax, (q, title) in zip(axes, QS):
            rows = sorted((r for r in recs if r["query"] == q), key=lambda r: (r["tau"], r["summary"]))
            xs = list(range(len(rows)))
            ax.axhline(0, color=GREEN, linewidth=1.1, zorder=2)
            for s, (lab, mk, dx) in SUM_STY.items():
                v = [r[s]["median_log10_recall"] for r in rows]
                zeros[s] += sum(1 for y in v if y == float("-inf"))
                ax.plot([x + dx for x in xs], [NEG if y == float("-inf") else y for y in v], linestyle="none", marker=mk,
                        color=MUTED, markersize=5.2, markeredgewidth=1.0, zorder=4)
            v = [r["suse"]["median_log10_recall"] for r in rows]
            zeros["suse"] += sum(1 for y in v if y == float("-inf"))
            ax.plot(xs, [NEG if y == float("-inf") else y for y in v], linestyle="none", marker=STY["suse"][2],
                    color=STY["suse"][1], markersize=5.6, markeredgewidth=1.2, zorder=5)
            ax.set_xlim(-0.6, len(rows) - 0.4)
            ax.set_ylim(YLO, YHI)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(r["summary"]) for r in rows])
            taus = sorted({r["tau"] for r in rows})
            for t in taus:
                ix = [x for x, r in zip(xs, rows) if r["tau"] == t]
                ax.annotate(f"$\\tau$ = {t}", xy=(sum(ix) / len(ix), 0), xycoords=("data", "axes fraction"), xytext=(0, -11.5),
                            textcoords="offset points", ha="center", va="top", fontsize=7.0)
                if ix[0] > 0:
                    ax.axvline(ix[0] - 0.5, color=GRID, linewidth=0.6, zorder=0)
            ax.set_yticks([0, -10, -20, NEG])
            ax.set_yticklabels(["0", "$-10$", "$-20$", "$-\\infty$"])
            ax.grid(True, axis="y")
            ax.tick_params(length=2.2, width=0.5)
            ax.set_xlabel("summary size $|S|$, grouped by window $\\tau$", labelpad=10.5)
            ax.set_title(title)
            break_row(ax, YTOP, SEP)
        axes[1].tick_params(axis="y", length=0)
        axes[0].set_ylabel("$\\log_{10}$(reported / true)")
        fig.subplots_adjust(wspace=0.06, bottom=0.3)
        hs = [Line2D([], [], linestyle="none", marker=STY["suse"][2], color=STY["suse"][1], markersize=5.6, markeredgewidth=1.2)]
        hs += [Line2D([], [], linestyle="none", marker=mk, color=MUTED, markersize=5.2, markeredgewidth=1.0) for _, mk, _ in SUM_STY.values()]
        hs += [Line2D([], [], color=GREEN, linewidth=1.1)]
        v1_legend(fig, [(hs, [STY["suse"][0]] + [lab for lab, _, _ in SUM_STY.values()] + ["true count (Inverse, exact)"])])
        v1_save("fig_recall", fig)
    med = [r["suse"]["median_log10_recall"] for r in recs]
    v1check("fig_recall", {"suseConfigs": str(len(recs)), "suseRecallWorst": f"{min(med):.0f}",
                           "suseRecallBest": "0.0" if f"{max(med):.1f}" == "-0.0" else f"{max(med):.1f}",
                           "suseRecallBelowFive": str(sum(1 for m in med if m <= -5)),
                           "recallPointsMin": str(min(r["points"] for r in recs)), "recallPointsMax": str(max(r["points"] for r in recs))})
    print(f"[F6] fig_recall: medians of 0 reported (row -inf), of {len(recs)} configurations: " + ", ".join(f"{s} {n}" for s, n in zeros.items()))


def fig_vsh_v2():
    """fig:vsh (Appendix F): vector smooth histograms against the buffered exact engines, span semantics: ratio relation
    on ABC (results/e7_smooth.json; exact: Inverse on 128-bit integers), power relation on A(B|C)*D
    (results/e9_magnitude.json; exact: RowStack-RT, ext. float).  (a), (b) peak bytes; (c) interval width (ratio: upper
    over lower bound minus one; power: one minus the ratio of the exponents), width 0 (a single point) in the row below
    the break; (d) rate of the exact engines and of the histograms with beta = eps = 0.01 (experiments/plots.py, fig_vsh;
    the vsh* and mag* macros stay with v1_repair)."""
    fin, kle = v1res("e7_smooth"), v1res("e9_magnitude")
    qf, qk = "ABC", "A(B|C)*D"

    def ser(data, q, eng, key=None, val=None):
        return sorted(((r["tau"], r) for r in data if r["query"] == q and r["engine"] == eng and valid(r)
                       and (key is None or r.get(key) == val)), key=lambda p: p[0])
    exf, exk = ser(fin, qf, "inverse"), ser(kle, qk, "rowstackrt")
    assert {r["num"] for _, r in exf} == {"u128"} and {r["num"] for _, r in exk} == {"xfloat"}
    rat = {b: ser(fin, qf, "vsh", "beta", b) for b in (0.1, 0.01, 0.001)}
    pw = {e: ser(kle, qk, "vsh", "eps", e) for e in (0.1, 0.01)}
    ZROW, ZSEP, ZTOP = 3.2e-5, 6.5e-5, 1.15e-4      # (c): row for width 0, separator, end of the spine
    size = V1_SIZE["fig_vsh"]

    def vline(ax, pts, a, rel, line=True):
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=VSH_SHADE[a], linestyle=VSH_LS[rel] if line else "none",
                    linewidth=1.1, marker=STY["vsh"][2], markersize=STY["vsh"][5], markerfacecolor=VSH_SHADE[a],
                    markeredgecolor=VSH_EDGE[a], markeredgewidth=0.7, zorder=4 if a != 0.001 else 5)

    def vproxy(a, rel):
        return Line2D([], [], color=VSH_SHADE[a], linestyle=VSH_LS[rel], linewidth=1.1, marker=STY["vsh"][2],
                      markersize=STY["vsh"][5], markerfacecolor=VSH_SHADE[a], markeredgecolor=VSH_EDGE[a], markeredgewidth=0.7)
    zero_at = defaultdict(list)          # tau -> accuracies with width 0 there (drawn side by side in the row)
    for a, rs in rat.items():
        for t, r in rs:
            if r["width"] == 0:
                zero_at[t].append(a)
    with plt.rc_context(BODY_RC):
        fig, axes = plt.subplots(1, 4, figsize=(size[0] / 72, size[1] / 72))
        draw(axes[0], "inverse/u128", [(t, r["peak_bytes"], steady(r)) for t, r in exf])
        for a, rs in rat.items():
            vline(axes[0], [(t, r["peak_bytes"]) for t, r in rs], a, "ratio")
        draw(axes[1], "rowstackrt", [(t, r["peak_bytes"], steady(r)) for t, r in exk])
        for a, rs in pw.items():
            vline(axes[1], [(t, r["peak_bytes"]) for t, r in rs], a, "power")
        ax = axes[2]
        for a, rs in rat.items():
            vline(ax, [(t, r["width"]) for t, r in rs if r["width"] > 0], a, "ratio")
        for a, rs in pw.items():
            assert all(r["width"] > 0 for _, r in rs)
            vline(ax, [(t, r["width"]) for t, r in rs], a, "power")
        for t, acc in zero_at.items():   # coinciding points of the row side by side, a factor 1.8 apart, centred on tau
            for j, a in enumerate(sorted(acc, reverse=True)):
                vline(ax, [(t * 1.8 ** (j - (len(acc) - 1) / 2), ZROW)], a, "ratio", line=False)
        draw(axes[3], "inverse/u128", [(t, r["throughput"], steady(r)) for t, r in exf])
        draw(axes[3], "rowstackrt", [(t, r["throughput"], steady(r)) for t, r in exk])
        vline(axes[3], [(t, r["throughput"]) for t, r in rat[0.01]], 0.01, "ratio")
        vline(axes[3], [(t, r["throughput"]) for t, r in pw[0.01]], 0.01, "power")
        for ax in axes:
            style_ax(ax)
            ax.set_xlim(600, 1.7e7)
            ktick(ax, [10 ** 3, 10 ** 5, 10 ** 7])
            ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=10))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel("window $\\tau$ (events)")
        for ax in (axes[0], axes[1], axes[3]):
            yrate(ax, None)
        axes[3].set_ylim(5e6, 3e8)
        axes[3].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax = axes[2]
        ax.set_ylim(2.2e-5, 0.4)
        ax.set_yticks([1e-3, 1e-2, 1e-1, ZROW])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v < 1e-4 else _tick(v)))
        ax.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([m * 10.0 ** e for e in (-4, -3, -2) for m in range(2, 10)
                                                                    if 1.15e-4 < m * 10.0 ** e < 0.4]))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        break_row(ax, ZTOP, ZSEP)
        axes[0].set_ylabel("peak bytes")
        axes[2].set_ylabel("width")
        axes[3].set_ylabel("events/s")
        axes[0].set_title("(a) memory, $ABC$")
        axes[1].set_title("(b) memory, $A(B|C)^{*}D$")
        axes[2].set_title("(c) interval width")
        axes[3].set_title("(d) throughput")
        fig.subplots_adjust(wspace=0.5, bottom=0.3)
        rows = [([proxy("inverse/u128"), tuple(vproxy(a, "ratio") for a in (0.1, 0.01, 0.001))],
                 ["Inverse, 128-bit ($ABC$)", "VSH, ratio ($ABC$), $\\beta$ = 0.1, 0.01, 0.001"]),
                ([proxy("rowstackrt"), tuple(vproxy(a, "power") for a in (0.1, 0.01))],
                 ["RowStack-RT ($A(B|C)^{*}D$)", "VSH, power ($A(B|C)^{*}D$), $\\varepsilon$ = 0.1, 0.01"])]
        v1_legend(fig, rows, handlelength=3.4)
        v1_save("fig_vsh", fig)
    big = max(t for t, _ in exf)
    e, v = dict(exf)[big], dict(rat[0.01])[big]
    ek = dict(exk)[big]
    M("magDigitCount", f"{math.floor(ek['total_log2'] * math.log10(2)) + 1:,}".replace(",", "{,}"),
      f"e9_magnitude.json {qk}, tau {big:g}, rowstackrt: decimal digits of the count, floor(log10 N) + 1 = floor({ek['total_log2'] * math.log10(2):.2f}) + 1 (v1 magDigits rounds log10 N)")
    got = {"vshTauMax": f"10^{{{round(math.log10(big))}}}", "vshExactMB": f"{e['peak_bytes'] / 2 ** 20:.0f}",
           "vshKB": f"{v['peak_bytes'] / 1024:.0f}", "vshMemRatio": f"{e['peak_bytes'] / v['peak_bytes']:,.0f}".replace(",", "{,}"),
           "vshThr": human_v1(v["throughput"]), "vshExactThr": human_v1(e["throughput"])}
    for a, tag in ((0.01, "Fine"), (0.1, "Coarse")):
        m = dict(pw[a])[big]
        got[f"mag{tag}KB"] = f"{m['peak_bytes'] / 1024:.0f}"
        got[f"mag{tag}Ratio"] = f"{ek['peak_bytes'] / m['peak_bytes']:,.0f}".replace(",", "{,}")
    got["magExactMB"] = f"{ek['peak_bytes'] / 2 ** 20:.0f}"
    v1check("fig_vsh", got)
    print(f"[F6] fig_vsh: width 0 (row '0' of (c)) at " + "; ".join(f"tau {t:g}: beta {', '.join(f'{a:g}' for a in sorted(acc, reverse=True))}"
                                                                for t, acc in sorted(zero_at.items())))


def fig_ooo_v2():
    """fig:ooo (Appendix F, v1 methodology): rate of the out-of-order engine for A(B|C)*D (window semantics, tau = 10^5,
    one result per arriving event) over the share of late events, one line per largest lateness (100, 1,000, 10,000
    time units); RowStack-RT on the ordered stream (in-order bound); a slack buffer of the same bound before RowStack-RT
    at 10% late events (results withheld for the bound).  results/e11_ooo.json; experiments/plots.py, fig_ooo."""
    recs = v1res("e11_ooo")
    q = "A(B|C)*D"
    R = [r for r in recs if r["query"] == q]
    base = [r for r in R if r["mode"] == "inorder"]
    zero = [r for r in R if r["mode"] == "ooo" and r["late_pct"] == 0]
    ks = sorted((r["max_late"], r["throughput"]) for r in R if r["mode"] == "kslack")
    assert len(base) == 1 and len(zero) == 1 and {r["late_pct"] for r in R if r["mode"] == "kslack"} == {10}
    base, zero = base[0], zero[0]
    pcts, lates = [0, 1, 10, 50], [100, 1000, 10000]
    d = {(r["late_pct"], r["max_late"]): r for r in R if r["mode"] == "ooo"}
    size = V1_SIZE["fig_ooo"]

    def oproxy(ml):
        return Line2D([], [], color=OOO_SHADE[ml], linestyle=OOO_LS[ml], linewidth=1.1, marker=OOO_MK, markersize=5.2,
                      markerfacecolor=OOO_SHADE[ml], markeredgecolor=OOO_EDGE[ml], markeredgewidth=0.6)
    with plt.rc_context(BODY_RC):
        fig, ax = plt.subplots(figsize=(size[0] / 72, size[1] / 72))
        ax.axhline(base["throughput"], color=BLUE, linewidth=STY["rowstackrt"][4], zorder=2)
        for ml in lates:
            pts = [(0, zero["throughput"])] + [(i, d[(p, ml)]["throughput"]) for i, p in enumerate(pcts) if p]
            ax.plot(*zip(*pts), color=OOO_SHADE[ml], linestyle=OOO_LS[ml], linewidth=1.1, marker=OOO_MK, markersize=5.2,
                    markerfacecolor=OOO_SHADE[ml], markeredgecolor=OOO_EDGE[ml], markeredgewidth=0.6, zorder=4 + lates.index(ml))
        for j, (ml, t) in enumerate(ks):    # left to right: bound 100, 1,000, 10,000; the outer two labelled
            ax.plot([2 + 0.17 * (j - 1)], [t], linestyle="none", marker=STY["rowstackrt"][2], color=BLUE,
                    markersize=STY["rowstackrt"][5], markeredgewidth=0.7, zorder=8)
            if j != 1:
                ax.text(2 + 0.17 * (j - 1) + 0.07 * (j - 1), t, f"$\\lambda$ = {ml:,}", ha="left" if j else "right", va="center",
                        fontsize=7.0, color=INK)
        ax.set_xticks(range(len(pcts)))
        ax.set_xticklabels([f"{p}%" for p in pcts])
        ax.set_xlim(-0.25, len(pcts) - 0.75)
        ax.set_xlabel("share of late events")
        ax.set_ylim(0, 23.5e6)
        ax.set_yticks([0, 5e6, 10e6, 15e6, 20e6])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:.0f}M"))
        ax.set_ylabel("events/s")
        ax.grid(True, axis="y")
        ax.tick_params(length=2.2, width=0.5)
        fig.subplots_adjust(bottom=0.3)
        rows = [([Line2D([], [], color=BLUE, linewidth=STY["rowstackrt"][4])], ["RowStack-RT, events in order"]),
                ([Line2D([], [], linestyle="none", marker=STY["rowstackrt"][2], color=BLUE, markersize=STY["rowstackrt"][5])],
                 ["slack buffer + RowStack-RT (results delayed by $\\lambda$)"]),
                ([tuple(oproxy(ml) for ml in lates)], ["out-of-order engine, lateness $\\leq \\lambda$ = 100, 1,000, 10,000"])]
        v1_legend(fig, rows, handlelength=3.6)
        v1_save("fig_ooo", fig)
    th = {p: [d[(p, ml)]["throughput"] for ml in lates] for p in (1, 10, 50)}
    v1check("fig_ooo", {"oooInorder": human_v1(base["throughput"]), "oooZero": human_v1(zero["throughput"]),
                        "oooOneMin": human_v1(min(th[1])), "oooOneMax": human_v1(max(th[1])),
                        "oooTenMin": human_v1(min(th[10])), "oooTenMax": human_v1(max(th[10])),
                        "oooFiftyMin": human_v1(min(th[50])), "oooFiftyMax": human_v1(max(th[50])),
                        "oooKslackMin": human_v1(min(t for _, t in ks)), "oooKslackMax": human_v1(max(t for _, t in ks))})


def sec_v1_figs():
    """F6: the four v1 figures of extended2, each on its own (one that fails leaves the others and the old file)"""
    for fn in (fig_states_v2, fig_recall_v2, fig_vsh_v2, fig_ooo_v2):
        try:
            fn()
        except Exception as e:
            FAILED.append(f"{fn.__name__}: {type(e).__name__}: {e}")
            print(f"[FAILED] {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)


# ======================================================================================================= v1 (Repair A)
def table_regime_v2(mod):
    """v2 rows of paper2/table_regime.tex and the regGap* macros, overriding what the unchanged v1 code of
    experiments/plots.py writes (v1 paper unchanged).  The v1 code prints the true and the reported count with an
    integer exponent but the certified interval with one decimal, so a printed true count can lie outside the printed
    interval (10^{73} next to [10^{73.2}, 10^{73.2}]); its thousands-separator replacement also turns the interval's
    comma into {,}; and it takes the gaps from the rounded exponents (149 - 142 = 7 for a gap of 6.2).  Here every
    exponent has one decimal (rounding is monotone, so a true count inside the interval prints inside it), the
    separator is applied to tau and m only, and the gaps are rounded once, from the unrounded exponents."""
    recs = mod.load("e10_summary_regime")
    if not recs:
        return
    sep = lambda n: f"{n:,}".replace(",", "{,}")
    lines = []
    for r in recs:
        v = r["vsh_0.01"]
        if not v["lo_log10"] <= r["truth_final_log10"] <= v["hi_log10"]:
            NOTES.append(f"table_regime_v2: tau {r['tau']}: final true count outside the final certified interval")
        lines.append(f"{sep(r['tau'])} & {sep(r['window'])} & $10^{{{r['truth_final_log10']:.1f}}}$ & "
                     f"$10^{{{r['suse_final_log10']:.1f}}}$ & {mod.human(r['suse_throughput'])} & "
                     f"$[10^{{{v['lo_log10']:.1f}}}, 10^{{{v['hi_log10']:.1f}}}]$ & {v['bytes'] / 1024:.0f} & "
                     f"{mod.human(v['throughput'])} & {r['exact_bytes'] / 1024:.0f} & {mod.human(r['exact_throughput'])} \\\\")
    with open(os.path.join(PAPER, "table_regime.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    gap = lambda r: r["truth_final_log10"] - r["suse_final_log10"]
    over = [r for r in recs if r["window"] > r["summary"]]   # windows that hold more relevant events than the summary
    mod.macro("regGapMin", f"{min(map(gap, over)):.0f}"); mod.macro("regGapMax", f"{max(map(gap, over)):.0f}")
    mod.macro("regGapFit", "/".join(f"{gap(r):.0f}" for r in recs if r["window"] <= r["summary"]))
    print("wrote table_regime.tex (v2 rows: one-decimal exponents; gaps from unrounded exponents)")


def v1_repair():
    """Regenerate table_regime and the vsh/mag/reg/reps macros of paper2/numbers.tex from the re-measured v1 results with
    the unchanged code of experiments/plots.py; writes only into paper2/.  The figure that the v1 code draws with the vsh
    macros goes into a temporary directory: paper2/figs/fig_vsh.{pdf,png} is drawn by fig_vsh_v2 (F6)."""
    path = os.path.join(ROOT, "experiments", "plots.py")
    changes = []
    with matplotlib.rc_context():
        spec = importlib.util.spec_from_file_location("plots_v1", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "paper"))
            mod.FIG = tmp               # the v1 fig_vsh -> tmp (discarded); its macros are kept below
            mod.ROOT = tmp              # table_regime -> tmp/paper/table_regime.tex (RES stays results/)
            mod.fig_vsh()
            mod.table_regime()
            mod.repetitions()
            shutil.copyfile(os.path.join(tmp, "paper", "table_regime.tex"), os.path.join(PAPER, "table_regime.tex"))
    print("wrote table_regime.tex (v1 code, Repair A records)")
    table_regime_v2(mod)
    nt = os.path.join(PAPER, "numbers.tex")
    lines = open(nt).read().splitlines()
    out = []
    for ln in lines:
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", ln)
        if m and re.match(r"(vsh|mag|reg|reps)[A-Z]", m.group(1)) and m.group(1) in mod.MACROS:
            new = str(mod.MACROS[m.group(1)])
            if new != m.group(2):
                changes.append((m.group(1), m.group(2), new))
                ln = f"\\newcommand{{\\{m.group(1)}}}{{{new}}}"
        out.append(ln)
    missing = [k for k in mod.MACROS if re.match(r"(vsh|mag|reg|reps)[A-Z]", k) and not any(f"\\newcommand{{\\{k}}}" in l for l in lines)]
    # the record of what Repair A changed: against the v1 paper's numbers.tex (read only), stable across re-runs
    v1 = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(os.path.join(ROOT, "paper", "numbers.tex")).read()))
    changes = [(k, v1[k], str(mod.MACROS[k])) for k in sorted(mod.MACROS) if re.match(r"(vsh|mag|reg|reps)[A-Z]", k)
               and k in v1 and v1[k] != str(mod.MACROS[k])]
    with open(nt, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"numbers.tex: {len(changes)} v1 macro values differ from paper/numbers.tex: " + ", ".join(f"{k} {o} -> {n}" for k, o, n in changes))
    return changes, missing


# ============================================================================================================ output
def write_numbers(stub):
    p = os.path.join(PAPER, "numbers2.tex")
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(p, "w") as f:
        f.write(f"% generated by experiments/v2/plots2.py ({'--stub' if stub else 'results: ' + os.path.relpath(RES, ROOT)}) on {now}; do not edit.\n")
        f.write(f"% Abax-Opt of a partitioned query = engine {ABAX_OPT_KEYED} (decision D1).  Stubs print in red.\n")
        f.write("\\providecommand{\\guardstale}[1]{\\textcolor{red}{[stale guard: #1]}}\n")
        f.write("% ---- guards (true: the primary claim holds); numbers in paper2/claims2.json\n")
        for g in GUARDS:
            v, nums, rule = GVAL.get(g, (True, None, "stub"))
            f.write(f"\\newif\\ifGuard{g} \\Guard{g}{'true' if v else 'false'} % {rule}{'' if nums is not None else ' [STUB: not computed]'}\n")
        for row in MACROS:
            f.write(f"% ---- {row[0]}\n")
            for n in row[1:]:
                if n in VAL:
                    v, src = VAL[n]
                    f.write(f"\\newcommand{{\\{n}}}{{{v}}} % {src}\n")
                else:
                    f.write(f"\\newcommand{{\\{n}}}{{\\textcolor{{red}}{{\\texttt{{{n}}}}}}} % STUB\n")
    print(f"wrote numbers2.tex ({len(VAL)} of {len(MACRO_NAMES)} macros computed, {len(GVAL)} of {len(GUARDS)} guards)")


def placeholders(stub):
    for t, n in TABLES.items():
        if t not in WRITTEN["tables"]:      # not produced by this run: a red placeholder row, never stale rows
            with open(os.path.join(PAPER, t + ".tex"), "w") as f:
                f.write("% generated by experiments/v2/plots2.py: placeholder (stub)\n")
                f.write(f"\\multicolumn{{{n}}}{{c}}{{\\textcolor{{red}}{{stub: {t}}}}} \\\\\n")
    for name in FIGURES:
        p = os.path.join(FIG, name + ".pdf")
        if name not in WRITTEN["figures"] and not os.path.exists(p):
            fig = plt.figure(figsize=(3.33, 1.4))
            fig.text(0.5, 0.5, f"stub: {name}", ha="center", va="center", color="red")
            fig.savefig(p)
            plt.close(fig)
            print("wrote placeholder figs/" + name + ".pdf")


def write_claims(stub, extra):
    D1 = ["realKeyedSettings", "realKeyedFilled", "realKeyedUnfilled", "realKeyedUnfilledSetting", "realKeyedOptMedian",
          "realKeyedOptMin", "realKeyedOptWithinFive", "realKeyedOptWithinTen", "realKeyedOptWithinFivePct",
          "realKeyedOptWithinTenPct", "realKeyedNearPct", "realKeyedWorstPriorSetting", "realKeyedWorstPriorRatio",
          "realKeyedWorstPriorPlan", "realKeyedWorstPriorChosen", "realKeyedCompactMemGainMax", "freshKeyedSettings",
          "freshKeyedOptMedian", "freshKeyedOptMin", "keysOptMedian", "keysCompactOverOptMin", "keysCompactOverOptMax"]
    c = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": "stub" if stub else "results", "results": os.path.relpath(RES, ROOT),
        "abax_opt_keyed": ABAX_OPT_KEYED,
        "guards": {g: {"value": GVAL.get(g, (True,))[0], "computed": g in GVAL,
                       "rule": GVAL[g][2] if g in GVAL else "stub", "numbers": GVAL[g][1] if g in GVAL else None} for g in GUARDS},
        "d1_macros": {n: {"value": VAL[n][0], "source": VAL[n][1]} for n in D1 if n in VAL},
        "macros": {n: {"value": VAL[n][0], "source": VAL[n][1]} for n in MACRO_NAMES if n in VAL},
        "stubs": [n for n in MACRO_NAMES if n not in VAL],
        "failed_sections": FAILED, "notes": NOTES, "figures": sorted(WRITTEN["figures"]), "tables": sorted(WRITTEN["tables"]),
    }
    c.update(extra)
    with open(os.path.join(PAPER, "claims2.json"), "w") as f:
        json.dump(c, f, indent=1, default=str)
    print("wrote claims2.json")


# ============================================================================================================= check
V2_PREFIX = r"(?:data|meth|cal|sel|scal|abl|real|fresh|alert|tail|burst|keys|cores|multi|dis|agg|mem|flink|enum)"
V1_PREFIX = r"(?:bench|cb|fifo|head|keyed|lat|mag|neg|num|ooo|ours|recall|reg|reps|sample|slide|states|suse|vsh|win)"
RETIRED = ("realCoreFlat realPriorOptRegretMax realPwSkipped freshCbDayOptMin freshCbDayOptMax freshRefineMin freshRefineMax "
           "burstPopTailChainBig burstPopTailMatBig burstTailRatioBig burstTailRatioSmall burstThrRatioMin burstThrRatioMax "
           "keysPwSkipFrom keysPwPredictedGB keysRtOverCompactMem keysCompactOverPwThrDense keysPwOverCompactThrSparse "
           "multiScaleSixteen multiPwOverRtMinute disOooExactAtReport disKslackOverOooMin disKslackOverOooMax disAtKExact "
           "disCbLatePct memExactOverSuseThrMin memExactOverSuseThrMax ablStepChunk ablRtCostPct").split()


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def check():
    defs2 = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\} %", open(os.path.join(PAPER, "numbers2.tex")).read()))
    guards2 = set(re.findall(r"\\newif\\ifGuard([A-Za-z]+)", open(os.path.join(PAPER, "numbers2.tex")).read()))
    defs1 = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(os.path.join(PAPER, "numbers.tex")).read()))
    main = open(os.path.join(PAPER, "main2.tex")).read()
    defsm = set(re.findall(r"\\(?:re)?newcommand\{?\\([A-Za-z]+)", main))
    files = sorted(f for f in glob.glob(os.path.join(PAPER, "*.tex")) if os.path.basename(f) not in ("numbers.tex", "numbers2.tex"))
    issues = defaultdict(list)
    used = defaultdict(list)
    used_g = defaultdict(list)
    for f in files:
        b = os.path.basename(f)
        raw = open(f).read().splitlines()
        for i, line in enumerate(raw, 1):
            ln = strip_comments(line)
            for n in re.findall(r"\\(" + V2_PREFIX + r"[A-Z][A-Za-z]*)", ln):
                used[n].append(f"{b}:{i}")
            for n in re.findall(r"\\(" + V1_PREFIX + r"[A-Z][A-Za-z]*)", ln):
                if n not in defs1 and n not in defs2 and n not in defsm:
                    issues["v1-pattern macro used but not defined in numbers.tex"].append(f"{b}:{i} \\{n}")
            for n in re.findall(r"\\ifGuard([A-Za-z]+)", ln):
                used_g[n].append(f"{b}:{i}")
            for n in re.findall(r"\\([A-Za-z]+)", ln):
                if n in RETIRED:
                    issues["retired macro used"].append(f"{b}:{i} \\{n}")
            for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", ln):
                p = os.path.join(PAPER, fig if fig.endswith(".pdf") or fig.endswith(".png") else fig + ".pdf")
                if not os.path.exists(p) and not os.path.exists(os.path.join(PAPER, fig + ".png")):
                    issues["figure file missing"].append(f"{b}:{i} {fig}")
            for t in re.findall(r"\\(?:tablerows|input)\{([^}]+)\}", ln):
                if t.startswith("table") and not os.path.exists(os.path.join(PAPER, t + ".tex")):
                    issues["table rows file missing"].append(f"{b}:{i} {t}")
        # guards without an else branch
        text = strip_comments("\n".join(raw))
        stack = []
        for m in re.finditer(r"\\(if[A-Za-z]*|else|fi)(?![A-Za-z])", text):
            tok = m.group(1)
            line = text.count("\n", 0, m.start()) + 1
            if tok.startswith("if"):
                if tok in ("iff", "ifthenelse"):
                    continue
                stack.append([tok, line, False])
            elif tok == "else":
                if stack:
                    stack[-1][2] = True
            else:
                if stack:
                    t, l0, has_else = stack.pop()
                    if t.startswith("ifGuard") and not has_else:
                        issues["guard without an else branch"].append(f"{b}:{l0} \\{t}")
        for t, l0, _ in stack:
            if t.startswith("ifGuard"):
                issues["guard without \\fi"].append(f"{b}:{l0} \\{t}")
    for n, locs in sorted(used.items()):
        if n not in defs2 and n not in defs1 and n not in defsm:
            issues["v2 macro used but not defined in numbers2.tex"].extend(f"{l} \\{n}" for l in locs)
        elif n in defs2 and "STUB" in defs2.get(n, "") or (n in defs2 and defs2[n].startswith("\\textcolor{red}")):
            issues["v2 macro used but still a stub"].extend(f"{l} \\{n}" for l in locs)
    for g, locs in sorted(used_g.items()):
        if g not in guards2:
            issues["guard used but not defined"].extend(f"{l} \\ifGuard{g}" for l in locs)
    unused = [n for n in defs2 if n not in used]
    unused_g = [g for g in guards2 if g not in used_g]
    digit = [n for n in defs2 if re.search(r"\d", n)]
    clash = [n for n in defs2 if n in defs1]
    if digit:
        issues["macro name with a digit"].extend(digit)
    if clash:
        issues["v1 macro name redefined in numbers2.tex"].extend(clash)
    print(f"check: {len(files)} files scanned; {len(defs2)} macros and {len(guards2)} guards defined in numbers2.tex; "
          f"{len(used)} distinct v2 macros used, {len(used_g)} guards used")
    for k, v in issues.items():
        print(f"[{k}] {len(v)}")
        for x in v[:60]:
            print("   ", x)
        if len(v) > 60:
            print(f"    ... {len(v) - 60} more")
    print(f"[v2 macros used] {len(used)}: " + "; ".join(f"\\{n} ({', '.join(l)})" for n, l in sorted(used.items())))
    print(f"[guards used] {len(used_g)}: " + "; ".join(f"\\ifGuard{n} ({', '.join(l)})" for n, l in sorted(used_g.items())))
    print(f"[defined and unused macros] {len(unused)}" + (": " + " ".join(unused[:400]) if unused else ""))
    print(f"[defined and unused guards] {len(unused_g)}" + (": " + " ".join(sorted(unused_g)) if unused_g else ""))
    if not issues and not unused and not unused_g:
        print("check: nothing to report")
    return issues, unused, unused_g


# ============================================================================================================== main
def main():
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--res", default=RES, help="directory of the v2 result files (default results/v2)")
    ap.add_argument("--no-v1", action="store_true", help="skip the Repair A regeneration of the v1 VSH outputs")
    a = ap.parse_args()
    RES = os.path.abspath(a.res)
    if a.check:
        check()
        return
    os.makedirs(FIG, exist_ok=True)
    extra = {}
    if not a.stub:
        files = all_files(RES)
        grid_flink = None
        for fn in (sec_data, lambda: sec_meth(files), sec_cal, sec_sel, sec_scal, sec_abl, sec_real, sec_fresh, sec_alerts,
                   sec_tail, sec_keys, fig_state_body, sec_v1_figs, sec_ooo, sec_mem, sec_agg, table_semantics_v2, sec_oos):
            try:
                fn()
            except Exception as e:
                name = getattr(fn, "__name__", "?")
                FAILED.append(f"{name}: {type(e).__name__}: {e}")
                print(f"[FAILED] {name}: {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
        try:
            grid_flink = sec_flink()
        except Exception as e:
            FAILED.append(f"sec_flink: {type(e).__name__}: {e}")
            print(f"[FAILED] sec_flink: {e}")
            traceback.print_exc(limit=3)
        try:
            sec_enum(grid_flink or [])
        except Exception as e:
            FAILED.append(f"sec_enum: {type(e).__name__}: {e}")
            print(f"[FAILED] sec_enum: {e}")
            traceback.print_exc(limit=3)
        if not a.no_v1:
            try:
                changes, missing = v1_repair()
                extra["v1_repair"] = {"changed": [{"macro": n, "old": o, "new": v} for n, o, v in changes], "not_in_numbers_tex": missing}
            except Exception as e:
                FAILED.append(f"v1_repair: {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
    placeholders(a.stub)
    write_numbers(a.stub)
    write_claims(a.stub, extra)
    stubs = [n for n in MACRO_NAMES if n not in VAL]
    if not a.stub:
        print(f"stubs left ({len(stubs)}): {' '.join(stubs)}")
        print(f"guards: " + ", ".join(f"{g}={'T' if GVAL[g][0] else 'F'}" for g in GUARDS if g in GVAL)
              + (f"; stub guards: {[g for g in GUARDS if g not in GVAL]}" if len(GVAL) < len(GUARDS) else ""))
        for n in NOTES:
            print("NOTE:", n)
        if FAILED:
            print("FAILED sections:", FAILED)


if __name__ == "__main__":
    main()
