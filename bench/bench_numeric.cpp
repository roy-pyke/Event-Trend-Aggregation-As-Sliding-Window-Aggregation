// Numerical behaviour of the number systems: every candidate engine runs in lock-step with an exact big-integer
// engine on the same sliding window and we record the relative error of the state-count row.
//
//   bench_numeric regex=... stream=... tau=... [limit=N] [samples=60]
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "common.hpp"

using namespace abax;

// relative error |cand - truth| / truth, computed on mantissa/exponent pairs (no overflow, ~1e-16 resolution)
static double rel_err(double cm, std::int64_t ce, const BigInt& truth) {
  if (truth == 0) return cm == 0.0 ? 0.0 : INFINITY;
  long te;
  const double tm = mpz_get_d_2exp(&te, truth.get_mpz_t());  // truth = tm * 2^te, tm in [0.5, 1)
  if (cm == 0.0 || !std::isfinite(cm)) return std::isfinite(cm) ? 1.0 : INFINITY;
  const std::int64_t d = ce - te;
  if (d > 1000 || d < -1000) return INFINITY;
  return std::fabs(std::ldexp(cm, static_cast<int>(d)) - tm) / tm;
}
static double rel_err(const XF& c, const BigInt& t) { return rel_err(c.m, c.e, t); }
static double rel_err(double c, const BigInt& t) {
  if (!std::isfinite(c)) return INFINITY;
  int e;
  const double m = std::frexp(c, &e);
  return rel_err(m, e, t);
}

struct Stat {
  std::string name;
  double max_err = 0, sum_err = 0;
  std::size_t n = 0, bad = 0, first_bad = 0;  // bad: error above 1e-6 (or non-finite)
  std::vector<std::pair<std::size_t, double>> series;
  void add(std::size_t i, double e, bool sample) {
    if (!(e <= 1e-6)) {
      if (!bad) first_bad = i;
      ++bad;
    }
    if (std::isfinite(e)) {
      max_err = std::max(max_err, e);
      sum_err += e;
      ++n;
    } else {
      max_err = INFINITY;
    }
    if (sample) series.emplace_back(i, e);
  }
};

template <class Eng>
static double row_err(const Automaton& A, Eng& eng, const BigInt* truth) {
  const auto* r = eng.row();
  double worst = 0;
  for (int q = 0; q < A.n; ++q) worst = std::max(worst, rel_err(r[q], truth[q]));
  return worst;
}

int main(int argc, char** argv) try {
  const bench::Args a(argc, argv);
  const std::string regex = a.str("regex");
  const std::uint64_t tau = a.u64("tau", 1000);
  const Automaton A = compile(regex);
  const auto ev = map_stream(bench::get_stream(a), A);
  const std::size_t samples = static_cast<std::size_t>(a.u64("samples", 60));
  const bool inv = Inverse<BigInt>::applicable(A, true);

  Inverse<BigInt> t_inv(A);
  RowStack<BigInt> t_rs(A);
  RowStackRT<XF> rt_xf(A);
  RowStack<XF> rs_xf(A);
  Inverse<XF> iv_xf(A);
  RowStackRT<double> rt_d(A);
  Inverse<double> iv_d(A);
  Stat s_rt{"rowstackrt/xfloat"}, s_rs{"rowstack/xfloat"}, s_ivx{"inverse/xfloat"}, s_rtd{"rowstackrt/double"}, s_ivd{"inverse/double"};

  Ring<WinEntry> win;
  std::size_t rel = 0, relevant_total = 0;
  for (const auto& e : ev) relevant_total += e.sym >= 0;
  const std::size_t every = std::max<std::size_t>(1, relevant_total / samples);
  double max_log2 = 0;
  for (const Event& e : ev) {
    if (e.sym < 0) continue;
    while (!win.empty() && e.ts - win.front().ts_value() > tau) {
      const int c = win.front().sym_value();
      if (inv) { t_inv.pop(c); iv_xf.pop(c); iv_d.pop(c); } else t_rs.pop(c);
      rt_xf.pop(c); rs_xf.pop(c); rt_d.pop(c);
      win.pop_front();
    }
    if (inv) { t_inv.push(e.sym); iv_xf.push(e.sym); iv_d.push(e.sym); } else t_rs.push(e.sym);
    rt_xf.push(e.sym); rs_xf.push(e.sym); rt_d.push(e.sym);
    win.push_back(WinEntry(e.ts, static_cast<std::uint8_t>(e.sym)));
    ++rel;
    const BigInt* truth = inv ? t_inv.row() : t_rs.row();
    const bool sample = rel % every == 0;
    s_rt.add(rel, row_err(A, rt_xf, truth), sample);
    s_rs.add(rel, row_err(A, rs_xf, truth), sample);
    s_rtd.add(rel, row_err(A, rt_d, truth), sample);
    if (inv) {
      s_ivx.add(rel, row_err(A, iv_xf, truth), sample);
      s_ivd.add(rel, row_err(A, iv_d, truth), sample);
    }
    for (int q = 0; q < A.n; ++q) max_log2 = std::max(max_log2, NumTraits<BigInt>::log2(truth[q]));
  }
  std::printf("{\"bench\":\"numeric\",\"regex\":\"%s\",\"tau\":%llu,\"relevant\":%zu,\"finite\":%s,\"max_count_log2\":%.3f,\"engines\":[", bench::json_escape(regex).c_str(),
              static_cast<unsigned long long>(tau), rel, A.finite_language ? "true" : "false", max_log2);
  bool first = true;
  for (const Stat* s : {&s_rt, &s_rs, &s_rtd, &s_ivx, &s_ivd}) {
    if (!inv && (s == &s_ivx || s == &s_ivd)) continue;
    std::printf("%s{\"name\":\"%s\",\"max_err\":%s,\"mean_err\":%.3e,\"bad\":%zu,\"first_bad\":%zu,\"series\":[", first ? "" : ",", s->name.c_str(),
                std::isfinite(s->max_err) ? ([&] { static char b[40]; std::snprintf(b, sizeof b, "%.3e", s->max_err); return b; }()) : "\"inf\"",
                s->n ? s->sum_err / static_cast<double>(s->n) : 0.0, s->bad, s->first_bad);
    for (std::size_t i = 0; i < s->series.size(); ++i)
      std::printf("%s[%zu,%s]", i ? "," : "", s->series[i].first, std::isfinite(s->series[i].second) ? [&] { static char b[40]; std::snprintf(b, sizeof b, "%.3e", s->series[i].second); return b; }() : "\"inf\"");
    std::printf("]}");
    first = false;
  }
  std::printf("]}\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
