// Randomised differential tests: every engine against the exact big-integer recompute oracle.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include <deque>
#include <map>

#include "DABA.hpp"  // defines _IFDEBUG, which TwoStacksLite.hpp uses
#include "FiBA.hpp"
#include "TwoStacksLite.hpp"
#include "abax/ablation.hpp"
#include "abax/automaton.hpp"
#include "abax/baselines.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "abax/histogram.hpp"
#include "abax/num.hpp"
#include "abax/ooo.hpp"
#include "abax/sample.hpp"
#include "abax/semiring.hpp"
#include "abax/weighted.hpp"
#include "v2_common.hpp"

using namespace abax;

static long checks = 0;
#define REQUIRE(cond, ...)                                  \
  do {                                                      \
    ++checks;                                               \
    if (!(cond)) {                                          \
      std::fprintf(stderr, "FAILED %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                    \
      std::fprintf(stderr, "\n");                           \
      std::exit(1);                                         \
    }                                                       \
  } while (0)

static BigInt mod_pow2(const BigInt& v, unsigned bits) {
  BigInt r;
  mpz_fdiv_r_2exp(r.get_mpz_t(), v.get_mpz_t(), bits);
  return r;
}
static BigInt to_big(u64 v) {
  BigInt r;
  mpz_import(r.get_mpz_t(), 1, -1, sizeof v, 0, 0, &v);
  return r;
}
static BigInt to_big(u128 v) {
  u64 parts[2] = {static_cast<u64>(v), static_cast<u64>(v >> 64)};
  BigInt r;
  mpz_import(r.get_mpz_t(), 2, -1, sizeof(u64), 0, 0, parts);
  return r;
}

template <class Eng>
static void check_exact(const Automaton& A, Eng& eng, const BigInt* ref, const char* what, const std::string& rx) {
  const BigInt* r = eng.row();
  for (int q = 0; q < A.n; ++q) REQUIRE(r[q] == ref[q], "%s exact mismatch, regex %s state %d", what, rx.c_str(), q);
}
template <class Eng, class W>
static void check_wrap(const Automaton& A, Eng& eng, const BigInt* ref, unsigned bits, const char* what, const std::string& rx) {
  const W* r = eng.row();
  for (int q = 0; q < A.n; ++q) REQUIRE(to_big(r[q]) == mod_pow2(ref[q], bits), "%s wrap mismatch, regex %s state %d", what, rx.c_str(), q);
}
template <class Eng>
static void check_float(const Automaton& A, Eng& eng, const BigInt* ref, const char* what, const std::string& rx, double tol = 1e-9) {
  const auto* r = eng.row();
  for (int q = 0; q < A.n; ++q) {
    const double a = num_log2(r[q]), b = num_log2(ref[q]);
    if (std::isinf(b)) REQUIRE(std::isinf(a), "%s: expected zero, regex %s state %d", what, rx.c_str(), q);
    else REQUIRE(std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)) + tol, "%s float mismatch %.17g vs %.17g, regex %s state %d", what, a, b, rx.c_str(), q);
  }
}

static void test_fifo(const Automaton& A, const std::string& rx, std::mt19937_64& rng, int ops, double p_push) {
  Recompute<BigInt> oracle(A);
  GenericTwoStacks<BigInt> gts(A);
  RowStack<BigInt> rs1(A, 1), rs7(A, 7), rsa(A);  // rsa, rta: chunk size chosen per segment
  RowStackRT<BigInt> rt1(A, 1), rt5(A, 5), rta(A);
  RowStackRT<BigInt> rtv1(A, 0, 2, false);  // v1 behaviour (product of the middle segments kept as a matrix)
  RowStack<XF> rsx(A, 16);
  RowStackRT<XF> rtx(A, 8);
  RowStack<u64> rs64(A, 4);
  RowStackRT<u128> rt128(A, 3);
  PerStart<BigInt> ps(A);
  const bool stam = A.any_match;  // per-event counters are defined for skip-till-any-match only
  std::unique_ptr<PerEvent<BigInt>> pe(stam ? new PerEvent<BigInt>(A) : nullptr);
  const bool inv_big = Inverse<BigInt>::applicable(A, true), inv_wrap = Inverse<u64>::applicable(A, false);
  Inverse<BigInt> ivb(A);
  Inverse<u64> iv64(A);
  Inverse<u128> iv128(A);
  std::deque<int> win;
  std::uniform_real_distribution<double> U(0, 1);
  for (int t = 0; t < ops; ++t) {
    const bool do_push = win.empty() || U(rng) < p_push;
    if (do_push) {
      const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
      win.push_back(c);
      oracle.push(c); gts.push(c); rtv1.push(c); rs1.push(c); rs7.push(c); rsa.push(c); rt1.push(c); rt5.push(c); rta.push(c); rsx.push(c); rtx.push(c);
      rs64.push(c); rt128.push(c); ps.push(c);
      if (stam) pe->push(c);
      if (inv_big) ivb.push(c);
      if (inv_wrap) { iv64.push(c); iv128.push(c); }
    } else {
      const int c = win.front();
      win.pop_front();
      oracle.pop(c); gts.pop(c); rtv1.pop(c); rs1.pop(c); rs7.pop(c); rsa.pop(c); rt1.pop(c); rt5.pop(c); rta.pop(c); rsx.pop(c); rtx.pop(c);
      rs64.pop(c); rt128.pop(c); ps.pop(c);
      if (stam) pe->pop(c);
      if (inv_big) ivb.pop(c);
      if (inv_wrap) { iv64.pop(c); iv128.pop(c); }
    }
    std::vector<BigInt> ref(oracle.row(), oracle.row() + A.n);
    check_exact(A, gts, ref.data(), "generic-two-stacks", rx);
    check_exact(A, rs1, ref.data(), "row-stack(B=1)", rx);
    check_exact(A, rs7, ref.data(), "row-stack(B=7)", rx);
    check_exact(A, rt1, ref.data(), "row-stack-rt(B=1)", rx);
    check_exact(A, rt5, ref.data(), "row-stack-rt(B=5)", rx);
    check_exact(A, rsa, ref.data(), "row-stack(adaptive B)", rx);
    check_exact(A, rta, ref.data(), "row-stack-rt(adaptive B)", rx);
    check_exact(A, rtv1, ref.data(), "row-stack-rt(v1, matrix tail)", rx);
    REQUIRE(rt1.matmuls() == 0 && rt5.matmuls() == 0 && rta.matmuls() == 0, "row-stack-rt (row chain) performed a matrix product");
    check_exact(A, ps, ref.data(), "per-start", rx);
    if (stam) check_exact(A, *pe, ref.data(), "per-event", rx);
    check_float(A, rsx, ref.data(), "row-stack<XF>", rx);
    check_float(A, rtx, ref.data(), "row-stack-rt<XF>", rx);
    check_wrap<RowStack<u64>, u64>(A, rs64, ref.data(), 64, "row-stack<u64>", rx);
    check_wrap<RowStackRT<u128>, u128>(A, rt128, ref.data(), 128, "row-stack-rt<u128>", rx);
    if (inv_big) check_exact(A, ivb, ref.data(), "inverse<BigInt>", rx);
    if (inv_wrap) {
      check_wrap<Inverse<u64>, u64>(A, iv64, ref.data(), 64, "inverse<u64>", rx);
      check_wrap<Inverse<u128>, u128>(A, iv128, ref.data(), 128, "inverse<u128>", rx);
    }
    // k segments hold at least 2^k - 1 events
    REQUIRE((std::size_t{1} << rt5.segments()) <= win.size() + 1 && (std::size_t{1} << rta.segments()) <= win.size() + 1, "too many segments: %zu for window %zu", rt5.segments(), win.size());
    REQUIRE(rt1.late_sweeps() == 0 && rt5.late_sweeps() == 0 && rta.late_sweeps() == 0 && rtx.late_sweeps() == 0 && rt128.late_sweeps() == 0,
            "a background sweep or a chunk look-ahead was not finished in time");
  }
}

// window-semantics drivers: RowStackRT vs PerWindow vs Recompute, exact
static void test_window_drivers(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  const std::uint64_t w = 1 + rng() % 40, slide = 1 + rng() % w;
  std::vector<Event> ev;
  std::uint64_t ts = 0;
  for (int i = 0; i < 400; ++i) {
    ts += 1 + rng() % 3;
    const int s = static_cast<int>(rng() % static_cast<unsigned>(A.nsym + 1)) - 1;
    ev.push_back({ts, static_cast<std::int16_t>(s)});
  }
  std::vector<BigInt> a, b, c;
  Recompute<BigInt> e1(A);
  RowStackRT<BigInt> e2(A, 4);
  WindowQuery<Recompute<BigInt>, BigInt> q1(A, e1, w, slide);
  WindowQuery<RowStackRT<BigInt>, BigInt> q2(A, e2, w, slide);
  PerWindowQuery<BigInt> q3(A, w, slide);
  for (const auto& e : ev) {
    q1.on_event(e.ts, e.sym, [&](std::uint64_t, const BigInt& v) { a.push_back(v); });
    q2.on_event(e.ts, e.sym, [&](std::uint64_t, const BigInt& v) { b.push_back(v); });
    q3.on_event(e.ts, e.sym, [&](std::uint64_t, const BigInt& v) { c.push_back(v); });
  }
  q1.finish(ts, [&](std::uint64_t, const BigInt& v) { a.push_back(v); });
  q2.finish(ts, [&](std::uint64_t, const BigInt& v) { b.push_back(v); });
  q3.finish(ts, [&](std::uint64_t, const BigInt& v) { c.push_back(v); });
  REQUIRE(a.size() == b.size() && a.size() == c.size(), "driver output sizes differ");
  for (std::size_t i = 0; i < a.size(); ++i) {
    REQUIRE(a[i] == b[i], "window driver: row-stack-rt differs at %zu (regex %s, w=%llu, s=%llu)", i, rx.c_str(), (unsigned long long)w, (unsigned long long)slide);
    REQUIRE(a[i] == c[i], "window driver: per-window differs at %zu (regex %s, w=%llu, s=%llu)", i, rx.c_str(), (unsigned long long)w, (unsigned long long)slide);
  }
}

// vector smooth histogram, both closeness relations, floats and exact integers, against the exact oracle
template <class Num>
static void test_hist(const Automaton& A, const std::string& rx, std::mt19937_64& rng, Closeness mode, double param, bool exact_num) {
  const std::uint64_t tau = 5 + rng() % 300;
  Recompute<BigInt> oracle(A);
  Ring<WinEntry> win;
  SuffixHistogram<Num> sh(A, mode, param, tau, 4 + rng() % 40);
  std::uint64_t ts = 0;
  std::size_t max_b = 0, max_win = 1;
  const int steps = exact_num ? 500 : 1500;
  for (int i = 0; i < steps; ++i) {
    ts += rng() % 3;   // ties allowed
    const int s = static_cast<int>(rng() % static_cast<unsigned>(A.nsym + 1)) - 1;
    if (s >= 0) {
      sh.push(ts, s);
      oracle.push(s);
      win.push_back(WinEntry(ts, static_cast<std::uint8_t>(s)));
    }
    if (i % 5 == 0) {
      const std::uint64_t t0 = ts > tau ? ts - tau : 0;  // window = events with timestamp > t0
      while (!win.empty() && win.front().ts_value() <= t0) {
        oracle.pop(win.front().sym_value());
        win.pop_front();
      }
      max_win = std::max(max_win, win.size());
      const BigInt* truth = oracle.row();
      const Num *lo, *hi;
      const bool exact = sh.rows(t0, lo, hi);
      for (int q = 0; q < A.n; ++q) {
        const double lt = NumTraits<BigInt>::log2(truth[q]), ll = num_log2(lo[q]), lh = num_log2(hi[q]);
        const double tol = exact_num ? 0.0 : 1e-9 * std::max(1.0, std::fabs(lt));
        REQUIRE(std::isinf(lt) ? std::isinf(ll) : ll <= lt + tol, "hist: lower bound above the truth (regex %s, state %d)", rx.c_str(), q);
        REQUIRE(std::isinf(lh) ? std::isinf(lt) : lt <= lh + tol, "hist: upper bound below the truth (regex %s, state %d)", rx.c_str(), q);
        if (exact) REQUIRE(std::fabs(ll - lt) <= tol || (std::isinf(ll) && std::isinf(lt)), "hist: 'exact' answer differs (regex %s)", rx.c_str());
      }
      const double cl = num_log2(final_sum(A, lo)), ch = num_log2(final_sum(A, hi));
      if (!std::isinf(ch)) {
        if (mode == Closeness::Ratio) REQUIRE(cl >= ch + std::log2(1.0 - param) - 1e-9, "hist: ratio guarantee violated (regex %s): 2^%.6f vs 2^%.6f", rx.c_str(), cl, ch);
        else REQUIRE(cl >= (1.0 - param) * ch - 1e-9, "hist: power guarantee violated (regex %s): 2^%.6f vs 2^%.6f", rx.c_str(), cl, ch);
      }
      max_b = std::max(max_b, sh.boundaries());
    }
  }
  if (mode == Closeness::Power) {  // size bound of the magnitude theorem (boundaries right after a compaction, doubled between compactions)
    const double bound = 4.0 * A.n * (std::log(static_cast<double>(max_win) + 2.0) / param + 2.0) + 2 * 44 + 8;
    REQUIRE(static_cast<double>(max_b) <= bound, "hist: %zu boundaries exceed the bound %.0f (regex %s, window %zu)", max_b, bound, rx.c_str(), max_win);
  }
}

// steady-state behaviour of the de-amortised engine: fixed-size window, long run
static void test_rt_steady() {
  const Automaton A = compile("A(B|C)*D", "Z");
  for (std::size_t w : {1u, 2u, 3u, 7u, 64u, 1000u, 4097u}) {
    for (std::size_t chunk : {0u, 1u, 4u, 64u}) {  // 0: chunk size chosen per segment
      RowStackRT<u64> rt(A, chunk);
      RowStack<u64> ref(A, 16);
      std::mt19937_64 rng(w * 31 + chunk);
      std::deque<int> win;
      std::size_t max_seg = 0;
      for (std::size_t i = 0; i < 20 * w + 2000; ++i) {
        const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
        if (win.size() == w) {
          rt.pop(win.front()); ref.pop(win.front());
          win.pop_front();
        }
        rt.push(c); ref.push(c);
        win.push_back(c);
        if (i > 4 * w) max_seg = std::max(max_seg, rt.segments());
        for (int q = 0; q < A.n; ++q) REQUIRE(rt.row()[q] == ref.row()[q], "steady: mismatch w=%zu chunk=%zu", w, chunk);
      }
      REQUIRE(rt.late_sweeps() == 0, "steady: late sweep w=%zu chunk=%zu", w, chunk);
      REQUIRE(max_seg <= 2, "steady: %zu segments for fixed window %zu", max_seg, w);
    }
  }
}

// window whose length wanders between m0 and m1: k segments imply 2^(k-3) < m1 / (m0 + 1), and no work is ever late
static void test_rt_varying() {
  const Automaton A = compile("A(B|C)*D", "Z");
  for (std::size_t m0 : {1u, 5u, 100u, 3000u}) {
    for (std::size_t factor : {1u, 2u, 4u, 16u}) {
      const std::size_t m1 = m0 * factor + 1;
      for (std::size_t chunk : {0u, 3u}) {
        RowStackRT<u64> rt(A, chunk);
        RowStackRT<u64> rtv1(A, chunk, 2, false);
        RowStack<u64> ref(A, 16);
        std::mt19937_64 rng(m0 * 131 + factor * 7 + chunk);
        std::deque<int> win;
        std::size_t max_seg = 0;
        bool grow = true;
        const std::size_t steps = 60 * m1 + 4000;
        for (std::size_t i = 0; i < steps; ++i) {
          // long monotone phases (the adversarial case for the number of segments), with random jitter
          if (win.size() >= m1) grow = false;
          if (win.size() <= m0) grow = true;
          const bool push = win.size() <= m0 || (win.size() < m1 && (rng() % 8 == 0 ? !grow : grow));
          if (push) {
            const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
            rt.push(c); rtv1.push(c); ref.push(c);
            win.push_back(c);
          } else {
            rt.pop(win.front()); rtv1.pop(win.front()); ref.pop(win.front());
            win.pop_front();
          }
          for (int q = 0; q < A.n; ++q) REQUIRE(rt.row()[q] == ref.row()[q] && rtv1.row()[q] == ref.row()[q], "varying: mismatch m0=%zu m1=%zu chunk=%zu", m0, m1, chunk);
          if (i > 8 * m1) max_seg = std::max(max_seg, rt.segments());
        }
        REQUIRE(rt.late_sweeps() == 0, "varying: late work m0=%zu m1=%zu chunk=%zu", m0, m1, chunk);
        REQUIRE(rt.matmuls() == 0, "varying: the row chain performed a matrix product");
        REQUIRE(max_seg <= 2 || (std::size_t{1} << (max_seg - 3)) * (m0 + 1) < m1, "varying: %zu segments for window in [%zu, %zu]", max_seg, m0, m1);
      }
    }
  }
}

// does the DFA accept the subsequence of `syms` selected by `mask`?
static bool accepts_mask(const Automaton& A, const std::vector<std::uint8_t>& syms, unsigned mask) {
  int q = A.init;
  for (std::size_t i = 0; i < syms.size(); ++i) {
    if (!(mask >> i & 1)) continue;
    q = A.delta[syms[i]][q];
    if (q < 0) return false;
  }
  return A.is_final[q];
}

// uniform match sampling: every match of a tiny window must come up with frequency 1/K
static void test_sampling(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  const std::size_t m = 1 + rng() % 9;
  std::vector<std::uint8_t> syms(m);
  for (auto& c : syms) c = static_cast<std::uint8_t>(rng() % static_cast<unsigned>(A.nsym));
  std::vector<unsigned> matches;
  for (unsigned mask = 1; mask < (1u << m); ++mask)
    if (accepts_mask(A, syms, mask)) matches.push_back(mask);
  const std::size_t K = matches.size();
  if (K == 0) {
    REQUIRE(sample_match(A, syms.data(), m, rng).empty(), "sampling: a match was returned for a window without matches (%s)", rx.c_str());
    return;
  }
  if (K > 200) return;
  std::vector<int> freq(1u << m, 0);
  const int N = static_cast<int>(400 * K);
  for (int t = 0; t < N; ++t) {
    const auto pos = sample_match(A, syms.data(), m, rng);
    unsigned mask = 0;
    for (auto i : pos) mask |= 1u << i;
    REQUIRE(mask != 0 && accepts_mask(A, syms, mask), "sampling: returned position set is not a match (%s)", rx.c_str());
    ++freq[mask];
  }
  const double expect = static_cast<double>(N) / static_cast<double>(K), tol = 6.0 * std::sqrt(expect) + 1.0;
  for (unsigned mask : matches)
    REQUIRE(std::fabs(freq[mask] - expect) <= tol, "sampling: match frequency %d far from the uniform expectation %.1f (%s, K=%zu)", freq[mask], expect, rx.c_str(), K);
}

// semiring two-stacks (COUNT and SUM via dual numbers, MIN) against enumeration of the window
static void test_semiring(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  SemiringTwoStacks<Dual<BigInt>> sum(A);
  SemiringTwoStacks<MinSR> mn(A);
  std::deque<std::pair<std::uint8_t, int>> win;
  const std::size_t cap = 1 + rng() % 9;
  for (int t = 0; t < 40; ++t) {
    if (win.size() == cap || (!win.empty() && rng() % 4 == 0)) {
      win.pop_front(); sum.pop(); mn.pop();
    }
    const auto c = static_cast<std::uint8_t>(rng() % static_cast<unsigned>(A.nsym));
    const int v = static_cast<int>(rng() % 10);
    win.emplace_back(c, v);
    sum.push(c, Dual<BigInt>(BigInt(1), BigInt(v)));
    mn.push(c, MinSR::of(v));
    std::vector<std::uint8_t> syms;
    for (auto& e : win) syms.push_back(e.first);
    long cnt = 0, tot = 0, best = -1;
    for (unsigned mask = 1; mask < (1u << syms.size()); ++mask) {
      if (!accepts_mask(A, syms, mask)) continue;
      ++cnt;
      for (std::size_t i = 0; i < syms.size(); ++i)
        if (mask >> i & 1) {
          tot += win[i].second;
          if (best < 0 || win[i].second < best) best = win[i].second;
        }
    }
    Dual<BigInt> got = sum.accepted();
    if (A.is_final[A.init]) got.a -= 1;  // the empty position set
    REQUIRE(got.a == cnt && got.b == tot, "semiring: COUNT/SUM mismatch (%s)", rx.c_str());
    const MinSR gm = mn.accepted();
    if (cnt == 0) REQUIRE(gm.bot || std::isinf(gm.v), "semiring: MIN reported without a match (%s)", rx.c_str());
    else REQUIRE(!gm.bot && gm.v == static_cast<double>(best), "semiring: MIN mismatch (%s): %g vs %ld", rx.c_str(), gm.v, best);
  }
}

// out-of-order engine: events arrive with random lateness; the row must equal the recurrence over the events
// received so far, sorted by (timestamp, arrival)
static void test_ooo(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  const std::uint64_t span = 1 + rng() % 12, tau = 3 + rng() % 400, max_late = rng() % 60;
  const unsigned late_pct = static_cast<unsigned>(rng() % 60);
  OooWindow<BigInt> w(A, span);
  struct E { std::uint64_t ts; std::uint64_t arr; int sym; };
  std::vector<E> seen;
  std::uint64_t now = 10, max_ts = 0, last_t0 = 0, arr = 0;
  std::vector<BigInt> row(A.n);
  for (int i = 0; i < 700; ++i) {
    now += rng() % 3 + (rng() % 50 == 0 ? rng() % 200 : 0);  // occasional gaps (empty buckets)
    std::uint64_t ts = now;
    if (rng() % 100 < late_pct) ts -= std::min<std::uint64_t>(ts, rng() % (max_late + 1));
    const int sym = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
    const bool ok = w.insert(ts, sym);
    if (ok) seen.push_back({ts, arr++, sym});
    else REQUIRE(ts <= last_t0, "ooo: an event inside the window was rejected (%s)", rx.c_str());
    max_ts = std::max(max_ts, ts);
    if (i % 3 == 0) {
      const std::uint64_t t0 = max_ts > tau ? max_ts - tau : 0;
      last_t0 = t0;
      std::vector<E> in;
      for (const auto& e : seen)
        if (e.ts > t0) in.push_back(e);
      std::stable_sort(in.begin(), in.end(), [](const E& a, const E& b) { return a.ts < b.ts; });
      for (int q = 0; q < A.n; ++q) row[q] = q == A.init ? 1 : 0;
      for (const auto& e : in) step_row(A, e.sym, row.data());
      const BigInt* got = w.row(t0);
      for (int q = 0; q < A.n; ++q) REQUIRE(got[q] == row[q], "ooo: row mismatch (%s, span %llu, tau %llu, state %d)", rx.c_str(), (unsigned long long)span, (unsigned long long)tau, q);
      seen.swap(in);  // events outside the window can never come back (t0 is monotone)
    }
  }
}

// past-window queries of the out-of-order engine: row_range(t0, t1) = recurrence over the received events with
// t0 < ts <= t1, for window ends t1 that lag the newest event by random delays
static void test_ooo_range(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  const std::uint64_t span = 1 + rng() % 12, tau = 3 + rng() % 400, max_late = rng() % 60, lag = rng() % 80;
  const unsigned late_pct = static_cast<unsigned>(rng() % 60);
  OooWindow<BigInt> w(A, span);
  struct E { std::uint64_t ts; int sym; };
  std::vector<E> seen;
  std::uint64_t now = 10, last_t0 = 0;
  std::vector<BigInt> row(A.n);
  for (int i = 0; i < 700; ++i) {
    now += rng() % 3 + (rng() % 50 == 0 ? rng() % 200 : 0);
    std::uint64_t ts = now;
    if (rng() % 100 < late_pct) ts -= std::min<std::uint64_t>(ts, rng() % (max_late + 1));
    const int sym = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
    if (w.insert(ts, sym)) seen.push_back({ts, sym});
    else REQUIRE(ts <= last_t0, "ooo range: an event inside the window was rejected (%s)", rx.c_str());
    if (i % 3 == 0 && now > lag) {
      const std::uint64_t t1 = now - lag - (rng() % 2 ? rng() % 20 : 0) * (lag > 20), t0 = std::max(last_t0, t1 > tau ? t1 - tau : 0);
      last_t0 = t0;
      std::vector<E> in;
      for (const auto& e : seen)
        if (e.ts > t0 && e.ts <= t1) in.push_back(e);
      std::stable_sort(in.begin(), in.end(), [](const E& a, const E& b) { return a.ts < b.ts; });
      for (int q = 0; q < A.n; ++q) row[q] = q == A.init ? 1 : 0;
      for (const auto& e : in) step_row(A, e.sym, row.data());
      const BigInt* got = w.row_range(t0, t1);
      for (int q = 0; q < A.n; ++q)
        REQUIRE(got[q] == row[q], "ooo range: row mismatch (%s, span %llu, tau %llu, lag %llu, state %d)", rx.c_str(), (unsigned long long)span, (unsigned long long)tau, (unsigned long long)lag, q);
      std::vector<E> keep;
      for (const auto& e : seen)
        if (e.ts > t0) keep.push_back(e);
      seen.swap(keep);
    }
  }
}

// segmented FIFO buffer against std::deque, across the small-array / block-list switch
static void test_segbuffer() {
  std::mt19937_64 rng(7);
  for (int round = 0; round < 6; ++round) {
    SegBuffer<std::uint32_t, 5> buf;  // blocks of 32 elements
    std::deque<std::uint32_t> ref;
    std::uint64_t head = 0;
    const double p_push = round < 2 ? 0.7 : (round < 4 ? 0.5 : 0.45);
    for (int i = 0; i < 20000; ++i) {
      if (ref.empty() || static_cast<double>(rng() % 1000) / 1000.0 < p_push) {
        const std::uint32_t v = static_cast<std::uint32_t>(rng());
        buf.push_back(v);
        ref.push_back(v);
      } else {
        buf.pop_front();
        ref.pop_front();
        ++head;
      }
      REQUIRE(buf.size() == ref.size() && buf.head() == head, "segbuffer: size/head mismatch");
      if (!ref.empty()) {
        REQUIRE(buf.front() == ref.front(), "segbuffer: front mismatch");
        const std::size_t k = rng() % ref.size();
        REQUIRE(buf[head + k] == ref[k], "segbuffer: element mismatch at %zu of %zu", k, ref.size());
      }
    }
  }
}

// ---- regular semantics beyond skip-till-any-match: the automaton against an independent oracle.
// A window over the stream alphabet is tagged (taken events upper case, skipped ones lower case) and the tagged
// string is matched with std::regex (negation, contiguity) or checked by direct simulation (skip-till-next-match).
static const std::string kStreamAlphabet = "ABCDE";

static std::string lower_except(const std::string& guard) {
  std::string cls;
  for (char c : kStreamAlphabet)
    if (guard.find(c) == std::string::npos) cls.push_back(static_cast<char>(c - 'A' + 'a'));
  return cls;
}
static std::string tagged_regex(const std::string& rx, Policy policy) {
  const std::string all = "[" + lower_except("") + "]*";
  if (policy == Policy::Contiguous) return all + "(?:" + rx + ")" + all;
  std::string out;
  for (std::size_t i = 0; i < rx.size(); ++i) {
    const char c = rx[i];
    if (c == '!') {
      std::string g;
      if (rx[i + 1] == '[') {
        for (i += 2; rx[i] != ']'; ++i) g.push_back(rx[i]);
      } else {
        g.push_back(rx[++i]);
      }
      const std::string cls = lower_except(g);
      out += "(?:" + (cls.empty() ? std::string() : "[" + cls + "]*") + rx[++i] + ")";
    } else if (c >= 'A' && c <= 'Z') {
      out += "(?:" + all + c + ")";
    } else {
      out.push_back(c);
    }
  }
  return "(?:" + out + ")" + all;
}
// skip-till-next-match by its definition, on the plain DFA D of the pattern
static bool next_match(const Automaton& D, const std::string& win, unsigned mask) {
  int q = D.init;
  const int m = static_cast<int>(win.size());
  int first = 0, last = m - 1;
  while (!(mask >> first & 1)) ++first;
  while (!(mask >> last & 1)) --last;
  for (int i = first; i <= last; ++i) {
    const int c = D.sym(win[static_cast<std::size_t>(i)]);
    if (mask >> i & 1) {
      if (c < 0 || D.delta[c][q] < 0) return false;
      q = D.delta[c][q];
    } else if (c >= 0 && D.delta[c][q] >= 0) {
      return false;  // an event that could extend the partial match was skipped
    }
  }
  return D.is_final[q];
}
static void test_policy_oracle(const std::string& rx, Policy policy, std::mt19937_64& rng) {
  const Automaton A = compile(rx, policy, "");
  const std::regex re(policy == Policy::Next ? std::string("x") : tagged_regex(rx, policy));
  const Automaton D = policy == Policy::Next ? compile(rx) : Automaton();
  for (int round = 0; round < 12; ++round) {
    const std::size_t m = 1 + rng() % 11;
    std::string win(m, 'A');
    std::vector<int> pay(m);
    for (std::size_t i = 0; i < m; ++i) {
      win[i] = kStreamAlphabet[rng() % kStreamAlphabet.size()];
      pay[i] = static_cast<int>(rng() % 10);
    }
    long cnt = 0, tot = 0;
    for (unsigned mask = 1; mask < (1u << m); ++mask) {
      bool ok;
      if (policy == Policy::Next) {
        ok = next_match(D, win, mask);
      } else {
        std::string tagged = win;
        for (std::size_t i = 0; i < m; ++i)
          if (!(mask >> i & 1)) tagged[i] = static_cast<char>(tagged[i] - 'A' + 'a');
        ok = std::regex_match(tagged, re);
      }
      if (!ok) continue;
      ++cnt;
      for (std::size_t i = 0; i < m; ++i)
        if (mask >> i & 1) tot += pay[i];
    }
    Recompute<BigInt> eng(A);
    SemiringTwoStacks<Dual<BigInt>> sum(A);
    for (std::size_t i = 0; i < m; ++i) {
      const int c = A.sym(win[i]);
      if (c < 0) continue;
      eng.push(c);
      sum.push(c, Dual<BigInt>(BigInt(1), BigInt(pay[i])));
    }
    const BigInt got = final_sum(A, eng.row());
    REQUIRE(got == cnt, "policy oracle: %s (policy %d) on %s: automaton %s, enumeration %ld", rx.c_str(), static_cast<int>(policy), win.c_str(), got.get_str().c_str(), cnt);
    Dual<BigInt> d = sum.accepted();
    if (A.is_final[A.init]) d.a -= 1;
    REQUIRE(d.a == cnt && d.b == tot, "policy oracle: semiring COUNT/SUM mismatch for %s (policy %d) on %s", rx.c_str(), static_cast<int>(policy), win.c_str());
  }
}
// the tagged construction without guards must reproduce the plain compiler
static void test_tagged_equals_plain(const std::string& rx) {
  const Automaton P = compile(rx, "Z"), T = compile_tagged(rx, "Z");
  REQUIRE(T.any_match && P.n == T.n && P.nsym == T.nsym && P.is_final == T.is_final && P.delta == T.delta && P.sym_char == T.sym_char,
          "tagged construction differs from the plain compiler for %s", rx.c_str());
}

// ------------------------------------------------------------------------------------------------ v2 engines
// ablation rungs (elementary updates, rows-only front), per-key plan switching, and the IBM library on lifted
// matrices, all against the exact oracle under random FIFO operations
template <int NMAX>
static void test_v2_fifo_n(const Automaton& A, const std::string& rx, std::mt19937_64& rng, int ops, double p_push) {
  using Op = IbmMatProd<u128, NMAX>;
  Op::setup(&A);
  using TSL = twostackslite::Aggregate<Op>;
  using DB = daba::Aggregate<Op>;
  using FB = btree::Aggregate<std::uint64_t, 4, btree::finger, Op>;
  IbmSwag<TSL, u128, NMAX> tsl(A, [] { return TSL(Op(), Op::identity); }, "ibm_tsl");
  IbmSwag<DB, u128, NMAX> db(A, [] { return DB(Op(), Op::identity); }, "ibm_daba");
  IbmSwag<FB, u128, NMAX> fb(A, [] { return FB(Op()); }, "ibm_fiba");
  Recompute<BigInt> oracle(A);
  TwoStacksElem<BigInt> tse(A);
  RowFront<BigInt> rf(A);
  v2::AdaptiveKey<BigInt> ak(A, 3, 7);
  std::deque<int> win;
  std::uniform_real_distribution<double> U(0, 1);
  for (int t = 0; t < ops; ++t) {
    if (win.empty() || U(rng) < p_push) {
      const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
      win.push_back(c);
      oracle.push(c); tse.push(c); rf.push(c); ak.push(c); tsl.push(c); db.push(c); fb.push(c);
    } else {
      const int c = win.front();
      win.pop_front();
      oracle.pop(c); tse.pop(c); rf.pop(c); ak.pop(c); tsl.pop(c); db.pop(c); fb.pop(c);
    }
    std::vector<BigInt> ref(oracle.row(), oracle.row() + A.n);
    check_exact(A, tse, ref.data(), "two-stacks-elementary", rx);
    check_exact(A, rf, ref.data(), "row-front", rx);
    check_exact(A, ak, ref.data(), "adaptive-key", rx);
    REQUIRE(ak.promoted() == (win.size() > 7) || (win.size() >= 3 && win.size() <= 7), "adaptive-key: plan does not follow the hysteresis (%zu events)", win.size());
    check_wrap<decltype(tsl), u128>(A, tsl, ref.data(), 128, "ibm-two-stacks-lite", rx);
    check_wrap<decltype(db), u128>(A, db, ref.data(), 128, "ibm-daba", rx);
    check_wrap<decltype(fb), u128>(A, fb, ref.data(), 128, "ibm-fiba", rx);
  }
}
static void test_v2_fifo(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  if (A.n > 18) return;
  for (double p : {0.55, 0.5, 0.35}) {
    if (A.n <= 6) test_v2_fifo_n<6>(A, rx, rng, 250, p);
    else test_v2_fifo_n<18>(A, rx, rng, 250, p);
  }
}

// SUM over matches with dual numbers: weighted RowStack-RT and weighted per-window counters against brute-force
// enumeration (short windows) and the weighted fold (long windows)
static void test_weighted(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  for (int c = 0; c < A.nsym; ++c)
    if (!A.plain[c]) return;  // weighted aggregates: skip-till-any-match without negation
  using D = DualN<BigInt>;
  {
    RowStackRT<D, true> rt(A, 3), rta(A);
    WRecompute<D> wr(A);
    std::deque<std::pair<int, int>> win;
    for (int t = 0; t < 120; ++t) {
      if (win.size() == 10 || (!win.empty() && rng() % 3 == 0)) {
        const int c = win.front().first;
        win.pop_front();
        rt.pop(c); rta.pop(c); wr.pop(c);
      } else {
        const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym)), v = static_cast<int>(rng() % 10);
        win.emplace_back(c, v);
        rt.push(c, static_cast<float>(v)); rta.push(c, static_cast<float>(v)); wr.push(c, static_cast<float>(v));
      }
      std::vector<std::uint8_t> syms;
      for (auto& e : win) syms.push_back(static_cast<std::uint8_t>(e.first));
      long cnt = 0, tot = 0;
      for (unsigned mask = 1; mask < (1u << syms.size()); ++mask) {
        if (!accepts_mask(A, syms, mask)) continue;
        ++cnt;
        for (std::size_t i = 0; i < syms.size(); ++i)
          if (mask >> i & 1) tot += win[i].second;
      }
      for (auto* row : {rt.row(), rta.row(), wr.row()}) {
        const D got = final_sum(A, row);  // final_sum already leaves out the empty position set
        REQUIRE(got.a == cnt && got.b == tot, "weighted: COUNT/SUM mismatch (%s): %s;%s vs %ld;%ld", rx.c_str(), got.a.get_str().c_str(), got.b.get_str().c_str(), cnt, tot);
      }
    }
  }
  {
    RowStackRT<D, true> rt(A, 4), rta(A);
    WRecompute<D> wr(A);
    std::deque<int> win;
    for (int t = 0; t < 400; ++t) {
      if (win.empty() || rng() % 100 < 55) {
        const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
        const float v = static_cast<float>(rng() % 100);
        win.push_back(c);
        rt.push(c, v); rta.push(c, v); wr.push(c, v);
      } else {
        const int c = win.front();
        win.pop_front();
        rt.pop(c); rta.pop(c); wr.pop(c);
      }
      const D* ref = wr.row();
      std::vector<D> r(ref, ref + A.n);
      for (int q = 0; q < A.n; ++q) REQUIRE(rt.row()[q] == r[q] && rta.row()[q] == r[q], "weighted: row-stack-rt differs from the fold (%s, state %d)", rx.c_str(), q);
    }
  }
  {  // window driver: weighted per-window counters and weighted RowStack-RT
    const std::uint64_t w = 1 + rng() % 20, slide = 1 + rng() % 6;
    RowStackRT<D, true> rt(A);
    WWindowQuery<RowStackRT<D, true>, D> q1(A, rt, w, slide);
    WPerWindowQuery<D> q2(A, w, slide);
    std::vector<D> a, b;
    std::uint64_t ts = 1;
    for (int i = 0; i < 200; ++i) {
      ts += rng() % 3;
      const int c = static_cast<int>(rng() % static_cast<unsigned>(A.nsym));
      const float v = static_cast<float>(rng() % 50);
      q1.on_event(ts, c, v, [&](std::uint64_t, const D& x) { a.push_back(x); });
      q2.on_event(ts, c, v, [&](std::uint64_t, const D& x) { b.push_back(x); });
    }
    q1.finish(ts, [&](std::uint64_t, const D& x) { a.push_back(x); });
    q2.finish(ts, [&](std::uint64_t, const D& x) { b.push_back(x); });
    REQUIRE(a.size() == b.size(), "weighted window drivers: %zu vs %zu results (%s)", a.size(), b.size(), rx.c_str());
    for (std::size_t i = 0; i < a.size(); ++i) REQUIRE(a[i] == b[i], "weighted window drivers differ at %zu (%s)", i, rx.c_str());
  }
}

// keyed drivers for one key: they skip exactly the boundaries whose window is empty and agree with the global
// driver everywhere else
static void test_keyed_drivers(const Automaton& A, const std::string& rx, std::mt19937_64& rng) {
  const std::uint64_t w = 1 + rng() % 30, slide = 1 + rng() % 10;
  std::vector<std::pair<std::uint64_t, int>> evs;
  std::uint64_t ts = 1 + rng() % 5;
  for (int i = 0; i < 300; ++i) {
    ts += rng() % 8 == 0 ? rng() % 100 : rng() % 3;
    evs.push_back({ts, static_cast<int>(rng() % static_cast<unsigned>(A.nsym + 1)) - 1});  // -1: irrelevant event
  }
  RowStackRT<BigInt> e(A);
  WindowQuery<RowStackRT<BigInt>, BigInt> g(A, e, w, slide);
  v2::KWindowQuery<RowStackRT<BigInt>, BigInt> k1(A, w, slide, std::size_t{0});
  v2::KWindowQuery<Recompute<BigInt>, BigInt> k2(A, w, slide);
  v2::KPerWindowQuery<BigInt> k3(A, w, slide);
  std::map<std::uint64_t, BigInt> a, b1, b2, b3;
  for (const auto& [t, c] : evs) {
    g.on_event(t, c, [&](std::uint64_t T, const BigInt& v) { a[T] = v; });
    k1.on_event(t, c, [&](std::uint64_t T, const BigInt& v) { b1[T] = v; });
    k2.on_event(t, c, [&](std::uint64_t T, const BigInt& v) { b2[T] = v; });
    k3.on_event(t, c, [&](std::uint64_t T, const BigInt& v) { b3[T] = v; });
  }
  const std::uint64_t last = evs.back().first + w + slide;
  g.finish(last, [&](std::uint64_t T, const BigInt& v) { a[T] = v; });
  k1.finish(last, [&](std::uint64_t T, const BigInt& v) { b1[T] = v; });
  k2.finish(last, [&](std::uint64_t T, const BigInt& v) { b2[T] = v; });
  k3.finish(last, [&](std::uint64_t T, const BigInt& v) { b3[T] = v; });
  REQUIRE(b1 == b2 && b1 == b3, "keyed drivers disagree (%s, w=%llu, s=%llu): %zu %zu %zu results", rx.c_str(), (unsigned long long)w, (unsigned long long)slide, b1.size(), b2.size(), b3.size());
  for (const auto& [T, v] : a) {
    bool nonempty = false;
    for (const auto& [t, c] : evs) nonempty = nonempty || (c >= 0 && t <= T && t + w > T);
    auto it = b1.find(T);
    if (nonempty) REQUIRE(it != b1.end() && it->second == v, "keyed driver: boundary %llu with a non-empty window missing or wrong (%s)", (unsigned long long)T, rx.c_str());
    else REQUIRE(it == b1.end(), "keyed driver: boundary %llu with an empty window emitted (%s)", (unsigned long long)T, rx.c_str());
  }
  for (const auto& [T, v] : b1) REQUIRE(a.count(T), "keyed driver: boundary %llu not produced by the global driver (%s)", (unsigned long long)T, rx.c_str());
}

static void run_engine_tests(const Automaton& A, const std::string& label, std::mt19937_64& rng) {
  test_fifo(A, label, rng, 300, 0.55);   // growing window
  test_fifo(A, label, rng, 300, 0.5);    // steady
  test_fifo(A, label, rng, 200, 0.35);   // frequently empty
  test_window_drivers(A, label, rng);
  test_v2_fifo(A, label, rng);
  test_keyed_drivers(A, label, rng);
  test_ooo(A, label, rng);
  test_ooo_range(A, label, rng);
  if (A.any_match) {
    test_sampling(A, label, rng);
    test_semiring(A, label, rng);
    test_weighted(A, label, rng);
  }
  test_hist<XF>(A, label, rng, Closeness::Power, 0.2, false);
  test_hist<XF>(A, label, rng, Closeness::Power, 0.03, false);
  test_hist<BigInt>(A, label, rng, Closeness::Power, 0.1, true);
  test_hist<XF>(A, label, rng, Closeness::Ratio, 0.1, false);
  test_hist<BigInt>(A, label, rng, Closeness::Ratio, 0.05, true);
}

int main(int argc, char** argv) {
  test_segbuffer();
  test_rt_steady();
  test_rt_varying();
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 20;
  std::mt19937_64 rng(12345);
  const std::vector<std::string> queries = {"ABC", "A(B|G)*A", "A*G(A|B)*G*A", "A(B*C)*D", "AB+C", "(AB)*", "A?B+", "(A|B)C(A|B)", "A(A|B)*", "AA", "AAA",
                                            "(AA)*B", "A.B", "A(B|C)?D*", "ABCDE", "(A|B)(C|D)(A|C)", "A+", "A", "(ABC)*", "A(BA)*", "AB|CD|AD", "a(b*c)*d(e|f)g*",
                                            "(AAA)*", "A(AAA)*B", "(AAA)+", "(AAAAA)*B", "B(AAA|C)*D"};
  const std::vector<std::string> negations = {"A!BC", "A![BD]C", "A(!BC)*D", "A(!BC|!CD)A", "A!BA", "A+!BC", "(A!BC)*", "A!BC!AD", "A!AA", "A![ABCDE]B", "AB!CA(A|B)*!DC"};
  const std::vector<std::string> policy_queries = {"ABC", "A(B|C)*D", "AB+C", "A+", "A(B*C)*D", "(A|B)C(A|B)", "A?B+", "(AB)*", "AA", "A(BA)*", "AB|CD|AD", "A"};
  for (const auto& q : queries) test_tagged_equals_plain(q);
  // Proposition 6: odd cycles (here of length 3 and 5) are invertible and handled by Inverse; even ones are not
  for (const char* q : {"(AAA)*", "A(AAA)*B", "(AAA)+", "(AAAAA)*B"}) REQUIRE(Inverse<BigInt>::applicable(compile(q, "Z"), true), "Inverse should apply to %s", q);
  for (const char* q : {"(AA)*B", "(AAAA)*"}) REQUIRE(!Inverse<BigInt>::applicable(compile(q, "Z"), true), "Inverse should not apply to %s", q);
  for (int r = 0; r < rounds; ++r) {
    for (const auto& q : queries) run_engine_tests(compile(q, "Z"), q, rng);
    for (const auto& q : negations) {
      test_policy_oracle(q, Policy::Any, rng);
      run_engine_tests(compile(q, "Z"), q, rng);
    }
    for (const auto& q : policy_queries) {
      test_policy_oracle(q, Policy::Any, rng);
      for (Policy pol : {Policy::Next, Policy::Contiguous}) {
        test_policy_oracle(q, pol, rng);
        run_engine_tests(compile(q, pol, "Z"), q + (pol == Policy::Next ? " [next]" : " [contiguous]"), rng);
      }
    }
  }
  std::printf("all engine tests passed (%ld checks)\n", checks);
  return 0;
}
