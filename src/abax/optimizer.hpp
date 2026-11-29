// Plan selection (v2).
//
// Every plan computes the same window product  e_init^T M_{c_1} ... M_{c_m}; the plans differ only in where the
// initial-state vector is multiplied in and which partial products they keep:
//   perwindow   one state-count row per open window instance (COGRA-style; "eager" left vector)  k rows
//   perstart    one row per START event in the window (A-Seq-style, generalised to automata)
//   recompute   nothing kept; the window is folded at every query
//   rowstack / rowstackrt   the left vector is deferred: one n x n back product, front rows from the symbols
//   inverse     one n x n product, evictions by the inverse event matrix (exact number types only)
// The model counts, per relevant event, the elementary operations of each plan as the code performs them
// (row step = |program| additions, row-times-matrix = n^2 multiply-adds), and calibrated constants
// (alpha + beta * units nanoseconds) turn the counts into time.  Constants come from microbenchmarks on
// calibration workloads that are disjoint from the evaluation grid (results/v2/calib.txt).
#pragma once

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "automaton.hpp"
#include "stream.hpp"

namespace abax {

struct WorkloadStats {
  double rate = 0;        // relevant events per time unit
  double start_frac = 0;  // fraction of relevant events whose symbol leaves the initial state
  double d_right = 0;     // mean size of the right (row-step) program per relevant event
  double d_left = 0;      // mean size of the left program per relevant event
  int n = 0;
  bool finite = false, any_match = true, invertible = false;
  double log2_count = 0;  // estimated size of the window counts in bits (set by a probe; drives the bigint cost)
};

// statistics from the first `prefix` events (the optimizer sees nothing else of the stream)
inline WorkloadStats measure_workload(const Automaton& A, const std::vector<Event>& ev, std::size_t prefix = 100000) {
  WorkloadStats st;
  st.n = A.n;
  st.finite = A.finite_language;
  st.any_match = A.any_match;
  st.invertible = A.all_invertible();
  const std::size_t N = std::min(prefix, ev.size());
  std::size_t rel = 0, starts = 0;
  double dr = 0, dl = 0;
  std::uint64_t t0 = 0, t1 = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const int s = ev[i].sym;
    if (s < 0) continue;
    if (rel == 0) t0 = ev[i].ts;
    t1 = ev[i].ts;
    ++rel;
    starts += A.starts[s];
    dr += static_cast<double>(A.right[s].ops.size());
    dl += static_cast<double>(A.left[s].ops.size());
  }
  if (rel > 0) {
    st.rate = static_cast<double>(rel) / std::max<double>(1.0, static_cast<double>(t1 - t0));
    st.start_frac = static_cast<double>(starts) / static_cast<double>(rel);
    st.d_right = dr / static_cast<double>(rel);
    st.d_left = dl / static_cast<double>(rel);
  }
  return st;
}

// Operation counts per relevant event.  mode "window": WITHIN tau SLIDE slide; mode "span": SuSe semantics
// (one query per relevant event, window of span tau).
inline double plan_units(const std::string& plan, const WorkloadStats& st, const std::string& mode, double tau, double slide) {
  const double n = st.n, d = std::max(0.25, st.d_right), dl = std::max(0.25, st.d_left);
  const double m = std::max(1.0, st.rate * tau);  // relevant events per window
  const bool span = mode == "span";
  const double k = span ? m : std::ceil(tau / slide);                     // window instances an event falls into
  const double q = span ? 1.0 : 1.0 / std::max(1e-12, st.rate * slide);  // queries per relevant event
  const double S = std::max(1.0, st.start_frac * m);                     // START events per window
  if (plan == "perwindow") return span ? INFINITY : k * d + q * 2 * n;
  if (plan == "perstart") return S * d + q * S * n;
  if (plan == "recompute") return 1 + q * m * d;
  if (plan == "rowstack") return n * d + 2 * n * dl + n * n + q * n;
  if (plan == "rowstackrt") return n * d + 3 * n * dl + 2 * n * n + q * n;
  if (plan == "inverse") return (st.any_match && st.invertible) ? n * d + n * dl + q * n : INFINITY;
  return INFINITY;
}

struct Calibration {
  // "plan/num" -> (alpha, beta, gamma) in ns:  t = alpha + units * (beta + gamma * limbs), where limbs = bits / 64 of
  // the window counts for bigint (an operation on big integers costs a fixed part plus a part per limb) and 0 for
  // the fixed-width types.  A line with two numbers has gamma = 0.
  struct Coef {
    double alpha = 0, beta = 0, gamma = 0;
  };
  std::map<std::string, Coef> coef;
  bool ok = false;
  static Calibration load(const std::string& path) {
    Calibration c;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ss(line);
      std::string key;
      Coef k;
      if (!(ss >> key >> k.alpha >> k.beta)) continue;
      if (!(ss >> k.gamma)) k.gamma = 0;
      c.coef[key] = k;
    }
    c.ok = !c.coef.empty();
    return c;
  }
  double ns(const std::string& plan, const std::string& num, double units, double limbs = 0) const {
    auto it = coef.find(plan + "/" + num);
    if (it == coef.end()) return INFINITY;
    return it->second.alpha + units * (it->second.beta + it->second.gamma * limbs);
  }
};

struct PlanChoice {
  std::string plan, num;
  double predicted_ns = INFINITY;
  std::vector<std::pair<std::string, double>> all;  // "plan/num" -> predicted ns per relevant event
};

// Candidate (plan, number type) pairs for an exactness requirement:  exact -> bigint (any plan; inverse is exact)
// or u128 for finite languages whose counts provably stay below 2^127 (max_log2_bound);  float -> xfloat, no
// inverse (subtraction in floating point is not stable, Section 4).
inline PlanChoice choose_plan(const WorkloadStats& st, const std::string& mode, double tau, double slide, bool exact, double max_log2_bound,
                              const Calibration& cal) {
  PlanChoice best;
  const std::vector<std::string> plans = {"perwindow", "perstart", "recompute", "rowstack", "rowstackrt", "inverse"};
  std::vector<std::string> nums;
  if (exact) {
    nums.push_back("bigint");
    if (st.finite && max_log2_bound < 127) nums.push_back("u128");
  } else {
    nums.push_back("xfloat");
  }
  for (const auto& num : nums)
    for (const auto& p : plans) {
      if (p == "inverse" && !exact) continue;
      if (p == "inverse" && num == "u128" && !st.any_match) continue;
      double u = plan_units(p, st, mode, tau, slide);
      if (!std::isfinite(u)) continue;
      const double limbs = num == "bigint" ? st.log2_count / 64.0 : 0.0;  // size of the window counts
      const double t = cal.ns(p, num, u, limbs);
      best.all.push_back({p + "/" + num, t});
      if (t < best.predicted_ns) {
        best.predicted_ns = t;
        best.plan = p;
        best.num = num;
      }
    }
  return best;
}

}  // namespace abax
