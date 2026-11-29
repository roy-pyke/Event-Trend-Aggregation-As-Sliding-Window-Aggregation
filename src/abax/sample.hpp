// Uniform sampling of a match from a window (witnesses for an aggregate).
//
// The matches of a window are far too many to list, and an aggregate alone cannot be inspected.  Because runs of the
// DFA correspond one-to-one to matches, a match can be drawn uniformly at random from the buffered symbols by the
// classical forward-filter / backward-sample scheme: the forward pass computes the state-count rows of all prefixes,
// the backward pass decides for each event, from the last to the first, whether the match skips or consumes it,
// with probabilities given by the counts.  Cost: O(m n) operations and numbers for a window of m events, on demand.
#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

namespace detail {
inline double xf_ratio(const XF& a, const XF& b) {  // a / b for 0 <= a <= b, b > 0
  if (a.m == 0.0) return 0.0;
  const std::int64_t d = a.e - b.e;
  if (d < -1000) return 0.0;
  return std::ldexp(a.m / b.m, static_cast<int>(d));
}
}  // namespace detail

// Returns the positions (ascending, 0-based) of a uniformly random match of the window syms[0..m), or an empty
// vector if the window has no match.
template <class Rng>
std::vector<std::uint32_t> sample_match(const Automaton& A, const std::uint8_t* syms, std::size_t m, Rng& rng) {
  if (!A.any_match) throw std::invalid_argument("sample_match: skip-till-any-match automata only");
  const int n = A.n;
  std::vector<XF> P((m + 1) * static_cast<std::size_t>(n));  // P[i] = state-count row of the prefix of length i
  P[A.init] = XF(1.0);
  for (std::size_t i = 0; i < m; ++i) {
    std::copy(P.begin() + static_cast<std::ptrdiff_t>(i * n), P.begin() + static_cast<std::ptrdiff_t>((i + 1) * n), P.begin() + static_cast<std::ptrdiff_t>((i + 1) * n));
    step_row(A, syms[i], P.data() + (i + 1) * n);
  }
  const XF* last = P.data() + m * n;
  XF total(0.0);
  for (int q = 0; q < n; ++q)
    if (A.is_final[q]) total += last[q];
  const bool empty_counts = A.is_final[A.init];  // the empty set is among the accepted position sets
  if (total.m == 0.0 || (empty_counts && total.log2() <= 0.0)) return {};

  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<std::uint32_t> pos;
  for (;;) {
    pos.clear();
    // accepting state of the run, proportional to the number of position sets ending there
    double u = U(rng), acc = 0.0;
    int q = -1;
    for (int f = 0; f < n; ++f) {
      if (!A.is_final[f]) continue;
      q = f;
      acc += detail::xf_ratio(last[f], total);
      if (u < acc) break;
    }
    for (std::size_t i = m; i > 0; --i) {
      const XF* prev = P.data() + (i - 1) * n;
      const XF& cur = P[i * n + q];
      u = U(rng);
      const double stay = detail::xf_ratio(prev[q], cur);
      if (u < stay) continue;                       // the match skips event i-1
      u -= stay;
      const int c = syms[i - 1];
      int chosen = -1;
      for (const auto& [p, dst] : A.edges[c]) {     // the match consumes event i-1: choose the predecessor state
        if (dst != q) continue;
        chosen = p;
        const double w = detail::xf_ratio(prev[p], cur);
        if (u < w) break;
        u -= w;
      }
      if (chosen < 0) continue;                     // rounding at the boundary of [0,1): treat as a skip
      pos.push_back(static_cast<std::uint32_t>(i - 1));
      q = chosen;
    }
    if (!pos.empty()) break;                        // the empty set is not a match: draw again
  }
  std::reverse(pos.begin(), pos.end());
  return pos;
}

}  // namespace abax
