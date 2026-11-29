// Vector smooth histogram (VSH): buffer-free window aggregation with certified bounds, for every regular expression.
//
// The structure keeps the state-count rows of a few suffixes of the stream ("boundaries").  A window that starts
// between two kept boundaries a < c is sandwiched entry-wise,  v_c <= rho <= v_a,  because a longer suffix has more
// (partial) matches.  A boundary between a and c may be dropped as soon as v_c is "close" to v_a, where closeness is
// one of two entry-wise relations that are preserved by every future event (all event matrices are non-negative
// integer matrices):
//
//   Ratio  (beta):  v_c >= (1 - beta) v_a         -> count within a factor 1 - beta.
//                   Preserved because non-negative linear maps preserve entry-wise inequalities.
//                   Needs O(n l / beta * log m) boundaries for finite languages (longest word l), but Omega(m) for
//                   languages with Kleene closure -- no structure of sublinear size can do better (lower bound).
//
//   Power  (eps):   v_c >= v_a ^ (1 - eps)        -> magnitude: log(count) within a factor 1 - eps.
//                   Preserved because for a non-negative INTEGER matrix N
//                       (v_c N)[q] = sum_p v_c[p] N[p,q] >= sum_p (v_a[p] N[p,q])^(1-eps) >= ((v_a N)[q])^(1-eps),
//                   using k >= k^(1-eps) for integers k >= 1 and the subadditivity of x -> x^(1-eps).
//                   Needs O(n / eps * log m) boundaries for EVERY regular expression.
//
// Both relations are applied to the row without the empty match (entry of the initial state minus one), so that they
// carry over to the reported count also when the initial state is accepting.
//
// Construction without inverses or subtraction (hence sound in floating point): arriving events are appended to a
// pending batch and multiplied into a matrix N.  A compaction (i) advances the stored rows, v <- v N, (ii) obtains
// the rows of all suffixes that start inside the batch by one backward sweep over the batch, (iii) drops boundaries
// beyond the horizon and (iv) prunes greedily.  The batch is as long as the list of boundaries, so the amortised
// cost per event is O(n^2) operations.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

enum class Closeness { Ratio, Power };

template <class Num>
class SuffixHistogram {
 public:
  // param: beta (Ratio) or eps (Power), in (0, 1).  horizon: longest window (in timestamp units) to be queried.
  SuffixHistogram(const Automaton& A, Closeness mode, double param, std::uint64_t horizon, std::size_t min_batch = 32)
      : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), mode_(mode), param_(param), horizon_(horizon), min_batch_(min_batch), batch_limit_(min_batch), N_(nn_), G_(nn_), lo_(A.n), hi_(A.n), tmp_(A.n) {
    set_identity(n_, N_.data());
    log_keep_ = std::log2(1.0 - param_);
  }

  // An event with (non-decreasing) timestamp ts and symbol c arrives.
  void push(std::uint64_t ts, int c) {
    pts_.push_back(ts);
    psym_.push_back(static_cast<std::uint8_t>(c));
    mul_right(A_, c, N_.data());
    now_ = ts;
    if (pts_.size() >= batch_limit_) compact();
  }

  // State-count rows bracketing the window {events with timestamp > t0}: lower <= truth <= upper entry-wise.
  // Returns true if the answer is exact (lower == upper).
  bool rows(std::uint64_t t0, const Num*& lower, const Num*& upper) {
    const std::size_t hi = static_cast<std::size_t>(std::upper_bound(ts_.begin(), ts_.end(), t0) - ts_.begin());
    if (hi == ts_.size()) {
      // the window starts inside the pending batch (or is empty): exact left-to-right recurrence over its tail
      const std::size_t i = static_cast<std::size_t>(std::upper_bound(pts_.begin(), pts_.end(), t0) - pts_.begin());
      for (int j = 0; j < n_; ++j) lo_[j] = Num(j == A_.init ? 1 : 0);
      for (std::size_t k = i; k < psym_.size(); ++k) step_row(A_, psym_[k], lo_.data());
      lower = upper = lo_.data();
      return true;
    }
    row_times(n_, v_.data() + hi * n_, N_.data(), lo_.data());
    lower = lo_.data();
    if (hi == 0 || seq_[hi] == seq_[hi - 1] + 1) {
      upper = lower;
      return true;
    }
    row_times(n_, v_.data() + (hi - 1) * n_, N_.data(), hi_.data());
    upper = hi_.data();
    return false;
  }

  std::size_t boundaries() const { return ts_.size(); }
  std::size_t pending() const { return pts_.size(); }
  // boundaries and pending events actually held (not vector capacities)
  std::size_t bytes() const { return ts_.size() * (16 + n_ * sizeof(Num)) + pts_.size() * 9 + (2 * nn_ + 3 * n_) * sizeof(Num); }
  void compact_now() { compact(); }

 private:
  // entry of a row without the empty match
  double log_entry(const Num* r, int q) const {
    if (q != A_.init) return num_log2(r[q]);
    const double l = num_log2(r[q]);
    if (l > 60) return l;  // subtracting one is below the resolution
    return std::log2(std::exp2(l) - 1.0);  // exact for small integers; -inf if the entry is 1
  }
  // may the boundaries strictly between a (earlier) and c (later) be dropped?
  bool close(const double* la, const double* lc) const {
    for (int q = 0; q < n_; ++q) {
      if (std::isinf(la[q]) && la[q] < 0) continue;       // entry of a is zero, hence that of c as well
      if (std::isinf(lc[q]) && lc[q] < 0) return false;   // a has matches here, c has none
      if (mode_ == Closeness::Ratio) {
        if (lc[q] < la[q] + log_keep_) return false;
      } else {
        if (lc[q] < (1.0 - param_) * la[q]) return false;
      }
    }
    return true;
  }

  void compact() {
    const std::size_t old = ts_.size(), R = pts_.size();
    // (i) advance the stored rows to the present
    for (std::size_t b = 0; b < old; ++b) {
      row_times(n_, v_.data() + b * n_, N_.data(), tmp_.data());
      std::copy(tmp_.begin(), tmp_.end(), v_.begin() + static_cast<std::ptrdiff_t>(b * n_));
    }
    // (ii) rows of the suffixes that start at the pending events: one backward sweep
    ts_.resize(old + R);
    seq_.resize(old + R);
    v_.resize((old + R) * n_);
    set_identity(n_, G_.data());
    for (std::size_t i = R; i-- > 0;) {
      mul_left(A_, psym_[i], G_.data());
      const Num* r = G_.data() + static_cast<std::size_t>(A_.init) * n_;
      std::copy(r, r + n_, v_.begin() + static_cast<std::ptrdiff_t>((old + i) * n_));
      ts_[old + i] = pts_[i];
      seq_[old + i] = next_seq_ + i;
    }
    next_seq_ += R;
    pts_.clear();
    psym_.clear();
    set_identity(n_, N_.data());
    // (iii) expiry: keep a single boundary at or before now - horizon (upper bracket of the longest window)
    const std::size_t m = ts_.size();
    std::size_t first = 0;
    bool beyond = false;  // ts_[first] lies at or before now - horizon: the boundary kept beyond the horizon
    if (now_ > horizon_) {
      const std::size_t inside = static_cast<std::size_t>(std::upper_bound(ts_.begin(), ts_.end(), now_ - horizon_) - ts_.begin());
      first = inside > 0 ? inside - 1 : 0;
      beyond = inside > 0;
    }
    // (iv) greedy pruning: from a kept boundary jump to the farthest boundary that is still close to it.  The boundary
    // beyond the horizon takes no part in it: it and its successor are both kept and the pass starts at the successor,
    // so that no boundary is stored for more than 2(m + R) events (R the largest batch; v2 appendix, floating point)
    logs_.resize((m - first) * n_);
    for (std::size_t i = first; i < m; ++i)
      for (int q = 0; q < n_; ++q) logs_[(i - first) * n_ + q] = log_entry(v_.data() + i * n_, q);
    std::size_t w = 0, i = first;
    while (i < m) {
      if (w != i) {
        ts_[w] = ts_[i];
        seq_[w] = seq_[i];
        std::copy(v_.begin() + static_cast<std::ptrdiff_t>(i * n_), v_.begin() + static_cast<std::ptrdiff_t>((i + 1) * n_), v_.begin() + static_cast<std::ptrdiff_t>(w * n_));
      }
      ++w;
      std::size_t j = i + 1;
      if (!(beyond && i == first))
        while (j + 1 < m && close(logs_.data() + (i - first) * n_, logs_.data() + (j + 1 - first) * n_)) ++j;
      i = j;
    }
    ts_.resize(w);
    seq_.resize(w);
    v_.resize(w * n_);
    batch_limit_ = std::max(min_batch_, w);
  }

  const Automaton& A_;
  int n_;
  std::size_t nn_;
  Closeness mode_;
  double param_;
  double log_keep_ = 0;
  std::uint64_t horizon_, now_ = 0, next_seq_ = 0;
  std::size_t min_batch_, batch_limit_;
  std::vector<Num> N_, G_, v_, lo_, hi_, tmp_;
  std::vector<std::uint64_t> ts_, seq_, pts_;
  std::vector<std::uint8_t> psym_;
  std::vector<double> logs_;

};

}  // namespace abax
