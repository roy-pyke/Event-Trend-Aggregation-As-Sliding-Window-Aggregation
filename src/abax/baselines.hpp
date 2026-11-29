// Re-implementations of the window-handling strategies of prior work, on the same automaton / number substrate
// as our engines so that only the algorithmic difference is measured.
//
//   PerStart  : A-Seq's Start Event Marking (SIGMOD'14) generalised from linear patterns to automata:
//               one counter vector per START (initiator) event in the window; every arrival updates all of them.
//   PerEvent  : SuSe's StateSummary in exact mode (SIGMOD'25): one counter vector per event in the window
//               (matches the event is involved in); every arrival updates all of them, and the expiry of an
//               initiator replays the window.  (The authors' own code is also benchmarked separately.)
//   PerWindow : one counter vector per window instance (GRETA / COGRA style "aggregate per window"):
//               every arrival updates the k = w/s instances it falls into.  See drivers.hpp.
#pragma once

#include <deque>
#include <vector>

#include <stdexcept>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

template <class Num>
class PerStart {
 public:
  explicit PerStart(const Automaton& A) : A_(A), n_(A.n), ans_(A.n) {}
  void push(int c) {
    for (auto& v : starts_) step_row(A_, c, v.data());
    if (A_.starts[c]) {
      std::vector<Num> v(n_, Num(0));
      v[A_.delta[c][A_.init]] = Num(1);
      starts_.push_back(std::move(v));
    }
    ++size_;
  }
  void pop(int c) {
    if (A_.starts[c]) starts_.pop_front();
    --size_;
  }
  const Num* row() {
    for (int j = 0; j < n_; ++j) ans_[j] = Num(j == A_.init ? 1 : 0);
    for (const auto& v : starts_)
      for (int j = 0; j < n_; ++j) ans_[j] += v[j];
    return ans_.data();
  }
  std::size_t size() const { return size_; }
  std::size_t bytes() const { return starts_.size() * (n_ * sizeof(Num) + sizeof(std::vector<Num>)) + n_ * sizeof(Num); }
  static constexpr const char* name = "per-start(A-Seq)";

 private:
  const Automaton& A_;
  int n_;
  std::deque<std::vector<Num>> starts_;
  std::vector<Num> ans_;
  std::size_t size_ = 0;
};

// SuSe-style exact StateSummary restricted to what window aggregation needs:
//   total[q]            = partial matches of the active window per state (global counter),
//   local[i][q]         = partial matches that involve the i-th event of the window (local counter).
// Arrival: O(m deg).  Expiry of an initiator: replay of the window, O(m^2 deg) (as in the authors' code).
template <class Num>
class PerEvent {
 public:
  explicit PerEvent(const Automaton& A) : A_(A), n_(A.n), total_(A.n), chg_(A.n) {
    if (!A.any_match) throw std::invalid_argument("per-event counters are defined for skip-till-any-match only");
    reset();
  }
  void push(int c) {
    advance(total_.data(), c, chg_.data());
    for (int j = 0; j < n_; ++j) total_[j] += chg_[j];
    std::vector<Num> lc(n_);
    for (auto& v : local_) {
      advance(v.data(), c, lc.data());
      for (int j = 0; j < n_; ++j) v[j] += lc[j];
    }
    local_.push_back(chg_);
    syms_.push_back(c);
  }
  void pop(int c) {
    syms_.pop_front();
    local_.pop_front();
    if (A_.starts[c]) replay();
  }
  const Num* row() { return total_.data(); }
  std::size_t size() const { return syms_.size(); }
  std::size_t bytes() const { return local_.size() * (n_ * sizeof(Num) + sizeof(std::vector<Num>)) + syms_.size() * sizeof(int) + 2 * n_ * sizeof(Num); }
  static constexpr const char* name = "per-event(SuSe)";

 private:
  void reset() {
    for (int j = 0; j < n_; ++j) total_[j] = Num(j == A_.init ? 1 : 0);
  }
  void advance(const Num* cnt, int c, Num* out) const {
    for (int j = 0; j < n_; ++j) out[j] = Num(0);
    for (const auto& [p, q] : A_.edges[c]) out[q] += cnt[p];
  }
  void replay() {
    reset();
    std::deque<int> syms;
    syms.swap(syms_);
    local_.clear();
    for (int c : syms) push(c);
  }
  const Automaton& A_;
  int n_;
  std::deque<std::vector<Num>> local_;
  std::deque<int> syms_;
  std::vector<Num> total_, chg_;
};

}  // namespace abax
