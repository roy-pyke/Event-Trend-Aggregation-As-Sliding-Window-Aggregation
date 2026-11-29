// Query drivers: they own the time-based window (timestamps of the relevant events) and translate the two
// query semantics into push / pop / row calls of an engine.
//
//   SpanQuery   (SuSe, SIGMOD'25):   total(t) = number of matches seen so far with  ts(last) - ts(first) <= tau.
//                                    Each arriving event e_j adds the matches that end at e_j and start in
//                                    [ts_j - tau, ts_j]; these are read off the window row *before* e_j is pushed.
//   WindowQuery (A-Seq/GRETA/COGRA): at every boundary T = k * slide report the number of matches contained in
//                                    the window (T - w, T]   ("WITHIN w SLIDE slide").
#pragma once

#include <cstdint>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"
#include "stream.hpp"

namespace abax {

// A buffered event: timestamp (56 bits) and symbol id (8 bits) packed into one word.
struct WinEntry {
  std::uint64_t packed;
  WinEntry() : packed(0) {}
  WinEntry(std::uint64_t ts_, std::uint8_t sym_) : packed((ts_ << 8) | sym_) {}
  std::uint64_t ts_value() const { return packed >> 8; }
  std::uint8_t sym_value() const { return static_cast<std::uint8_t>(packed); }
};

template <class Engine, class Num>
class SpanQuery {
 public:
  SpanQuery(const Automaton& A, Engine& eng, std::uint64_t tau) : A_(A), eng_(eng), tau_(tau), total_(0) {}
  inline void on_event(std::uint64_t ts, int sym) {
    if (sym < 0) return;  // irrelevant events neither create matches nor need to be stored
    while (!win_.empty() && ts - win_.front().ts_value() > tau_) {
      eng_.pop(win_.front().sym_value());
      win_.pop_front();
    }
    const Num* r = eng_.row();
    for (int p : A_.final_src[sym]) total_ += r[p];
    eng_.push(sym);
    win_.push_back({ts, static_cast<std::uint8_t>(sym)});
  }
  const Num& total() const { return total_; }
  std::size_t window_size() const { return win_.size(); }
  std::size_t bytes() const { return win_.bytes(); }

 private:
  const Automaton& A_;
  Engine& eng_;
  std::uint64_t tau_;
  Num total_;
  Ring<WinEntry> win_;
};

template <class Engine, class Num>
class WindowQuery {
 public:
  WindowQuery(const Automaton& A, Engine& eng, std::uint64_t w, std::uint64_t slide) : A_(A), eng_(eng), w_(w), slide_(slide), next_(slide) {}
  // Calls emit(T, count) for every boundary T < ts, then adds the event.
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, Emit&& emit) {
    while (next_ < ts) {
      flush(next_, emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    eng_.push(sym);
    win_.push_back({ts, static_cast<std::uint8_t>(sym)});
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts) {
      flush(next_, emit);
      next_ += slide_;
    }
  }
  std::size_t bytes() const { return win_.bytes(); }

 private:
  template <class Emit>
  inline void flush(std::uint64_t T, Emit&& emit) {
    while (!win_.empty() && win_.front().ts_value() + w_ <= T) {  // event outside (T - w, T]
      eng_.pop(win_.front().sym_value());
      win_.pop_front();
    }
    emit(T, final_sum(A_, eng_.row()));
  }
  const Automaton& A_;
  Engine& eng_;
  std::uint64_t w_, slide_, next_;
  Ring<WinEntry> win_;
};

// One counter vector per window instance; every event updates all instances it falls into.
template <class Num>
class PerWindowQuery {
 public:
  PerWindowQuery(const Automaton& A, std::uint64_t w, std::uint64_t slide) : A_(A), n_(A.n), w_(w), slide_(slide), next_(slide) {
    k_ = static_cast<std::size_t>((w + slide - 1) / slide);
    inst_.assign(k_ * n_, Num(0));
    for (std::size_t i = 0; i < k_; ++i) inst_[i * n_ + A_.init] = Num(1);
  }
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, Emit&& emit) {
    while (next_ < ts) {
      flush(emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    // instance j (boundary T_j = next_ + j * slide) contains ts iff T_j - w < ts
    std::uint64_t T = next_;
    for (std::size_t j = 0; j < k_ && T < ts + w_; ++j, T += slide_) step_row(A_, sym, inst_.data() + ((head_ + j) % k_) * n_);
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts) {
      flush(emit);
      next_ += slide_;
    }
  }
  std::size_t bytes() const { return inst_.size() * sizeof(Num); }
  std::size_t instances() const { return k_; }

 private:
  template <class Emit>
  inline void flush(Emit&& emit) {
    Num* r = inst_.data() + head_ * n_;
    emit(next_, final_sum(A_, r));
    for (int j = 0; j < n_; ++j) r[j] = Num(j == A_.init ? 1 : 0);  // recycle as the newest instance
    head_ = (head_ + 1) % k_;
  }
  const Automaton& A_;
  int n_;
  std::uint64_t w_, slide_, next_;
  std::size_t k_ = 0, head_ = 0;
  std::vector<Num> inst_;
};

}  // namespace abax
