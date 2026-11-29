// SUM / AVG (v2): dual numbers a + b x (x^2 = 0) and weighted elementary steps.
//
// An event of type c with payload v is the matrix  I + (1 + v x) T_c  (skip-till-any-match).  The product over a
// window has a = COUNT and b = SUM of the payloads over all matches (each match contributes the sum of its
// events' payloads); AVG = b / a.  The weighted steps are the COUNT steps with the T_c part scaled by the weight,
// so every structure of engines.hpp carries over; only skip-till-any-match automata are supported here (the
// programs of other policies do not separate S_c from T_c).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "automaton.hpp"
#include "drivers.hpp"
#include "engines.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

template <class Num>
struct DualN {
  Num a{0}, b{0};
  DualN() = default;
  DualN(int v) : a(Num(v)), b(Num(0)) {}  // NOLINT (implicit on purpose: engines write Num(0), Num(1))
  DualN(const Num& a_, const Num& b_) : a(a_), b(b_) {}
  friend DualN operator+(const DualN& x, const DualN& y) { return DualN(x.a + y.a, x.b + y.b); }
  friend DualN operator-(const DualN& x, const DualN& y) { return DualN(x.a - y.a, x.b - y.b); }
  friend DualN operator*(const DualN& x, const DualN& y) { return DualN(x.a * y.a, x.a * y.b + x.b * y.a); }
  DualN& operator+=(const DualN& o) {
    a += o.a;
    b += o.b;
    return *this;
  }
  DualN& operator-=(const DualN& o) {
    a -= o.a;
    b -= o.b;
    return *this;
  }
  friend bool operator==(const DualN& x, const DualN& y) { return x.a == y.a && x.b == y.b; }
};

template <class X>
struct DualWeight<DualN<X>> {
  static DualN<X> make(float v) { return DualN<X>(X(1), X(static_cast<double>(v))); }
};

template <class X>
struct NumTraits<DualN<X>> {
  static constexpr const char* name = "dual";
  static double log2(const DualN<X>& v) { return NumTraits<X>::log2(v.a); }
  static DualN<X> half(const DualN<X>& v) { return DualN<X>(NumTraits<X>::half(v.a), NumTraits<X>::half(v.b)); }
  static std::string str(const DualN<X>& v) { return NumTraits<X>::str(v.a) + ";" + NumTraits<X>::str(v.b); }
};

inline void require_plain(const Automaton& A, int c) {
  if (!A.plain[c]) throw std::invalid_argument("weighted aggregates need skip-till-any-match without negation");
}

// r <- r (I + w T_c)
template <class Num>
inline void step_row_w(const Automaton& A, int c, const Num& w, Num* r) {
  require_plain(A, c);
  const Program& p = A.right[c];
  if (!p.needs_tmp) {
    for (const auto& [dst, src] : p.ops) r[dst] += r[src] * w;
  } else {
    Num tmp[64];
    for (int i = 0; i < A.n; ++i) tmp[i] = r[i];
    for (const auto& [dst, src] : p.ops) r[dst] += tmp[src] * w;
  }
}
// M <- M (I + w T_c)
template <class Num>
inline void mul_right_w(const Automaton& A, int c, const Num& w, Num* M) {
  for (int i = 0; i < A.n; ++i) step_row_w(A, c, w, M + static_cast<std::size_t>(i) * A.n);
}
// M <- (I + w T_c) M
template <class Num>
inline void mul_left_w(const Automaton& A, int c, const Num& w, Num* M) {
  require_plain(A, c);
  const Program& p = A.left[c];
  const int n = A.n;
  if (!p.needs_tmp) {
    for (const auto& [dst, src] : p.ops) {
      Num* d = M + static_cast<std::size_t>(dst) * n;
      const Num* s = M + static_cast<std::size_t>(src) * n;
      for (int j = 0; j < n; ++j) d[j] += s[j] * w;
    }
  } else {
    std::vector<Num> old(M, M + static_cast<std::size_t>(n) * n);
    for (const auto& [dst, src] : p.ops) {
      Num* d = M + static_cast<std::size_t>(dst) * n;
      const Num* s = old.data() + static_cast<std::size_t>(src) * n;
      for (int j = 0; j < n; ++j) d[j] += s[j] * w;
    }
  }
}

// ------------------------------------------------------------------------------------------------ baselines
// Weighted recompute: the buffered window (symbol + payload) is folded at every query.
template <class Num>
class WRecompute {
 public:
  explicit WRecompute(const Automaton& A) : A_(A), ans_(A.n) {}
  void push(int c, float v) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    vals_.push_back(v);
  }
  void pop(int) {
    syms_.pop_front();
    vals_.pop_front();
  }
  const Num* row() {
    for (int i = 0; i < A_.n; ++i) ans_[i] = Num(i == A_.init ? 1 : 0);
    for (std::uint64_t s = syms_.head(); s != syms_.tail(); ++s) step_row_w(A_, syms_[s], DualWeight<Num>::make(vals_[s]), ans_.data());
    return ans_.data();
  }
  std::size_t bytes() const { return syms_.bytes() + vals_.bytes() + ans_.size() * sizeof(Num); }

 private:
  const Automaton& A_;
  SymBuffer syms_;
  SegBuffer<float, 12> vals_;
  std::vector<Num> ans_;
};

// Weighted window driver (WITHIN w SLIDE slide) for engines with push(c, v).
template <class Engine, class Num>
class WWindowQuery {
 public:
  WWindowQuery(const Automaton& A, Engine& eng, std::uint64_t w, std::uint64_t slide) : A_(A), eng_(eng), w_(w), slide_(slide), next_(slide) {}
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, float v, Emit&& emit) {
    while (next_ < ts) {
      flush(next_, emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    eng_.push(sym, v);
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
    while (!win_.empty() && win_.front().ts_value() + w_ <= T) {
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

// Weighted per-window counters (COGRA-style): one dual row per window instance.
template <class Num>
class WPerWindowQuery {
 public:
  WPerWindowQuery(const Automaton& A, std::uint64_t w, std::uint64_t slide) : A_(A), n_(A.n), w_(w), slide_(slide), next_(slide) {
    k_ = static_cast<std::size_t>((w + slide - 1) / slide);
    inst_.assign(k_ * n_, Num(0));
    for (std::size_t i = 0; i < k_; ++i) inst_[i * n_ + A_.init] = Num(1);
  }
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, float v, Emit&& emit) {
    while (next_ < ts) {
      flush(emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    const Num wgt = DualWeight<Num>::make(v);
    std::uint64_t T = next_;
    for (std::size_t j = 0; j < k_ && T < ts + w_; ++j, T += slide_) step_row_w(A_, sym, wgt, inst_.data() + ((head_ + j) % k_) * n_);
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts) {
      flush(emit);
      next_ += slide_;
    }
  }
  std::size_t bytes() const { return inst_.size() * sizeof(Num); }

 private:
  template <class Emit>
  inline void flush(Emit&& emit) {
    Num* r = inst_.data() + head_ * n_;
    emit(next_, final_sum(A_, r));
    for (int j = 0; j < n_; ++j) r[j] = Num(j == A_.init ? 1 : 0);
    head_ = (head_ + 1) % k_;
  }
  const Automaton& A_;
  int n_;
  std::uint64_t w_, slide_, next_;
  std::size_t k_ = 0, head_ = 0;
  std::vector<Num> inst_;
};

}  // namespace abax
