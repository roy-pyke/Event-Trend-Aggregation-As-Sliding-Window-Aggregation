// Aggregates beyond COUNT: the reduction over an arbitrary commutative semiring K.
//
// An event of type c with weight w in K is the matrix  I (+) w T_c ;  the entry [p][q] of a window product is
//     (+)_{position sets leading p -> q}  (x)_{events in the set} w(event).
//   Dual<Num>  : a + b x with x^2 = 0 (expectation semiring).  With w = 1 + v x:  a = COUNT, b = SUM of the payloads
//                over all matches; AVG = b / a.
//   MinSR      : (min, min) with a separate zero.  With w = v:  MIN of the payloads over all matches (MAX: negate).
// SemiringTwoStacks is the plain two-stacks algorithm on full matrices.  It needs no subtraction, hence works for
// every semiring; it is the general (unoptimised) counterpart of the COUNT engines in engines.hpp.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "automaton.hpp"
#include "num.hpp"

namespace abax {

template <class Num>
struct Dual {
  Num a{0}, b{0};
  Dual() = default;
  Dual(const Num& a_, const Num& b_) : a(a_), b(b_) {}
  static Dual zero() { return Dual(Num(0), Num(0)); }
  static Dual one() { return Dual(Num(1), Num(0)); }
  friend Dual operator+(const Dual& x, const Dual& y) { return Dual(x.a + y.a, x.b + y.b); }
  friend Dual operator*(const Dual& x, const Dual& y) { return Dual(x.a * y.a, x.a * y.b + x.b * y.a); }
};

struct MinSR {
  double v = 0;
  bool bot = true;  // the additive zero: "no position set"
  static MinSR zero() { return MinSR{}; }
  static MinSR one() { return MinSR{std::numeric_limits<double>::infinity(), false}; }
  static MinSR of(double x) { return MinSR{x, false}; }
  friend MinSR operator+(const MinSR& x, const MinSR& y) {
    if (x.bot) return y;
    if (y.bot) return x;
    return MinSR{x.v < y.v ? x.v : y.v, false};
  }
  friend MinSR operator*(const MinSR& x, const MinSR& y) {
    if (x.bot || y.bot) return MinSR{};
    return MinSR{x.v < y.v ? x.v : y.v, false};
  }
};

template <class K>
class SemiringTwoStacks {
 public:
  explicit SemiringTwoStacks(const Automaton& A) : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), back_(nn_), tmp_(nn_), elem_(nn_), ans_(A.n) { identity(back_); }
  void push(int c, const K& w) {
    if (A_.plain[c]) {
      identity(elem_);
    } else {  // S_c with weight one
      for (auto& e : elem_) e = K::zero();
      for (int p = 0; p < n_; ++p)
        if (A_.skip[c][p] >= 0) elem_[static_cast<std::size_t>(p) * n_ + A_.skip[c][p]] = K::one();
    }
    for (const auto& [p, q] : A_.edges[c]) elem_[static_cast<std::size_t>(p) * n_ + q] = elem_[static_cast<std::size_t>(p) * n_ + q] + w;
    back_vals_.insert(back_vals_.end(), elem_.begin(), elem_.end());
    mul(back_.data(), elem_.data(), tmp_.data());
    back_.swap(tmp_);
  }
  void pop() {
    if (front_.empty()) {  // flip: suffix products of the back part, the oldest element ends on top
      const std::size_t m = back_vals_.size() / nn_;
      front_.resize(m * nn_);
      std::vector<K> acc(nn_);
      identity(acc);
      for (std::size_t k = 0; k < m; ++k) {
        mul(back_vals_.data() + (m - 1 - k) * nn_, acc.data(), tmp_.data());
        acc = tmp_;
        std::copy(acc.begin(), acc.end(), front_.begin() + static_cast<std::ptrdiff_t>(k * nn_));
      }
      back_vals_.clear();
      identity(back_);
    }
    front_.resize(front_.size() - nn_);
  }
  // entry [init][q] of the window product, for all q
  const K* row() {
    for (int j = 0; j < n_; ++j) {
      if (front_.empty()) {
        ans_[j] = back_[static_cast<std::size_t>(A_.init) * n_ + j];
      } else {
        const K* top = front_.data() + front_.size() - nn_ + static_cast<std::size_t>(A_.init) * n_;
        K s = K::zero();
        for (int k = 0; k < n_; ++k) s = s + top[k] * back_[static_cast<std::size_t>(k) * n_ + j];
        ans_[j] = s;
      }
    }
    return ans_.data();
  }
  // (+) over the accepting states (the empty position set, of weight one, is included if the initial state accepts)
  K accepted() {
    const K* r = row();
    K s = K::zero();
    for (int q = 0; q < n_; ++q)
      if (A_.is_final[q]) s = s + r[q];
    return s;
  }

 private:
  void identity(std::vector<K>& M) const {
    for (int i = 0; i < n_; ++i)
      for (int j = 0; j < n_; ++j) M[static_cast<std::size_t>(i) * n_ + j] = i == j ? K::one() : K::zero();
  }
  void mul(const K* X, const K* Y, K* out) const {
    for (int i = 0; i < n_; ++i)
      for (int j = 0; j < n_; ++j) {
        K s = K::zero();
        for (int k = 0; k < n_; ++k) s = s + X[static_cast<std::size_t>(i) * n_ + k] * Y[static_cast<std::size_t>(k) * n_ + j];
        out[static_cast<std::size_t>(i) * n_ + j] = s;
      }
  }
  const Automaton& A_;
  int n_;
  std::size_t nn_;
  std::vector<K> front_, back_vals_, back_, tmp_, elem_, ans_;
};

}  // namespace abax
