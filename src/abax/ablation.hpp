// Ablation engines (v2): the steps between the black-box two-stacks and RowStack, one idea per step.
//
//   rung 0  IbmSwag<...>      the authors' code of generic SWAG algorithms (IBM sliding-window-aggregators:
//                             TwoStacksLite, DABA, FiBA) on lifted n x n matrices, combined by O(n^3) products;
//                             the query is a full product, from which one row is read
//   rung 1  GenericTwoStacks  (engines.hpp) same representation, but front and query use the initial-state row
//   rung 2  TwoStacksElem     + event matrices are elementary: push / flip by O(n deg) row and column operations;
//                             the front still holds a full suffix matrix per element, the back only symbols
//   rung 3  RowFront          + the front needs one row per element (n numbers instead of n^2)
//   rung 4  RowStack          + rows are recomputed from the symbols chunk by chunk (engines.hpp)
//   rung 5  RowStackRT        + de-amortised, row-chain queries (engines.hpp)
#pragma once

#include <ostream>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

// ------------------------------------------------------------------------------------------------ rung 2
template <class Num>
class TwoStacksElem {
 public:
  explicit TwoStacksElem(const Automaton& A) : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), back_(nn_), G_(nn_), ans_(A.n) {
    set_identity(n_, back_.data());
  }
  void push(int c) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    mul_right(A_, c, back_.data());
  }
  void pop(int) {
    if (fpos_ == flen_) flip();
    syms_.pop_front();
    ++fpos_;
  }
  const Num* row() {
    if (fpos_ == flen_) {
      for (int j = 0; j < n_; ++j) ans_[j] = back_[static_cast<std::size_t>(A_.init) * n_ + j];
    } else {
      const Num* top = front_.data() + fpos_ * nn_ + static_cast<std::size_t>(A_.init) * n_;
      row_times(n_, top, back_.data(), ans_.data());
    }
    return ans_.data();
  }
  std::size_t size() const { return syms_.size(); }
  std::size_t bytes() const { return syms_.bytes() + (front_.capacity() + 2 * nn_ + n_) * sizeof(Num); }
  static constexpr const char* name = "two-stacks-elementary";

 private:
  void flip() {
    const std::uint64_t lo = syms_.head();
    flen_ = syms_.size();
    fpos_ = 0;
    front_.resize(flen_ * nn_);
    set_identity(n_, G_.data());
    for (std::size_t i = flen_; i-- > 0;) {  // suffix products, newest first
      mul_left(A_, syms_[lo + i], G_.data());
      std::copy(G_.begin(), G_.end(), front_.begin() + static_cast<std::ptrdiff_t>(i * nn_));
    }
    set_identity(n_, back_.data());
  }
  const Automaton& A_;
  int n_;
  std::size_t nn_;
  SymBuffer syms_;
  std::size_t flen_ = 0, fpos_ = 0;
  std::vector<Num> front_, back_, G_, ans_;
};

// ------------------------------------------------------------------------------------------------ rung 3
template <class Num>
class RowFront {
 public:
  explicit RowFront(const Automaton& A) : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), back_(nn_), G_(nn_), ans_(A.n) {
    set_identity(n_, back_.data());
  }
  void push(int c) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    mul_right(A_, c, back_.data());
  }
  void pop(int) {
    if (fpos_ == flen_) flip();
    syms_.pop_front();
    ++fpos_;
  }
  const Num* row() {
    if (fpos_ == flen_) {
      for (int j = 0; j < n_; ++j) ans_[j] = back_[static_cast<std::size_t>(A_.init) * n_ + j];
    } else {
      row_times(n_, rows_.data() + fpos_ * n_, back_.data(), ans_.data());
    }
    return ans_.data();
  }
  std::size_t size() const { return syms_.size(); }
  std::size_t bytes() const { return syms_.bytes() + (rows_.capacity() + 2 * nn_ + n_) * sizeof(Num); }
  static constexpr const char* name = "row-front";

 private:
  void flip() {
    const std::uint64_t lo = syms_.head();
    flen_ = syms_.size();
    fpos_ = 0;
    rows_.resize(flen_ * static_cast<std::size_t>(n_));
    set_identity(n_, G_.data());
    for (std::size_t i = flen_; i-- > 0;) {
      mul_left(A_, syms_[lo + i], G_.data());
      const Num* r = G_.data() + static_cast<std::size_t>(A_.init) * n_;
      std::copy(r, r + n_, rows_.begin() + static_cast<std::ptrdiff_t>(i * n_));
    }
    set_identity(n_, back_.data());
  }
  const Automaton& A_;
  int n_;
  std::size_t nn_;
  SymBuffer syms_;
  std::size_t flen_ = 0, fpos_ = 0;
  std::vector<Num> rows_, back_, G_, ans_;
};

// ------------------------------------------------------------------------------------------------ rung 0
// Lifted matrix with inline storage (no allocation per combine); only the leading n x n block is used.
template <class Num, int NMAX>
struct MatN {
  int n = 0;
  Num a[NMAX * NMAX];
  // FiBA compares aggregates to stop repairs early and prints them in its debug output
  friend bool operator==(const MatN& x, const MatN& y) {
    if (x.n != y.n) return false;
    for (int i = 0; i < x.n * x.n; ++i)
      if (!(x.a[i] == y.a[i])) return false;
    return true;
  }
  friend std::ostream& operator<<(std::ostream& os, const MatN& m) { return os << "MatN(" << m.n << ")"; }
};

// Monoid of lifted event matrices in the binOpFunc interface of the IBM library (In / Partial / Out, lift,
// combine, lower, identity).  The automaton is global because the library default-constructs the operator.
template <class Num, int NMAX>
struct IbmMatProd {
  typedef int In;
  typedef MatN<Num, NMAX> Partial;
  typedef MatN<Num, NMAX> Out;
  static inline const Automaton* A = nullptr;
  static inline Partial identity{};
  static void setup(const Automaton* a) {
    A = a;
    identity.n = a->n;
    for (int i = 0; i < NMAX * NMAX; ++i) identity.a[i] = Num(0);
    for (int i = 0; i < a->n; ++i) identity.a[i * a->n + i] = Num(1);
  }
  Partial lift(const In& c) const {
    Partial M;
    const int n = A->n;
    M.n = n;
    for (int i = 0; i < n * n; ++i) M.a[i] = Num(0);
    if (A->plain[c]) {
      for (int i = 0; i < n; ++i) M.a[i * n + i] = Num(1);
    } else {
      for (int p = 0; p < n; ++p)
        if (A->skip[c][p] >= 0) M.a[p * n + A->skip[c][p]] += Num(1);
    }
    for (const auto& [p, q] : A->edges[c]) M.a[p * n + q] += Num(1);
    return M;
  }
  Partial combine(const Partial& x, const Partial& y) const {
    Partial z;
    z.n = x.n;
    matmul(x.n, x.a, y.a, z.a);
    return z;
  }
  Out lower(const Partial& p) const { return p; }
};

// Engine interface around an IBM aggregate (Agg = twostackslite / daba / btree Aggregate of IbmMatProd).
template <class Agg, class Num, int NMAX>
class IbmSwag {
 public:
  template <class Make>
  IbmSwag(const Automaton& A, Make make, const char* label) : A_(A), agg_(make()), ans_(A.n), label_(label) {}
  void push(int c) { agg_.insert(c); ++size_; }
  void pop(int) { agg_.evict(); --size_; }
  const Num* row() {
    const auto M = agg_.query();
    for (int j = 0; j < A_.n; ++j) ans_[j] = M.a[A_.init * A_.n + j];
    return ans_.data();
  }
  std::size_t size() const { return size_; }
  // the library does not report its memory; the drivers measure the process instead (see bench rss fields)
  std::size_t bytes() const { return size_ * sizeof(MatN<Num, NMAX>); }
  const char* label() const { return label_; }

 private:
  const Automaton& A_;
  Agg agg_;
  std::vector<Num> ans_;
  const char* label_;
  std::size_t size_ = 0;
};

}  // namespace abax
