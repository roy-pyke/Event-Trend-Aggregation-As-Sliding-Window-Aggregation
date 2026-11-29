// FIFO window engines.  Every engine maintains, for the current window w = c_1 .. c_m (relevant symbols only),
//     row()[q] = ( e_init^T  M_{c_1} M_{c_2} ... M_{c_m} )[q],     M_c = I + T_c,
// i.e. the number of (partial) matches of the window that end in state q (the empty one included).
//
// Common interface:   push(sym)  append the newest event
//                     pop(sym)   evict the oldest event (its symbol is passed for engines that need it)
//                     row()      pointer to n counters, valid until the next mutation
//                     bytes()    memory held by the engine
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

// ------------------------------------------------------------------------------------------------
// Recompute: keeps the raw window and re-runs the DP on every query.  O(m * deg) per query.
template <class Num>
class Recompute {
 public:
  explicit Recompute(const Automaton& A) : A_(A), ans_(A.n) {}
  void push(int c) { syms_.push_back(static_cast<std::uint8_t>(c)); }
  void pop(int) { syms_.pop_front(); }
  const Num* row() {
    for (int i = 0; i < A_.n; ++i) ans_[i] = Num(i == A_.init ? 1 : 0);
    for (std::uint64_t s = syms_.head(); s != syms_.tail(); ++s) step_row(A_, syms_[s], ans_.data());
    return ans_.data();
  }
  std::size_t size() const { return syms_.size(); }
  std::size_t bytes() const { return syms_.bytes() + ans_.size() * sizeof(Num); }
  static constexpr const char* name = "recompute";

 private:
  const Automaton& A_;
  SymBuffer syms_;
  std::vector<Num> ans_;
};

// ------------------------------------------------------------------------------------------------
// GenericTwoStacks: the textbook two-stacks SWAG with the monoid used as a black box:
// every element is lifted to a full matrix and combined with a general O(n^3) product.
template <class Num>
class GenericTwoStacks {
 public:
  explicit GenericTwoStacks(const Automaton& A) : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), back_agg_(nn_), ans_(A.n), tmp_(nn_), elem_(nn_) {
    set_identity(n_, back_agg_.data());
  }
  void push(int c) {
    lift(c, elem_.data());
    back_vals_.insert(back_vals_.end(), elem_.begin(), elem_.end());
    matmul(n_, back_agg_.data(), elem_.data(), tmp_.data());
    back_agg_.swap(tmp_);
  }
  void pop(int) {
    if (front_.empty()) flip();
    front_.resize(front_.size() - nn_);
  }
  const Num* row() {
    if (front_.empty()) {
      for (int j = 0; j < n_; ++j) ans_[j] = back_agg_[static_cast<std::size_t>(A_.init) * n_ + j];
    } else {
      row_times(n_, front_.data() + front_.size() - nn_ + static_cast<std::size_t>(A_.init) * n_, back_agg_.data(), ans_.data());
    }
    return ans_.data();
  }
  std::size_t bytes() const { return (front_.capacity() + back_vals_.capacity() + 3 * nn_ + n_) * sizeof(Num); }
  static constexpr const char* name = "generic-two-stacks";

 private:
  void lift(int c, Num* M) const {
    if (A_.plain[c]) {
      set_identity(n_, M);
    } else {
      for (std::size_t i = 0; i < nn_; ++i) M[i] = Num(0);
      for (int p = 0; p < n_; ++p)
        if (A_.skip[c][p] >= 0) M[static_cast<std::size_t>(p) * n_ + A_.skip[c][p]] += Num(1);
    }
    for (const auto& [p, q] : A_.edges[c]) M[static_cast<std::size_t>(p) * n_ + q] += Num(1);
  }
  void flip() {
    const std::size_t m = back_vals_.size() / nn_;
    front_.resize(m * nn_);
    std::vector<Num> acc(nn_);
    set_identity(n_, acc.data());
    for (std::size_t k = 0; k < m; ++k) {  // newest first: suffix products, oldest ends on top of the stack
      const Num* v = back_vals_.data() + (m - 1 - k) * nn_;
      matmul(n_, v, acc.data(), tmp_.data());
      acc = tmp_;
      std::copy(acc.begin(), acc.end(), front_.begin() + static_cast<std::ptrdiff_t>(k * nn_));
    }
    back_vals_.clear();
    set_identity(n_, back_agg_.data());
  }
  const Automaton& A_;
  int n_;
  std::size_t nn_;
  std::vector<Num> front_, back_vals_, back_agg_, ans_, tmp_, elem_;
};

// ------------------------------------------------------------------------------------------------
// Chunk size of a segment of len events: B = ceil(sqrt(n * len)) balances the len / B suffix matrices (n^2 numbers
// each) against the B rows (n numbers each) of the chunk being evicted, 2 n^1.5 sqrt(len) numbers in total.
// Short segments are a single chunk (B >= kMinChunk), so that their elements are swept once, not twice.
// A fixed size can be requested instead (chunk > 0).
inline constexpr std::size_t kMinChunk = 64;
inline std::size_t chunk_size(std::size_t chunk, int n, std::size_t len) {
  if (chunk > 0) return chunk;
  const double target = std::sqrt(static_cast<double>(n) * static_cast<double>(len));
  std::size_t b = static_cast<std::size_t>(target);
  while (b * b < static_cast<std::size_t>(n) * len) ++b;
  return std::max<std::size_t>(b, kMinChunk);
}

// ------------------------------------------------------------------------------------------------
// RowStack: structure-aware two-stacks (amortised).
//   * events are stored as one byte (their symbol); nothing is lifted to a matrix;
//   * the front stack keeps only the initial-state *row* of every suffix product, and only for the
//     chunk that is currently being evicted; one full suffix matrix is kept per chunk of B events;
//   * the back part is a single matrix, updated by column operations of an elementary matrix.
// push: O(n deg) ring operations; pop: O(n^2); flip and chunk sweeps: O(n deg) per element, amortised.
template <class Num>
class RowStack {
 public:
  explicit RowStack(const Automaton& A, std::size_t chunk = 0)
      : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), chunk_(chunk), B_(std::max<std::size_t>(chunk, 1)), back_(nn_), G_(nn_), ans_(A.n) {
    set_identity(n_, back_.data());
    reset_ans();
  }
  void push(int c) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    mul_right(A_, c, back_.data());
    step_row(A_, c, ans_.data());
  }
  void pop(int) {
    if (fpos_ == flen_) flip();
    syms_.pop_front();
    ++fpos_;
    if (fpos_ == flen_) {
      reset_top();
    } else {
      if (fpos_ % B_ == 0) load_chunk(fpos_ / B_);
      top_ = rows_.data() + (fpos_ % B_) * n_;
    }
    row_times(n_, top_, back_.data(), ans_.data());
  }
  const Num* row() { return ans_.data(); }
  std::size_t size() const { return syms_.size(); }
  std::size_t bytes() const { return syms_.bytes() + (mats_.capacity() + rows_.size() + 2 * nn_ + 2 * n_) * sizeof(Num); }
  static constexpr const char* name = "row-stack";

 private:
  void reset_top() {
    e0_.assign(n_, Num(0));
    e0_[A_.init] = Num(1);
    top_ = e0_.data();
  }
  void reset_ans() {
    reset_top();
    for (int j = 0; j < n_; ++j) ans_[j] = e0_[j];
  }
  // the back part [head, tail) becomes the new front
  void flip() {
    flo_ = syms_.head();
    flen_ = syms_.size();
    fpos_ = 0;
    B_ = chunk_size(chunk_, n_, flen_);
    const std::size_t nchunks = (flen_ + B_ - 1) / B_;
    mats_.resize(nchunks * nn_);
    if (rows_.size() < std::min(flen_, B_) * n_) rows_.resize(std::min(flen_, B_) * n_);  // grows to B rows at most
    set_identity(n_, G_.data());
    for (std::size_t i = flen_; i-- > 0;) {
      mul_left(A_, syms_[flo_ + i], G_.data());
      if (i < B_) {
        const Num* r = G_.data() + static_cast<std::size_t>(A_.init) * n_;
        std::copy(r, r + n_, rows_.begin() + static_cast<std::ptrdiff_t>(i * n_));
      } else if (i % B_ == 0) {
        std::copy(G_.begin(), G_.end(), mats_.begin() + static_cast<std::ptrdiff_t>((i / B_) * nn_));
      }
    }
    set_identity(n_, back_.data());
    top_ = rows_.data();
  }
  // rows of chunk j (j >= 1) from the suffix matrix of chunk j+1
  void load_chunk(std::size_t j) {
    const std::size_t lo = j * B_, hi = std::min(flen_, lo + B_);
    if (hi == flen_) set_identity(n_, G_.data());
    else std::copy(mats_.begin() + static_cast<std::ptrdiff_t>((j + 1) * nn_), mats_.begin() + static_cast<std::ptrdiff_t>((j + 2) * nn_), G_.begin());
    for (std::size_t i = hi; i-- > lo;) {
      mul_left(A_, syms_[flo_ + i], G_.data());
      const Num* r = G_.data() + static_cast<std::size_t>(A_.init) * n_;
      std::copy(r, r + n_, rows_.begin() + static_cast<std::ptrdiff_t>((i - lo) * n_));
    }
  }

  const Automaton& A_;
  int n_;
  std::size_t nn_, chunk_, B_;
  SymBuffer syms_;
  std::uint64_t flo_ = 0;            // sequence number of the first element of the front segment
  std::size_t flen_ = 0, fpos_ = 0;  // front segment length and number of elements already evicted from it
  std::vector<Num> back_, G_, mats_, rows_, ans_, e0_;
  const Num* top_ = nullptr;
};

// ------------------------------------------------------------------------------------------------
// RowStackRT: de-amortised RowStack ("geometric segments").
// The window is  seg_1 seg_2 ... seg_k back.  Whenever |back| exceeds the total size of the frozen segments, the
// back is frozen into a new segment.  Each new segment is larger than everything before it, so k <= log2(m + 1).
// Nothing is ever computed in one piece:
//   * background sweep: every operation performs two steps of the backward sweep of the oldest segment that is
//     not yet swept; the sweep records the suffix matrices at the chunk boundaries and the rows of the first
//     chunk, and it always finishes before the segment becomes the oldest one;
//   * chunk look-ahead: while the oldest segment is evicted chunk by chunk, every pop performs one step of the
//     sweep that produces the rows of the next chunk (a chunk has B elements, so the B pops of a chunk suffice).
// Hence a push or a pop performs a constant number of elementary steps and row-times-matrix products; in addition
// a freeze multiplies two matrices and the exhaustion of a segment multiplies at most k - 2.
//
// Query row (v2).  With chain = true (the default) the answer is the row chain
//     top * A_2 * ... * A_k * back,        A_j = product of the whole segment j,
// i.e. k row-times-matrix products and no matrix-times-matrix product at all: a freeze or an exhaustion only moves
// pointers.  For windows of constant length k <= 2, so every operation is O(n^2) in the worst case; in general
// 2^(k-3) < m1 / (m0 + 1) bounds k.  chain = false keeps the v1 behaviour (the product A_2 ... A_k is maintained
// as a matrix, one matrix product per freeze and up to k - 2 per exhaustion); it is kept for the comparison only.
// Weighted = true (v2): SUM / AVG over skip-till-any-match automata with dual numbers (weighted.hpp); every event
// carries a payload (4 bytes), the event matrix is I + (1 + v x) T_c.
template <class Num> struct DualWeight;  // DualWeight<Num>::make(v) = 1 + v x, specialised in weighted.hpp
template <class Num, bool Weighted = false>
class RowStackRT {
 public:
  explicit RowStackRT(const Automaton& A, std::size_t chunk = 0, int steps_per_op = 2, bool chain = true)
      : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), chunk_(chunk), steps_(steps_per_op), chain_(chain), back_(nn_),
        tail_(chain ? 0 : nn_), Gp_(nn_), tmpM_(chain ? 0 : nn_), ans_(A.n), tmpr_(A.n), tmpr2_(A.n), e0_(A.n, Num(0)) {
    e0_[A_.init] = Num(1);
    set_identity(n_, back_.data());
    if (!chain_) set_identity(n_, tail_.data());
    ans_ = e0_;
  }
  void push(int c, float v = 0.0f) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    if constexpr (Weighted) {
      vals_.push_back(v);
      const Num w = DualWeight<Num>::make(v);
      mul_right_w(A_, c, w, back_.data());
      step_row_w(A_, c, w, ans_.data());
    } else {
      mul_right(A_, c, back_.data());
      step_row(A_, c, ans_.data());
    }
    ++back_len_;
    background(steps_);
    maybe_freeze();
  }
  void pop(int) {
    assert(!segs_.empty());
    background(steps_);  // before the eviction: the next segment must be ready when this pop exhausts the oldest one
    look_ahead_step();   // before the eviction: the next chunk must be ready when this pop exhausts the current one
    syms_.pop_front();
    if constexpr (Weighted) vals_.pop_front();
    Segment& s = segs_.front();
    ++s.pos;
    --front_total_;
    if (s.pos == s.len) {
      if (spare_.size() < 2) spare_.push_back(std::move(s));  // its buffers are reused by the next segment that is frozen
      segs_.pop_front();
      if (!segs_.empty()) {
        if (!chain_) rebuild_tail();
        enter_front();
      }
    } else if (s.pos == cur_hi_) {
      next_chunk(s);
    }
    refresh_ans();
    maybe_freeze();
  }
  const Num* row() { return ans_.data(); }
  std::size_t size() const { return syms_.size(); }
  std::size_t segments() const { return segs_.size(); }
  std::size_t late_sweeps() const { return late_sweeps_; }  // work that had to be finished in one piece: always 0
  std::size_t matmuls() const { return matmuls_; }          // matrix-times-matrix products: always 0 with chain = true
  std::size_t max_segments() const { return max_segs_; }
  std::size_t bytes() const {
    std::size_t b = syms_.bytes() + vals_.bytes() + (cur_.capacity() + nxt_.capacity() + back_.size() + tail_.size() + Gp_.size() + tmpM_.size() + 4 * n_) * sizeof(Num);
    for (const auto& s : segs_) b += (s.mats.capacity() + s.rows0.capacity() + s.agg.capacity() + s.G.capacity()) * sizeof(Num) + sizeof(Segment);
    for (const auto& s : spare_) b += (s.mats.capacity() + s.rows0.capacity() + s.agg.capacity() + s.G.capacity()) * sizeof(Num) + sizeof(Segment);
    return b;
  }
  static constexpr const char* name = "row-stack-rt";

 private:
  struct Segment {
    std::uint64_t lo = 0;      // sequence number of the first element
    std::size_t len = 0, pos = 0, B = 1, nchunks = 0;
    std::vector<Num> agg;      // product of the whole segment
    std::vector<Num> mats;     // suffix products starting at chunks nchunks-1, ..., 1 (in this order)
    std::vector<Num> rows0;    // initial-state rows of the suffixes starting in chunk 0, last element first
    std::vector<Num> G;        // working matrix of the background sweep
    std::size_t next = 0;      // the sweep has processed elements [next, len)
    bool swept = false;
  };

  // M <- M_e M for the buffered event with sequence number seq
  inline void left(std::uint64_t seq, Num* M) {
    if constexpr (Weighted) mul_left_w(A_, syms_[seq], DualWeight<Num>::make(vals_[seq]), M);
    else mul_left(A_, syms_[seq], M);
  }
  void maybe_freeze() {
    if (back_len_ <= front_total_) return;
    Segment s;
    if (!spare_.empty()) {  // reuse the buffers of an exhausted segment: no allocation while segment sizes are stable
      s = std::move(spare_.back());
      spare_.pop_back();
      s.mats.clear();
      s.rows0.clear();
    }
    s.lo = syms_.tail() - back_len_;
    s.len = back_len_;
    s.pos = 0;
    s.swept = false;
    s.agg.assign(back_.begin(), back_.end());
    s.next = s.len;
    s.B = chunk_size(chunk_, n_, s.len);
    s.nchunks = (s.len + s.B - 1) / s.B;
    // both are filled by the sweep; reserving does not touch the memory
    fit(s.mats, (s.nchunks - 1) * nn_);
    fit(s.rows0, std::min(s.len, s.B) * n_);
    s.G.resize(nn_);
    set_identity(n_, s.G.data());
    const bool becomes_front = segs_.empty();
    if (!becomes_front && !chain_) {
      matmul(n_, tail_.data(), s.agg.data(), tmpM_.data());
      tail_.swap(tmpM_);
      ++matmuls_;
    }
    segs_.push_back(std::move(s));
    max_segs_ = std::max(max_segs_, segs_.size());
    front_total_ += back_len_;
    back_len_ = 0;
    set_identity(n_, back_.data());
    if (becomes_front) enter_front();  // a segment that is frozen as the oldest one has a single element
  }
  void sweep_step(Segment& s) {
    const std::size_t i = --s.next;
    left(s.lo + i, s.G.data());
    if (i < s.B) {  // chunk 0: its rows are needed as soon as the segment becomes the oldest one
      const Num* r = s.G.data() + static_cast<std::size_t>(A_.init) * n_;
      s.rows0.insert(s.rows0.end(), r, r + n_);
    } else if (i % s.B == 0) {
      s.mats.insert(s.mats.end(), s.G.begin(), s.G.end());  // suffix matrix of chunk i / B
    }
    if (s.next == 0) s.swept = true;
  }
  // capacity for `need` numbers in an empty buffer; a buffer that is far too large is given back
  static void fit(std::vector<Num>& v, std::size_t need) {
    if (v.capacity() < need || v.capacity() > 4 * need + 64) {
      std::vector<Num>().swap(v);
      v.reserve(need);
    }
  }
  void background(int budget) {
    for (auto& s : segs_) {
      while (!s.swept && budget > 0) {
        sweep_step(s);
        --budget;
      }
      if (budget == 0) break;
    }
  }
  // the first segment has just become the oldest one: its sweep is complete, so the rows of its chunk 0 are there
  void enter_front() {
    Segment& t = segs_.front();
    if (!t.swept) {  // only for a segment of one element, frozen as the oldest one (Theorem on RowStack-RT)
      if (t.len > 1) ++late_sweeps_;
      while (!t.swept) sweep_step(t);
    }
    cur_.swap(t.rows0);  // the previous buffer stays with the segment and is reused
    t.rows0.clear();
    cur_hi_ = std::min(t.len, t.B);
    start_look_ahead(t, 1);
  }
  // start to produce the rows of chunk j of the oldest segment, from the suffix matrix of chunk j + 1
  void start_look_ahead(const Segment& s, std::size_t j) {
    nxt_.clear();
    la_lo_ = la_next_ = la_hi_ = 0;
    if (j >= s.nchunks) return;
    la_lo_ = j * s.B;
    la_hi_ = la_next_ = std::min(s.len, la_lo_ + s.B);
    if (nxt_.capacity() < (la_hi_ - la_lo_) * n_) fit(nxt_, s.B * n_);
    if (la_hi_ == s.len) {
      set_identity(n_, Gp_.data());
    } else {
      const std::size_t pos = (s.nchunks - 2 - j) * nn_;
      std::copy(s.mats.begin() + static_cast<std::ptrdiff_t>(pos), s.mats.begin() + static_cast<std::ptrdiff_t>(pos + nn_), Gp_.begin());
    }
  }
  void look_ahead_step() {
    if (la_next_ == la_lo_) return;
    const Segment& s = segs_.front();
    left(s.lo + --la_next_, Gp_.data());
    const Num* r = Gp_.data() + static_cast<std::size_t>(A_.init) * n_;
    nxt_.insert(nxt_.end(), r, r + n_);
  }
  // the current chunk of the oldest segment is exhausted: the look-ahead has produced the rows of the next one
  void next_chunk(const Segment& s) {
    if (la_next_ != la_lo_) {  // never taken: a chunk has B elements and every pop performs a look-ahead step
      ++late_sweeps_;
      while (la_next_ != la_lo_) look_ahead_step();
    }
    cur_.swap(nxt_);
    cur_hi_ = la_hi_;
    start_look_ahead(s, s.pos / s.B + 1);
  }
  void rebuild_tail() {  // v1 only (chain = false)
    set_identity(n_, tail_.data());
    for (std::size_t k = 1; k < segs_.size(); ++k) {
      matmul(n_, tail_.data(), segs_[k].agg.data(), tmpM_.data());
      tail_.swap(tmpM_);
      ++matmuls_;
    }
  }
  void refresh_ans() {
    if (segs_.empty()) {
      for (int j = 0; j < n_; ++j) ans_[j] = back_[static_cast<std::size_t>(A_.init) * n_ + j];
      return;
    }
    const Segment& s = segs_.front();
    const Num* top = cur_.data() + (cur_hi_ - 1 - s.pos) * n_;  // rows are stored last element first
    if (segs_.size() == 1) {
      row_times(n_, top, back_.data(), ans_.data());
    } else if (!chain_) {
      row_times(n_, top, tail_.data(), tmpr_.data());
      row_times(n_, tmpr_.data(), back_.data(), ans_.data());
    } else {  // row chain: top * A_2 * ... * A_k * back
      const Num* cur = top;
      Num* buf[2] = {tmpr_.data(), tmpr2_.data()};
      int b = 0;
      for (std::size_t k = 1; k < segs_.size(); ++k) {
        row_times(n_, cur, segs_[k].agg.data(), buf[b]);
        cur = buf[b];
        b ^= 1;
      }
      row_times(n_, cur, back_.data(), ans_.data());
    }
  }

  const Automaton& A_;
  int n_;
  std::size_t nn_, chunk_;
  int steps_;
  bool chain_;
  SymBuffer syms_;
  struct NoVals { std::size_t bytes() const { return 0; } };
  std::conditional_t<Weighted, SegBuffer<float, 12>, NoVals> vals_;
  std::deque<Segment> segs_;
  std::vector<Segment> spare_;  // exhausted segments whose buffers are reused
  std::size_t front_total_ = 0, back_len_ = 0, late_sweeps_ = 0, matmuls_ = 0, max_segs_ = 0;
  std::size_t cur_hi_ = 0;                          // the current chunk of the oldest segment ends before element cur_hi_
  std::size_t la_lo_ = 0, la_hi_ = 0, la_next_ = 0;  // look-ahead: chunk [la_lo_, la_hi_), elements [la_next_, la_hi_) done
  std::vector<Num> back_, tail_, Gp_, tmpM_, cur_, nxt_, ans_, tmpr_, tmpr2_, e0_;
};

// ------------------------------------------------------------------------------------------------
// Inverse: subtract-on-evict in the group generated by the event matrices.
//   push: W <- W (I + T_c)          pop: W <- (I + T_c)^{-1} W
// Applicable exactly when I + T_c is invertible for every c, i.e. no delta_c has a cycle of even length
// (the determinant proposition, Section 4.4 of the paper).  Trees hanging into a cycle are solved targets first; an odd cycle p_1 -> ... -> p_L -> p_1 by
//     X[p_1] = (W[p_1] - W[p_2] + W[p_3] - ... + W[p_L]) / 2,   X[p_L] = W[p_L] - X[p_1],  ...,  X[p_2] = W[p_2] - X[p_3]
// (a self-loop is the case L = 1).  Exact for ring number types; every cycle needs a division by 2, which exists
// for BigInt (exact: the alternating sum is even) and floats but not in Z/2^k.
template <class Num>
class Inverse {
 public:
  explicit Inverse(const Automaton& A) : A_(A), n_(A.n), W_(static_cast<std::size_t>(A.n) * A.n) {
    set_identity(n_, W_.data());
    prog_.resize(A.nsym);
    for (int c = 0; c < A.nsym; ++c) build(c);
  }
  static bool on_cycle(const Automaton& A, int c, int p) {
    int r = A.delta[c][p];
    for (int len = 1; r >= 0 && len <= A.n; ++len) {
      if (r == p) return true;
      r = A.delta[c][r];
    }
    return false;
  }
  static bool applicable(const Automaton& A, bool can_halve) {
    if (!A.any_match) return false;  // S_c + T_c is singular as soon as a partial match can be discarded
    for (int c = 0; c < A.nsym; ++c) {
      if (!A.invertible[c]) return false;  // an even cycle
      if (!can_halve)
        for (int p = 0; p < A.n; ++p)
          if (on_cycle(A, c, p)) return false;
    }
    return true;
  }
  void push(int c) { mul_right(A_, c, W_.data()); ++size_; }
  void pop(int c) {
    for (const Op& op : prog_[c]) {
      Num* d = W_.data() + static_cast<std::size_t>(op.dst) * n_;
      if (op.src < 0) {
        for (int j = 0; j < n_; ++j) d[j] = NumTraits<Num>::half(d[j]);
      } else if (op.add) {
        const Num* s = W_.data() + static_cast<std::size_t>(op.src) * n_;
        for (int j = 0; j < n_; ++j) d[j] += s[j];
      } else {
        const Num* s = W_.data() + static_cast<std::size_t>(op.src) * n_;
        for (int j = 0; j < n_; ++j) d[j] -= s[j];
      }
    }
    --size_;
  }
  const Num* row() { return W_.data() + static_cast<std::size_t>(A_.init) * n_; }
  std::size_t size() const { return size_; }
  std::size_t bytes() const { return W_.size() * sizeof(Num) + heap_bytes(W_); }
  static constexpr const char* name = "inverse";

 private:
  struct Op { int dst, src; bool add; };  // src < 0: halve row dst;  otherwise row dst += / -= row src
  // Solve (I + T_c) X = W for X in place:  X[p] + X[delta(p)] = W[p].  Cycles first (see the class comment), then
  // the trees hanging into them, targets first:  X[p] = W[p] - X[delta(p)].
  void build(int c) {
    std::vector<char> done(n_, 0), on_path(n_, 0);
    for (int p0 = 0; p0 < n_; ++p0) {  // find the cycles of the functional graph of delta_c
      std::vector<int> path;
      int q = p0;
      while (q >= 0 && !done[q] && !on_path[q]) {
        on_path[q] = 1;
        path.push_back(q);
        q = A_.delta[c][q];
      }
      if (q >= 0 && on_path[q]) {  // path from q to its end is a cycle  q = p_1 -> p_2 -> ... -> p_L -> q
        std::vector<int> cyc(std::find(path.begin(), path.end(), q), path.end());
        const std::size_t L = cyc.size();
        if (L % 2 == 0) {  // singular (det = 0, Section 4.4 of the paper): applicable() is false, the program is never run
          for (int v : cyc) done[v] = 1;
          for (int v : path) on_path[v] = 0;
          continue;
        }
        for (std::size_t j = 1; j < L; ++j) prog_[c].push_back({cyc[0], cyc[j], j % 2 == 0});  // W1 - W2 + W3 - ...
        prog_[c].push_back({cyc[0], -1, false});                                                // halve
        for (std::size_t i = L - 1; i >= 1; --i) prog_[c].push_back({cyc[i], cyc[(i + 1) % L], false});
        for (int v : cyc) done[v] = 1;
      }
      for (int v : path) on_path[v] = 0;
    }
    auto visit = [&](auto&& self, int p) -> void {
      if (done[p]) return;
      done[p] = 1;
      const int q = A_.delta[c][p];
      if (q < 0) return;
      self(self, q);
      prog_[c].push_back({p, q, false});
    };
    for (int p = 0; p < n_; ++p) visit(visit, p);
  }
  const Automaton& A_;
  int n_;
  std::vector<Num> W_;
  std::vector<std::vector<Op>> prog_;
  std::size_t size_ = 0;
};

}  // namespace abax
