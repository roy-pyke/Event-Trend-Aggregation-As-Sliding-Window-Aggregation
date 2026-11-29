// Low-level kernels shared by all engines: the three ways an event matrix M_c acts.  For skip-till-any-match
// M_c = I + T_c and the updates run in place; for other regular semantics (negation, contiguity, ...)
// M_c = S_c + T_c and the update goes through a temporary (Program::general).
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "automaton.hpp"

namespace abax {

// r <- r (I + T_c)            (one step of the left-to-right DP on a row vector of n counters)
template <class Num>
inline void step_row(const Automaton& A, int c, Num* r) {
  const Program& p = A.right[c];
  if (!p.needs_tmp) {
    for (const auto& [dst, src] : p.ops) r[dst] += r[src];
  } else {
    Num tmp[64];
    for (int i = 0; i < A.n; ++i) tmp[i] = r[i];
    if (p.general)
      for (int i = 0; i < A.n; ++i) r[i] = Num(0);
    for (const auto& [dst, src] : p.ops) r[dst] += tmp[src];
  }
}

// M <- M (I + T_c)            (append an event on the right of a product; column operations)
template <class Num>
inline void mul_right(const Automaton& A, int c, Num* M) {
  for (int i = 0; i < A.n; ++i) step_row(A, c, M + static_cast<std::size_t>(i) * A.n);
}

// M <- (I + T_c) M            (prepend an event on the left of a product; row operations)
template <class Num>
inline void mul_left(const Automaton& A, int c, Num* M) {
  const Program& p = A.left[c];
  const int n = A.n;
  if (!p.needs_tmp) {
    for (const auto& [dst, src] : p.ops) {
      Num* d = M + static_cast<std::size_t>(dst) * n;
      const Num* s = M + static_cast<std::size_t>(src) * n;
      if (dst == src) {
        for (int j = 0; j < n; ++j) d[j] += d[j];
      } else {
        for (int j = 0; j < n; ++j) d[j] += s[j];
      }
    }
  } else {
    std::vector<Num> old(M, M + static_cast<std::size_t>(n) * n);
    if (p.general)
      for (std::size_t i = 0; i < static_cast<std::size_t>(n) * n; ++i) M[i] = Num(0);
    for (const auto& [dst, src] : p.ops) {
      Num* d = M + static_cast<std::size_t>(dst) * n;
      const Num* s = old.data() + static_cast<std::size_t>(src) * n;
      for (int j = 0; j < n; ++j) d[j] += s[j];
    }
  }
}

template <class Num>
inline void set_identity(int n, Num* M) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) M[static_cast<std::size_t>(i) * n + j] = Num(i == j ? 1 : 0);
}

// out <- r M    (row vector times matrix)
template <class Num>
inline void row_times(int n, const Num* r, const Num* M, Num* out) {
  for (int j = 0; j < n; ++j) out[j] = Num(0);
  for (int k = 0; k < n; ++k) {
    const Num rk = r[k];
    const Num* row = M + static_cast<std::size_t>(k) * n;
    for (int j = 0; j < n; ++j) out[j] += rk * row[j];
  }
}

// out <- X Y    (generic matrix product; out must not alias the inputs)
template <class Num>
inline void matmul(int n, const Num* X, const Num* Y, Num* out) {
  for (int i = 0; i < n; ++i) row_times(n, X + static_cast<std::size_t>(i) * n, Y, out + static_cast<std::size_t>(i) * n);
}

// Number of matches represented by a state-count row (the empty match is never reported).
template <class Num>
inline Num final_sum(const Automaton& A, const Num* r) {
  Num s(0);
  for (int q = 0; q < A.n; ++q)
    if (A.is_final[q] && q != A.init) s += r[q];
  if (A.is_final[A.init]) s += r[A.init] - Num(1);
  return s;
}
// variant without subtraction, for automata whose initial state is not final (the common case)
template <class Num>
inline Num final_sum_nosub(const Automaton& A, const Num* r) {
  Num s(0);
  for (int q = 0; q < A.n; ++q)
    if (A.is_final[q]) s += r[q];
  return s;
}

// FIFO buffer addressed by absolute sequence numbers.
// While it holds at most 2^LogBlock elements it is one circular array that doubles on demand (the copy is bounded
// by the block size, so small windows -- e.g. many partitions -- stay small).  Beyond that it is a list of
// fixed-size blocks: push_back and pop_front then never copy existing elements, so no operation does work
// proportional to the buffer size (a growable array would copy the whole window whenever it doubles).
template <class T, std::size_t LogBlock = 12>
class SegBuffer {
 public:
  static constexpr std::size_t kBlock = std::size_t{1} << LogBlock;
  std::uint64_t head() const { return head_; }
  std::uint64_t tail() const { return tail_; }           // one past the newest
  std::size_t size() const { return static_cast<std::size_t>(tail_ - head_); }
  bool empty() const { return head_ == tail_; }
  const T& operator[](std::uint64_t seq) const {
    if (blocks_.empty()) return small_[seq & (cap_ - 1)];
    const std::uint64_t off = seq - base_;
    return blocks_[static_cast<std::size_t>(off >> LogBlock)][off & (kBlock - 1)];
  }
  const T& front() const { return (*this)[head_]; }
  void push_back(const T& v) {
    if (blocks_.empty()) {
      if (size() < cap_) {
        small_[tail_++ & (cap_ - 1)] = v;
        return;
      }
      if (cap_ < kBlock) {  // double the circular array (at most kBlock elements are copied)
        const std::size_t ncap = cap_ ? cap_ * 2 : 16;
        std::unique_ptr<T[]> bigger(new T[ncap]);
        for (std::uint64_t q = head_; q != tail_; ++q) bigger[q & (ncap - 1)] = small_[q & (cap_ - 1)];
        small_ = std::move(bigger);
        cap_ = ncap;
        small_[tail_++ & (cap_ - 1)] = v;
        return;
      }
      // the array is a full block: switch to the block list, with the current content as its first block
      std::unique_ptr<T[]> first(new T[kBlock]);
      for (std::uint64_t q = head_; q != tail_; ++q) first[q - head_] = small_[q & (cap_ - 1)];
      small_.reset();
      cap_ = 0;
      base_ = head_;
      blocks_.push_back(std::move(first));
    }
    const std::uint64_t off = tail_ - base_;
    if ((off >> LogBlock) == blocks_.size()) blocks_.emplace_back(new T[kBlock]);
    blocks_[static_cast<std::size_t>(off >> LogBlock)][off & (kBlock - 1)] = v;
    ++tail_;
  }
  void pop_front() {
    ++head_;
    if (!blocks_.empty() && head_ - base_ >= kBlock && blocks_.size() > 1) {  // the first block is entirely behind the head
      blocks_.pop_front();
      base_ += kBlock;
    }
  }
  std::size_t bytes() const { return (blocks_.empty() ? cap_ : blocks_.size() * kBlock) * sizeof(T); }

 private:
  std::unique_ptr<T[]> small_;
  std::size_t cap_ = 0;
  std::deque<std::unique_ptr<T[]>> blocks_;
  std::uint64_t base_ = 0, head_ = 0, tail_ = 0;  // base_: sequence number of the first slot of blocks_[0]
};

using SymBuffer = SegBuffer<std::uint8_t, 12>;

}  // namespace abax
