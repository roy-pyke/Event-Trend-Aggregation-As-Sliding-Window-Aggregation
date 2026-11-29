// Out-of-order window engine.
//
// Events may arrive in any order as long as they are not older than the current window start.  The answer at any
// time reflects all events received so far (no reordering buffer, no result delay); a late event is inserted where
// it belongs in time and the window product is repaired locally.
//
// Because the summary of a window is a product in a monoid, this needs no pattern-specific machinery:
//   * time is cut into buckets of `span` time units; a bucket keeps its events sorted by timestamp;
//   * the window is  [oldest bucket] [middle buckets] [newest bucket]:
//       - oldest bucket: initial-state rows of its suffixes (as in RowStack), so that expiry inside it is a lookup;
//       - middle buckets: one matrix each, combined by a segment tree; their product `mid` is cached;
//       - newest bucket ("hot"): one matrix, extended in O(n d) by an in-order arrival;
//   * an in-order event costs O(n d); closing a bucket or expiring one costs O(n^3 log C) for C buckets, amortised
//     over the events of the bucket; a late event costs O(B n d + n^3 log C) for buckets of B events.
// A query is  row(oldest) * mid * hot,  two row-times-matrix products.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"
#include "num.hpp"

namespace abax {

template <class Num>
class OooWindow {
 public:
  OooWindow(const Automaton& A, std::uint64_t bucket_span)
      : A_(A), n_(A.n), nn_(static_cast<std::size_t>(A.n) * A.n), span_(bucket_span), hot_(nn_), mid_(nn_), tmpM_(nn_), tmpM2_(nn_), G_(nn_), ans_(A.n), tmpr_(A.n) {
    set_identity(n_, hot_.data());
    set_identity(n_, mid_.data());
    resize_tree(64);
  }

  // Insert an event; returns false if it lies before the start of the last queried window (too late to matter).
  bool insert(std::uint64_t ts, int c) {
    if (queried_ && ts <= t0_) return false;
    const std::uint64_t b = ts / span_;
    if (buckets_.empty()) {
      lo_ = hi_ = b;
      buckets_.emplace_back();
    }
    if (b < lo_) open_left(b);
    while (hi_ < b) open_bucket();
    Bucket& bk = buckets_[static_cast<std::size_t>(b - lo_)];
    auto it = std::upper_bound(bk.ev.begin(), bk.ev.end(), ts, [](std::uint64_t t, const Ev& e) { return t < e.ts; });
    const bool at_end = it == bk.ev.end();
    bk.ev.insert(it, Ev{ts, static_cast<std::uint8_t>(c)});
    ++size_;
    if (b == hi_) {
      if (at_end) mul_right(A_, c, hot_.data());
      else bucket_matrix(bk, hot_.data());
      if (b == lo_) lo_rows_valid_ = false;
    } else if (b == lo_) {
      lo_rows_valid_ = false;
    } else {  // a middle bucket: repair its leaf and the cached product of the middle part
      bucket_matrix(bk, tmpM_.data());
      set_leaf(b, tmpM_.data());
      recompute_mid();
      ++late_repairs_;
    }
    return true;
  }

  // State-count row of the window {events with timestamp > t0}.  t0 must not decrease between calls.
  const Num* row(std::uint64_t t0) {
    t0_ = t0;
    queried_ = true;
    while (!buckets_.empty() && lo_ < hi_ && (lo_ + 1) * span_ <= t0 + 1) expire_bucket();  // whole bucket <= t0
    for (int j = 0; j < n_; ++j) ans_[j] = Num(j == A_.init ? 1 : 0);
    if (buckets_.empty()) return ans_.data();
    const Bucket& first = buckets_.front();
    const std::size_t i = static_cast<std::size_t>(std::upper_bound(first.ev.begin(), first.ev.end(), t0, [](std::uint64_t t, const Ev& e) { return t < e.ts; }) - first.ev.begin());
    if (lo_ == hi_) {  // single bucket: plain recurrence over its events inside the window
      for (std::size_t k = i; k < first.ev.size(); ++k) step_row(A_, first.ev[k].sym, ans_.data());
      return ans_.data();
    }
    if (!lo_rows_valid_) sweep_lo();
    const Num* top = i < first.ev.size() ? lo_rows_.data() + i * n_ : ans_.data();  // ans_ currently holds e_init
    row_times(n_, top, mid_.data(), tmpr_.data());
    row_times(n_, tmpr_.data(), hot_.data(), ans_.data());
    return ans_.data();
  }

  // State-count row of the window {events with t0 < timestamp <= t1} (v2: results for a past window end, e.g.
  // t1 = now - L for results delayed by L).  t0 must not decrease between calls (of row and row_range).
  // Cost: O(n^3 log C) for the middle buckets plus O(B d) for the partial buckets at both ends.
  const Num* row_range(std::uint64_t t0, std::uint64_t t1) {
    t0_ = t0;
    queried_ = true;
    while (!buckets_.empty() && lo_ < hi_ && (lo_ + 1) * span_ <= t0 + 1) expire_bucket();
    for (int j = 0; j < n_; ++j) ans_[j] = Num(j == A_.init ? 1 : 0);
    if (buckets_.empty() || t1 <= t0) return ans_.data();
    const std::uint64_t b1 = std::min<std::uint64_t>(hi_, t1 / span_);
    if (b1 < lo_) return ans_.data();
    const Bucket& hot = buckets_.back();
    if (b1 == hi_ && (hot.ev.empty() || hot.ev.back().ts <= t1)) return row(t0);  // the window ends after the newest event
    const Bucket& first = buckets_.front();
    const std::size_t i = static_cast<std::size_t>(std::upper_bound(first.ev.begin(), first.ev.end(), t0, [](std::uint64_t t, const Ev& e) { return t < e.ts; }) - first.ev.begin());
    if (b1 == lo_) {
      for (std::size_t k = i; k < first.ev.size() && first.ev[k].ts <= t1; ++k) step_row(A_, first.ev[k].sym, ans_.data());
      return ans_.data();
    }
    if (!lo_rows_valid_) sweep_lo();
    const Num* top = i < first.ev.size() ? lo_rows_.data() + i * n_ : ans_.data();
    if (b1 >= lo_ + 2) {  // middle buckets lo_+1 .. b1-1
      qM_.resize(nn_);
      const std::size_t a = static_cast<std::size_t>((lo_ + 1) & (cap_ - 1)), b = static_cast<std::size_t>((b1 - 1) & (cap_ - 1));
      if (a <= b) {
        range(a, b + 1, qM_.data());
      } else {
        range(a, cap_, tmpM_.data());
        std::vector<Num> right(nn_);
        range(0, b + 1, right.data());
        matmul(n_, tmpM_.data(), right.data(), qM_.data());
      }
      row_times(n_, top, qM_.data(), tmpr_.data());
    } else {
      std::copy(top, top + n_, tmpr_.begin());
    }
    for (const Ev& e : buckets_[static_cast<std::size_t>(b1 - lo_)].ev) {  // the partial bucket at the window end
      if (e.ts > t1) break;
      step_row(A_, e.sym, tmpr_.data());
    }
    std::copy(tmpr_.begin(), tmpr_.end(), ans_.begin());
    return ans_.data();
  }

  std::size_t size() const { return size_; }
  std::size_t buckets() const { return buckets_.size(); }
  std::size_t late_repairs() const { return late_repairs_; }
  std::size_t bytes() const {
    std::size_t b = (tree_.size() + lo_rows_.capacity() + 4 * nn_ + 2 * n_) * sizeof(Num);
    for (const auto& k : buckets_) b += k.ev.capacity() * sizeof(Ev) + sizeof(Bucket);
    return b;
  }

 private:
  struct Ev {
    std::uint64_t ts;
    std::uint8_t sym;
  };
  struct Bucket {
    std::vector<Ev> ev;  // sorted by timestamp, arrival order among equal timestamps
  };

  void bucket_matrix(const Bucket& bk, Num* M) const {
    set_identity(n_, M);
    for (const Ev& e : bk.ev) mul_right(A_, e.sym, M);
  }
  // the newest bucket is closed and a new, empty one is opened
  void open_bucket() {
    if (hi_ - lo_ + 2 > cap_) grow_tree();
    if (hi_ > lo_) {  // the closed bucket joins the middle part
      set_leaf(hi_, hot_.data());
      matmul(n_, mid_.data(), hot_.data(), tmpM_.data());
      mid_.swap(tmpM_);
    }
    ++hi_;
    buckets_.emplace_back();
    set_identity(n_, hot_.data());
  }
  // a late event is older than every live bucket (but inside the window): extend the bucket list to the left
  void open_left(std::uint64_t b) {
    while (lo_ > b) {
      if (hi_ - lo_ + 2 > cap_) grow_tree();
      if (lo_ < hi_) {  // the bucket that was the oldest becomes a middle bucket
        bucket_matrix(buckets_.front(), tmpM_.data());
        set_leaf(lo_, tmpM_.data());
      }
      --lo_;
      buckets_.emplace_front();
    }
    lo_rows_valid_ = false;
    recompute_mid();
  }
  // the oldest bucket leaves the window; the next one becomes the oldest and leaves the middle part
  void expire_bucket() {
    size_ -= buckets_.front().ev.size();
    buckets_.pop_front();
    ++lo_;
    lo_rows_valid_ = false;
    recompute_mid();
  }
  // initial-state rows of the suffixes of the oldest bucket
  void sweep_lo() {
    const Bucket& bk = buckets_.front();
    lo_rows_.resize(bk.ev.size() * n_);
    set_identity(n_, G_.data());
    for (std::size_t i = bk.ev.size(); i-- > 0;) {
      mul_left(A_, bk.ev[i].sym, G_.data());
      const Num* r = G_.data() + static_cast<std::size_t>(A_.init) * n_;
      std::copy(r, r + n_, lo_rows_.begin() + static_cast<std::ptrdiff_t>(i * n_));
    }
    lo_rows_valid_ = true;
  }

  // ---- segment tree over bucket ids (ring of cap_ leaves, leaf of bucket id at position id & (cap_ - 1))
  Num* node(std::size_t i) { return tree_.data() + i * nn_; }
  void resize_tree(std::size_t cap) {
    cap_ = cap;
    tree_.assign(2 * cap_ * nn_, Num(0));
    for (std::size_t i = 1; i < 2 * cap_; ++i) set_identity(n_, node(i));
  }
  void grow_tree() {  // rare: the window spans more buckets than the ring holds
    const std::uint64_t old_lo = lo_, old_hi = hi_;
    resize_tree(cap_ * 4);
    for (std::uint64_t b = old_lo + 1; b < old_hi; ++b) {  // leaves of the middle buckets
      bucket_matrix(buckets_[static_cast<std::size_t>(b - old_lo)], node(cap_ + (b & (cap_ - 1))));
    }
    for (std::size_t i = cap_ - 1; i >= 1; --i) matmul(n_, node(2 * i), node(2 * i + 1), node(i));
  }
  void set_leaf(std::uint64_t b, const Num* M) {
    std::size_t i = cap_ + static_cast<std::size_t>(b & (cap_ - 1));
    std::copy(M, M + nn_, node(i));
    for (i >>= 1; i >= 1; i >>= 1) matmul(n_, node(2 * i), node(2 * i + 1), node(i));
  }
  // product of the leaves at positions [l, r), in order
  void range(std::size_t l, std::size_t r, Num* out) {
    std::vector<Num>& L = rangeL_;
    std::vector<Num>& R = rangeR_;
    L.assign(nn_, Num(0));
    R.assign(nn_, Num(0));
    set_identity(n_, L.data());
    set_identity(n_, R.data());
    for (l += cap_, r += cap_; l < r; l >>= 1, r >>= 1) {
      if (l & 1) {
        matmul(n_, L.data(), node(l++), tmpM2_.data());
        L.swap(tmpM2_);
      }
      if (r & 1) {
        matmul(n_, node(--r), R.data(), tmpM2_.data());
        R.swap(tmpM2_);
      }
    }
    matmul(n_, L.data(), R.data(), out);
  }
  // mid = product of the buckets lo_+1 .. hi_-1
  void recompute_mid() {
    if (hi_ < lo_ + 2) {
      set_identity(n_, mid_.data());
      return;
    }
    const std::size_t a = static_cast<std::size_t>((lo_ + 1) & (cap_ - 1)), b = static_cast<std::size_t>((hi_ - 1) & (cap_ - 1));
    if (a <= b) {
      range(a, b + 1, mid_.data());
    } else {  // the ring wraps
      range(a, cap_, tmpM_.data());
      std::vector<Num> right(nn_);
      range(0, b + 1, right.data());
      matmul(n_, tmpM_.data(), right.data(), mid_.data());
    }
  }

  const Automaton& A_;
  int n_;
  std::size_t nn_;
  std::uint64_t span_;
  std::uint64_t lo_ = 0, hi_ = 0;       // ids of the oldest and newest live bucket
  std::uint64_t t0_ = 0;                // start of the last queried window
  bool queried_ = false;
  std::deque<Bucket> buckets_;          // buckets_[i] has id lo_ + i
  std::size_t cap_ = 0, size_ = 0, late_repairs_ = 0;
  std::vector<Num> tree_, hot_, mid_, tmpM_, tmpM2_, G_, ans_, tmpr_, lo_rows_, rangeL_, rangeR_, qM_;
  bool lo_rows_valid_ = false;
};

}  // namespace abax
