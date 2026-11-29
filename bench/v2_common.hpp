// v2 benchmark helpers: stream files (text or binary), process memory, and the keyed drivers.
#pragma once

#include <mach/mach.h>
#include <sys/resource.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "abax/automaton.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "abax/kernel.hpp"
#include "abax/num.hpp"
#include "abax/stream.hpp"

namespace v2 {

// ------------------------------------------------------------------------------------------------ streams
// Binary format (written by experiments/v2/convert_*.py):
//   "ABXS" | u32 version=1 | u64 count | u32 flags (1: keys, 2: values) | u32 reserved
//   u64 ts[count] | char type[count] | u32 key[count] (if flags & 1) | f32 value[count] (if flags & 2)
// Text format: one event per line, "TYPE TS [KEY [VALUE]]" (or SuSe's "TYPE TS TYPE TS ..." stream).
struct Stream {
  std::vector<std::uint64_t> ts;
  std::vector<char> type;
  std::vector<std::uint32_t> key;
  std::vector<float> val;
  bool has_key = false, has_val = false;
  std::size_t size() const { return ts.size(); }
};

inline Stream load(const std::string& path, std::size_t limit = SIZE_MAX) {
  Stream s;
  if (path.rfind("synthetic:", 0) == 0) {
    // synthetic:N:ALPHABET:ZIPF_S:SEED, the generator of the first harness (timestamps 1, 2, 3, ...), so that its
    // experiments can be re-measured on the same stream (2026-11-22: e13 -> run2.py sem).  The generator's vector is
    // freed before the caller's RSS baseline: runs on synthetic streams do not report RSS.
    std::vector<std::string> p;
    for (std::size_t b = 0;;) {
      const std::size_t e = path.find(':', b);
      p.push_back(path.substr(b, e == std::string::npos ? std::string::npos : e - b));
      if (e == std::string::npos) break;
      b = e + 1;
    }
    if (p.size() != 5) throw std::invalid_argument("synthetic:N:ALPHABET:ZIPF:SEED");
    const auto raw = abax::synthetic_stream(std::min<std::size_t>(limit, std::strtoull(p[1].c_str(), nullptr, 10)), p[2],
                                            std::strtod(p[3].c_str(), nullptr), std::strtoull(p[4].c_str(), nullptr, 10));
    s.ts.reserve(raw.size());
    s.type.reserve(raw.size());
    for (const auto& e : raw) {
      s.ts.push_back(e.ts);
      s.type.push_back(e.type);
    }
    return s;
  }
  if (path.size() > 4 && path.substr(path.size() - 4) == ".bin") {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[4];
    std::uint32_t version, flags, reserved;
    std::uint64_t count;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&count), 8);
    in.read(reinterpret_cast<char*>(&flags), 4);
    in.read(reinterpret_cast<char*>(&reserved), 4);
    if (std::memcmp(magic, "ABXS", 4) != 0 || version != 1) throw std::runtime_error("bad stream file " + path);
    const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(count, limit));
    s.ts.resize(n);
    s.type.resize(n);
    in.read(reinterpret_cast<char*>(s.ts.data()), static_cast<std::streamsize>(n * 8));
    in.seekg(static_cast<std::streamoff>(24 + count * 8));
    in.read(s.type.data(), static_cast<std::streamsize>(n));
    std::streamoff off = static_cast<std::streamoff>(24 + count * 9);
    if (flags & 1) {
      s.has_key = true;
      s.key.resize(n);
      in.seekg(off);
      in.read(reinterpret_cast<char*>(s.key.data()), static_cast<std::streamsize>(n * 4));
      off += static_cast<std::streamoff>(count * 4);
    }
    if (flags & 2) {
      s.has_val = true;
      s.val.resize(n);
      in.seekg(off);
      in.read(reinterpret_cast<char*>(s.val.data()), static_cast<std::streamsize>(n * 4));
    }
    return s;
  }
  // text: detect the layout from the first tokens of the first line, read incrementally (2026-11-22): a SuSe file is
  // one line of about a million tokens, and buffering that line as strings left tens of MB of freed memory in the
  // process before the caller's RSS baseline (rss_loaded), which the engines then reused (NASDAQ RSS understated)
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<std::string> tok;   // at most 8 tokens: only tok.size() >= 3, >= 4 and tok[2] are used
  {
    std::string cur;
    for (int ch; tok.size() < 8 && (ch = in.get()) != EOF && ch != '\n';) {
      if (std::isspace(ch)) {
        if (!cur.empty()) {
          tok.push_back(cur);
          cur.clear();
        }
      } else {
        cur.push_back(static_cast<char>(ch));
      }
    }
    if (!cur.empty() && tok.size() < 8) tok.push_back(cur);
  }
  in.clear();
  in.seekg(0);
  if (tok.size() >= 3 && tok[2].size() == 1 && std::isalpha(static_cast<unsigned char>(tok[2][0])) && !std::isdigit(static_cast<unsigned char>(tok[2][0]))) {
    // SuSe layout: TYPE TS TYPE TS ...; a first pass counts the events so that the arrays are allocated once
    char c;
    std::uint64_t t;
    std::size_t n = 0;
    while (n < limit && in >> c >> t) ++n;
    in.clear();
    in.seekg(0);
    s.type.reserve(n);
    s.ts.reserve(n);
    while (s.size() < limit && in >> c >> t) {
      s.type.push_back(c);
      s.ts.push_back(t);
    }
    return s;
  }
  s.has_key = tok.size() >= 3;
  s.has_val = tok.size() >= 4;
  std::string line;
  while (s.size() < limit && std::getline(in, line)) {
    std::istringstream ls(line);
    char c;
    std::uint64_t t;
    if (!(ls >> c >> t)) continue;
    s.type.push_back(c);
    s.ts.push_back(t);
    if (s.has_key) {
      std::uint32_t k = 0;
      ls >> k;
      s.key.push_back(k);
    }
    if (s.has_val) {
      float v = 0;
      ls >> v;
      s.val.push_back(v);
    }
  }
  return s;
}

inline std::vector<abax::Event> map_events(const Stream& s, const abax::Automaton& A) {
  std::vector<abax::Event> out(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) out[i] = {s.ts[i], static_cast<std::int16_t>(A.sym(s.type[i]))};
  return out;
}

// ------------------------------------------------------------------------------------------------ memory
inline std::size_t rss_now() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
  return static_cast<std::size_t>(info.resident_size);
}
inline std::size_t rss_peak() {
  rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<std::size_t>(ru.ru_maxrss);  // bytes on macOS
}

// ------------------------------------------------------------------------------------------------ keyed drivers
// WITHIN w SLIDE slide for one key.  A result is emitted at every boundary whose window holds at least one relevant
// event of the key (as Flink fires a keyed window only when it has contents); boundaries with empty windows are
// skipped.
template <class Engine, class Num>
class KWindowQuery {
 public:
  template <class... A>
  KWindowQuery(const abax::Automaton& aut, std::uint64_t w, std::uint64_t slide, A... a) : A_(aut), eng_(aut, a...), w_(w), slide_(slide), next_(slide) {}
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, Emit&& emit) {
    while (next_ < ts) {
      if (win_.empty()) {  // every boundary before ts has an empty window: skip to the first boundary >= ts
        next_ = std::max(slide_, ((ts + slide_ - 1) / slide_) * slide_);
        break;
      }
      flush(next_, emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    eng_.push(sym);
    win_.push_back({ts, static_cast<std::uint8_t>(sym)});
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts && !win_.empty()) {
      flush(next_, emit);
      next_ += slide_;
    }
  }
  std::size_t bytes() const { return eng_.bytes() + win_.bytes() + sizeof(*this); }
  Engine& engine() { return eng_; }

 private:
  template <class Emit>
  inline void flush(std::uint64_t T, Emit&& emit) {
    while (!win_.empty() && win_.front().ts_value() + w_ <= T) {
      eng_.pop(win_.front().sym_value());
      win_.pop_front();
    }
    if (!win_.empty()) emit(T, abax::final_sum(A_, eng_.row()));
  }
  const abax::Automaton& A_;
  Engine eng_;
  std::uint64_t w_, slide_, next_;
  abax::Ring<abax::WinEntry> win_;
};

// Per-window counters for one key (COGRA-style); boundaries are skipped once every instance is empty.
template <class Num>
class KPerWindowQuery {
 public:
  KPerWindowQuery(const abax::Automaton& A, std::uint64_t w, std::uint64_t slide) : A_(A), n_(A.n), w_(w), slide_(slide), next_(slide) {
    k_ = static_cast<std::size_t>((w + slide - 1) / slide);
    inst_.assign(k_ * n_, Num(0));
    for (std::size_t i = 0; i < k_; ++i) inst_[i * n_ + A_.init] = Num(1);
  }
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, Emit&& emit) {
    while (next_ < ts) {
      if (!has_last_ || next_ >= last_ + w_) {  // no event lies in this or any later window before ts: skip
        for (std::size_t i = 0; i < k_; ++i)
          for (int j = 0; j < n_; ++j) inst_[i * n_ + j] = Num(j == A_.init ? 1 : 0);
        next_ = std::max(slide_, ((ts + slide_ - 1) / slide_) * slide_);
        break;
      }
      flush(emit);
      next_ += slide_;
    }
    if (sym < 0) return;
    std::uint64_t T = next_;
    for (std::size_t j = 0; j < k_ && T < ts + w_; ++j, T += slide_) abax::step_row(A_, sym, inst_.data() + ((head_ + j) % k_) * n_);
    last_ = ts;
    has_last_ = true;
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts && next_ < last_ + w_) {
      flush(emit);
      next_ += slide_;
    }
  }
  std::size_t bytes() const { return inst_.capacity() * sizeof(Num) + sizeof(*this); }

 private:
  template <class Emit>
  inline void flush(Emit&& emit) {
    Num* r = inst_.data() + head_ * n_;
    emit(next_, abax::final_sum(A_, r));
    for (int j = 0; j < n_; ++j) r[j] = Num(j == A_.init ? 1 : 0);
    head_ = (head_ + 1) % k_;
  }
  const abax::Automaton& A_;
  int n_;
  std::uint64_t w_, slide_, next_;
  std::size_t k_ = 0, head_ = 0;
  std::vector<Num> inst_;
  std::uint64_t last_ = 0;
  bool has_last_ = false;
};

// SuSe semantics for one key (the engine lives inside).
template <class Engine, class Num>
class KSpanQuery {
 public:
  template <class... A>
  KSpanQuery(const abax::Automaton& aut, std::uint64_t tau, A... a) : eng_(aut, a...), q_(aut, eng_, tau) {}
  KSpanQuery(const KSpanQuery&) = delete;
  inline void on_event(std::uint64_t ts, int sym) { q_.on_event(ts, sym); }
  const Num& total() const { return q_.total(); }
  std::size_t bytes() const { return eng_.bytes() + q_.bytes() + sizeof(*this); }

 private:
  Engine eng_;
  abax::SpanQuery<Engine, Num> q_;
};

// ------------------------------------------------------------------------------------------------ adaptive keys
// Per-key plan switching (v2): a key starts with the fold over its buffered window (cheap while the window holds a
// few events) and is promoted to RowStack-RT once its window exceeds `hi` events; the RowStack-RT is built from
// the same buffered symbols.  It is dropped again below `lo` events (hysteresis).
template <class Num>
class AdaptiveKey {
 public:
  AdaptiveKey(const abax::Automaton& A, std::size_t lo, std::size_t hi) : A_(A), lo_(lo), hi_(hi), ans_(A.n) {}
  void push(int c) {
    syms_.push_back(static_cast<std::uint8_t>(c));
    if (rt_) rt_->push(c);
    else if (syms_.size() > hi_) promote();
  }
  void pop(int c) {
    syms_.pop_front();
    if (rt_) {
      rt_->pop(c);
      if (syms_.size() < lo_) rt_.reset();
    }
  }
  const Num* row() {
    if (rt_) return rt_->row();
    for (int i = 0; i < A_.n; ++i) ans_[i] = Num(i == A_.init ? 1 : 0);
    for (std::uint64_t s = syms_.head(); s != syms_.tail(); ++s) abax::step_row(A_, syms_[s], ans_.data());
    return ans_.data();
  }
  std::size_t bytes() const { return syms_.bytes() + ans_.size() * sizeof(Num) + (rt_ ? rt_->bytes() : 0) + sizeof(*this); }
  bool promoted() const { return static_cast<bool>(rt_); }
  static inline std::size_t promotions = 0;

 private:
  void promote() {
    rt_ = std::make_unique<abax::RowStackRT<Num>>(A_);
    for (std::uint64_t s = syms_.head(); s != syms_.tail(); ++s) rt_->push(syms_[s]);
    ++promotions;
  }
  const abax::Automaton& A_;
  std::size_t lo_, hi_;
  abax::SymBuffer syms_;
  std::unique_ptr<abax::RowStackRT<Num>> rt_;
  std::vector<Num> ans_;
};

// ------------------------------------------------------------------------------------------------ compact keys
// Per-key state for very many keys (v2 key scaling).  The window is a byte ring holding, per event, its symbol and
// the varint-encoded gap to the previous event's timestamp (2-4 bytes per event instead of the 9 bytes of the
// generic driver); the count is folded from the ring while the window is small and a RowStack-RT, built from the
// ring's symbols, takes over above `hi` events (dropped again below `lo`).  Everything that all keys share (the
// automaton, the window and the thresholds) lives in one CompactConfig.
struct CompactConfig {
  const abax::Automaton* A;
  std::uint64_t w, slide;
  std::size_t lo, hi;
};

template <class Num>
class CompactKeyQuery {
 public:
  CompactKeyQuery(const CompactConfig* cfg) : cfg_(cfg), next_(cfg->slide) {}
  template <class Emit>
  inline void on_event(std::uint64_t ts, int sym, Emit&& emit) {
    while (next_ < ts) {
      if (count_ == 0) {
        next_ = std::max(cfg_->slide, ((ts + cfg_->slide - 1) / cfg_->slide) * cfg_->slide);
        break;
      }
      flush(next_, emit);
      next_ += cfg_->slide;
    }
    if (sym < 0) return;
    push(ts, sym);
  }
  template <class Emit>
  void finish(std::uint64_t last_ts, Emit&& emit) {
    while (next_ <= last_ts && count_ > 0) {
      flush(next_, emit);
      next_ += cfg_->slide;
    }
  }
  std::size_t bytes() const { return sizeof(*this) + cap_ + (rt_ ? rt_->bytes() : 0); }
  bool promoted() const { return static_cast<bool>(rt_); }
  static inline std::size_t promotions = 0;

 private:
  std::uint8_t at(std::uint32_t pos) const { return buf_[pos & (cap_ - 1)]; }
  void put(std::uint8_t b) { buf_[(tail_++) & (cap_ - 1)] = b; }
  void reserve(std::uint32_t extra) {
    if ((tail_ - head_) + extra <= cap_) return;
    std::uint32_t ncap = cap_ ? cap_ : 8;
    while ((tail_ - head_) + extra > ncap) ncap *= 2;
    resize(ncap);
  }
  void resize(std::uint32_t ncap) {
    std::unique_ptr<std::uint8_t[]> nb(new std::uint8_t[ncap]);
    const std::uint32_t used = tail_ - head_;
    for (std::uint32_t i = 0; i < used; ++i) nb[i] = at(head_ + i);
    buf_ = std::move(nb);
    cap_ = ncap;
    head_ = 0;
    tail_ = used;
  }
  void push(std::uint64_t ts, int sym) {
    reserve(11);
    put(static_cast<std::uint8_t>(sym));
    std::uint64_t d = count_ == 0 ? 0 : ts - back_ts_;
    while (d >= 0x80) {
      put(static_cast<std::uint8_t>(d | 0x80));
      d >>= 7;
    }
    put(static_cast<std::uint8_t>(d));
    if (count_ == 0) front_ts_ = ts;
    back_ts_ = ts;
    ++count_;
    if (rt_) rt_->push(sym);
    else if (count_ > cfg_->hi) promote();
  }
  std::uint32_t skip_entry(std::uint32_t pos) const {  // position after the entry at pos
    ++pos;
    while (at(pos) & 0x80) ++pos;
    return pos + 1;
  }
  std::uint64_t gap_at(std::uint32_t pos) const {  // the timestamp gap stored in the entry at pos
    std::uint64_t d = 0;
    int sh = 0;
    ++pos;
    for (;;) {
      const std::uint8_t b = at(pos++);
      d |= static_cast<std::uint64_t>(b & 0x7f) << sh;
      if (!(b & 0x80)) break;
      sh += 7;
    }
    return d;
  }
  void pop() {
    const int sym = at(head_);
    head_ = skip_entry(head_);
    --count_;
    if (count_ > 0) front_ts_ += gap_at(head_);
    if (rt_) {
      rt_->pop(sym);
      if (count_ < cfg_->lo) rt_.reset();
    }
    if (cap_ > 64 && (tail_ - head_) * 4 < cap_) resize(cap_ / 2);
  }
  void promote() {
    rt_ = std::make_unique<abax::RowStackRT<Num>>(*cfg_->A);
    for (std::uint32_t p = head_; p != tail_; p = skip_entry(p)) rt_->push(at(p));
    ++promotions;
  }
  template <class Emit>
  inline void flush(std::uint64_t T, Emit&& emit) {
    while (count_ > 0 && front_ts_ + cfg_->w <= T) pop();
    if (count_ == 0) return;
    if (rt_) {
      emit(T, abax::final_sum(*cfg_->A, rt_->row()));
      return;
    }
    const abax::Automaton& A = *cfg_->A;
    thread_local std::vector<Num> row;
    row.assign(A.n, Num(0));
    row[A.init] = Num(1);
    for (std::uint32_t p = head_; p != tail_; p = skip_entry(p)) abax::step_row(A, at(p), row.data());
    emit(T, abax::final_sum(A, row.data()));
  }
  const CompactConfig* cfg_;
  std::unique_ptr<std::uint8_t[]> buf_;
  std::uint32_t cap_ = 0, head_ = 0, tail_ = 0, count_ = 0;
  std::uint64_t front_ts_ = 0, back_ts_ = 0, next_;
  std::unique_ptr<abax::RowStackRT<Num>> rt_;
};

}  // namespace v2
