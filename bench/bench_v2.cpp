// bench_v2: unified driver for the v2 experiments.
//
//   bench_v2 mode=window|span|multi stream=PATH regex=RX tau=T [slide=S] engine=E [num=xfloat|double|bigint|u128|u64]
//            [keyed=0|1] [threads=1] [weighted=0|1] [latency=0|1] [budget=SECONDS] [limit=N] [policy=any|next|contiguous]
//            [calib=PATH] [exact=0|1] [lo=L hi=H] [regexes=RX1;RX2;... shared=0|1] [repeat=R]
//
// engines (window and span):  perwindow (window only) perstart perevent recompute generic tselem rowfront rowstack
//                              rowstackrt rowstackrt_v1 inverse ibm_tsl ibm_daba ibm_fiba adaptive (keyed)
//                              opt (plan selection, then the chosen plan)  predict (print the model's predictions)
//                              optk (keyed: plan selection per query from per-key statistics, then the chosen plan)
// mode=window: WITHIN tau SLIDE slide, a result at every boundary (keyed: per key, boundaries of empty windows are
// skipped); mode=span: SuSe semantics, total over all events (keyed: per key); mode=multi: several queries over one
// stream, with (shared=1) or without a shared event buffer.
// Steady state: throughput is measured from the first event at which the stream time has covered one window
// (first timestamp + tau, + slide under window semantics) to the end of the run ("steady_seconds",
// "steady_events"); "throughput_all" includes the fill.  budget=SECONDS stops a run after that much steady-state
// processing ("truncated": true), so a stopped run always covers a full window first; a run whose window has not
// filled after fill_cap=SECONDS (default 30) is stopped and flagged "unfilled" (its throughput covers the fill only
// and overstates the steady state).
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "DABA.hpp"  // defines _IFDEBUG, which TwoStacksLite.hpp uses without defining
#include "TwoStacksLite.hpp"
#include "FiBA.hpp"
#include "abax/ablation.hpp"
#include "abax/baselines.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "abax/optimizer.hpp"
#include "abax/weighted.hpp"
#include "common.hpp"
#include "v2_common.hpp"

using namespace abax;
using bench::Args;

struct Result {
  double seconds = 0, overhead = 0, paused = 0, span_total_log2 = -INFINITY;
  std::size_t processed = 0, windows = 0, peak_bytes = 0, keys = 0, expired = 0;
  bool truncated = false, unfilled = false;
  double steady_seconds = 0;
  std::size_t steady_events = 0;
  double digest = 0, max_log2 = -INFINITY;
  std::string last = "null", latency = "null", extra;
};

template <class Num>
static inline void account(Result& r, const Num& v) {
  ++r.windows;
  const double l = num_log2(v);
  if (!std::isinf(l)) {
    r.digest += l < 40 ? std::log2(1.0 + std::exp2(l)) : l;
    r.max_log2 = std::max(r.max_log2, l);
  }
}
template <class Num>
static std::string short_str(const Num& v) {
  std::string s = num_str(v);
  if (s.size() > 60) s = s.substr(0, 20) + "...(" + std::to_string(s.size()) + " digits)";
  return s;
}

struct Ctx {
  const Args& a;
  const Automaton& A;
  const v2::Stream& S;
  const std::vector<Event>& ev;
  std::string mode;
  std::uint64_t tau, slide;
  double budget;
  bool latency;
  std::FILE* dump = nullptr;  // dump=PATH: binary records (u64 boundary, u32 key, f64 log2 count) of every result
  std::uint32_t cur_key = 0;
  double fill_cap = 30;
  template <class Num>
  void record(std::uint64_t T, const Num& v) {
    if (!dump) return;
    const double l = num_log2(v);
    std::fwrite(&T, 8, 1, dump);
    std::fwrite(&cur_key, 4, 1, dump);
    std::fwrite(&l, 8, 1, dump);
  }
};

// Steady-state clock of one timing loop (see the header): stop() is called every 4,096 events with the index of the
// next event, the timestamp of the current one and the time spent outside the timed region so far.
struct Steady {
  double t0, budget, cap, tw = -1;
  std::uint64_t warm_ts;
  std::size_t iw = 0;
  Steady(const Ctx& c, bool span)
      : t0(bench::now_s()), budget(c.budget), cap(c.fill_cap), warm_ts((c.S.ts.empty() ? 0 : c.S.ts.front()) + c.tau + (span ? 0 : c.slide)) {}
  bool stop(std::size_t next_i, std::uint64_t ts, double paused, Result& r) {
    const double now = bench::now_s() - paused;
    if (tw < 0) {
      if (ts >= warm_ts) {
        tw = now;
        iw = next_i;
      } else if (now - t0 > cap) {
        r.unfilled = r.truncated = true;
        return true;
      }
      return false;
    }
    if (now - tw > budget) {
      r.truncated = true;
      return true;
    }
    return false;
  }
  void finish(std::size_t processed, double paused, Result& r) const {
    const double now = bench::now_s() - paused;
    if (tw >= 0 && processed > iw) {
      r.steady_seconds = now - tw;
      r.steady_events = processed - iw;
    }
  }
};

// ------------------------------------------------------------------------------------------------ global (one key)
template <class Num, class Query, class Bytes>
static void drive_window(Ctx& c, Query& q, Result& r, Bytes bytes) {
  bench::Latency lat;
  Num last(0);
  auto emit = [&](std::uint64_t T, const Num& v) {
    account(r, v);
    c.record(T, v);
    last = v;
  };
  Steady clk(c, false);
  const double t0 = clk.t0;
  std::size_t i = 0;
  for (; i < c.ev.size(); ++i) {
    const Event& e = c.ev[i];
    if (c.latency) {
      const std::uint64_t s = bench::now_ns();
      q.on_event(e.ts, e.sym, emit);
      lat.add(bench::now_ns() - s);
    } else {
      q.on_event(e.ts, e.sym, emit);
    }
    if ((i & 0xfff) == 0xfff) {
      r.peak_bytes = std::max(r.peak_bytes, bytes());
      if (clk.stop(i + 1, e.ts, 0, r)) {
        ++i;
        break;
      }
    }
  }
  if (!r.truncated) q.finish(c.ev.empty() ? 0 : c.ev.back().ts, emit);
  r.seconds = bench::now_s() - t0;
  r.processed = i;
  clk.finish(i, 0, r);
  r.peak_bytes = std::max(r.peak_bytes, bytes());
  r.last = short_str(last);
  r.latency = lat.json();
}

template <class Num, class Engine>
static void window_engine(Ctx& c, Engine& eng, Result& r) {
  WindowQuery<Engine, Num> q(c.A, eng, c.tau, c.slide);
  drive_window<Num>(c, q, r, [&] { return eng.bytes() + q.bytes(); });
}

template <class Num, class Engine>
static void span_engine(Ctx& c, Engine& eng, Result& r) {
  SpanQuery<Engine, Num> q(c.A, eng, c.tau);
  bench::Latency lat;
  Steady clk(c, true);
  const double t0 = clk.t0;
  std::size_t i = 0;
  for (; i < c.ev.size(); ++i) {
    const Event& e = c.ev[i];
    if (c.latency) {
      const std::uint64_t s = bench::now_ns();
      q.on_event(e.ts, e.sym);
      lat.add(bench::now_ns() - s);
    } else {
      q.on_event(e.ts, e.sym);
    }
    if ((i & 0xfff) == 0xfff) {
      r.peak_bytes = std::max(r.peak_bytes, eng.bytes() + q.bytes());
      if (clk.stop(i + 1, e.ts, 0, r)) {
        ++i;
        break;
      }
    }
  }
  r.seconds = bench::now_s() - t0;
  r.processed = i;
  clk.finish(i, 0, r);
  r.peak_bytes = std::max(r.peak_bytes, eng.bytes() + q.bytes());
  r.windows = 1;
  r.last = short_str(q.total());
  r.max_log2 = num_log2(q.total());
  r.digest = std::isinf(r.max_log2) ? 0 : r.max_log2;
  r.latency = lat.json();
}

template <class Num, class Engine>
static void run_engine(Ctx& c, Engine& eng, Result& r) {
  if (c.mode == "span") span_engine<Num>(c, eng, r);
  else if (c.mode == "oplat") oplat_engine<Num>(c, eng, r);
  else window_engine<Num>(c, eng, r);
}

// mode=oplat: the window driver of mode=window, but every engine operation (push, pop, row query) is timed on its
// own, so latency tails show the cost of single operations rather than of the batches a boundary may evict.
// "pop_late" repeats the pops at boundaries from 2 tau after the first event on, after the transient of the first
// windows (the largest numbers of RowStack-RT segments occur while the first window fills; experiments/v2/burst_segments.py).
// optimes=<path> also writes the time of every operation, in order: u64 index of the first late pop, then for push, pop
// and query a u64 count and u32 ns each, so that repeated runs can be combined per operation (run2.py burst: per
// operation the smallest time of five runs).
template <class Num, class Engine>
static void oplat_engine(Ctx& c, Engine& eng, Result& r) {
  bench::Latency lp, lo, lq, lol;
  lp.ns.reserve(c.ev.size());
  lo.ns.reserve(c.ev.size());
  lol.ns.reserve(c.ev.size());
  lq.ns.reserve(c.ev.empty() ? 0 : std::min<std::uint64_t>(c.ev.back().ts - c.ev.front().ts + 2, 4 * c.ev.size()) / c.slide);
  std::size_t first_late = SIZE_MAX;
  Ring<WinEntry> win;
  std::uint64_t next = c.slide;
  const std::uint64_t late_from = c.ev.empty() ? 0 : c.ev.front().ts + 2 * c.tau;
  Steady clk(c, false);
  const double t0 = clk.t0;
  std::size_t i = 0;
  for (; i < c.ev.size(); ++i) {
    const Event& e = c.ev[i];
    while (next < e.ts) {
      while (!win.empty() && win.front().ts_value() + c.tau <= next) {
        const int sym = win.front().sym_value();
        const std::uint64_t s = bench::now_ns();
        eng.pop(sym);
        const std::uint64_t dt = bench::now_ns() - s;
        lo.add(dt);
        if (next >= late_from) {
          if (first_late == SIZE_MAX) first_late = lo.ns.size() - 1;
          lol.add(dt);
        }
        win.pop_front();
      }
      const std::uint64_t s = bench::now_ns();
      const Num v = final_sum(c.A, eng.row());
      lq.add(bench::now_ns() - s);
      account(r, v);
      next += c.slide;
    }
    if (e.sym < 0) continue;
    const std::uint64_t s = bench::now_ns();
    eng.push(e.sym);
    lp.add(bench::now_ns() - s);
    win.push_back({e.ts, static_cast<std::uint8_t>(e.sym)});
    if ((i & 0xfff) == 0xfff && clk.stop(i + 1, e.ts, 0, r)) {
      ++i;
      break;
    }
  }
  r.seconds = bench::now_s() - t0;
  r.processed = i;
  clk.finish(i, 0, r);
  r.peak_bytes = eng.bytes() + win.bytes();
  const std::string path = c.a.str("optimes", "");
  if (!path.empty()) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("optimes: cannot write " + path);
    const std::uint64_t fl = first_late == SIZE_MAX ? lo.ns.size() : first_late;
    std::fwrite(&fl, sizeof fl, 1, f);
    for (const bench::Latency* l : {&lp, &lo, &lq}) {
      const std::uint64_t n = l->ns.size();
      std::fwrite(&n, sizeof n, 1, f);
      std::fwrite(l->ns.data(), sizeof(std::uint32_t), n, f);
    }
    std::fclose(f);
  }
  r.latency = "{\"push\":" + lp.json() + ",\"pop\":" + lo.json() + ",\"query\":" + lq.json() + ",\"pop_late\":" + lol.json() + "}";
}

template <class Num, int NMAX>
static bool run_ibm(Ctx& c, const std::string& engine, Result& r) {
  using Op = IbmMatProd<Num, NMAX>;
  Op::setup(&c.A);
  if (engine == "ibm_tsl") {
    using Agg = twostackslite::Aggregate<Op>;
    IbmSwag<Agg, Num, NMAX> eng(c.A, [] { return Agg(Op(), Op::identity); }, "ibm_tsl");
    run_engine<Num>(c, eng, r);
  } else if (engine == "ibm_daba") {
    using Agg = daba::Aggregate<Op>;
    IbmSwag<Agg, Num, NMAX> eng(c.A, [] { return Agg(Op(), Op::identity); }, "ibm_daba");
    run_engine<Num>(c, eng, r);
  } else if (engine == "ibm_fiba") {
    using Agg = btree::Aggregate<std::uint64_t, 4, btree::finger, Op>;
    IbmSwag<Agg, Num, NMAX> eng(c.A, [] { return Agg(Op()); }, "ibm_fiba");
    run_engine<Num>(c, eng, r);
  } else {
    return false;
  }
  return true;
}

template <class Num>
static bool dispatch_ibm(Ctx& c, const std::string& engine, Result& r) {
  const int n = c.A.n;
  if (n <= 4) return run_ibm<Num, 4>(c, engine, r);
  if (n <= 6) return run_ibm<Num, 6>(c, engine, r);
  if (n <= 8) return run_ibm<Num, 8>(c, engine, r);
  if (n <= 12) return run_ibm<Num, 12>(c, engine, r);
  if (n <= 18) return run_ibm<Num, 18>(c, engine, r);
  throw std::invalid_argument("ibm engines: at most 18 states");
}

static bool can_halve(const std::string& num) { return !(num == "u64" || num == "u128"); }

template <class Num>
static bool dispatch_global(Ctx& c, const std::string& engine, const std::string& num, Result& r) {
  if (engine == "perwindow") {
    if (c.mode == "span") return false;
    PerWindowQuery<Num> q(c.A, c.tau, c.slide);
    drive_window<Num>(c, q, r, [&] { return q.bytes(); });
    return true;
  }
  if (engine.rfind("ibm_", 0) == 0) {
    if constexpr (std::is_same_v<Num, XF> || std::is_same_v<Num, double>) return dispatch_ibm<Num>(c, engine, r);
    else throw std::invalid_argument("ibm engines: num=xfloat or double");
  }
  if (engine == "recompute") { Recompute<Num> e(c.A); run_engine<Num>(c, e, r); }
  else if (engine == "generic") { GenericTwoStacks<Num> e(c.A); run_engine<Num>(c, e, r); }
  else if (engine == "tselem") { TwoStacksElem<Num> e(c.A); run_engine<Num>(c, e, r); }
  else if (engine == "rowfront") { RowFront<Num> e(c.A); run_engine<Num>(c, e, r); }
  else if (engine == "rowstack") { RowStack<Num> e(c.A, static_cast<std::size_t>(c.a.u64("chunk", 0))); run_engine<Num>(c, e, r); }
  else if (engine == "rowstackrt" || engine == "rowstackrt_v1") {
    RowStackRT<Num> e(c.A, static_cast<std::size_t>(c.a.u64("chunk", 0)), 2, engine == "rowstackrt");
    run_engine<Num>(c, e, r);
    r.extra += ",\"max_segments\":" + std::to_string(e.max_segments()) + ",\"matmuls\":" + std::to_string(e.matmuls());
  } else if (engine == "inverse") {
    if (!Inverse<Num>::applicable(c.A, can_halve(num))) return false;
    Inverse<Num> e(c.A);
    run_engine<Num>(c, e, r);
  } else if (engine == "perstart") { PerStart<Num> e(c.A); run_engine<Num>(c, e, r); }
  else if (engine == "perevent") {
    if (!c.A.any_match) return false;
    PerEvent<Num> e(c.A);
    run_engine<Num>(c, e, r);
  } else {
    throw std::invalid_argument("unknown engine " + engine);
  }
  return true;
}

// ------------------------------------------------------------------------------------------------ keyed
// Keys are dense ids (the converters and generators number them 0..K-1).  One state per key, created at the key's
// first event; with threads=T the keys are hash-partitioned, every thread owns the states of its keys.
static inline unsigned part_of(std::uint32_t key, unsigned T) { return (key * 2654435761u >> 7) % T; }

// Expiry (expire=1, the default): the state of a key whose window has drained -- no event of the key for
// tau + slide time units -- is finished (its remaining results are emitted) and freed; a later event of the key
// starts a fresh state.  This is what window-cleanup timers do in a stream processor, and it applies to every plan
// alike.  The expiry queue holds (timestamp, key) of the relevant events of the last tau + slide time units.
// Peak memory: live states (sampled every 2^18 events, outside the timed region) plus the expiry queue and the
// per-key bookkeeping (last timestamp and state pointer, 16 bytes per key).
template <class Num, class State, class Make>
static void keyed_part(Ctx& c, std::vector<std::unique_ptr<State>>& states, std::vector<std::uint64_t>& last_ts, const std::vector<std::uint32_t>* idx, unsigned part,
                       unsigned T, Make make, Result& r) {
  constexpr bool span = requires(State& st) { st.total(); };
  const bool expire = c.a.u64("expire", 1) != 0;
  const std::uint64_t horizon = span ? c.tau + 1 : c.tau + c.slide;
  Num last(0), span_total(0);
  std::uint32_t key = 0;
  auto emit = [&](std::uint64_t T, const Num& v) {
    account(r, v);
    if (c.dump) {
      c.cur_key = key;
      c.record(T, v);
    }
    last = v;
  };
  struct Exp {
    std::uint64_t ts;
    std::uint32_t key;
  };
  Ring<Exp> expq;
  std::size_t live_bytes = 0, expired = 0;
  double paused = 0;
  auto sample_bytes = [&] {
    const double s0 = bench::now_s();
    std::size_t b = 0;
    for (std::size_t k = 0; k < states.size(); ++k)
      if (states[k] && (T <= 1 || part_of(static_cast<std::uint32_t>(k), T) == part)) b += states[k]->bytes();
    live_bytes = std::max(live_bytes, b + expq.bytes());
    paused += bench::now_s() - s0;
  };
  const std::size_t N = idx ? idx->size() : c.ev.size();
  Steady clk(c, span);
  std::size_t j = 0;
  for (; j < N; ++j) {
    const std::size_t i = idx ? (*idx)[j] : j;
    const Event& e = c.ev[i];
    if (e.sym < 0) continue;
    if (expire) {
      while (!expq.empty() && expq.front().ts + horizon <= e.ts) {
        const Exp x = expq.front();
        expq.pop_front();
        auto& st = states[x.key];
        if (st && last_ts[x.key] == x.ts) {
          if constexpr (span) {
            span_total += st->total();
          } else {
            key = x.key;
            st->finish(x.ts + horizon, emit);
          }
          st.reset();
          ++expired;
        }
      }
    }
    key = c.S.key[i];
    auto& slot = states[key];
    if (!slot) {
      slot = make();
      ++r.keys;
    }
    if constexpr (span) slot->on_event(e.ts, e.sym);
    else slot->on_event(e.ts, e.sym, emit);
    if (expire) {
      last_ts[key] = e.ts;
      expq.push_back({e.ts, key});
    }
    if ((j & 0x3ffff) == 0x3ffff) sample_bytes();
    if ((j & 0xfff) == 0xfff && clk.stop(j + 1, e.ts, paused, r)) {
      ++j;
      break;
    }
  }
  clk.finish(j, paused, r);
  sample_bytes();
  r.processed = j;
  if constexpr (span) {
    Num total = span_total;
    for (std::size_t k = 0; k < states.size(); ++k)
      if (states[k] && (T <= 1 || part_of(static_cast<std::uint32_t>(k), T) == part)) total += states[k]->total();
    r.last = short_str(total);
    r.max_log2 = num_log2(total);
    r.digest = std::isinf(r.max_log2) ? 0 : r.max_log2;
    r.windows = 1;
    r.span_total_log2 = r.max_log2;
  } else {
    if (!r.truncated)
      for (std::size_t k = 0; k < states.size(); ++k)
        if (states[k] && (T <= 1 || part_of(static_cast<std::uint32_t>(k), T) == part)) {
          key = static_cast<std::uint32_t>(k);
          states[k]->finish(c.ev.back().ts, emit);
        }
    r.last = short_str(last);
  }
  r.peak_bytes = live_bytes;
  r.expired = expired;
  r.paused = paused;
}

template <class Num, class State, class Make>
static void keyed_run(Ctx& c, Make make, Result& r) {
  const unsigned T = static_cast<unsigned>(std::max<std::uint64_t>(1, c.a.u64("threads", 1)));
  std::uint32_t kmax = 0;
  for (std::uint32_t k : c.S.key) kmax = std::max(kmax, k);
  std::vector<std::unique_ptr<State>> states(static_cast<std::size_t>(kmax) + 1);
  std::vector<std::uint64_t> last_ts(states.size(), 0);
  double t0 = 0;
  if (T <= 1) {
    t0 = bench::now_s();
    keyed_part<Num, State>(c, states, last_ts, nullptr, 0, 1, make, r);
    r.seconds = bench::now_s() - t0 - r.paused;
  } else {
    // the partitioning pass (outside the timed region: a partitioned source delivers each partition its events)
    std::vector<std::vector<std::uint32_t>> parts(T);
    for (std::size_t i = 0; i < c.ev.size(); ++i)
      if (c.ev[i].sym >= 0) parts[part_of(c.S.key[i], T)].push_back(static_cast<std::uint32_t>(i));
    std::vector<Result> rs(T);
    std::vector<std::thread> th;
    t0 = bench::now_s();
    for (unsigned t = 0; t < T; ++t) th.emplace_back([&, t] { keyed_part<Num, State>(c, states, last_ts, &parts[t], t, T, make, rs[t]); });
    for (auto& x : th) x.join();
    double paused = 0;
    Num total(0);
    std::size_t rel = 0, steady_rel = 0;
    for (unsigned t = 0; t < T; ++t) {
      rel += parts[t].size();
      steady_rel += rs[t].steady_events;
      r.steady_seconds = std::max(r.steady_seconds, rs[t].steady_seconds);
      r.unfilled = r.unfilled || rs[t].unfilled;
      r.windows += rs[t].windows;
      r.keys += rs[t].keys;
      r.expired += rs[t].expired;
      r.peak_bytes += rs[t].peak_bytes;
      r.truncated = r.truncated || rs[t].truncated;
      r.processed += rs[t].processed;
      paused = std::max(paused, rs[t].paused);
      if constexpr (requires(State& st) { st.total(); }) {
        if (!std::isinf(rs[t].span_total_log2)) total += Num(0);  // totals are added below from the log2 values
      } else {
        r.digest += rs[t].digest;
        r.max_log2 = std::max(r.max_log2, rs[t].max_log2);
      }
    }
    r.seconds = bench::now_s() - t0 - paused;
    // the partitions hold relevant events only: steady events in stream events
    r.steady_events = rel ? static_cast<std::size_t>(static_cast<double>(steady_rel) * static_cast<double>(c.ev.size()) / static_cast<double>(rel)) : 0;
    if constexpr (requires(State& st) { st.total(); }) {
      // span totals of the partitions: log2 of the sum from the partitions' log2 totals
      double m = -INFINITY;
      for (unsigned t = 0; t < T; ++t) m = std::max(m, rs[t].span_total_log2);
      double acc = 0;
      for (unsigned t = 0; t < T; ++t)
        if (!std::isinf(rs[t].span_total_log2)) acc += std::exp2(rs[t].span_total_log2 - m);
      r.max_log2 = std::isinf(m) ? m : m + std::log2(acc);
      r.digest = std::isinf(r.max_log2) ? 0 : r.max_log2;
      r.windows = 1;
      r.last = "(threads)";
    } else {
      r.last = "(threads)";
    }
  }
  if (!r.truncated) r.processed = c.ev.size();
  r.peak_bytes += states.capacity() * sizeof(void*) + last_ts.capacity() * sizeof(std::uint64_t);
  r.extra += ",\"expired\":" + std::to_string(r.expired);
}

// promotion thresholds of the per-key plan switch (fold <-> RowStack-RT) from the cost model.  Per-event cost without
// results: RowStack-RT c_rt = alpha_rt + beta_rt c_RT with c_RT = n d + 3 n dl + 2 n^2 operations; recompute
// c_rec = alpha_rec + beta_rec (appending to the buffer, the 1 of its operation count).  A result costs RowStack-RT
// beta_rt n and the fold over m events beta_rec m d.  Span mode (one result per event): the fold is cheaper while
// c_rec + beta_rec m d < c_rt + beta_rt n, i.e. m* = (c_rt + beta_rt n - c_rec) / (beta_rec d).  Window mode: an event
// lives through k = tau/slide boundaries; per boundary m/k events arrive, the fold costs (m/k) c_rec + beta_rec m d
// and RowStack-RT (m/k) c_rt + beta_rt n, so the fold is cheaper while m (beta_rec d - (c_rt - c_rec)/k) < beta_rt n.
// (Until 2026-11-22 c_rec was left out; with the runs' statistics this changes none of the 77 thresholds of the
// realk/keysk/freshk runs.)  Without a calibration file all constants are 1 (operation counts only).  Promotion at
// m*, demotion at m*/2.
static std::pair<std::size_t, std::size_t> auto_thresholds(const Automaton& A, const std::vector<Event>& ev, const std::string& mode, double k, const std::string& num,
                                                           const Calibration& cal) {
  const WorkloadStats st = measure_workload(A, ev);
  const double n = A.n, d = std::max(0.25, st.d_right), dl = std::max(0.25, st.d_left);
  const double crt = n * d + 3 * n * dl + 2 * n * n;
  double a_rt = 0, b_rt = 1, a_rec = 0, b_rec = 1;
  if (cal.ok) {
    auto it = cal.coef.find("rowstackrt/" + num), jt = cal.coef.find("recompute/" + num);
    if (it != cal.coef.end() && jt != cal.coef.end()) {
      a_rt = it->second.alpha;  // bigint: the per-limb terms scale both sides alike and are left out
      b_rt = it->second.beta;
      a_rec = jt->second.alpha;
      b_rec = jt->second.beta;
    }
  }
  const double c_rt = a_rt + b_rt * crt, c_rec = a_rec + b_rec;
  double mstar;
  if (mode == "span") {
    mstar = (c_rt + b_rt * n - c_rec) / (b_rec * d);
  } else {
    const double gain = b_rec * d - (c_rt - c_rec) / k;
    mstar = gain > 0 ? b_rt * n / gain : 1e18;
  }
  const std::size_t hi = static_cast<std::size_t>(std::min(1e18, std::max(2.0, std::ceil(mstar))));
  return {std::max<std::size_t>(1, hi / 2), hi};
}

// Memory guard for plans whose state per key does not depend on the key's events (per-window counters): predicted
// bytes, with the keys that have state at the same time bounded by the keys of the events of one window (plus slide).
static double perwindow_keyed_bytes(const Ctx& c, std::size_t num_size) {
  std::uint32_t kmax = 0;
  for (std::uint32_t k : c.S.key) kmax = std::max(kmax, k);
  std::size_t lo = 0, best = 0;
  for (std::size_t hi = 0; hi < c.ev.size(); ++hi) {
    while (c.ev[lo].ts + c.tau + c.slide <= c.ev[hi].ts) ++lo;
    best = std::max(best, hi - lo + 1);
  }
  const double keys = std::min(static_cast<double>(kmax) + 1, static_cast<double>(best)), k = std::ceil(static_cast<double>(c.tau) / static_cast<double>(c.slide));
  return keys * k * c.A.n * static_cast<double>(num_size);
}

template <class Num>
static bool dispatch_keyed(Ctx& c, const std::string& engine, const std::string& num, Result& r) {
  const bool span = c.mode == "span";
  const std::uint64_t tau = c.tau, slide = c.slide;
  const Automaton& A = c.A;
  if (engine == "perwindow" && !span) {
    const double bytes = perwindow_keyed_bytes(c, sizeof(Num));
    if (bytes > c.a.f64("mem_limit_gb", 14) * 1e9) {
      r.extra += ",\"skipped\":\"memory\",\"predicted_bytes\":" + std::to_string(bytes);
      return false;
    }
  }
  std::size_t lo = c.a.u64("lo", 0), hi = c.a.u64("hi", 0);
  if (hi == 0) std::tie(lo, hi) = auto_thresholds(A, c.ev, c.mode, std::ceil(static_cast<double>(tau) / static_cast<double>(slide)), num, Calibration::load(c.a.str("calib", "results/v2/calib.txt")));
#define ABAX_KEYED(ENGINE_T, ...)                                                                                          \
  do {                                                                                                                     \
    if (span) {                                                                                                            \
      using St = v2::KSpanQuery<ENGINE_T, Num>;                                                                            \
      keyed_run<Num, St>(c, [&] { return std::make_unique<St>(A, tau __VA_OPT__(, ) __VA_ARGS__); }, r);                    \
    } else {                                                                                                               \
      using St = v2::KWindowQuery<ENGINE_T, Num>;                                                                          \
      keyed_run<Num, St>(c, [&] { return std::make_unique<St>(A, tau, slide __VA_OPT__(, ) __VA_ARGS__); }, r);             \
    }                                                                                                                      \
  } while (0)
  if (engine == "perwindow") {
    if (span) return false;
    using St = v2::KPerWindowQuery<Num>;
    keyed_run<Num, St>(c, [&] { return std::make_unique<St>(A, tau, slide); }, r);
  } else if (engine == "recompute") ABAX_KEYED(Recompute<Num>);
  else if (engine == "rowstack") ABAX_KEYED(RowStack<Num>, std::size_t{0});
  else if (engine == "rowstackrt") ABAX_KEYED(RowStackRT<Num>, std::size_t{0});
  else if (engine == "perstart") ABAX_KEYED(PerStart<Num>);
  else if (engine == "perevent") {
    if (!A.any_match) return false;
    ABAX_KEYED(PerEvent<Num>);
  } else if (engine == "inverse") {
    if (!Inverse<Num>::applicable(A, can_halve(num))) return false;
    ABAX_KEYED(Inverse<Num>);
  } else if (engine == "adaptive") {
    ABAX_KEYED(v2::AdaptiveKey<Num>, lo, hi);
    r.extra += ",\"promotions\":" + std::to_string(v2::AdaptiveKey<Num>::promotions);
  } else if (engine == "compact") {
    if (span) throw std::invalid_argument("compact: mode=window");
    static v2::CompactConfig cfg;
    cfg = v2::CompactConfig{&A, tau, slide, lo, hi};
    using St = v2::CompactKeyQuery<Num>;
    keyed_run<Num, St>(c, [&] { return std::make_unique<St>(&cfg); }, r);
    r.extra += ",\"promotions\":" + std::to_string(v2::CompactKeyQuery<Num>::promotions);
  } else {
    throw std::invalid_argument("unknown keyed engine " + engine);
  }
#undef ABAX_KEYED
  if (engine == "adaptive" || engine == "compact") r.extra += ",\"lo\":" + std::to_string(lo) + ",\"hi\":" + std::to_string(hi);
  return true;
}

// ------------------------------------------------------------------------------------------------ weighted
template <class Num>
static bool dispatch_weighted(Ctx& c, const std::string& engine, Result& r) {
  if (c.mode != "window" || !c.S.has_val) throw std::invalid_argument("weighted: mode=window and a stream with values");
  auto run_q = [&](auto& q, auto bytes) {
    Num last(0);
    auto emit = [&](std::uint64_t, const Num& v) {
      account(r, v.a);
      last = v;
    };
    Steady clk(c, false);
    const double t0 = clk.t0;
    std::size_t i = 0;
    for (; i < c.ev.size(); ++i) {
      q.on_event(c.ev[i].ts, c.ev[i].sym, c.S.val[i], emit);
      if ((i & 0xfff) == 0xfff) {
        r.peak_bytes = std::max(r.peak_bytes, bytes());
        if (clk.stop(i + 1, c.ev[i].ts, 0, r)) {
          ++i;
          break;
        }
      }
    }
    if (!r.truncated) q.finish(c.ev.back().ts, emit);
    r.seconds = bench::now_s() - t0;
    r.processed = i;
    clk.finish(i, 0, r);
    r.peak_bytes = std::max(r.peak_bytes, bytes());
    r.last = short_str(last);
  };
  if (engine == "perwindow") {
    WPerWindowQuery<Num> q(c.A, c.tau, c.slide);
    run_q(q, [&] { return q.bytes(); });
  } else if (engine == "recompute") {
    WRecompute<Num> e(c.A);
    WWindowQuery<WRecompute<Num>, Num> q(c.A, e, c.tau, c.slide);
    run_q(q, [&] { return e.bytes() + q.bytes(); });
  } else if (engine == "rowstackrt") {
    RowStackRT<Num, true> e(c.A);
    WWindowQuery<RowStackRT<Num, true>, Num> q(c.A, e, c.tau, c.slide);
    run_q(q, [&] { return e.bytes() + q.bytes(); });
  } else {
    throw std::invalid_argument("weighted engines: perwindow recompute rowstackrt");
  }
  return true;
}

// ------------------------------------------------------------------------------------------------ multi-query
// Q queries (regexes=RX1;RX2;...) with the same window WITHIN tau SLIDE slide over one stream.  shared=1: one buffer
// of the raw events (timestamp and type) of the window drives all Q engines, each engine maps the type to its own
// symbol; shared=0: one driver per query, each buffering the events relevant to its query.  perwindow keeps its
// k instances per query either way.
template <class Num, class Engine, class MakeEng>
static void multi_run(Ctx& c, const std::vector<Automaton>& As, bool shared, MakeEng make, Result& r) {
  const std::size_t Q = As.size();
  std::vector<std::array<std::int16_t, 256>> sym(Q);
  for (std::size_t q = 0; q < Q; ++q)
    for (int t = 0; t < 256; ++t) sym[q][t] = static_cast<std::int16_t>(As[q].sym(static_cast<char>(t)));
  std::vector<std::unique_ptr<Engine>> eng;
  for (std::size_t q = 0; q < Q; ++q) eng.push_back(make(As[q]));
  auto emit = [&](std::uint64_t, const Num& v) { account(r, v); };
  Steady clk(c, false);
  const double t0 = clk.t0;
  std::size_t i = 0;
  if (shared) {
    Ring<WinEntry> win;
    std::uint64_t next = c.slide;
    auto flush = [&](std::uint64_t T) {
      while (!win.empty() && win.front().ts_value() + c.tau <= T) {
        const int t = win.front().sym_value();
        for (std::size_t q = 0; q < Q; ++q)
          if (sym[q][t] >= 0) eng[q]->pop(sym[q][t]);
        win.pop_front();
      }
      for (std::size_t q = 0; q < Q; ++q) emit(T, final_sum(As[q], eng[q]->row()));
    };
    for (; i < c.ev.size(); ++i) {
      const std::uint64_t ts = c.S.ts[i];
      while (next < ts) {
        flush(next);
        next += c.slide;
      }
      const int t = static_cast<unsigned char>(c.S.type[i]);
      bool any = false;
      for (std::size_t q = 0; q < Q; ++q)
        if (sym[q][t] >= 0) {
          eng[q]->push(sym[q][t]);
          any = true;
        }
      if (any) win.push_back({ts, static_cast<std::uint8_t>(t)});
      if ((i & 0xfff) == 0xfff) {
        std::size_t b = win.bytes();
        for (auto& e : eng) b += e->bytes();
        r.peak_bytes = std::max(r.peak_bytes, b);
        if (clk.stop(i + 1, ts, 0, r)) {
          ++i;
          break;
        }
      }
    }
    if (!r.truncated)
      while (next <= c.S.ts.back()) {
        flush(next);
        next += c.slide;
      }
    std::size_t b = win.bytes();
    for (auto& e : eng) b += e->bytes();
    r.peak_bytes = std::max(r.peak_bytes, b);
  } else {
    std::vector<std::unique_ptr<WindowQuery<Engine, Num>>> qs;
    for (std::size_t q = 0; q < Q; ++q) qs.push_back(std::make_unique<WindowQuery<Engine, Num>>(As[q], *eng[q], c.tau, c.slide));
    for (; i < c.ev.size(); ++i) {
      const std::uint64_t ts = c.S.ts[i];
      const int t = static_cast<unsigned char>(c.S.type[i]);
      for (std::size_t q = 0; q < Q; ++q) qs[q]->on_event(ts, sym[q][t], emit);
      if ((i & 0xfff) == 0xfff) {
        std::size_t b = 0;
        for (std::size_t q = 0; q < Q; ++q) b += eng[q]->bytes() + qs[q]->bytes();
        r.peak_bytes = std::max(r.peak_bytes, b);
        if (clk.stop(i + 1, ts, 0, r)) {
          ++i;
          break;
        }
      }
    }
    if (!r.truncated)
      for (std::size_t q = 0; q < Q; ++q) qs[q]->finish(c.S.ts.back(), emit);
    std::size_t b = 0;
    for (std::size_t q = 0; q < Q; ++q) b += eng[q]->bytes() + qs[q]->bytes();
    r.peak_bytes = std::max(r.peak_bytes, b);
  }
  r.seconds = bench::now_s() - t0;
  r.processed = i;
  clk.finish(i, 0, r);
}

template <class Num>
static bool dispatch_multi(Ctx& c, const std::vector<Automaton>& As, const std::string& engine, Result& r) {
  const bool shared = c.a.u64("shared", 1) != 0;
  if (engine == "perwindow") {
    std::vector<std::unique_ptr<PerWindowQuery<Num>>> qs;
    std::vector<std::array<std::int16_t, 256>> sym(As.size());
    for (std::size_t q = 0; q < As.size(); ++q) {
      qs.push_back(std::make_unique<PerWindowQuery<Num>>(As[q], c.tau, c.slide));
      for (int t = 0; t < 256; ++t) sym[q][t] = static_cast<std::int16_t>(As[q].sym(static_cast<char>(t)));
    }
    auto emit = [&](std::uint64_t, const Num& v) { account(r, v); };
    Steady clk(c, false);
    const double t0 = clk.t0;
    std::size_t i = 0;
    for (; i < c.ev.size(); ++i) {
      const int t = static_cast<unsigned char>(c.S.type[i]);
      for (std::size_t q = 0; q < As.size(); ++q) qs[q]->on_event(c.S.ts[i], sym[q][t], emit);
      if ((i & 0xfff) == 0xfff && clk.stop(i + 1, c.S.ts[i], 0, r)) {
        ++i;
        break;
      }
    }
    if (!r.truncated)
      for (auto& q : qs) q->finish(c.S.ts.back(), emit);
    r.seconds = bench::now_s() - t0;
    r.processed = i;
    clk.finish(i, 0, r);
    for (auto& q : qs) r.peak_bytes += q->bytes();
    return true;
  }
  if (engine == "rowstackrt") multi_run<Num, RowStackRT<Num>>(c, As, shared, [](const Automaton& A) { return std::make_unique<RowStackRT<Num>>(A); }, r);
  else if (engine == "rowstack") multi_run<Num, RowStack<Num>>(c, As, shared, [](const Automaton& A) { return std::make_unique<RowStack<Num>>(A); }, r);
  else if (engine == "recompute") multi_run<Num, Recompute<Num>>(c, As, shared, [](const Automaton& A) { return std::make_unique<Recompute<Num>>(A); }, r);
  else throw std::invalid_argument("multi: engine=perwindow|rowstackrt|rowstack|recompute");
  r.extra += std::string(",\"shared\":") + (shared ? "true" : "false") + ",\"queries\":" + std::to_string(As.size());
  return true;
}

// ------------------------------------------------------------------------------------------------ selection
// largest number of relevant events inside any window of span tau (two pointers over the stream)
static std::size_t max_window(const std::vector<Event>& ev, std::uint64_t tau) {
  std::size_t best = 0, lo = 0, cnt = 0;
  std::vector<std::uint64_t> ts;
  for (const auto& e : ev)
    if (e.sym >= 0) ts.push_back(e.ts);
  for (std::size_t hi = 0; hi < ts.size(); ++hi) {
    ++cnt;
    while (ts[lo] + tau <= ts[hi]) {
      ++lo;
      --cnt;
    }
    best = std::max(best, cnt);
  }
  return best;
}
// log2 of an upper bound on the number of matches in a window of m events (finite language, longest word L):
// a match is an index set of at most L events, so the count is at most sum_{l <= L} C(m, l).
static double finite_count_bound_log2(std::size_t m, int L) {
  double s = 0;  // log2 of the sum, accumulated in floating point
  double best = -INFINITY;
  std::vector<double> terms;
  for (int l = 1; l <= L && static_cast<std::size_t>(l) <= m; ++l) terms.push_back(std::lgamma(m + 1.0) - std::lgamma(l + 1.0) - std::lgamma(m - l + 1.0));
  for (double t : terms) best = std::max(best, t);
  for (double t : terms) s += std::exp(t - best);
  return (best + std::log(s)) / std::log(2.0);
}
static int longest_word(const Automaton& A) {  // finite language: longest accepted word = longest path (DAG)
  std::vector<int> memo(A.n, -2);
  std::function<int(int)> go = [&](int q) -> int {
    if (memo[q] != -2) return memo[q];
    int best = A.is_final[q] ? 0 : -1;
    for (int c = 0; c < A.nsym; ++c) {
      const int r = A.delta[c][q];
      if (r >= 0) {
        const int sub = go(r);
        if (sub >= 0) best = std::max(best, sub + 1);
      }
    }
    return memo[q] = best;
  };
  return go(A.init);
}

// ------------------------------------------------------------------------------------------------ keyed selection
// Abax-Opt for partitioned queries (engine optk; keyed=1, mode=window, num=xfloat): the model of choose_plan evaluated
// with per-key statistics, then the chosen plan.  Over the first three windows of the stream (at least 10^6 and at
// most 4 * 10^6 relevant events), with the expiry rule of keyed_part, the statistics count the relevant events E, the
// boundaries at which a key's window is non-empty B (the union of the boundaries of the key's events), the key states
// created C, the START events and the program sizes.  A key thus sees m = (tau/slide) E/B events per window and
// q = B/E results per event; plan_units is evaluated at the effective rate E/(B slide), which yields exactly these m
// and q.  Each plan is charged in addition C/E times the measured cost of creating a key's state, feeding it one
// event and dropping it (a probe: states until 2,048 or 5 ms).  Candidates: per-window counters (unless the memory
// guard excludes them), per-start, recompute, RowStack and RowStack-RT.
struct KeyedStats {
  double E = 0, B = 0, C = 0, starts = 0, dr = 0, dl = 0;
  double live = 0;          // sum over relevant events of the key's live START events when the event is pushed
  std::size_t scanned = 0;  // stream events looked at
};
static KeyedStats keyed_stats(const Ctx& c) {
  struct K {
    std::uint64_t last_ts = 0, last_b = 0;
    bool live = false;
    std::vector<std::uint64_t> st;  // timestamps of the key's START events still in its window, from index head
    std::size_t head = 0;
  };
  std::unordered_map<std::uint32_t, K> keys;
  KeyedStats s;
  const std::uint64_t w = c.tau, sl = c.slide, horizon = c.tau + c.slide;
  std::uint64_t t0 = 0;
  // stats_from, stats_to (fractions of the stream; defaults 0 and 1): the out-of-sample check of the selection reads
  // the statistics from a part of the stream only, e.g. its first half, or the same prefix rule started at its middle
  const double nev = static_cast<double>(c.ev.size());
  const std::size_t i0 = static_cast<std::size_t>(std::clamp(c.a.f64("stats_from", 0), 0.0, 1.0) * nev);
  const std::size_t i1 = std::min(c.ev.size(), static_cast<std::size_t>(std::clamp(c.a.f64("stats_to", 1), 0.0, 1.0) * nev));
  std::size_t i = i0;
  for (; i < i1; ++i) {
    const Event& e = c.ev[i];
    if (e.sym < 0) continue;
    if (s.E == 0) t0 = e.ts;
    if (s.E >= 4e6 || (s.E >= 1e6 && e.ts >= t0 + 3 * w)) break;
    K& k = keys[c.S.key[i]];
    if (!k.live || k.last_ts + horizon <= e.ts) {  // a new state: first event of the key, or the old state expired
      s.C += 1;
      k.live = true;
      k.last_b = 0;
      k.st.clear();
      k.head = 0;
    }
    // per-start (A-Seq-style) updates one row per live START event of the key.  Their number is averaged over the
    // events, not over the windows: a busy key has many live starts and many events (size-biased mean).  When the
    // event is pushed, the driver has popped, at the boundaries below ts, every event that left their windows.
    if (e.ts > sl) {
      const std::uint64_t tl = (e.ts - 1) / sl * sl;  // largest boundary below ts
      while (k.head < k.st.size() && k.st[k.head] + w <= tl) ++k.head;
    }
    s.live += static_cast<double>(k.st.size() - k.head);
    if (c.A.starts[e.sym]) {
      if (k.head > 64 && 2 * k.head > k.st.size()) {
        k.st.erase(k.st.begin(), k.st.begin() + static_cast<std::ptrdiff_t>(k.head));
        k.head = 0;
      }
      k.st.push_back(e.ts);
    }
    const std::uint64_t first = std::max(sl, (e.ts + sl - 1) / sl * sl);  // the event's boundaries: multiples of slide in [ts, ts + w)
    if (first < e.ts + w) {
      const std::uint64_t last = (e.ts + w - 1) / sl * sl;
      const std::uint64_t from = k.last_b >= first ? k.last_b + sl : first;
      if (from <= last) s.B += static_cast<double>((last - from) / sl + 1);
      k.last_b = std::max(k.last_b, last);
    }
    k.last_ts = e.ts;
    s.E += 1;
    s.starts += c.A.starts[e.sym];
    s.dr += static_cast<double>(c.A.right[e.sym].ops.size());
    s.dl += static_cast<double>(c.A.left[e.sym].ops.size());
  }
  s.scanned = i - i0;
  return s;
}
// nanoseconds to create a key's state, feed it the first relevant event of the stream and drop it
template <class State, class Make>
static double probe_state_ns(const Ctx& c, Make make) {
  std::size_t i0 = 0;
  while (i0 < c.ev.size() && c.ev[i0].sym < 0) ++i0;
  if (i0 == c.ev.size()) return 0;
  const std::uint64_t ts = c.ev[i0].ts;
  const int sym = c.ev[i0].sym;
  std::size_t emitted = 0, n = 0;
  auto emit = [&](std::uint64_t, const auto&) { ++emitted; };
  const double t0 = bench::now_s();
  double t = t0;
  while (n < 2048 && t - t0 < 0.005) {
    for (int j = 0; j < 16; ++j, ++n) {
      std::unique_ptr<State> st = make();
      st->on_event(ts, sym, emit);
    }
    t = bench::now_s();
  }
  if (emitted == static_cast<std::size_t>(-1)) std::fputs("", stderr);  // keeps the states observable
  return 1e9 * (t - t0) / static_cast<double>(n);
}
template <class Num>
static std::string choose_keyed(const Ctx& c, const std::string& num, const Calibration& cal, std::string& json) {
  if (c.mode != "window") throw std::invalid_argument("optk: mode=window");
  const KeyedStats ks = keyed_stats(c);
  if (ks.E == 0 || ks.B == 0) throw std::runtime_error("optk: no relevant events");
  WorkloadStats st;
  st.n = c.A.n;
  st.finite = c.A.finite_language;
  st.any_match = c.A.any_match;
  st.invertible = c.A.all_invertible();
  st.rate = ks.E / (ks.B * static_cast<double>(c.slide));
  st.start_frac = ks.starts / ks.E;
  st.d_right = ks.dr / ks.E;
  st.d_left = ks.dl / ks.E;
  const double cpe = ks.C / ks.E, tau = static_cast<double>(c.tau), slide = static_cast<double>(c.slide);
  const Automaton& A = c.A;
  const std::uint64_t T = c.tau, S = c.slide;
  const bool pw_ok = perwindow_keyed_bytes(c, sizeof(Num)) <= c.a.f64("mem_limit_gb", 14) * 1e9;
  std::string best, preds, creates;
  double best_t = INFINITY;
  char buf[256];
  for (const std::string p : {"perwindow", "perstart", "recompute", "rowstack", "rowstackrt"}) {
    if (p == "perwindow" && !pw_ok) continue;
    double u = plan_units(p, st, "window", tau, slide);
    if (!std::isfinite(u)) continue;
    if (p == "perstart") {  // the event term with the measured live starts per event (see keyed_stats) instead of start_frac * m
      const double S = std::max(1.0, st.start_frac * std::max(1.0, st.rate * tau));
      u += (std::max(1.0, ks.live / ks.E) - S) * std::max(0.25, st.d_right);
    }
    double kappa;
    if (p == "perwindow") {
      using St = v2::KPerWindowQuery<Num>;
      kappa = probe_state_ns<St>(c, [&] { return std::make_unique<St>(A, T, S); });
    } else if (p == "perstart") {
      using St = v2::KWindowQuery<PerStart<Num>, Num>;
      kappa = probe_state_ns<St>(c, [&] { return std::make_unique<St>(A, T, S); });
    } else if (p == "recompute") {
      using St = v2::KWindowQuery<Recompute<Num>, Num>;
      kappa = probe_state_ns<St>(c, [&] { return std::make_unique<St>(A, T, S); });
    } else if (p == "rowstack") {
      using St = v2::KWindowQuery<RowStack<Num>, Num>;
      kappa = probe_state_ns<St>(c, [&] { return std::make_unique<St>(A, T, S, std::size_t{0}); });
    } else {
      using St = v2::KWindowQuery<RowStackRT<Num>, Num>;
      kappa = probe_state_ns<St>(c, [&] { return std::make_unique<St>(A, T, S, std::size_t{0}); });
    }
    const double t = cal.ns(p, num, u) + cpe * kappa;
    std::snprintf(buf, sizeof buf, "%s\"%s/%s\":%.6g", preds.empty() ? "" : ",", p.c_str(), num.c_str(), std::isfinite(t) ? t : -1.0);
    preds += buf;
    std::snprintf(buf, sizeof buf, "%s\"%s\":%.6g", creates.empty() ? "" : ",", p.c_str(), kappa);
    creates += buf;
    if (t < best_t) {
      best_t = t;
      best = p;
    }
  }
  if (best.empty()) throw std::runtime_error("optk: no applicable plan");
  std::snprintf(buf, sizeof buf, ",\"chosen\":\"%s/%s\",\"predicted_ns\":%.4g", best.c_str(), num.c_str(), best_t);
  json = buf;
  std::snprintf(buf, sizeof buf, ",\"kstats\":{\"events\":%.0f,\"boundaries\":%.0f,\"states\":%.0f,\"scanned\":%zu,\"m\":%.6g,\"q\":%.6g,\"states_per_event\":%.6g,", ks.E, ks.B, ks.C,
                ks.scanned, tau / slide * ks.E / ks.B, ks.B / ks.E, cpe);
  json += buf;
  std::snprintf(buf, sizeof buf, "\"start_frac\":%.4g,\"live_starts\":%.6g,\"d_right\":%.4g,\"d_left\":%.4g,\"perwindow_fits\":%s}", st.start_frac, ks.live / ks.E, st.d_right, st.d_left,
                pw_ok ? "true" : "false");
  json += buf;
  json += ",\"predictions\":{" + preds + "},\"create_ns\":{" + creates + "}";
  return best;
}

int main(int argc, char** argv) try {
  const Args a(argc, argv);
  const std::string mode = a.str("mode", "window"), regex = a.str("regex"), num0 = a.str("num", "xfloat");
  std::string engine = a.str("engine", "rowstackrt"), num = num0;
  std::vector<Automaton> multi;
  if (mode == "multi") {
    for (const auto& rx : bench::split(a.str("regexes"), ';'))
      if (!rx.empty()) multi.push_back(compile(rx, parse_policy(a.str("policy", "any"))));
    if (multi.empty()) throw std::invalid_argument("mode=multi needs regexes=RX1;RX2;...");
  }
  const Automaton A = mode == "multi" ? multi.front() : compile(regex, parse_policy(a.str("policy", "any")));
  const std::size_t rss0 = v2::rss_now();
  const v2::Stream S = v2::load(a.str("stream"), static_cast<std::size_t>(a.u64("limit", SIZE_MAX)));
  const auto ev = v2::map_events(S, A);
  const std::size_t rss_loaded = v2::rss_now();
  Ctx c{a, A, S, ev, mode, a.u64("tau", 1000), a.u64("slide", 1), a.f64("budget", 1e18), a.u64("latency", 0) != 0};
  c.fill_cap = a.f64("fill_cap", 30);
  const bool keyed = a.u64("keyed", 0) && S.has_key;
  if (a.has("dump")) {
    if (a.u64("threads", 1) > 1) throw std::invalid_argument("dump: threads=1");
    c.dump = std::fopen(a.str("dump").c_str(), "wb");
    if (!c.dump) throw std::runtime_error("cannot open dump file");
  }
  Result r;
  std::string choice_json;
  if (engine == "opt" || engine == "predict") {
    const double s0 = bench::now_s();
    WorkloadStats st = measure_workload(A, ev);
    const bool exact = a.u64("exact", 0) != 0;
    double bound = INFINITY;
    if (exact) {
      if (A.finite_language) bound = finite_count_bound_log2(max_window(ev, c.tau), longest_word(A));
      // probe: size of the counts over the first window (drives the big-integer cost)
      RowStackRT<XF> pe(A);
      WindowQuery<RowStackRT<XF>, XF> pq(A, pe, c.tau, c.mode == "span" ? std::max<std::uint64_t>(1, c.tau / 16) : c.slide);
      double mx = 0;
      const std::size_t lim = std::min<std::size_t>(ev.size(), std::max<std::size_t>(200000, static_cast<std::size_t>(3 * st.rate * c.tau)));
      for (std::size_t i = 0; i < lim; ++i) pq.on_event(ev[i].ts, ev[i].sym, [&](std::uint64_t, const XF& v) { mx = std::max(mx, v.log2()); });
      st.log2_count = mx;
    }
    const Calibration cal = Calibration::load(a.str("calib", "results/v2/calib.txt"));
    if (!cal.ok) throw std::runtime_error("calibration file missing");
    const PlanChoice ch = choose_plan(st, mode, static_cast<double>(c.tau), static_cast<double>(c.slide), exact, bound, cal);
    r.overhead = bench::now_s() - s0;
    char buf[512];
    std::snprintf(buf, sizeof buf, ",\"chosen\":\"%s/%s\",\"predicted_ns\":%.4g,\"stats\":{\"rate\":%.6g,\"start_frac\":%.4g,\"d_right\":%.4g,\"d_left\":%.4g,\"log2_count\":%.4g,\"bound_log2\":%.4g}",
                  ch.plan.c_str(), ch.num.c_str(), ch.predicted_ns, st.rate, st.start_frac, st.d_right, st.d_left, st.log2_count, std::isinf(bound) ? -1.0 : bound);
    choice_json = buf;
    choice_json += ",\"predictions\":{";
    for (std::size_t i = 0; i < ch.all.size(); ++i) {
      std::snprintf(buf, sizeof buf, "%s\"%s\":%.6g", i ? "," : "", ch.all[i].first.c_str(), std::isfinite(ch.all[i].second) ? ch.all[i].second : -1.0);
      choice_json += buf;
    }
    choice_json += "}";
    if (engine == "predict") {
      std::printf("{\"bench\":\"v2\",\"engine\":\"predict\",\"mode\":\"%s\",\"regex\":\"%s\",\"tau\":%llu,\"slide\":%llu,\"states\":%d%s}\n", mode.c_str(), bench::json_escape(regex).c_str(),
                  static_cast<unsigned long long>(c.tau), static_cast<unsigned long long>(c.slide), A.n, choice_json.c_str());
      return 0;
    }
    engine = ch.plan;
    num = ch.num;
  }
  if (engine == "optk") {
    if (!keyed) throw std::invalid_argument("optk: keyed=1 on a stream with keys");
    if (num != "xfloat") throw std::invalid_argument("optk: num=xfloat");
    const double s0 = bench::now_s();
    const Calibration cal = Calibration::load(a.str("calib", "results/v2/calib.txt"));
    if (!cal.ok) throw std::runtime_error("calibration file missing");
    engine = choose_keyed<XF>(c, num, cal, choice_json);
    r.overhead = bench::now_s() - s0;
    if (a.u64("choose_only", 0)) {  // print the choice and stop (offline validation of the model against measured plans)
      std::printf("{\"bench\":\"v2\",\"engine\":\"optk\",\"choose_only\":true,\"regex\":\"%s\",\"tau\":%llu,\"slide\":%llu,\"states\":%d,\"stats_from\":%.4g,\"stats_to\":%.4g,\"overhead_s\":%.6g%s}\n",
                  bench::json_escape(regex).c_str(), static_cast<unsigned long long>(c.tau), static_cast<unsigned long long>(c.slide), A.n, a.f64("stats_from", 0), a.f64("stats_to", 1),
                  r.overhead, choice_json.c_str());
      return 0;
    }
  }
  bool ok = false;
  const bool weighted = a.u64("weighted", 0) != 0;
  if (mode == "multi") {
    if (num != "xfloat") throw std::invalid_argument("multi: num=xfloat");
    ok = dispatch_multi<XF>(c, multi, engine, r);
  } else if (weighted) ok = dispatch_weighted<DualN<XF>>(c, engine, r);
  else if (keyed) {
    if (num == "xfloat") ok = dispatch_keyed<XF>(c, engine, num, r);
    else if (num == "double") ok = dispatch_keyed<double>(c, engine, num, r);
    else if (num == "bigint") ok = dispatch_keyed<BigInt>(c, engine, num, r);
    else if (num == "u128") ok = dispatch_keyed<u128>(c, engine, num, r);
    else throw std::invalid_argument("unknown num " + num);
  } else {
    if (num == "xfloat") ok = dispatch_global<XF>(c, engine, num, r);
    else if (num == "double") ok = dispatch_global<double>(c, engine, num, r);
    else if (num == "bigint") ok = dispatch_global<BigInt>(c, engine, num, r);
    else if (num == "u128") ok = dispatch_global<u128>(c, engine, num, r);
    else if (num == "u64") ok = dispatch_global<u64>(c, engine, num, r);
    else throw std::invalid_argument("unknown num " + num);
  }
  r.seconds += r.overhead;
  if (c.dump) std::fclose(c.dump);
  std::size_t relevant = 0;
  for (const auto& e : ev) relevant += e.sym >= 0;
  // time span of the processed prefix (a truncated run must still cover several windows)
  const std::uint64_t pspan = ev.empty() ? 0 : ev[std::min(ev.size(), std::max<std::size_t>(1, r.processed)) - 1].ts - ev.front().ts;
  r.extra += ",\"processed_span\":" + std::to_string(pspan);
  const std::size_t rss_end = v2::rss_peak();
  // steady-state throughput where the run covered a full window, else over the whole run
  const double thr_all = static_cast<double>(r.processed) / std::max(1e-12, r.seconds);
  const double thr = r.steady_events > 0 && r.steady_seconds > 0 ? static_cast<double>(r.steady_events) / r.steady_seconds : thr_all;
  r.extra += ",\"throughput_all\":" + std::to_string(thr_all) + ",\"steady_seconds\":" + std::to_string(r.steady_seconds) + ",\"steady_events\":" +
             std::to_string(r.steady_events) + ",\"unfilled\":" + (r.unfilled ? "true" : "false");
  std::printf("{\"bench\":\"v2\",\"mode\":\"%s\",\"engine\":\"%s\",\"requested\":\"%s\",\"num\":\"%s\",\"regex\":\"%s\",\"tau\":%llu,\"slide\":%llu,\"keyed\":%s,\"threads\":%llu,\"weighted\":%s,"
              "\"states\":%d,\"symbols\":%d,\"finite\":%s,\"applicable\":%s",
              mode.c_str(), engine.c_str(), a.str("engine", "rowstackrt").c_str(), num.c_str(), bench::json_escape(regex).c_str(), static_cast<unsigned long long>(c.tau),
              static_cast<unsigned long long>(c.slide), keyed ? "true" : "false", static_cast<unsigned long long>(a.u64("threads", 1)), weighted ? "true" : "false", A.n, A.nsym,
              A.finite_language ? "true" : "false", ok ? "true" : "false");
  if (ok)
    std::printf(",\"events\":%zu,\"relevant\":%zu,\"processed\":%zu,\"truncated\":%s,\"seconds\":%.6f,\"overhead_s\":%.6f,\"throughput\":%.1f,\"ns_per_event\":%.3f,\"peak_bytes\":%zu,"
                "\"rss_stream\":%zu,\"rss_peak\":%zu,\"keys\":%zu,\"windows\":%zu,\"digest\":%.9g,\"max_log2\":%.9g,\"last\":\"%s\",\"latency\":%s%s",
                ev.size(), relevant, r.processed, r.truncated ? "true" : "false", r.seconds, r.overhead, thr, 1e9 / thr,
                r.peak_bytes, rss_loaded > rss0 ? rss_loaded - rss0 : 0, rss_end, r.keys, r.windows, r.digest, std::isinf(r.max_log2) ? -1.0 : r.max_log2, r.last.c_str(), r.latency.c_str(),
                r.extra.c_str());
  else
    std::printf("%s", r.extra.c_str());  // e.g. "skipped" and "predicted_bytes" of a run the memory guard did not start
  std::printf("%s}\n", choice_json.c_str());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
