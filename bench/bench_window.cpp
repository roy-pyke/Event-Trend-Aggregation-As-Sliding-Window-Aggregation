// Window semantics (A-Seq / GRETA / COGRA): at every boundary T = k * slide report the number of matches inside
// the window (T - w, T].
//
//   bench_window regex=ABC stream=... w=10000 slide=100 engine=rowstackrt|rowstack|inverse|generic|recompute|
//                perstart|perevent|perwindow num=xfloat [limit=N] [latency=1] [chunk=B] [repeat=R]
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "abax/baselines.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "common.hpp"

using namespace abax;
using bench::Args;

struct Result {
  double seconds = 0;
  std::size_t windows = 0, peak_bytes = 0;
  double digest = 0;     // sum of log2(1 + count) over all emitted windows (engine-independent up to rounding)
  double max_log2 = 0;
  std::string last;
  std::string latency = "null";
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

template <class Query, class Num>
static void drive(Query& q, const std::vector<Event>& ev, Result& r, bool latency, std::size_t (*bytes)(void*), void* ctx) {
  bench::Latency lat;
  Num last(0);
  std::size_t i = 0;
  auto emit = [&](std::uint64_t, const Num& v) {
    account(r, v);
    last = v;
  };
  const double t0 = bench::now_s();
  for (const Event& e : ev) {
    if (latency) {
      const std::uint64_t a = bench::now_ns();
      q.on_event(e.ts, e.sym, emit);
      lat.add(bench::now_ns() - a);
    } else {
      q.on_event(e.ts, e.sym, emit);
    }
    if ((++i & 0xfff) == 0) r.peak_bytes = std::max(r.peak_bytes, bytes(ctx));
  }
  q.finish(ev.empty() ? 0 : ev.back().ts, emit);
  r.seconds = bench::now_s() - t0;
  r.peak_bytes = std::max(r.peak_bytes, bytes(ctx));
  r.last = num_str(last);
  if (r.last.size() > 60) r.last = r.last.substr(0, 20) + "...(" + std::to_string(r.last.size()) + " digits)";
  r.latency = lat.json();
}

template <class Engine, class Num, class... EngArgs>
static Result run(const Automaton& A, const std::vector<Event>& ev, std::uint64_t w, std::uint64_t slide, bool latency, int repeat, EngArgs... eng_args) {
  Result best;
  for (int rep = 0; rep < repeat; ++rep) {
    Result r;
    Engine eng(A, eng_args...);
    WindowQuery<Engine, Num> q(A, eng, w, slide);
    struct Ctx { Engine* e; WindowQuery<Engine, Num>* q; } ctx{&eng, &q};
    drive<WindowQuery<Engine, Num>, Num>(q, ev, r, latency, [](void* p) { auto* c = static_cast<Ctx*>(p); return c->e->bytes() + c->q->bytes(); }, &ctx);
    if (rep == 0 || r.seconds < best.seconds) best = r;
  }
  return best;
}

template <class Num>
static bool dispatch(const std::string& engine, const Automaton& A, const std::vector<Event>& ev, std::uint64_t w, std::uint64_t slide, const Args& a, Result& out) {
  const bool latency = a.u64("latency", 0);
  const int repeat = static_cast<int>(a.u64("repeat", 1));
  if (engine == "perwindow") {
    for (int rep = 0; rep < repeat; ++rep) {
      Result r;
      PerWindowQuery<Num> q(A, w, slide);
      drive<PerWindowQuery<Num>, Num>(q, ev, r, latency, [](void* p) { return static_cast<PerWindowQuery<Num>*>(p)->bytes(); }, &q);
      if (rep == 0 || r.seconds < out.seconds) out = r;
    }
  } else if (engine == "recompute") out = run<Recompute<Num>, Num>(A, ev, w, slide, latency, repeat);
  else if (engine == "generic") out = run<GenericTwoStacks<Num>, Num>(A, ev, w, slide, latency, repeat);
  else if (engine == "rowstack") out = run<RowStack<Num>, Num>(A, ev, w, slide, latency, repeat, static_cast<std::size_t>(a.u64("chunk", 0)));
  else if (engine == "rowstackrt") out = run<RowStackRT<Num>, Num>(A, ev, w, slide, latency, repeat, static_cast<std::size_t>(a.u64("chunk", 0)));
  else if (engine == "inverse") {
    const bool can_halve = !(std::string(NumTraits<Num>::name) == "u64" || std::string(NumTraits<Num>::name) == "u128");
    if (!Inverse<Num>::applicable(A, can_halve)) return false;
    out = run<Inverse<Num>, Num>(A, ev, w, slide, latency, repeat);
  } else if (engine == "perstart") out = run<PerStart<Num>, Num>(A, ev, w, slide, latency, repeat);
  else if (engine == "perevent") out = run<PerEvent<Num>, Num>(A, ev, w, slide, latency, repeat);
  else throw std::invalid_argument("unknown engine " + engine);
  return true;
}

int main(int argc, char** argv) try {
  const Args a(argc, argv);
  const std::string regex = a.str("regex"), engine = a.str("engine", "rowstackrt"), num = a.str("num", "xfloat");
  const std::uint64_t w = a.u64("w", 1000), slide = a.u64("slide", 1);
  const Automaton A = compile(regex, parse_policy(a.str("policy", "any")));  // policy=any|next|contiguous; negation: A!BC
  const auto ev = map_stream(bench::get_stream(a), A);
  Result r;
  bool ok;
  if (num == "bigint") ok = dispatch<BigInt>(engine, A, ev, w, slide, a, r);
  else if (num == "xfloat") ok = dispatch<XF>(engine, A, ev, w, slide, a, r);
  else if (num == "double") ok = dispatch<double>(engine, A, ev, w, slide, a, r);
  else if (num == "u64") ok = dispatch<u64>(engine, A, ev, w, slide, a, r);
  else if (num == "u128") ok = dispatch<u128>(engine, A, ev, w, slide, a, r);
  else throw std::invalid_argument("unknown num " + num);
  std::size_t relevant = 0;
  for (const auto& e : ev) relevant += e.sym >= 0;
  std::printf("{\"bench\":\"window\",\"engine\":\"%s\",\"num\":\"%s\",\"regex\":\"%s\",\"w\":%llu,\"slide\":%llu,\"states\":%d,\"symbols\":%d,\"policy\":\"%s\",\"finite\":%s,\"applicable\":%s",
              engine.c_str(), num.c_str(), bench::json_escape(regex).c_str(), static_cast<unsigned long long>(w), static_cast<unsigned long long>(slide), A.n, A.nsym, a.str("policy", "any").c_str(), A.finite_language ? "true" : "false", ok ? "true" : "false");
  if (ok)
    std::printf(",\"events\":%zu,\"relevant\":%zu,\"seconds\":%.6f,\"throughput\":%.1f,\"ns_per_event\":%.2f,\"peak_bytes\":%zu,\"windows\":%zu,\"digest\":%.9g,\"max_log2\":%.9g,\"last\":\"%s\",\"latency\":%s",
                ev.size(), relevant, r.seconds, static_cast<double>(ev.size()) / r.seconds, 1e9 * r.seconds / static_cast<double>(ev.size()), r.peak_bytes, r.windows, r.digest, r.max_log2, r.last.c_str(), r.latency.c_str());
  std::printf("}\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
