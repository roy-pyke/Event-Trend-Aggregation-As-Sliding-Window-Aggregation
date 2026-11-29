// Span semantics (SuSe): cumulative number of matches with ts(last) - ts(first) <= tau.
//
//   bench_span regex=A(B|G)*A stream=PATH|synthetic:N:ALPHABET:ZIPF:SEED tau=500 engine=rowstackrt num=xfloat
//              [limit=N] [eval=t1,t2,...] [latency=1] [chunk=B] [repeat=R] [full=1] [stats=exact]
//
// peak_bytes and max_window are sampled every 4,096 events (every 256 for vsh) inside the timed loop; with
// stats=exact they come instead from one untimed replay that measures them after every event.
//
// Prints one JSON object.  "obs" are the totals observed right before the event with each eval timestamp is
// processed (the convention of the SuSe authors' driver), so they can be compared entry by entry.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "abax/baselines.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "abax/histogram.hpp"
#include "common.hpp"

using namespace abax;
using bench::Args;

static bool g_exact_stats = false;  // stats=exact: untimed replay for peak_bytes and max_window

struct Result {
  double seconds = 0;
  std::size_t relevant = 0, peak_bytes = 0, max_window = 0;
  std::string total, total_hi;
  double total_log2 = 0, total_hi_log2 = 0;
  std::vector<std::string> obs;
  std::vector<double> obs_log2, obs_hi_log2;
  std::string latency = "null";
  std::size_t extra = 0;
};

template <class Num>
static std::string show(const Num& v, bool full) {
  std::string s = num_str(v);
  if (!full && s.size() > 60) s = s.substr(0, 20) + "...(" + std::to_string(s.size()) + " digits)";
  return s;
}

template <class Engine, class Num, class... EngArgs>
static Result run(const Automaton& A, const std::vector<Event>& ev, std::uint64_t tau, const std::vector<std::uint64_t>& eval, bool latency, bool full, int repeat, EngArgs... eng_args) {
  Result best;
  for (int rep = 0; rep < repeat; ++rep) {
    Result r;
    Engine eng(A, eng_args...);
    SpanQuery<Engine, Num> q(A, eng, tau);
    bench::Latency lat;
    if (latency) lat.ns.reserve(ev.size());
    std::size_t ei = 0, i = 0;
    const double t0 = bench::now_s();
    for (const Event& e : ev) {
      while (ei < eval.size() && e.ts >= eval[ei]) {
        r.obs.push_back(show(q.total(), full));
        r.obs_log2.push_back(num_log2(q.total()));
        ++ei;
      }
      if (latency) {
        const std::uint64_t a = bench::now_ns();
        q.on_event(e.ts, e.sym);
        lat.add(bench::now_ns() - a);
      } else {
        q.on_event(e.ts, e.sym);
      }
      if (e.sym >= 0) ++r.relevant;
      if ((++i & 0xfff) == 0) {
        r.peak_bytes = std::max(r.peak_bytes, eng.bytes() + q.bytes());
        r.max_window = std::max(r.max_window, q.window_size());
      }
    }
    r.seconds = bench::now_s() - t0;
    r.peak_bytes = std::max(r.peak_bytes, eng.bytes() + q.bytes());
    r.max_window = std::max(r.max_window, q.window_size());
    r.total = show(q.total(), full);
    r.total_log2 = num_log2(q.total());
    r.latency = lat.json();
    if (rep == 0 || r.seconds < best.seconds) best = r;
  }
  if (g_exact_stats) {
    Engine eng(A, eng_args...);
    SpanQuery<Engine, Num> q(A, eng, tau);
    best.peak_bytes = best.max_window = 0;
    for (const Event& e : ev) {
      q.on_event(e.ts, e.sym);
      best.peak_bytes = std::max(best.peak_bytes, eng.bytes() + q.bytes());
      best.max_window = std::max(best.max_window, q.window_size());
    }
  }
  return best;
}

// vector smooth histogram with either closeness relation: certified lower / upper totals, no event buffer
template <class Num>
static Result run_hist(const Automaton& A, const std::vector<Event>& ev, std::uint64_t tau, const std::vector<std::uint64_t>& eval, Closeness mode, double param, bool latency, bool full, int repeat) {
  Result best;
  for (int rep = 0; rep < repeat; ++rep) {
    Result r;
    SuffixHistogram<Num> sh(A, mode, param, tau + 1);
    Num lo_total(0), hi_total(0);
    bench::Latency lat;
    std::size_t ei = 0, i = 0;
    const double t0 = bench::now_s();
    for (const Event& e : ev) {
      while (ei < eval.size() && e.ts >= eval[ei]) {
        r.obs.push_back(show(lo_total, full));
        r.obs_log2.push_back(num_log2(lo_total));
        r.obs_hi_log2.push_back(num_log2(hi_total));
        ++ei;
      }
      if (e.sym >= 0) {
        const std::uint64_t a = latency ? bench::now_ns() : 0;
        const Num *lo, *hi;
        sh.rows(e.ts > tau ? e.ts - tau - 1 : 0, lo, hi);
        for (int p : A.final_src[e.sym]) {
          lo_total += lo[p];
          hi_total += hi[p];
        }
        sh.push(e.ts, e.sym);
        if (latency) lat.add(bench::now_ns() - a);
        ++r.relevant;
      }
      if ((++i & 0xff) == 0) {
        r.peak_bytes = std::max(r.peak_bytes, sh.bytes());
        r.max_window = std::max(r.max_window, sh.boundaries() + sh.pending());
      }
    }
    r.seconds = bench::now_s() - t0;
    r.peak_bytes = std::max(r.peak_bytes, sh.bytes());
    r.total = show(lo_total, full);
    r.total_hi = show(hi_total, full);
    r.total_log2 = num_log2(lo_total);
    r.total_hi_log2 = num_log2(hi_total);
    r.latency = lat.json();
    if (rep == 0 || r.seconds < best.seconds) best = r;
  }
  if (g_exact_stats) {
    SuffixHistogram<Num> sh(A, mode, param, tau + 1);
    best.peak_bytes = best.max_window = 0;
    for (const Event& e : ev) {
      if (e.sym >= 0) {
        const Num *lo, *hi;
        sh.rows(e.ts > tau ? e.ts - tau - 1 : 0, lo, hi);
        sh.push(e.ts, e.sym);
      }
      best.peak_bytes = std::max(best.peak_bytes, sh.bytes());
      best.max_window = std::max(best.max_window, sh.boundaries() + sh.pending());
    }
  }
  return best;
}

template <class Num>
static bool dispatch(const std::string& engine, const Automaton& A, const std::vector<Event>& ev, std::uint64_t tau, const std::vector<std::uint64_t>& eval, const Args& a, Result& out) {
  const bool latency = a.u64("latency", 0), full = a.u64("full", 0);
  const int repeat = static_cast<int>(a.u64("repeat", 1));
  if (engine == "recompute") out = run<Recompute<Num>, Num>(A, ev, tau, eval, latency, full, repeat);
  else if (engine == "generic") out = run<GenericTwoStacks<Num>, Num>(A, ev, tau, eval, latency, full, repeat);
  else if (engine == "rowstack") out = run<RowStack<Num>, Num>(A, ev, tau, eval, latency, full, repeat, static_cast<std::size_t>(a.u64("chunk", 0)));
  else if (engine == "rowstackrt") out = run<RowStackRT<Num>, Num>(A, ev, tau, eval, latency, full, repeat, static_cast<std::size_t>(a.u64("chunk", 0)));
  else if (engine == "inverse") {
    const bool can_halve = !(std::string(NumTraits<Num>::name) == "u64" || std::string(NumTraits<Num>::name) == "u128");
    if (!Inverse<Num>::applicable(A, can_halve)) return false;
    out = run<Inverse<Num>, Num>(A, ev, tau, eval, latency, full, repeat);
  } else if (engine == "perstart") out = run<PerStart<Num>, Num>(A, ev, tau, eval, latency, full, repeat);
  else if (engine == "perevent") out = run<PerEvent<Num>, Num>(A, ev, tau, eval, latency, full, repeat);
  else throw std::invalid_argument("unknown engine " + engine);
  return true;
}

int main(int argc, char** argv) try {
  const Args a(argc, argv);
  const std::string regex = a.str("regex"), engine = a.str("engine", "rowstackrt"), num = a.str("num", "xfloat");
  const std::uint64_t tau = a.u64("tau", 100);
  g_exact_stats = a.str("stats", "sampled") == "exact";
  const Automaton A = compile(regex, parse_policy(a.str("policy", "any")));  // policy=any|next|contiguous; negation: A!BC
  const auto raw = bench::get_stream(a);
  const auto ev = map_stream(raw, A);
  std::vector<std::uint64_t> eval;
  for (const auto& s : bench::split(a.str("eval"), ',')) eval.push_back(std::strtoull(s.c_str(), nullptr, 10));
  std::sort(eval.begin(), eval.end());

  Result r;
  bool ok = true;
  if (engine == "vsh") {
    const Closeness mode = a.str("mode", "ratio") == "power" ? Closeness::Power : Closeness::Ratio;
    const double param = mode == Closeness::Power ? a.f64("eps", 0.05) : a.f64("beta", 0.01);
    if (mode == Closeness::Ratio && !A.finite_language && !a.u64("force", 0)) ok = false;  // would need linear space
    else if (num == "u128") r = run_hist<u128>(A, ev, tau, eval, mode, param, a.u64("latency", 0), a.u64("full", 0), static_cast<int>(a.u64("repeat", 1)));
    else if (num == "bigint") r = run_hist<BigInt>(A, ev, tau, eval, mode, param, a.u64("latency", 0), a.u64("full", 0), static_cast<int>(a.u64("repeat", 1)));
    else r = run_hist<XF>(A, ev, tau, eval, mode, param, a.u64("latency", 0), a.u64("full", 0), static_cast<int>(a.u64("repeat", 1)));
  } else if (num == "bigint") ok = dispatch<BigInt>(engine, A, ev, tau, eval, a, r);
  else if (num == "xfloat") ok = dispatch<XF>(engine, A, ev, tau, eval, a, r);
  else if (num == "double") ok = dispatch<double>(engine, A, ev, tau, eval, a, r);
  else if (num == "u64") ok = dispatch<u64>(engine, A, ev, tau, eval, a, r);
  else if (num == "u128") ok = dispatch<u128>(engine, A, ev, tau, eval, a, r);
  else throw std::invalid_argument("unknown num " + num);

  std::printf("{\"bench\":\"span\",\"engine\":\"%s\",\"num\":\"%s\",\"regex\":\"%s\",\"tau\":%llu,\"states\":%d,\"finite\":%s,\"applicable\":%s,\"stats\":\"%s\"",
              engine.c_str(), num.c_str(), bench::json_escape(regex).c_str(), static_cast<unsigned long long>(tau), A.n, A.finite_language ? "true" : "false", ok ? "true" : "false",
              g_exact_stats ? "exact" : "sampled");
  if (ok) {
    std::printf(",\"events\":%zu,\"relevant\":%zu,\"seconds\":%.6f,\"throughput\":%.1f,\"ns_per_event\":%.2f,\"peak_bytes\":%zu,\"max_window\":%zu,\"total\":\"%s\",\"total_log2\":%.12g",
                ev.size(), r.relevant, r.seconds, static_cast<double>(ev.size()) / r.seconds, 1e9 * r.seconds / static_cast<double>(ev.size()), r.peak_bytes, r.max_window, r.total.c_str(),
                std::isinf(r.total_log2) ? -1.0 : r.total_log2);
    if (!r.total_hi.empty()) std::printf(",\"total_hi\":\"%s\",\"total_hi_log2\":%.12g", r.total_hi.c_str(), std::isinf(r.total_hi_log2) ? -1.0 : r.total_hi_log2);
    std::printf(",\"latency\":%s,\"obs\":[", r.latency.c_str());
    for (std::size_t i = 0; i < r.obs.size(); ++i) std::printf("%s\"%s\"", i ? "," : "", r.obs[i].c_str());
    std::printf("],\"obs_log2\":[");
    for (std::size_t i = 0; i < r.obs_log2.size(); ++i) std::printf("%s%.12g", i ? "," : "", std::isinf(r.obs_log2[i]) ? -1.0 : r.obs_log2[i]);
    std::printf("]");
    if (!r.obs_hi_log2.empty()) {
      std::printf(",\"obs_hi_log2\":[");
      for (std::size_t i = 0; i < r.obs_hi_log2.size(); ++i) std::printf("%s%.12g", i ? "," : "", std::isinf(r.obs_hi_log2[i]) ? -1.0 : r.obs_hi_log2[i]);
      std::printf("]");
    }
  }
  std::printf("}\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
