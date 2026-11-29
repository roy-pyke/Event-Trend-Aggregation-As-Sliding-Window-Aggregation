// Out-of-order arrival: window semantics, one result per arriving event (matches in the window (max_ts - tau, max_ts]
// among the events received so far).
//
//   bench_ooo regex=A(B|C)*D stream=synthetic:N:ALPHABET:ZIPF:SEED|FILE.bin tau=100000 late_pct=10
//             [delay=uniform|exp|pareto] [max_late=1000] [mean=200] [alpha=1.5 xm=10]
//             mode=ooo|kslack|inorder|fiba [kslack=K | kslack_q=0.99] [span=128] [truth=0|1] [sample=64] [unique=0|1]
//
// Disorder model: every event is, with probability late_pct/100, delivered later than its timestamp by a delay
// drawn from  uniform{1..max_late} (default, as in v1), exponential(mean), or Pareto(xm, alpha) (heavy-tailed);
// delay=value takes every event's delay from the stream's value column times value_scale (late_pct is ignored):
// for Citi Bike (value = ride duration in minutes, value_scale=60000) a ride is delivered when it ends.
//   mode=ooo     : OooWindow; results are immediate and include late events once they arrive; an event older than
//                  the current window start is dropped (it affects no current or future result); with ooo_delay=L
//                  every result is for the window ending L time units before the delivery time of the latest event
//                  (the result delay of K-slack with K = L, for a comparison at equal delay);
//   mode=fiba    : the general out-of-order sliding-window aggregator FiBA (Tangwongsan et al., VLDB'19) on the
//                  lifted event matrices, keyed by timestamp (bulk eviction of the expired prefix); same results;
//   mode=kslack  : reorder buffer that holds every event for K time units, then the in-order RowStack-RT; an event
//                  delayed by more than K is dropped (its slot was already released); results are delayed by K;
//                  K = kslack, or the kslack_q quantile of the realized delays of the late events;
//   mode=inorder : the stream without disorder through RowStack-RT (upper bound).
// truth=1 compares every sample-th result with the exact count of its window over the complete stream (all events
// with timestamps in the window, ignoring arrival); this needs unique timestamps: unique=1 spreads ties
// (ts' = 1024 ts + rank among equal timestamps; tau, the delays and K are scaled by 1024 internally, so all
// parameters stay in the stream's time unit).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "DABA.hpp"
#include "FiBA.hpp"
#include "abax/ablation.hpp"
#include "abax/engines.hpp"
#include "abax/ooo.hpp"
#include "common.hpp"
#include "v2_common.hpp"

using namespace abax;

struct Arrival {
  std::uint64_t ts, key;  // key: delivery time
  std::int16_t sym;
};

struct Sampled {
  std::uint64_t t;  // window end
  double log2v;
};

template <int NMAX>
static void run_fiba(const Automaton& A, const std::vector<Arrival>& arr, std::uint64_t tau, std::size_t sample, std::vector<Sampled>& out, std::size_t& results,
                     double& digest, double& last, std::size_t& dropped, std::size_t& peak) {
  using Op = IbmMatProd<XF, NMAX>;
  Op::setup(&A);
  btree::Aggregate<std::uint64_t, 4, btree::finger, Op> agg{Op()};
  std::uint64_t max_ts = 0;
  std::size_t size = 0;
  for (const Arrival& e : arr) {
    const std::uint64_t cut = std::max(max_ts, e.ts) > tau ? std::max(max_ts, e.ts) - tau : 0;
    if (e.ts <= cut && max_ts > 0) {  // older than the window start
      ++dropped;
    } else {
      agg.insert(e.ts, e.sym);
      ++size;
    }
    if (e.ts > max_ts) {
      max_ts = e.ts;
      if (cut > 0 && agg.size() > 0 && agg.oldest() <= cut) agg.bulkEvict(cut);
    }
    const auto M = agg.query();
    std::vector<XF> row(M.a + A.init * A.n, M.a + A.init * A.n + A.n);
    const double l = final_sum(A, row.data()).log2();
    last = l;
    if (!std::isinf(l)) digest += l;
    if (results % sample == 0) out.push_back({max_ts, l});
    ++results;
  }
  peak = agg.size() * sizeof(typename Op::Partial) * 2;  // leaves and inner aggregates, a lower bound
}

int main(int argc, char** argv) try {
  const bench::Args a(argc, argv);
  const std::string regex = a.str("regex"), mode = a.str("mode", "ooo"), delay = a.str("delay", "uniform");
  const std::uint64_t scale = a.u64("unique", 0) ? 1024 : 1;
  const std::uint64_t tau = a.u64("tau", 100000) * scale, max_late = a.u64("max_late", 1000), span = a.u64("span", 128) * scale;
  const unsigned late_pct = static_cast<unsigned>(a.u64("late_pct", 10));
  const double mean = a.f64("mean", 200), alpha = a.f64("alpha", 1.5), xm = a.f64("xm", 10);
  const bool truth = a.u64("truth", 0) != 0;
  const std::size_t sample = std::max<std::uint64_t>(1, a.u64("sample", 64));
  const Automaton A = compile(regex, parse_policy(a.str("policy", "any")));  // policy=any|next|contiguous; negation: A!BC
  std::vector<Event> ev;
  std::vector<float> vals;
  const std::string spec = a.str("stream");
  if (spec.size() > 4 && spec.compare(spec.size() - 4, 4, ".bin") == 0) {
    const v2::Stream S = v2::load(spec, static_cast<std::size_t>(a.u64("limit", SIZE_MAX)));
    ev = v2::map_events(S, A);
    vals = S.val;
  } else {
    ev = map_stream(bench::get_stream(a), A);
  }
  if (delay == "value" && vals.size() != ev.size()) throw std::invalid_argument("delay=value needs a stream with values");
  const double vscale = a.f64("value_scale", 1.0);
  if (scale > 1) {  // spread ties: ts' = ts * 1024 + rank among equal timestamps
    std::uint64_t prev = UINT64_MAX, r = 0;
    for (auto& e : ev) {
      r = e.ts == prev ? r + 1 : 0;
      prev = e.ts;
      e.ts = e.ts * 1024 + std::min<std::uint64_t>(r, 1023);
    }
  }

  std::vector<Arrival> arr;
  arr.reserve(ev.size());
  std::mt19937_64 rng(a.u64("seed", 1));
  std::exponential_distribution<double> Ex(1.0 / std::max(1e-9, mean));
  std::uniform_real_distribution<double> U01(0.0, 1.0);
  std::size_t late = 0;
  std::vector<std::uint64_t> delays;
  for (std::size_t ei = 0; ei < ev.size(); ++ei) {
    const Event& e = ev[ei];
    if (e.sym < 0) continue;
    std::uint64_t key = e.ts;
    if (mode != "inorder" && delay == "value") {
      const std::uint64_t d = static_cast<std::uint64_t>(std::max(0.0, std::round(static_cast<double>(vals[ei]) * vscale))) * scale;
      if (d > 0) {
        key += d;
        ++late;
        delays.push_back(d);
      }
    } else if (mode != "inorder" && rng() % 100 < late_pct) {
      std::uint64_t d = 0;
      if (delay == "uniform") d = max_late > 0 ? 1 + rng() % max_late : 0;
      else if (delay == "exp") d = 1 + static_cast<std::uint64_t>(Ex(rng));
      else if (delay == "pareto") d = static_cast<std::uint64_t>(std::ceil(xm / std::pow(1.0 - U01(rng), 1.0 / alpha)));
      else throw std::invalid_argument("delay=uniform|exp|pareto");
      d *= scale;
      if (d > 0) {
        key += d;
        ++late;
        delays.push_back(d);
      }
    }
    arr.push_back({e.ts, key, e.sym});
  }
  std::stable_sort(arr.begin(), arr.end(), [](const Arrival& x, const Arrival& y) { return x.key < y.key; });
  std::uint64_t K = a.u64("kslack", max_late) * scale;
  if (a.has("kslack_q") && !delays.empty()) {
    std::vector<std::uint64_t> d = delays;
    const double q = a.f64("kslack_q", 0.99);
    const std::size_t i = std::min(d.size() - 1, static_cast<std::size_t>(std::floor(q * static_cast<double>(d.size()))));
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(i), d.end());
    K = d[i];
  }

  double digest = 0, last = 0;
  std::size_t results = 0, peak = 0, repairs = 0, dropped = 0;
  std::vector<Sampled> sampled;
  auto account = [&](std::uint64_t t, const XF& v) {
    last = v.log2();
    if (!std::isinf(last)) digest += last;
    if (truth && results % sample == 0) sampled.push_back({t, last});
    ++results;
  };
  const double t0 = bench::now_s();
  const std::uint64_t L = a.u64("ooo_delay", 0) * scale;  // mode=ooo: results for the window ending L before now
  if (mode == "ooo") {
    OooWindow<XF> w(A, span);
    std::uint64_t max_ts = 0;
    std::size_t i = 0;
    for (const Arrival& e : arr) {
      if (!w.insert(e.ts, e.sym)) ++dropped;
      max_ts = std::max(max_ts, e.ts);
      if (L == 0) {
        account(max_ts, final_sum(A, w.row(max_ts > tau ? max_ts - tau : 0)));
      } else if (e.key > L) {  // now = delivery time of this event
        const std::uint64_t t1 = e.key - L;
        account(t1, final_sum(A, w.row_range(t1 > tau ? t1 - tau : 0, t1)));
      }
      if ((++i & 0xfff) == 0) peak = std::max(peak, w.bytes());
    }
    peak = std::max(peak, w.bytes());
    repairs = w.late_repairs();
  } else if (mode == "fiba") {
    if (A.n <= 4) run_fiba<4>(A, arr, tau, truth ? sample : SIZE_MAX, sampled, results, digest, last, dropped, peak);
    else if (A.n <= 8) run_fiba<8>(A, arr, tau, truth ? sample : SIZE_MAX, sampled, results, digest, last, dropped, peak);
    else if (A.n <= 18) run_fiba<18>(A, arr, tau, truth ? sample : SIZE_MAX, sampled, results, digest, last, dropped, peak);
    else throw std::invalid_argument("fiba: at most 18 states");
  } else {  // in-order engine, fed either directly (inorder) or through a reorder buffer (kslack)
    RowStackRT<XF> eng(A);
    Ring<std::uint64_t> win;  // packed (ts << 8 | sym)
    auto feed = [&](std::uint64_t ts, int sym) {
      while (!win.empty() && (win.front() >> 8) + tau <= ts) {
        eng.pop(static_cast<int>(win.front() & 0xff));
        win.pop_front();
      }
      eng.push(sym);
      win.push_back((ts << 8) | static_cast<std::uint64_t>(sym));
      account(ts, final_sum(A, eng.row()));
    };
    if (mode == "inorder") {
      for (const Arrival& e : arr) feed(e.ts, e.sym);
      peak = eng.bytes() + win.bytes();
    } else if (mode == "kslack") {
      using Item = std::pair<std::uint64_t, std::uint64_t>;  // (ts, arrival index << 8 | sym)
      std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
      std::uint64_t idx = 0, released = 0;  // released: timestamp up to which the slots were released
      bool any = false;
      for (const Arrival& e : arr) {
        if (any && e.ts < released) {  // its slot was released already: the event is dropped
          ++dropped;
          continue;
        }
        heap.emplace(e.ts, (idx++ << 8) | static_cast<std::uint64_t>(e.sym));
        while (!heap.empty() && heap.top().first + K <= e.key) {  // nothing older is expected any more
          released = heap.top().first;
          any = true;
          feed(heap.top().first, static_cast<int>(heap.top().second & 0xff));
          heap.pop();
        }
        if ((idx & 0xfff) == 0) peak = std::max(peak, eng.bytes() + win.bytes() + heap.size() * sizeof(Item));
      }
      while (!heap.empty()) {
        feed(heap.top().first, static_cast<int>(heap.top().second & 0xff));
        heap.pop();
      }
    } else {
      throw std::invalid_argument("unknown mode " + mode);
    }
  }
  const double sec = bench::now_s() - t0;

  // accuracy against the complete stream: count of the window (t - tau, t] over all events
  double err_mean = 0, err_max = 0, frac_exact = 1, frac_1pct = 1, bits_mean = 0, bits_max = 0;
  if (truth && !sampled.empty()) {
    std::vector<Event> sorted;
    for (const Arrival& e : arr) sorted.push_back({e.ts, e.sym});
    std::stable_sort(sorted.begin(), sorted.end(), [](const Event& x, const Event& y) { return x.ts < y.ts; });
    std::vector<std::size_t> order(sampled.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return sampled[x].t < sampled[y].t; });
    RowStackRT<XF> eng(A);
    std::size_t lo = 0, hi = 0, exact = 0, within = 0;
    for (std::size_t k : order) {
      const std::uint64_t t = sampled[k].t;
      while (hi < sorted.size() && sorted[hi].ts <= t) eng.push(sorted[hi++].sym);
      while (lo < hi && sorted[lo].ts + tau <= t) eng.pop(sorted[lo++].sym);
      const double g = final_sum(A, eng.row()).log2(), r = sampled[k].log2v;
      double e = 0;  // relative error 1 - R/G (R <= G: results never contain events outside the stream)
      if (std::isinf(g)) e = std::isinf(r) ? 0 : 1;
      else e = std::isinf(r) ? 1 : std::fabs(1.0 - std::exp2(r - g));
      err_mean += e;
      err_max = std::max(err_max, e);
      // error in bits, |log2 R - log2 G| (a zero result for a non-zero truth counts as log2 G + 1 bits)
      const double b = std::isinf(g) ? (std::isinf(r) ? 0 : r + 1) : (std::isinf(r) ? g + 1 : std::fabs(r - g));
      bits_mean += b;
      bits_max = std::max(bits_max, b);
      exact += e < 1e-9;
      within += e < 0.01;
    }
    err_mean /= static_cast<double>(order.size());
    bits_mean /= static_cast<double>(order.size());
    frac_exact = static_cast<double>(exact) / static_cast<double>(order.size());
    frac_1pct = static_cast<double>(within) / static_cast<double>(order.size());
  }
  std::printf("{\"bench\":\"ooo\",\"mode\":\"%s\",\"regex\":\"%s\",\"delay\":\"%s\",\"tau\":%llu,\"late_pct\":%u,\"max_late\":%llu,\"mean\":%g,\"alpha\":%g,\"xm\":%g,\"K\":%llu,"
              "\"span\":%llu,\"events\":%zu,\"relevant\":%zu,\"late_events\":%zu,\"dropped\":%zu,\"seconds\":%.6f,\"throughput\":%.1f,\"peak_bytes\":%zu,\"late_repairs\":%zu,"
              "\"results\":%zu,\"last_log2\":%.9g,\"digest\":%.12g,\"truth\":%s,\"err_mean\":%.6g,\"err_max\":%.6g,\"frac_exact\":%.6g,\"frac_1pct\":%.6g,\"bits_mean\":%.6g,\"bits_max\":%.6g,\"samples\":%zu}\n",
              mode.c_str(), bench::json_escape(regex).c_str(), delay.c_str(), static_cast<unsigned long long>(tau / scale), late_pct, static_cast<unsigned long long>(max_late), mean, alpha, xm,
              static_cast<unsigned long long>(mode == "kslack" ? K / scale : 0), static_cast<unsigned long long>(span / scale), ev.size(), arr.size(), late, dropped, sec,
              static_cast<double>(ev.size()) / sec, peak, repairs, results, std::isinf(last) ? -1.0 : last, digest, truth ? "true" : "false", err_mean, err_max, frac_exact,
              frac_1pct, bits_mean, bits_max, sampled.size());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
