// Partitioned streams (PARTITION BY key): one engine per key, span semantics per key, global total.
//
//   bench_keyed regex=A(B|G)*A stream=data/nasdaq_keyed.stream tau=60 engine=rowstackrt num=xfloat [repeat=R]
//
// Stream lines: TYPE TIMESTAMP KEY.  Reports the sum over all keys of the number of matches whose span is at most tau.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "abax/baselines.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "common.hpp"

using namespace abax;

struct KeyedEvent {
  std::uint64_t ts;
  std::uint32_t key;
  std::int16_t sym;
};

template <class Engine, class Num>
struct KeyState {
  Engine eng;
  SpanQuery<Engine, Num> q;
  template <class... A>
  KeyState(const Automaton& aut, std::uint64_t tau, A... a) : eng(aut, a...), q(aut, eng, tau) {}
};

struct Result {
  double seconds = 0;
  std::size_t keys = 0, bytes = 0, relevant = 0;
  std::string total;
  double total_log2 = 0;
};

template <class Engine, class Num, class... A>
static Result run(const Automaton& aut, const std::vector<KeyedEvent>& ev, std::uint64_t tau, int repeat, A... args) {
  Result best;
  for (int rep = 0; rep < repeat; ++rep) {
    Result r;
    std::unordered_map<std::uint32_t, std::unique_ptr<KeyState<Engine, Num>>> states;
    const double t0 = bench::now_s();
    for (const KeyedEvent& e : ev) {
      if (e.sym < 0) continue;
      auto& slot = states[e.key];
      if (!slot) slot = std::make_unique<KeyState<Engine, Num>>(aut, tau, args...);
      slot->q.on_event(e.ts, e.sym);
      ++r.relevant;
    }
    Num total(0);
    for (auto& [k, s] : states) {
      total += s->q.total();
      r.bytes += s->eng.bytes() + s->q.bytes() + sizeof(KeyState<Engine, Num>);
    }
    r.seconds = bench::now_s() - t0;
    r.keys = states.size();
    r.total = num_str(total);
    if (r.total.size() > 60) r.total = r.total.substr(0, 20) + "...(" + std::to_string(r.total.size()) + " digits)";
    r.total_log2 = num_log2(total);
    if (rep == 0 || r.seconds < best.seconds) best = r;
  }
  return best;
}

template <class Num>
static bool dispatch(const std::string& engine, const Automaton& aut, const std::vector<KeyedEvent>& ev, std::uint64_t tau, int repeat, Result& out) {
  if (engine == "rowstackrt") out = run<RowStackRT<Num>, Num>(aut, ev, tau, repeat, static_cast<std::size_t>(0));
  else if (engine == "rowstack") out = run<RowStack<Num>, Num>(aut, ev, tau, repeat, static_cast<std::size_t>(0));
  else if (engine == "inverse") {
    const bool can_halve = !(std::string(NumTraits<Num>::name) == "u64" || std::string(NumTraits<Num>::name) == "u128");
    if (!Inverse<Num>::applicable(aut, can_halve)) return false;
    out = run<Inverse<Num>, Num>(aut, ev, tau, repeat);
  } else if (engine == "perstart") out = run<PerStart<Num>, Num>(aut, ev, tau, repeat);
  else if (engine == "perevent") out = run<PerEvent<Num>, Num>(aut, ev, tau, repeat);
  else if (engine == "recompute") out = run<Recompute<Num>, Num>(aut, ev, tau, repeat);
  else if (engine == "generic") out = run<GenericTwoStacks<Num>, Num>(aut, ev, tau, repeat);
  else throw std::invalid_argument("unknown engine " + engine);
  return true;
}

int main(int argc, char** argv) try {
  const bench::Args a(argc, argv);
  const std::string regex = a.str("regex"), engine = a.str("engine", "rowstackrt"), num = a.str("num", "xfloat");
  const std::uint64_t tau = a.u64("tau", 60);
  const int repeat = static_cast<int>(a.u64("repeat", 1));
  const Automaton aut = compile(regex);
  std::vector<KeyedEvent> ev;
  {
    std::ifstream in(a.str("stream"));
    if (!in) throw std::runtime_error("cannot open stream");
    char type;
    std::uint64_t ts;
    std::uint32_t key;
    while (in >> type >> ts >> key) ev.push_back({ts, key, static_cast<std::int16_t>(aut.sym(type))});
  }
  Result r;
  bool ok;
  if (num == "bigint") ok = dispatch<BigInt>(engine, aut, ev, tau, repeat, r);
  else if (num == "xfloat") ok = dispatch<XF>(engine, aut, ev, tau, repeat, r);
  else if (num == "double") ok = dispatch<double>(engine, aut, ev, tau, repeat, r);
  else if (num == "u128") ok = dispatch<u128>(engine, aut, ev, tau, repeat, r);
  else throw std::invalid_argument("unknown num " + num);
  std::printf("{\"bench\":\"keyed\",\"engine\":\"%s\",\"num\":\"%s\",\"regex\":\"%s\",\"tau\":%llu,\"applicable\":%s", engine.c_str(), num.c_str(), bench::json_escape(regex).c_str(),
              static_cast<unsigned long long>(tau), ok ? "true" : "false");
  if (ok)
    std::printf(",\"events\":%zu,\"relevant\":%zu,\"keys\":%zu,\"seconds\":%.6f,\"throughput\":%.1f,\"peak_bytes\":%zu,\"total\":\"%s\",\"total_log2\":%.12g", ev.size(), r.relevant, r.keys,
                r.seconds, static_cast<double>(ev.size()) / r.seconds, r.bytes, r.total.c_str(), std::isinf(r.total_log2) ? -1.0 : r.total_log2);
  std::printf("}\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
