// Cost of drawing uniformly random matches from a window (forward pass + backward sampling).
//   bench_sample regex=A(B|C)*D stream=synthetic:N:ALPHABET:ZIPF:SEED window=100000 samples=20
#include <cstdio>
#include <random>
#include <vector>

#include "abax/sample.hpp"
#include "common.hpp"

using namespace abax;

int main(int argc, char** argv) try {
  const bench::Args a(argc, argv);
  const Automaton A = compile(a.str("regex"));
  const auto ev = map_stream(bench::get_stream(a), A);
  const std::size_t window = static_cast<std::size_t>(a.u64("window", 100000)), samples = static_cast<std::size_t>(a.u64("samples", 20));
  std::vector<std::uint8_t> syms;
  for (const Event& e : ev) {
    if (e.sym >= 0) syms.push_back(static_cast<std::uint8_t>(e.sym));
    if (syms.size() == window) break;
  }
  std::mt19937_64 rng(1);
  std::size_t total_len = 0;
  const double t0 = bench::now_s();
  for (std::size_t s = 0; s < samples; ++s) total_len += sample_match(A, syms.data(), syms.size(), rng).size();
  const double sec = (bench::now_s() - t0) / static_cast<double>(samples);
  std::printf("{\"bench\":\"sample\",\"regex\":\"%s\",\"window\":%zu,\"seconds_per_sample\":%.6f,\"mean_match_length\":%.1f}\n", bench::json_escape(a.str("regex")).c_str(), syms.size(), sec,
              static_cast<double>(total_len) / static_cast<double>(samples));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
