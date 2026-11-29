// Event streams: loading (SuSe text format "TYPE TIMESTAMP TYPE TIMESTAMP ...") and synthetic generation.
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "automaton.hpp"
#include "kernel.hpp"

namespace abax {

struct RawEvent {
  char type;
  std::uint64_t ts;
};

inline std::vector<RawEvent> load_stream(const std::string& path, std::size_t limit = SIZE_MAX) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<RawEvent> out;
  RawEvent e;
  while (out.size() < limit && in >> e.type >> e.ts) out.push_back(e);
  return out;
}

// Symbols drawn i.i.d. from `alphabet` with Zipf(s) weights (s = 0: uniform); timestamps 1, 2, 3, ...
inline std::vector<RawEvent> synthetic_stream(std::size_t n, const std::string& alphabet, double zipf_s, std::uint64_t seed) {
  std::vector<double> w(alphabet.size());
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = 1.0 / std::pow(static_cast<double>(i + 1), zipf_s);
  std::mt19937_64 rng(seed);
  std::discrete_distribution<int> dist(w.begin(), w.end());
  std::vector<RawEvent> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = {alphabet[static_cast<std::size_t>(dist(rng))], i + 1};
  return out;
}

// Pre-mapped event: symbol id of the query automaton (-1 = irrelevant for the query).
struct Event {
  std::uint64_t ts;
  std::int16_t sym;
};

inline std::vector<Event> map_stream(const std::vector<RawEvent>& raw, const Automaton& A) {
  std::vector<Event> out(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) out[i] = {raw[i].ts, static_cast<std::int16_t>(A.sym(raw[i].type))};
  return out;
}

// FIFO of buffered window entries (see SegBuffer in kernel.hpp).
template <class T>
using Ring = SegBuffer<T, 10>;

}  // namespace abax
