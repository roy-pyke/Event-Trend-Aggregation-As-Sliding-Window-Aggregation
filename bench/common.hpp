// Shared helpers for the benchmark drivers: key=value arguments, timing, stream specification, JSON output.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "abax/automaton.hpp"
#include "abax/stream.hpp"

namespace bench {

struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const auto eq = a.find('=');
      if (eq == std::string::npos) throw std::invalid_argument("expected key=value, got " + a);
      kv[a.substr(0, eq)] = a.substr(eq + 1);
    }
  }
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  std::uint64_t u64(const std::string& k, std::uint64_t d) const { return has(k) ? std::strtoull(kv.at(k).c_str(), nullptr, 10) : d; }
  double f64(const std::string& k, double d) const { return has(k) ? std::strtod(kv.at(k).c_str(), nullptr) : d; }
};

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline std::uint64_t now_ns() { return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

inline std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) out.push_back(item);
  return out;
}

// stream=PATH  or  stream=synthetic:N:ALPHABET:ZIPF_S:SEED
inline std::vector<abax::RawEvent> get_stream(const Args& a) {
  const std::string spec = a.str("stream");
  const std::size_t limit = static_cast<std::size_t>(a.u64("limit", SIZE_MAX));
  if (spec.rfind("synthetic:", 0) == 0) {
    const auto p = split(spec, ':');
    if (p.size() != 5) throw std::invalid_argument("synthetic:N:ALPHABET:ZIPF:SEED");
    return abax::synthetic_stream(std::min<std::size_t>(limit, std::strtoull(p[1].c_str(), nullptr, 10)), p[2], std::strtod(p[3].c_str(), nullptr), std::strtoull(p[4].c_str(), nullptr, 10));
  }
  return abax::load_stream(spec, limit);
}

inline std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

struct Latency {
  std::vector<std::uint32_t> ns;
  void add(std::uint64_t v) { ns.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(v, UINT32_MAX))); }
  std::string json() {
    if (ns.empty()) return "null";
    std::sort(ns.begin(), ns.end());
    auto q = [&](double p) { return ns[std::min(ns.size() - 1, static_cast<std::size_t>(p * static_cast<double>(ns.size())))]; };
    double mean = 0;
    for (auto v : ns) mean += v;
    mean /= static_cast<double>(ns.size());
    char b[256];
    std::snprintf(b, sizeof b, "{\"mean\":%.1f,\"p50\":%u,\"p99\":%u,\"p999\":%u,\"p9999\":%u,\"max\":%u}", mean, q(0.5), q(0.99), q(0.999), q(0.9999), ns.back());
    return b;
  }
};

}  // namespace bench
