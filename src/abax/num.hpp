// Number systems for match aggregation.
//
// Counts of subsequence matches grow polynomially (finite languages) or exponentially (Kleene closure) in the
// window size, so the choice of the number representation is part of the algorithm:
//   * u64 / u128   : wrap-around rings Z/2^k.  Exact whenever the true answer is < 2^k, even if intermediate
//                    values wrap (the map Z -> Z/2^k is a ring homomorphism).  Supports subtraction.
//   * BigInt       : exact, unbounded (GMP).
//   * double       : fast, relative error ~1e-16 per operation, overflows at 1.8e308.
//   * XF           : "extended float": double mantissa + 64-bit exponent.  Never overflows in practice
//                    (range 2^(+-9e18)); relative error ~1e-16 per operation.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef ABAX_WITH_GMP
#include <gmpxx.h>
#endif

namespace abax {

using u64 = std::uint64_t;
using u128 = unsigned __int128;

// ------------------------------------------------------------------------------------------------ XF
struct XF {
  double m = 0.0;        // 0, or |m| in [1,2)
  std::int64_t e = 0;    // value = m * 2^e

  XF() = default;
  XF(double v) { *this = normalized(v, 0); }  // NOLINT (implicit on purpose)

  static inline XF normalized(double m, std::int64_t e) {
    XF r;
    if (m == 0.0) return r;
    std::uint64_t bits;
    std::memcpy(&bits, &m, 8);
    const int ex = static_cast<int>((bits >> 52) & 0x7ff) - 1023;
    bits = (bits & ~(0x7ffULL << 52)) | (1023ULL << 52);
    std::memcpy(&r.m, &bits, 8);
    r.e = e + ex;
    return r;
  }

  static inline double pow2neg(std::int64_t d) {  // 2^-d for 0 <= d < 64, exact
    std::uint64_t bits = static_cast<std::uint64_t>(1023 - d) << 52;
    double r;
    std::memcpy(&r, &bits, 8);
    return r;
  }

  friend inline XF operator+(const XF& a, const XF& b) {
    if (a.m == 0.0) return b;
    if (b.m == 0.0) return a;
    const std::int64_t d = a.e - b.e;
    if (d >= 0) {
      if (d >= 64) return a;
      return normalized(a.m + b.m * pow2neg(d), a.e);
    }
    if (d <= -64) return b;
    return normalized(b.m + a.m * pow2neg(-d), b.e);
  }
  friend inline XF operator-(const XF& a, const XF& b) {
    XF nb = b;
    nb.m = -nb.m;
    return a + nb;
  }
  friend inline XF operator*(const XF& a, const XF& b) {
    if (a.m == 0.0 || b.m == 0.0) return XF();
    return normalized(a.m * b.m, a.e + b.e);
  }
  XF& operator+=(const XF& o) { return *this = *this + o; }
  XF& operator-=(const XF& o) { return *this = *this - o; }
  XF& operator*=(const XF& o) { return *this = *this * o; }
  friend bool operator==(const XF& a, const XF& b) { return a.m == b.m && a.e == b.e; }

  double log2() const { return m == 0.0 ? -INFINITY : static_cast<double>(e) + std::log2(std::fabs(m)); }
  double to_double() const { return std::ldexp(m, e > 4000 ? 4000 : (e < -4000 ? -4000 : static_cast<int>(e))); }
};

// ------------------------------------------------------------------------------------------------ traits
template <class T>
struct NumTraits;

template <>
struct NumTraits<double> {
  static constexpr const char* name = "double";
  static constexpr bool exact = false;
  static constexpr bool ring = true;  // has subtraction (inexact)
  static double log2(double v) { return v > 0 ? std::log2(v) : -INFINITY; }
  static double half(double v) { return v * 0.5; }
  static std::string str(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.15e", v);
    return b;
  }
};

template <>
struct NumTraits<XF> {
  static constexpr const char* name = "xfloat";
  static constexpr bool exact = false;
  static constexpr bool ring = true;
  static double log2(const XF& v) { return v.log2(); }
  static XF half(XF v) {
    if (v.m != 0.0) v.e -= 1;
    return v;
  }
  static std::string str(const XF& v) {  // decimal scientific notation with arbitrary exponent
    if (v.m == 0.0) return "0";
    const long double l10 = (static_cast<long double>(v.e) + std::log2(std::fabs(static_cast<long double>(v.m)))) * 0.30102999566398119521L;
    const long double fl = std::floor(l10);
    char b[80];
    std::snprintf(b, sizeof b, "%s%.12Lfe+%lld", v.m < 0 ? "-" : "", std::pow(10.0L, l10 - fl), static_cast<long long>(fl));
    return b;
  }
};

template <>
struct NumTraits<u64> {
  static constexpr const char* name = "u64";
  static constexpr bool exact = true;  // modulo 2^64
  static constexpr bool ring = true;
  static double log2(u64 v) { return v ? std::log2(static_cast<double>(v)) : -INFINITY; }
  static u64 half(u64 v) { return v >> 1; }  // not a ring operation; engines never call it for Z/2^k
  static std::string str(u64 v) { return std::to_string(v); }
};

template <>
struct NumTraits<u128> {
  static constexpr const char* name = "u128";
  static constexpr bool exact = true;  // modulo 2^128
  static constexpr bool ring = true;
  static double to_double(u128 v) { return static_cast<double>(static_cast<u64>(v >> 64)) * 18446744073709551616.0 + static_cast<double>(static_cast<u64>(v)); }
  static double log2(u128 v) { return v ? std::log2(to_double(v)) : -INFINITY; }
  static u128 half(u128 v) { return v >> 1; }  // see u64
  static std::string str(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v) {
      s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(v % 10)));
      v /= 10;
    }
    return s;
  }
};

#ifdef ABAX_WITH_GMP
using BigInt = mpz_class;
template <>
struct NumTraits<BigInt> {
  static constexpr const char* name = "bigint";
  static constexpr bool exact = true;
  static constexpr bool ring = true;
  static double log2(const BigInt& v) {
    if (v == 0) return -INFINITY;
    long ex;
    const double d = mpz_get_d_2exp(&ex, v.get_mpz_t());
    return static_cast<double>(ex) + std::log2(std::fabs(d));
  }
  static BigInt half(const BigInt& v) {  // exact division by two (caller guarantees evenness)
    BigInt r;
    mpz_divexact_ui(r.get_mpz_t(), v.get_mpz_t(), 2);
    return r;
  }
  static std::string str(const BigInt& v) { return v.get_str(); }
};
#endif

// heap bytes owned by a number beyond sizeof (non-zero only for arbitrary-precision integers)
template <class T>
inline std::size_t num_heap_bytes(const T&) { return 0; }
#ifdef ABAX_WITH_GMP
inline std::size_t num_heap_bytes(const BigInt& v) { return mpz_size(v.get_mpz_t()) * sizeof(mp_limb_t); }
#endif
template <class T>
inline std::size_t heap_bytes(const std::vector<T>& v) {
  std::size_t b = 0;
  for (const auto& x : v) b += num_heap_bytes(x);
  return b;
}

template <class T>
inline double num_log2(const T& v) { return NumTraits<T>::log2(v); }
template <class T>
inline std::string num_str(const T& v) { return NumTraits<T>::str(v); }

}  // namespace abax
