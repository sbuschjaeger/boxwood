// The code of the batch losses (see losses.hpp), included by losses_generic.cpp and losses_avx2.cpp inside their
// namespace. Everything here has internal linkage, so the AVX2 file defines no function another file could pick up
// (see kernels/kernels.hpp). Values are selected, never branched on, so the loops vectorize (the files are compiled
// with -fno-trapping-math, which only allows that; it changes no result).

namespace {

inline double from_bits(uint64_t u) {
  double d;
  std::memcpy(&d, &u, sizeof d);
  return d;
}

inline uint64_t to_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, sizeof u);
  return u;
}

/// exp(x) for x <= 0, within 2 ulp; below -708 the result is exp(-708) (about 3e-308: these results are only ever
/// added to 1 or divided by a sum >= 1). x = k ln2 + r with |r| <= ln2 / 2 (ln2 in two parts, so r is exact to
/// float64), exp(r) by its Taylor polynomial to r^13 (the rest is below 2^-60 relative), times 2^k set by bits.
inline double exp_nonpositive(double x) {
  const double shift = 6755399441055744.0;  // 1.5 * 2^52: x / ln2 + shift has k in its low bits
  const double xc = x < -708.0 ? -708.0 : x;
  const double t = xc * 1.4426950408889634 + shift;
  const double kd = t - shift;
  const double r = (xc - kd * 6.93147180369123816490e-01) - kd * 1.90821492927058770002e-10;
  double p = 1.0 / 6227020800.0;
  p = p * r + 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  const uint64_t k = to_bits(t) - to_bits(shift);  // k as a 64-bit integer (two's complement)
  return p * from_bits((k + 1023) << 52);
}

/// log(x) for x >= 1, within 4 ulp. x = 2^e m with m in [sqrt(1/2), sqrt(2)), log m = 2 atanh(s) with
/// s = (m - 1) / (m + 1), |s| <= 0.1716, by its series to s^23 (the rest is below 2^-60).
inline double log_ge1(double x) {
  const uint64_t u = to_bits(x);
  // The exponent as a double without an integer conversion (which AVX2 lacks): 2^52 + e - 2^52.
  const double e = from_bits((u >> 52) | 0x4330000000000000ULL) - 4503599627370496.0 - 1023.0;
  const double m0 = from_bits((u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
  const bool big = m0 > 1.4142135623730951;
  const double half = m0 * 0.5, e1 = e + 1.0;
  const double m = big ? half : m0;
  const double kd = big ? e1 : e;
  const double s = (m - 1.0) / (m + 1.0), z = s * s;
  double p = 1.0 / 23.0;
  p = p * z + 1.0 / 21.0;
  p = p * z + 1.0 / 19.0;
  p = p * z + 1.0 / 17.0;
  p = p * z + 1.0 / 15.0;
  p = p * z + 1.0 / 13.0;
  p = p * z + 1.0 / 11.0;
  p = p * z + 1.0 / 9.0;
  p = p * z + 1.0 / 7.0;
  p = p * z + 1.0 / 5.0;
  p = p * z + 1.0 / 3.0;
  p = p * z + 1.0;
  return (kd * 6.93147180369123816490e-01 + 2.0 * s * p) + kd * 1.90821492927058770002e-10;
}

/// log(1 + e) for e in [0, 1], within 4 ulp: 2 atanh(s) with s = e / (2 + e) exactly (no rounding of 1 + e),
/// s <= 1/3, by its series to s^35 (the rest is below 2^-60).
inline double log1p_unit(double e) {
  const double s = e / (2.0 + e), z = s * s;
  double p = 1.0 / 35.0;
  p = p * z + 1.0 / 33.0;
  p = p * z + 1.0 / 31.0;
  p = p * z + 1.0 / 29.0;
  p = p * z + 1.0 / 27.0;
  p = p * z + 1.0 / 25.0;
  p = p * z + 1.0 / 23.0;
  p = p * z + 1.0 / 21.0;
  p = p * z + 1.0 / 19.0;
  p = p * z + 1.0 / 17.0;
  p = p * z + 1.0 / 15.0;
  p = p * z + 1.0 / 13.0;
  p = p * z + 1.0 / 11.0;
  p = p * z + 1.0 / 9.0;
  p = p * z + 1.0 / 7.0;
  p = p * z + 1.0 / 5.0;
  p = p * z + 1.0 / 3.0;
  p = p * z + 1.0;
  return 2.0 * s * p;
}

}  // namespace

void logistic(const double* f, const double* y, size_t n, double* loss, double* g, double* h) {
  for (size_t i = 0; i < n; ++i) {
    // With e = exp(-|f|): softplus(f) = max(f, 0) + log1p(e), sigmoid(f) = 1 / (1 + e) for f >= 0, e / (1 + e)
    // otherwise; neither overflows.
    const double fi = f[i];
    const double a = fi < 0.0 ? -fi : fi;
    const double e = exp_nonpositive(-a);
    const double sp = (fi > 0.0 ? fi : 0.0) + log1p_unit(e);
    const double p = (fi >= 0.0 ? 1.0 : e) / (1.0 + e);
    loss[i] = sp - y[i] * fi;
    g[i] = p - y[i];
    h[i] = p * (1.0 - p);
  }
}

void softmax(const double* f, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g, double* h,
             double* scratch) {
  const uint32_t K = n_outputs;
  double* e = scratch;            // n x K: exp(f_k - max)
  double* sum = scratch + n * K;  // n: their sums
  // e_k = exp(f_k - max) <= 1 (one pass over all n * K values, which vectorizes); then p_k = e_k / sum, so each
  // output needs one exp (not a second one for p_k = exp(f_k - logsumexp)).
  for (size_t i = 0; i < n; ++i) {
    double mx = f[i * K];
    for (uint32_t k = 1; k < K; ++k) mx = f[i * K + k] > mx ? f[i * K + k] : mx;
    for (uint32_t k = 0; k < K; ++k) e[i * K + k] = f[i * K + k] - mx;
  }
  for (size_t j = 0; j < n * K; ++j) e[j] = exp_nonpositive(e[j]);
  for (size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (uint32_t k = 0; k < K; ++k) s += e[i * K + k];
    sum[i] = s;
  }
  for (size_t i = 0; i < n; ++i) loss[i] = log_ge1(sum[i]);  // log of the sum (>= 1), the max added below
  for (size_t i = 0; i < n; ++i) {
    double mx = f[i * K];
    for (uint32_t k = 1; k < K; ++k) mx = f[i * K + k] > mx ? f[i * K + k] : mx;
    double l = mx + loss[i];  // logsumexp
    for (uint32_t k = 0; k < K; ++k) {
      l -= y[i * K + k] * f[i * K + k];
      const double p = e[i * K + k] / sum[i];
      g[i * K + k] = p - y[i * K + k];
      h[i * K + k] = p * (1.0 - p);
    }
    loss[i] = l;
  }
}
