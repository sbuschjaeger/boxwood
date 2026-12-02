#pragma once

// The logistic and softmax losses of the CPU fit for a batch of observations, without the math library: exp and
// log as plain float64 operations (a range reduction, a polynomial, the exponent set by bits), so every CPU and
// every operating system computes the same bits, and the loops vectorize. losses_impl.hpp holds the code;
// losses_generic.cpp compiles it for every CPU, losses_avx2.cpp with AVX2, and the dispatch picks one at run time.
// Both give the same bits: the operations are the same IEEE operations, in the same order, without fused
// multiply-adds. Like the SIMD kernels, the files see only raw pointers (see kernels/kernels.hpp).

#include <cstddef>
#include <cstdint>

namespace boxwood {
namespace losses {

/// The logistic loss of n observations with margins f (n values) and targets y (n values): loss = softplus(f) - y f,
/// g = sigmoid(f) - y, h = sigmoid(f) (1 - sigmoid(f)). Each value is within a few ulp of the formula in exact
/// arithmetic.
void logistic(const double* f, const double* y, size_t n, double* loss, double* g, double* h);

/// The softmax loss of n observations with K outputs each (margins f and targets y: n x K, row-major):
/// loss = logsumexp(f) - sum_k y_k f_k, g_k = p_k - y_k, h_k = p_k (1 - p_k) with p = softmax(f). `scratch` holds
/// n * K + n values.
void softmax(const double* f, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g, double* h,
             double* scratch);

namespace generic {
void logistic(const double* f, const double* y, size_t n, double* loss, double* g, double* h);
void softmax(const double* f, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g, double* h,
             double* scratch);
}  // namespace generic

namespace avx2 {
void logistic(const double* f, const double* y, size_t n, double* loss, double* g, double* h);
void softmax(const double* f, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g, double* h,
             double* scratch);
}  // namespace avx2

}  // namespace losses
}  // namespace boxwood
