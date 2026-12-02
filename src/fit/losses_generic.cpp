// The batch losses for every CPU (see losses.hpp), and the dispatch to the AVX2 build where the CPU has AVX2.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fit/losses.hpp"
#include "kernels/backend.hpp"

namespace boxwood {
namespace losses {

namespace generic {
#include "fit/losses_impl.hpp"
}  // namespace generic

namespace {

/// Whether the AVX2 build exists in this binary and the CPU runs it (the avx2 backend's CPU check).
bool use_avx2() {
#if defined(BOXWOOD_SIMD_x86)
  static const bool avx2 = find_backend("avx2") != nullptr;
  return avx2;
#else
  return false;
#endif
}

}  // namespace

void logistic(const double* f, const double* y, size_t n, double* loss, double* g, double* h) {
#if defined(BOXWOOD_SIMD_x86)
  if (use_avx2()) return avx2::logistic(f, y, n, loss, g, h);
#endif
  generic::logistic(f, y, n, loss, g, h);
}

void softmax(const double* f, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g, double* h,
             double* scratch) {
#if defined(BOXWOOD_SIMD_x86)
  if (use_avx2()) return avx2::softmax(f, y, n, n_outputs, loss, g, h, scratch);
#endif
  generic::softmax(f, y, n, n_outputs, loss, g, h, scratch);
}

}  // namespace losses
}  // namespace boxwood
