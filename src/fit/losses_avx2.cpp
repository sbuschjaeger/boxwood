// The batch losses compiled with AVX2 (see losses.hpp); the same operations as losses_generic.cpp, so the same bits.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fit/losses.hpp"

namespace boxwood {
namespace losses {
namespace avx2 {
#include "fit/losses_impl.hpp"
}  // namespace avx2
}  // namespace losses
}  // namespace boxwood
