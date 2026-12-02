#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "kernels/kernels.hpp"

namespace boxwood {

/// One prediction backend: the run-time CPU check and the two passes over a block of
/// observations, encode (input values -> codes) and the tree kernels (codes -> leaves).
/// Each backend is one .cpp file compiled with its own flags; the codes of a
/// block are feature-major (see OteView).
struct Backend {
  const char* name;
  bool (*available)();  // CPU check at run time
  size_t group_size;    // observations per vector group of the kernels (1 = scalar)
  void (*encode)(const OteView&, const float* rows, const int32_t* cat_hashes, size_t n_obs, const BlockScratch&,
                 uint8_t* codes);
  void (*accumulate)(const OteView&, const uint8_t* codes, size_t n_obs, const BlockScratch&, double* margins);
  void (*leaf_index)(const OteView&, const uint8_t* codes, size_t n_obs, const BlockScratch&, uint8_t* out);
  /// The CUDA backend: the host encodes with the encoder of best_backend(),
  /// the device evaluates the trees (see cuda/device.hpp); accumulate and
  /// leaf_index are null.
  bool device = false;
};

/// The first available CPU backend of the table (fastest first), cached after
/// the first call: `scalar` is always available. The CUDA backend comes after
/// it, so it is never the default.
const Backend& best_backend();

/// The backend named `name`, or nullptr if the name is unknown or the backend
/// is not available on this CPU.
const Backend* find_backend(std::string_view name);

}  // namespace boxwood
