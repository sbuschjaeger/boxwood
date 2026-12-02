#pragma once

// The CUDA backend as the rest of the library sees it: plain C++, no CUDA
// headers. cuda.cu implements it when boxwood is built with BOXWOOD_CUDA=ON;
// otherwise stub.cpp does, and available() is false.
//
// The host hashes the categorical values (the strings stay there); the device
// encodes the features with the integer and float operations of the CPU encoder,
// so the codes are those of every CPU backend, and evaluates the trees. Prediction is bit-exact with the CPU backends:
// each margin is the bias plus the leaf values in tree order (int8: plus unit * the exact integer sum of each block of
// trees), rounded the same way. A fit computes the same quantities as on the CPU, but sums over the observations in
// another order and with CUDA's exp and log, so its results differ in the last bits; the order is fixed (it depends
// only on the number of observations), so a fit gives the same bits on every run.

#include <cstddef>
#include <cstdint>
#include <memory>

#include "boxwood/ensemble.hpp"

namespace boxwood {

struct OteView;

namespace cuda {

/// Whether boxwood was built with the CUDA backend and this machine has a CUDA device.
bool available();

/// The numeric encoder and the trees of an ensemble on the device: the border
/// search trees, every split's feature, kind and arg, the depths and the leaf
/// tables. Made once per KernelTables.
class DeviceModel;

/// Uploads the trees of `view`.
std::shared_ptr<const DeviceModel> upload_model(const OteView& view);

/// A pinned host buffer of at least `count` values for the category hashes of a
/// chunk of observations, owned by the calling thread and valid until its next
/// call.
int32_t* host_hashes(size_t count);

/// The input of a chunk of n observations: the numeric rows (n x n_numeric
/// float32, row-major) in host or device memory, and the signed 32-bit hashes of
/// the categorical values (n x n_categorical, row-major, host memory; null
/// without categorical features). The device encodes both.
struct Chunk {
  const float* rows = nullptr;
  bool rows_on_device = false;
  const int32_t* categorical_hashes = nullptr;
  size_t n = 0;
};

/// margins (n x K, row-major) = bias + the leaf values of every tree.
void accumulate(const DeviceModel& model, const Chunk& chunk, const double* bias, double* margins);

/// The leaf index of every observation in every tree, n x n_trees, row-major.
void leaf_index(const DeviceModel& model, const Chunk& chunk, uint8_t* out);

/// The observations of a fit on the device and the passes over them that the
/// optimizers need. All values are float64 in fit units, laid out as in
/// FitData: the parameters theta are the leaf values of all trees (leaf_begin
/// order), then the K bias values. Block b < T is tree b, block T the bias.
class DeviceFit {
 public:
  /// Uploads the observations: `leaf` (n x T, row-major), `y` (n x K) and
  /// `weight` (n) of the training set, and the same of the holdout (n_hold = 0:
  /// none).
  DeviceFit(Task task, uint32_t n_outputs, uint32_t n_trees, const uint32_t* leaf_begin, size_t n, const uint8_t* leaf,
            const double* y, const double* weight, size_t n_hold, const uint8_t* hold_leaf, const double* hold_y,
            const double* hold_weight);
  ~DeviceFit();
  DeviceFit(const DeviceFit&) = delete;
  DeviceFit& operator=(const DeviceFit&) = delete;

  /// Starts TreeNewton at theta with the anchor (total values), lambda, whether
  /// the loss needs a line search, the training weight sum and the penalty at
  /// theta; returns the mean weighted loss at theta.
  double newton_start(const double* theta, const double* anchor, double lambda, bool line_search, double weight_sum,
                      double penalty);

  /// One TreeNewton sweep over the trees and the bias, as tree_newton in
  /// optimize.cpp, on the device: every block's sums, Newton step, line search
  /// and update. Writes theta and returns the objective after the sweep.
  double newton_sweep(double* theta);

  /// One pass at theta: returns the weighted loss sum and writes the raw sums
  /// of weight * g and weight * h of every parameter (total + K values). Sets
  /// the margins and derivatives to those of theta.
  double pass(const double* theta, double* grad, double* curv);

  /// The holdout's weighted loss sum at theta.
  double holdout_loss_sum(const double* theta);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cuda
}  // namespace boxwood
