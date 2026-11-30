#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#include "boxwood/ensemble.hpp"

namespace boxwood {

struct FitData;  // defined in src/fit/optimize.hpp

/// Tree-Newton: one step is one sweep over the trees and then the bias; each takes the Newton step with the exact
/// diagonal curvature (each observation is in exactly one leaf of a tree). For logistic and softmax a tree's step is
/// halved while the objective increases.
struct TreeNewton {};

/// Gradient descent with backtracking: each fit starts with the step size `learning_rate`, halves it while the
/// objective increases and tries twice the step after an accepted one.
struct GradientDescent {
  double learning_rate = 1.0;
};

/// Adam (beta1 = 0.9, beta2 = 0.999, eps = 1e-8) with bias correction. `t`, `m` and `v` are its state: a later fit
/// or update with this struct continues from it; empty moments, or moments of another length, start afresh.
struct Adam {
  double learning_rate = 0.01;
  int64_t t = 0;
  std::vector<double> m;
  std::vector<double> v;
};

/// One of the three optimizers.
using Optimizer = std::variant<TreeNewton, GradientDescent, Adam>;

/// When a fit stops: after `max_iter` steps, or when the relative drop of the objective is at most `tol`, or with
/// `use_holdout` after `patience` steps without a lower holdout loss (then the best step by holdout loss is kept).
struct StopRule {
  int max_iter = 200;
  double tol = 1e-3;
  bool use_holdout = false;
  int patience = 10;
};

/// What one fit or update did. The objectives and losses are in the units of the fit (regression: y / sigma); the
/// holdout losses are mean weighted losses without the penalty, NaN without a holdout.
struct FitResult {
  double objective_start = std::numeric_limits<double>::quiet_NaN();  // J at the start
  double objective = std::numeric_limits<double>::quiet_NaN();        // J at the result
  double holdout_loss_start = std::numeric_limits<double>::quiet_NaN();
  double holdout_loss = std::numeric_limits<double>::quiet_NaN();
  double sigma = 1.0;  // the scale used
  int iterations = 0;
  bool converged = false;
};

/// The budget of a prune: at most this many split evaluations per observation (the sum of the tree depths), or at
/// most this many bytes of to_bytes(). Exactly one is given.
struct Budget {
  std::optional<uint64_t> splits;
  std::optional<uint64_t> bytes;
};

/// An ensemble whose leaf values can be refit to data. Refinement keeps the splits, borders and CTR tables: `fit`
/// and `update` change the leaf values and the bias, `prune` cuts trees to their first levels.
///
/// Each call works for one sigma and one lambda on one batch of observations: all of the data, a mini-batch or a
/// window of a stream. Choosing lambda, comparing runs on a holdout and keeping the best is the caller's part.
///
/// The objective is J = mean weighted loss + (lambda / 2) * ||w - a||^2 over the leaf values w, with the anchor a
/// (the leaf values before the call, or those of another ensemble) and the bias unpenalized. It is computed in
/// float64 with the targets, leaves and bias divided by sigma; the result is stored as the ensemble's leaf type.
/// The features of a batch are read once per call, to compute the leaf index of every observation in every tree
/// (n x n_trees bytes), so a batch may point into memory-mapped files.
class RefinableEnsemble : public ObliviousTreeEnsemble {
 public:
  /// Wraps `model`; refinement then changes this copy.
  explicit RefinableEnsemble(ObliviousTreeEnsemble model);

  /// Minimizes J on `data` with `optimizer` from the current leaves until `stop` ends it, and stores the result.
  /// With observations in `holdout`, the result reports the holdout loss before and after, and `stop.use_holdout`
  /// keeps the step with the lowest one. `sigma` (regression only) is the scale of the targets: without one, the
  /// weighted standard deviation of y, 1 for classification; the scale used is kept for `update`. `anchor` is an
  /// ensemble with the same trees whose leaves are the anchor (null: this one's leaves before the call).
  /// Throws Error if y is not n * K values, weight is not n values, a weight is negative or their sum is 0, lambda
  /// < 0, a learning rate is not positive, `stop.use_holdout` has no holdout observations, sigma is not positive or
  /// is given for classification, the anchor's trees differ, or a feature shape is wrong (as in predict_margin).
  FitResult fit(const Batch& data, const Batch& holdout, Optimizer& optimizer, double lambda,
                const StopRule& stop = {}, std::optional<double> sigma = std::nullopt,
                const ObliviousTreeEnsemble* anchor = nullptr);

  /// Exactly `steps` steps of `optimizer` on J over `data`, anchored at the leaves before the call: the call for
  /// data that arrives over time or is too large for one fit, one call per batch. Adam continues from its state.
  /// Without a sigma, the one of the last fit, prune or update; if there was none, 1. It is never computed from the
  /// batch: a small first batch would fix a noisy scale for all later ones.
  /// Throws Error as `fit`, and if steps < 1.
  FitResult update(const Batch& data, Optimizer& optimizer, double lambda, int steps,
                   std::optional<double> sigma = std::nullopt);

  /// Cuts every tree to its first levels so the ensemble fits `budget`, and returns the number of trees removed (a
  /// tree cut to no level goes into the bias). The levels are chosen by iterative hard thresholding of J on `data`
  /// in the level basis of the trees (each tree's leaves as the sums of one value per node on their path), with a
  /// knapsack over the trees; the leaves of a cut tree are the means of the leaves it merges. `stop` limits the
  /// iterations (`max_iter`, `tol`); `sigma` as in `fit`. Refit the leaves of the cut ensemble with `fit`.
  /// Throws Error as `fit`, and if the budget does not give exactly one of `splits` and `bytes`, or `bytes` is
  /// smaller than the ensemble without trees.
  uint32_t prune(const Batch& data, double lambda, const Budget& budget, const StopRule& stop = {},
                 std::optional<double> sigma = std::nullopt);

  /// The sigma of the last fit, prune or update; none before the first.
  std::optional<double> sigma() const { return sigma_; }

 private:
  /// Checks the inputs and builds the data of a fit: sigma, the anchor and the observations of `data` and
  /// `holdout` in fit units.
  FitData fit_data(const Batch& data, const Batch& holdout, double lambda, const StopRule& stop,
                   std::optional<double> sigma, const ObliviousTreeEnsemble& anchor) const;
  /// Runs the optimizer from the current leaves, writes the result back and fills the result.
  FitResult minimize_and_store(const FitData& d, Optimizer& optimizer);
  /// Cuts every tree to its kept level (see prune). `u` and `bias` are in fit units, laid out as in
  /// prune_to_budget. Returns the number of removed trees.
  uint32_t cut_to_levels(const std::vector<double>& u, const std::vector<uint32_t>& levels,
                         const std::vector<double>& bias, double sigma);

  std::optional<double> sigma_;  // of the last fit, prune or update: the units of a later update
};

}  // namespace boxwood
