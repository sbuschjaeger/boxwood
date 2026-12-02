#pragma once

// The data of a leaf refit (FitData, in float64 and fit units), the losses, one
// pass over the observations, and minimize, which runs an optimizer on it.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "boxwood/refinable.hpp"
#include "cuda/device.hpp"

namespace boxwood {

/// Per-observation loss with its gradient and curvature, one small struct per task.
/// `eval` writes the loss value, g = dloss/dF_k and h = d2loss/dF_k^2 for every
/// output k, reading `margin` and the target `y` (n_outputs values each).
struct Squared {
  static constexpr bool line_search = false;    // the Newton step is exact
  static constexpr bool unit_curvature = true;  // h = 1 for every margin
  static void eval(const double* margin, const double* y, uint32_t n_outputs, double& loss, double* g, double* h);
};

struct Logistic {
  static constexpr bool line_search = true;
  static constexpr bool unit_curvature = false;
  static void eval(const double* margin, const double* y, uint32_t n_outputs, double& loss, double* g, double* h);
};

struct Softmax {
  static constexpr bool line_search = true;
  static constexpr bool unit_curvature = false;
  static void eval(const double* margin, const double* y, uint32_t n_outputs, double& loss, double* g, double* h);
};

/// The observations of a fit as the optimizers read them: the leaf index of every observation
/// in every tree (n x n_trees), the target in fit units (y / sigma, n x K) and
/// the weights (n values, 1 when none are given) with their sum `weight_sum`. The
/// features are read once, to compute the leaf indices.
struct FitObservations {
  size_t n = 0;
  std::vector<uint8_t> leaf;
  std::vector<double> y;
  std::vector<double> weight;
  double weight_sum = 0.0;
};

/// The fixed data of a fit. The parameters are one flat vector theta: the leaf
/// values of all trees in `leaf_begin` order, then the n_outputs bias values. Everything
/// is float64 and in the units of the fit (regression: divided by sigma).
struct FitData {
  uint32_t n_outputs = 1;
  uint32_t n_trees = 0;
  const uint32_t* leaf_begin = nullptr;  // n_trees + 1
  size_t total = 0;                      // number of leaf values
  double lambda = 0.0;
  double sigma = 1.0;          // regression scale, 1 otherwise
  std::vector<double> anchor;  // total values: the leaves at the start of the fit
  StopRule stop;
  FitObservations train;
  FitObservations hold;  // n = 0: no holdout
  // The observations on the CUDA device (the CUDA backend): the passes run there,
  // and train.leaf and hold.leaf are empty.
  std::shared_ptr<cuda::DeviceFit> device;
};

// ---------------------------------------------------------------------------
// The pass over the training observations gives the objective, its gradient and its
// diagonal curvature. Shared by the optimizers and by the pruning fit.

/// The raw float64 sums of a pass: the weighted loss, the weight, and the
/// gradient and curvature per parameter -- the leaf values in `leaf_begin`
/// order, then the n_outputs bias outputs.
struct PassSums {
  double loss = 0.0;
  double weight_sum = 0.0;
  std::vector<double> g;  // total + K
  std::vector<double> h;  // total + K
};

/// F = bias + the leaf value of every tree the observation falls in, read from the flat
/// `theta`. `leaf_x` is the observation's leaf index per tree (n_trees values).
inline void margin_from_theta(const FitData& f, const uint8_t* leaf_x, const double* theta, double* margin) {
  for (uint32_t k = 0; k < f.n_outputs; ++k) margin[k] = theta[f.total + k];
  for (uint32_t t = 0; t < f.n_trees; ++t) {
    const double* lv = theta + f.leaf_begin[t] + static_cast<size_t>(leaf_x[t]) * f.n_outputs;
    for (uint32_t k = 0; k < f.n_outputs; ++k) margin[k] += lv[k];
  }
}

/// The penalty (lambda/2) * ||w - anchor||^2 of the leaf part of `theta`.
inline double penalty(const FitData& f, std::span<const double> theta) {
  double p = 0.0;
  for (size_t j = 0; j < f.total; ++j) {
    const double d = theta[j] - f.anchor[j];
    p += 0.5 * f.lambda * d * d;
  }
  return p;
}

/// One pass over the training observations with parameters `theta`.
template <class Loss>
inline PassSums pass(const FitData& f, std::span<const double> theta) {
  const uint32_t n_outputs = f.n_outputs, T = f.n_trees;
  const FitObservations& r = f.train;
  PassSums out;
  out.g.assign(f.total + n_outputs, 0.0);
  out.h.assign(f.total + n_outputs, 0.0);
  std::vector<double> margin(n_outputs), g(n_outputs), h(n_outputs);
  for (size_t i = 0; i < r.n; ++i) {
    margin_from_theta(f, &r.leaf[i * T], theta.data(), margin.data());
    double l;
    Loss::eval(margin.data(), &r.y[i * n_outputs], n_outputs, l, g.data(), h.data());
    const double s = r.weight[i];
    out.loss += s * l;
    for (uint32_t t = 0; t < T; ++t) {
      const size_t base = f.leaf_begin[t] + static_cast<size_t>(r.leaf[i * T + t]) * n_outputs;
      for (uint32_t k = 0; k < n_outputs; ++k) {
        out.g[base + k] += s * g[k];
        out.h[base + k] += s * h[k];
      }
    }
    for (uint32_t k = 0; k < n_outputs; ++k) {
      out.g[f.total + k] += s * g[k];
      out.h[f.total + k] += s * h[k];
    }
  }
  out.weight_sum = r.weight_sum;
  return out;
}

/// One pass over the training observations, on the device if the fit has one.
template <class Loss>
inline PassSums sum_pass(const FitData& f, std::span<const double> theta) {
  if (!f.device) return pass<Loss>(f, theta);
  PassSums out;
  out.g.assign(f.total + f.n_outputs, 0.0);
  out.h.assign(f.total + f.n_outputs, 0.0);
  out.loss = f.device->pass(theta.data(), out.g.data(), out.h.data());
  out.weight_sum = f.train.weight_sum;
  return out;
}

/// J = (1/S) * weighted loss + penalty.
inline double objective_at(const FitData& f, const PassSums& sums, std::span<const double> theta) {
  return sums.loss / sums.weight_sum + penalty(f, theta);
}

/// The full-batch gradient and curvature of parameter `j` from the pass sums:
/// the normalized loss derivative plus, for a leaf value, the penalty term.
inline void grad_curv(const FitData& f, const PassSums& s, std::span<const double> theta, size_t j, double& grad,
                      double& curv) {
  const bool leaf_val = j < f.total;
  grad = s.g[j] / s.weight_sum + (leaf_val ? f.lambda * (theta[j] - f.anchor[j]) : 0.0);
  curv = s.h[j] / s.weight_sum + (leaf_val ? f.lambda : 0.0);
}

/// Calls fn(Loss{}) with the loss of the task.
template <class Fn>
auto with_loss(Task task, Fn fn) -> decltype(fn(Squared{})) {
  switch (task) {
    case Task::regression:
      return fn(Squared{});
    case Task::binary:
      return fn(Logistic{});
    case Task::multiclass:
      return fn(Softmax{});
  }
  return decltype(fn(Squared{})){};
}

/// What one optimizer run did: J at the start and at the result, the iterations, and whether the relative drop
/// of J ended it.
struct RunResult {
  double objective_start = 0.0;
  double objective = 0.0;
  int iterations = 0;
  bool converged = false;
};

/// Runs `optimizer` on the fit `d` from `theta` until the stop rule of `d` ends it; `theta` then holds the result
/// (with `use_holdout`: the iterate with the lowest holdout loss). Adam continues from the state in its struct and
/// leaves its new state there.
RunResult minimize(Task task, const FitData& d, Optimizer& optimizer, std::vector<double>& theta);

/// The holdout's mean weighted loss (no penalty) at `theta`. Needs a holdout (d.hold.n > 0).
double holdout_loss_at(Task task, const FitData& d, std::span<const double> theta);

}  // namespace boxwood
