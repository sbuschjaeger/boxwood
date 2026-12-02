// RefinableEnsemble: input checks and the data of a fit, writing the result back, pruning to a budget and cutting
// the trees. The optimizers are in optimize.cpp, iterative hard thresholding in prune.cpp.

#include "boxwood/refinable.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "cuda/device.hpp"
#include "fit/optimize.hpp"
#include "fit/prune.hpp"
#include "kernel_tables.hpp"

namespace boxwood {

namespace {

/// Checks the settings of an optimizer.
void check_optimizer(const Optimizer& optimizer) {
  if (const GradientDescent* g = std::get_if<GradientDescent>(&optimizer)) {
    BW_CHECK(g->learning_rate > 0.0, "the learning rate must be > 0");
  }
  if (const Adam* a = std::get_if<Adam>(&optimizer)) {
    BW_CHECK(a->learning_rate > 0.0, "the learning rate must be > 0");
    BW_CHECK(a->m.size() == a->v.size(), "Adam's moments must have equal length");
  }
}

}  // namespace

RefinableEnsemble::RefinableEnsemble(ObliviousTreeEnsemble model) : ObliviousTreeEnsemble(std::move(model)) {}

FitData RefinableEnsemble::fit_data(const Batch& data, const Batch& holdout, double lambda, const StopRule& stop,
                                    std::optional<double> sigma) const {
  BW_CHECK(lambda >= 0.0, "lambda must be >= 0");
  BW_CHECK(!stop.use_holdout || holdout.n > 0, "use_holdout needs a holdout with observations");
  BW_CHECK(!sigma || (std::isfinite(*sigma) && *sigma > 0.0), "sigma must be positive and finite");
  BW_CHECK(!sigma || *sigma == 1.0 || task_ == Task::regression, "sigma is for regression only");
  const auto check_targets = [&](const Batch& b) {
    BW_CHECK(b.y.size() == b.n * n_outputs_, "y size does not match n * n_outputs");
    BW_CHECK(b.weight.empty() || b.weight.size() == b.n, "weight size does not match n");
    for (const double v : b.weight) BW_CHECK(v >= 0.0, "weights must be >= 0");
  };
  check_targets(data);
  if (holdout.n > 0) check_targets(holdout);

  // Regression without a given sigma: sigma = the weighted standard deviation
  // of y (West's one-pass update, stable for any mean; 1 if the variance is
  // 0). The fit then works on y / sigma.
  double weight_sum = 0.0, mean = 0.0, m2 = 0.0;
  if (!sigma && task_ == Task::regression) {
    for (size_t i = 0; i < data.n; ++i) {
      const double s = data.weight.empty() ? 1.0 : data.weight[i];
      if (s == 0.0) continue;
      weight_sum += s;
      const double delta = data.y[i] - mean;
      mean += s / weight_sum * delta;
      m2 += s * delta * (data.y[i] - mean);
    }
  }

  const size_t T = depth_.size();
  FitData d;
  d.n_outputs = n_outputs_;
  d.n_trees = static_cast<uint32_t>(T);
  d.leaf_begin = tables_->leaf_begin.data();
  d.total = tables_->leaf_begin[T];
  d.lambda = lambda;
  d.sigma = sigma.value_or(m2 > 0.0 ? std::sqrt(m2 / weight_sum) : 1.0);
  d.stop = stop;
  d.threads = FitThreads{pool_.get(), pool_ != nullptr ? threads_ : 1u};  // those of set_threads
  d.anchor.resize(d.total);
  for (size_t t = 0; t < T; ++t) {
    for (size_t j = tables_->leaf_begin[t]; j < tables_->leaf_begin[t + 1]; ++j) {
      d.anchor[j] = static_cast<double>(leaf_value(j, t)) / d.sigma;
    }
  }

  // The observations in fit units, with their leaf indices: the only read of the
  // features during a fit.
  const auto fit_observations = [&](const Batch& b) {
    FitObservations r;
    r.n = b.n;
    r.leaf.resize(b.n * T);
    leaf_index(b, std::span<uint8_t>(r.leaf));
    r.y.resize(b.n * n_outputs_);
    for (size_t i = 0; i < b.n * n_outputs_; ++i) r.y[i] = b.y[i] / d.sigma;
    r.weight = b.weight.empty() ? std::vector<double>(b.n, 1.0) : std::vector<double>(b.weight.begin(), b.weight.end());
    for (const double v : r.weight) r.weight_sum += v;
    return r;
  };
  d.train = fit_observations(data);
  BW_CHECK(d.train.weight_sum > 0.0, "the sum of the weights must be positive");
  if (holdout.n > 0) {
    d.hold = fit_observations(holdout);
    BW_CHECK(d.hold.weight_sum > 0.0, "the sum of the holdout weights must be positive");
  }
  // The CUDA backend: the observations move to the device, where the passes of the fit run.
  if (on_device()) {
    d.device = std::make_shared<cuda::DeviceFit>(task_, n_outputs_, d.n_trees, d.leaf_begin, d.train.n,
                                                 d.train.leaf.data(), d.train.y.data(), d.train.weight.data(), d.hold.n,
                                                 d.hold.leaf.data(), d.hold.y.data(), d.hold.weight.data());
    std::vector<uint8_t>().swap(d.train.leaf);
    std::vector<uint8_t>().swap(d.hold.leaf);
  }
  return d;
}

FitResult RefinableEnsemble::minimize_and_store(const FitData& d, Optimizer& optimizer) {
  // The parameters start at the anchor (the current leaves), then the bias, in fit units.
  std::vector<double> theta(d.anchor);
  for (uint32_t k = 0; k < n_outputs_; ++k) theta.push_back(bias_[k] / d.sigma);

  FitResult r;
  const bool has_hold = d.hold.n > 0;
  if (has_hold) r.holdout_loss_start = holdout_loss_at(task_, d, theta);
  const RunResult run = minimize(task_, d, optimizer, theta);
  if (has_hold) r.holdout_loss = holdout_loss_at(task_, d, theta);
  r.objective_start = run.objective_start;
  r.objective = run.objective;
  r.iterations = run.iterations;
  r.converged = run.converged;
  r.sigma = d.sigma;

  std::vector<float> w(d.total);
  for (size_t j = 0; j < d.total; ++j) w[j] = static_cast<float>(theta[j] * d.sigma);
  for (uint32_t k = 0; k < n_outputs_; ++k) bias_[k] = theta[d.total + k] * d.sigma;
  store_leaves(std::move(w));
  sigma_ = d.sigma;
  return r;
}

FitResult RefinableEnsemble::fit(const Batch& data, const Batch& holdout, Optimizer& optimizer, double lambda,
                                 const StopRule& stop, std::optional<double> sigma) {
  check_optimizer(optimizer);
  const FitData d = fit_data(data, holdout, lambda, stop, sigma);
  return minimize_and_store(d, optimizer);
}

FitResult RefinableEnsemble::update(const Batch& data, Optimizer& optimizer, double lambda, int steps,
                                    std::optional<double> sigma) {
  BW_CHECK(steps >= 1, "steps must be >= 1");
  check_optimizer(optimizer);
  // tol < 0 never counts as converged, so the run does exactly `steps` iterations.
  const StopRule stop{steps, -1.0, false, 1};
  const FitData d = fit_data(data, Batch{}, lambda, stop, sigma ? sigma : sigma_.value_or(1.0));
  return minimize_and_store(d, optimizer);
}

uint32_t RefinableEnsemble::prune(const Batch& data, double lambda, const Budget& budget, const StopRule& stop,
                                  std::optional<double> sigma) {
  BW_CHECK(budget.splits.has_value() != budget.bytes.has_value(), "give a split budget or a byte budget, not both");
  // The cost of keeping k levels of tree t: k split evaluations, or the
  // bytes of the cut tree (a tree cut to 0 levels goes into the bias). For
  // bytes, the budget of the trees is the byte budget minus everything else.
  LevelCost cost(depth_.size());
  for (size_t t = 0; t < depth_.size(); ++t) {
    for (uint32_t k = 0; k <= depth_[t]; ++k) cost[t].push_back(budget.splits ? k : k == 0 ? 0 : tree_bytes(k));
  }
  uint64_t tree_budget = 0;
  if (budget.splits) {
    tree_budget = *budget.splits;
  } else {
    const uint64_t rest = to_bytes().size() - info().tree_bytes;
    BW_CHECK(*budget.bytes >= rest,
             "the byte budget is smaller than the model without trees (" + std::to_string(rest) + " bytes)");
    tree_budget = *budget.bytes - rest;
  }
  // Prune in the level basis of the current leaves, on J with these leaves as
  // the anchor, and cut this ensemble to the kept levels.
  const FitData d = fit_data(data, Batch{}, lambda, stop, sigma);
  std::vector<double> bias(n_outputs_);
  for (uint32_t k = 0; k < n_outputs_; ++k) bias[k] = bias_[k] / d.sigma;
  const PruneResult pr = prune_to_budget(task_, d, std::move(bias), cost, tree_budget);
  sigma_ = d.sigma;
  return cut_to_levels(pr.u, pr.levels, pr.bias, d.sigma);
}

uint32_t RefinableEnsemble::cut_to_levels(const std::vector<double>& u, const std::vector<uint32_t>& levels,
                                          const std::vector<double>& bias, double sigma) {
  std::vector<uint8_t> new_depth;
  std::vector<uint32_t> new_split_feature;
  std::vector<uint8_t> new_split_kind, new_split_arg;
  std::vector<float> new_leaves;
  std::vector<double> new_bias(n_outputs_);
  for (uint32_t k = 0; k < n_outputs_; ++k) new_bias[k] = bias[k] * sigma;
  uint32_t removed = 0;
  size_t u_off = 0;
  for (size_t t = 0; t < depth_.size(); ++t) {
    const uint32_t keep = levels[t];
    const size_t nodes = (size_t{1} << (depth_[t] + 1)) - 1;
    if (keep == 0) {
      ++removed;
      for (uint32_t k = 0; k < n_outputs_; ++k) new_bias[k] += u[u_off + k] * sigma;  // the u_0 of the tree
    } else {
      new_depth.push_back(static_cast<uint8_t>(keep));
      for (uint32_t s = tables_->split_begin[t]; s < tables_->split_begin[t] + keep; ++s) {
        new_split_feature.push_back(split_feature_[s]);
        new_split_kind.push_back(split_kind_[s]);
        new_split_arg.push_back(split_arg_[s]);
      }
      const size_t L = size_t{1} << keep;
      std::vector<std::vector<double>> w(n_outputs_);
      for (uint32_t k = 0; k < n_outputs_; ++k) {
        std::vector<double> uk(nodes);
        for (size_t i = 0; i < nodes; ++i) uk[i] = u[u_off + i * n_outputs_ + k];
        w[k] = from_level_basis(uk, keep);
      }
      for (size_t j = 0; j < L; ++j)
        for (uint32_t k = 0; k < n_outputs_; ++k) new_leaves.push_back(static_cast<float>(w[k][j] * sigma));
    }
    u_off += nodes * n_outputs_;
  }
  depth_ = std::move(new_depth);
  split_feature_ = std::move(new_split_feature);
  split_kind_ = std::move(new_split_kind);
  split_arg_ = std::move(new_split_arg);
  bias_ = std::move(new_bias);
  store_leaves(std::move(new_leaves));  // reads the new depth_; rebuilds the derived arrays
  return removed;
}

}  // namespace boxwood
