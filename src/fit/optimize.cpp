// The losses, the optimizers (tree Newton, Adam, gradient descent) and the
// strategies for lambda of the leaf refit. They work on a FitData and know
// nothing about the ensemble (see ensemble_fit.cpp).

#include "fit/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace boxwood {

void Squared::eval(const double* margin, const double* y, uint32_t, double& loss, double* g, double* h) {
  const double d = margin[0] - y[0];
  loss = 0.5 * d * d;
  g[0] = d;
  h[0] = 1.0;
}

void Logistic::eval(const double* margin, const double* y, uint32_t, double& loss, double* g, double* h) {
  const double f = margin[0];
  // One exp for both: softplus(f) = max(f,0) + log1p(e) and sigmoid(f) with
  // e = exp(-|f|), so neither overflows for any f.
  const double e = std::exp(-std::fabs(f));
  const double sp = std::max(f, 0.0) + std::log1p(e);
  const double p = f >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
  loss = sp - y[0] * f;
  g[0] = p - y[0];
  h[0] = p * (1.0 - p);
}

void Softmax::eval(const double* margin, const double* y, uint32_t n_outputs, double& loss, double* g, double* h) {
  double m = margin[0];
  for (uint32_t k = 1; k < n_outputs; ++k) m = std::max(m, margin[k]);
  double sum = 0.0;
  for (uint32_t k = 0; k < n_outputs; ++k) sum += std::exp(margin[k] - m);
  const double lse = m + std::log(sum);
  loss = lse;
  for (uint32_t k = 0; k < n_outputs; ++k) {
    loss -= y[k] * margin[k];
    const double p = std::exp(margin[k] - lse);
    g[k] = p - y[k];
    h[k] = p * (1.0 - p);
  }
}

namespace {

/// Stop-rule and holdout bookkeeping shared by every optimizer. After one
/// iteration `step` records the objective, keeps the best iterate by holdout
/// loss and reports whether the loop continues.
class FitLoop {
 public:
  FitLoop(const StopRule& stop, std::span<const double> theta, double objective_start)
      : stop_(stop), last_objective_(objective_start), best_objective_(objective_start) {
    if (stop_.use_holdout) best_theta_.assign(theta.begin(), theta.end());
  }

  /// Records one finished iteration: `objective` (started at `objective_before`) and
  /// holdout loss `hold` (ignored without a holdout). Returns false to stop.
  bool step(std::span<const double> theta, double objective_before, double objective, double hold) {
    ++iters_;
    last_objective_ = objective;
    if (stop_.use_holdout) {
      if (hold < best_hold_) {
        best_hold_ = hold;
        best_objective_ = objective;
        best_theta_.assign(theta.begin(), theta.end());
        no_improve_ = 0;
      } else {
        ++no_improve_;
      }
    }
    // Converged on a small decrease. An increase (Adam can overshoot) is not
    // convergence: the loop keeps going. TreeNewton and backtracking GD never
    // increase J, so for them this is the plain relative-drop test.
    const double drop = objective_before - objective;
    if (drop >= 0.0 && drop <= stop_.tol * std::max(1.0, std::fabs(objective))) {
      converged_ = true;
      return false;
    }
    return iters_ < stop_.max_iter && !(stop_.use_holdout && no_improve_ >= stop_.patience);
  }

  /// With a holdout, put the best iterate back into `theta` so the caller writes
  /// the parameters the report describes.
  void restore_best(std::vector<double>& theta) const {
    if (stop_.use_holdout) theta = best_theta_;
  }

  /// Whether the stop rule still allows another iteration; checked before each
  /// one so `max_iter = 0` runs none.
  bool running() const { return iters_ < stop_.max_iter; }

  FitReport report(double objective_start) const {
    FitReport r;
    r.objective_start = objective_start;
    r.objective = stop_.use_holdout ? best_objective_ : last_objective_;
    r.holdout_loss = stop_.use_holdout ? best_hold_ : std::numeric_limits<double>::quiet_NaN();
    r.iterations = iters_;
    r.converged = converged_;
    return r;
  }

 private:
  StopRule stop_;
  double last_objective_;
  double best_objective_;
  double best_hold_ = std::numeric_limits<double>::infinity();
  std::vector<double> best_theta_;
  int iters_ = 0;
  int no_improve_ = 0;
  bool converged_ = false;
};

/// The holdout's mean weighted loss (no penalty) at `theta`.
template <class Loss>
double holdout_loss(const FitData& f, std::span<const double> theta) {
  const uint32_t n_outputs = f.n_outputs, T = f.n_trees;
  const FitObservations& r = f.hold;
  std::vector<double> margin(n_outputs), g(n_outputs), h(n_outputs);
  double sum = 0.0;
  for (size_t i = 0; i < r.n; ++i) {
    margin_from_theta(f, &r.leaf[i * T], theta.data(), margin.data());
    double l;
    Loss::eval(margin.data(), &r.y[i * n_outputs], n_outputs, l, g.data(), h.data());
    sum += r.weight[i] * l;
  }
  return sum / r.weight_sum;
}

/// The holdout loss the stop rule needs after an iteration (0 without a holdout).
template <class Loss>
double hold_for_stop(const FitData& f, std::span<const double> theta) {
  return f.stop.use_holdout ? holdout_loss<Loss>(f, theta) : 0.0;
}

/// TreeNewton. The blocks are the trees and, as block T, the bias (one leaf,
/// no penalty). A block's step is Newton's with the exact diagonal curvature
/// (each observation is in exactly one leaf of a tree); Logistic and Softmax halve it
/// while the objective increases (up to 10 times, else no step). The margins
/// of all observations are kept, and so are the loss derivatives at them: the loss at
/// an accepted step is evaluated with its derivatives, which the next block
/// sums. So a block step evaluates the loss once per observation (plus once per halving).
template <class Loss>
FitReport tree_newton(const FitData& f, std::vector<double>& theta) {
  const uint32_t n_outputs = f.n_outputs, T = f.n_trees;
  const FitObservations& r = f.train;
  const size_t n = r.n;
  const std::vector<uint8_t>& leaf = r.leaf;
  const std::vector<double>& y = r.y;
  const std::vector<double>& s = r.weight;
  const double weight_sum = r.weight_sum;

  // F: the margins; g, h: the loss derivatives at F. trial_g, trial_h: the
  // derivatives at the margins of the last data_loss call.
  std::vector<double> margin(n * n_outputs), Fc(n_outputs), g(n * n_outputs), h(n * n_outputs), trial_g(n * n_outputs),
      trial_h(n * n_outputs);
  for (size_t i = 0; i < n; ++i) margin_from_theta(f, &leaf[i * T], theta.data(), &margin[i * n_outputs]);
  // Mean weighted loss with the margins moved by c * step[slot(i) + k].
  const auto data_loss = [&](const auto& slot, const std::vector<double>& step, double c) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      for (uint32_t k = 0; k < n_outputs; ++k) Fc[k] = margin[i * n_outputs + k] + c * step[slot(i) + k];
      double l;
      Loss::eval(Fc.data(), &y[i * n_outputs], n_outputs, l, &trial_g[i * n_outputs], &trial_h[i * n_outputs]);
      sum += s[i] * l;
    }
    return sum / weight_sum;
  };
  const std::vector<double> no_step(n_outputs, 0.0);
  double data = data_loss([](size_t) { return size_t{0}; }, no_step, 0.0);
  g.swap(trial_g);
  h.swap(trial_h);
  double pen = penalty(f, theta);
  const double objective_start = data + pen;
  double objective = objective_start;
  FitLoop loop(f.stop, theta, objective_start);
  std::vector<double> grad, curv, step;  // of one block, reused across blocks

  while (loop.running()) {
    const double objective_before = objective;
    for (uint32_t b = 0; b <= T; ++b) {
      const bool is_bias = b == T;
      const size_t off = is_bias ? f.total : f.leaf_begin[b];
      const size_t len = is_bias ? n_outputs : f.leaf_begin[b + 1] - f.leaf_begin[b];
      const auto slot = [&](size_t i) { return is_bias ? size_t{0} : size_t{leaf[i * T + b]} * n_outputs; };
      grad.assign(len, 0.0);
      curv.assign(len, 0.0);
      for (size_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < n_outputs; ++k) {
          grad[slot(i) + k] += s[i] * g[i * n_outputs + k];
          curv[slot(i) + k] += s[i] * h[i * n_outputs + k];
        }
      }
      const double lam = is_bias ? 0.0 : f.lambda;
      step.resize(len);
      for (size_t j = 0; j < len; ++j) {
        const double Gj = grad[j] / weight_sum + lam * (is_bias ? 0.0 : theta[off + j] - f.anchor[off + j]);
        const double Hj = curv[j] / weight_sum + lam;
        step[j] = Hj != 0.0 ? -Gj / Hj : 0.0;
      }
      for (int bt = 0; bt <= (Loss::line_search ? 10 : 0); ++bt) {
        const double c = std::ldexp(1.0, -bt);
        const double data_c = data_loss(slot, step, c);
        double pen_c = pen;
        for (size_t j = 0; is_bias == false && j < len; ++j) {
          const double d0 = theta[off + j] - f.anchor[off + j];
          const double d1 = d0 + c * step[j];
          pen_c += 0.5 * lam * (d1 * d1 - d0 * d0);
        }
        if (!Loss::line_search || data_c + pen_c <= data + pen) {
          for (size_t j = 0; j < len; ++j) theta[off + j] += c * step[j];
          for (size_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < n_outputs; ++k) margin[i * n_outputs + k] += c * step[slot(i) + k];
          }
          g.swap(trial_g);
          h.swap(trial_h);
          data = data_c;
          pen = pen_c;
          break;
        }
      }
    }
    objective = data + pen;
    if (!loop.step(theta, objective_before, objective, hold_for_stop<Loss>(f, theta))) break;
  }
  loop.restore_best(theta);
  return loop.report(objective_start);
}

// ---------------------------------------------------------------------------
// Gradient descent and Adam: one pass gives the objective and its gradient;
// the optimizers step from the pass sums (see fit.hpp).

/// The iteration loop of gradient descent and Adam: J at the start from one
/// pass, then `iteration(sums, J)` until the stop rule ends. An iteration
/// moves theta, leaves the pass sums at the new theta in `sums` and returns
/// the new J. With a holdout the best iterate is put back into theta.
template <class Loss, class Iteration>
FitReport pass_loop(const FitData& f, std::vector<double>& theta, Iteration iteration) {
  PassSums sums = pass<Loss>(f, theta);
  const double objective_start = objective_at(f, sums, theta);
  double objective = objective_start;
  FitLoop loop(f.stop, theta, objective_start);
  while (loop.running()) {
    const double objective_before = objective;
    objective = iteration(sums, objective_before);
    if (!loop.step(theta, objective_before, objective, hold_for_stop<Loss>(f, theta))) break;
  }
  loop.restore_best(theta);
  return loop.report(objective_start);
}

/// The gradient of J from the pass sums `s` (leaf values and bias).
std::vector<double> gradient(const FitData& f, const PassSums& s, std::span<const double> theta) {
  std::vector<double> grad(f.total + f.n_outputs);
  for (size_t j = 0; j < grad.size(); ++j) {
    double curv;  // unused: gradient descent and Adam need only the gradient
    grad_curv(f, s, theta, j, grad[j], curv);
  }
  return grad;
}

/// GradientDescent: theta <- theta - eta*G with backtracking (start at eta,
/// halve until J does not increase, up to 30 times; after an accepted step
/// try 2*eta next time). No step that keeps J from increasing ends the fit.
template <class Loss>
FitReport gradient_descent(const FitData& f, std::vector<double>& theta, double lr) {
  double eta = lr > 0.0 ? lr : 1.0;
  return pass_loop<Loss>(f, theta, [&](PassSums& sums, double objective) {
    const std::vector<double> grad = gradient(f, sums, theta);
    for (int bt = 0; bt <= 30; ++bt, eta *= 0.5) {
      std::vector<double> trial(theta.size());
      for (size_t j = 0; j < trial.size(); ++j) trial[j] = theta[j] - eta * grad[j];
      PassSums ts = pass<Loss>(f, trial);
      const double Jt = objective_at(f, ts, trial);
      if (Jt <= objective) {
        theta = std::move(trial);
        sums = std::move(ts);
        eta *= 2.0;
        return Jt;
      }
    }
    return objective;  // no step: the drop is 0, so the loop counts it as converged
  });
}

/// Adam (beta1 = 0.9, beta2 = 0.999, eps = 1e-8) with bias correction, one
/// step per pass. The state `st` goes in and comes out, so a later run (the
/// next lambda of a path, or `update`) continues where this one ended.
template <class Loss>
FitReport adam(const FitData& f, std::vector<double>& theta, double lr, AdamState& st) {
  const size_t P = f.total + f.n_outputs;
  if (st.m.size() != P || st.v.size() != P) {  // no usable state: start fresh
    st.m.assign(P, 0.0);
    st.v.assign(P, 0.0);
    st.t = 0;
  }
  const double eta = lr > 0.0 ? lr : 0.01;
  const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  return pass_loop<Loss>(f, theta, [&](PassSums& sums, double) {
    const std::vector<double> grad = gradient(f, sums, theta);
    ++st.t;
    const double c1 = 1.0 - std::pow(b1, static_cast<double>(st.t));
    const double c2 = 1.0 - std::pow(b2, static_cast<double>(st.t));
    for (size_t j = 0; j < P; ++j) {
      st.m[j] = b1 * st.m[j] + (1.0 - b1) * grad[j];
      st.v[j] = b2 * st.v[j] + (1.0 - b2) * grad[j] * grad[j];
      theta[j] -= eta * (st.m[j] / c1) / (std::sqrt(st.v[j] / c2) + eps);
    }
    sums = pass<Loss>(f, theta);
    return objective_at(f, sums, theta);
  });
}

/// The holdout's mean weighted loss (no penalty) at `theta`. Needs a holdout
/// (d.hold.n > 0); the caller checks.
double holdout_loss_at(Task task, const FitData& d, std::span<const double> theta) {
  return with_loss(task, [&](auto loss) { return holdout_loss<decltype(loss)>(d, theta); });
}

/// Runs `optimizer` (with `learning_rate`, 0 = its default) on the fit `d`
/// until its stop rule ends it; theta starts at the start parameters and holds
/// the result. Adam starts from `adam_state` (fresh when its moments are empty)
/// and leaves its new state there; the other optimizers do not touch it.
FitReport run_optimizer(Task task, OptimizerKind optimizer, double learning_rate, const FitData& d,
                        std::vector<double>& theta, AdamState& adam_state) {
  return with_loss(task, [&](auto loss) {
    using Loss = decltype(loss);
    switch (optimizer) {
      case OptimizerKind::adam:
        return adam<Loss>(d, theta, learning_rate, adam_state);
      case OptimizerKind::gradient_descent:
        return gradient_descent<Loss>(d, theta, learning_rate);
      case OptimizerKind::tree_newton:
        break;
    }
    return tree_newton<Loss>(d, theta);
  });
}

/// The path stops after this many lambdas in a row without a better holdout loss.
constexpr int path_patience = 2;

}  // namespace

FitReport run_strategy(Task task, FitData& d, const FitOptions& options, std::vector<double>& theta, double& fit_lambda,
                       AdamState& st) {
  const bool has_hold = d.hold.n > 0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double hold_start = has_hold ? holdout_loss_at(task, d, theta) : nan;
  const std::vector<double> theta_start(theta);

  StopRule stop = options.stop;
  std::vector<double> lambdas;
  switch (options.strategy) {
    case Strategy::fixed:
      lambdas = {options.lambda};
      break;
    case Strategy::path:
      BW_CHECK(has_hold, "the path strategy needs a holdout");
      stop.use_holdout = false;  // the path compares the runs itself, on the holdout
      lambdas = {1e2, 1e1, 1.0, 1e-1, 1e-2, 1e-3, 1e-4};
      break;
    case Strategy::early_stop:
      BW_CHECK(has_hold, "the early_stop strategy needs a holdout");
      stop.use_holdout = true;
      lambdas = {options.lambda};
      break;
  }

  FitReport rep{};
  rep.holdout_loss_start = hold_start;
  std::vector<double> best_theta;
  FitReport best{};
  double best_hold = std::numeric_limits<double>::infinity();
  int no_improve = 0;
  for (size_t i = 0; i < lambdas.size(); ++i) {
    const double lam = lambdas[i];
    d.lambda = lam;
    d.stop = stop;
    const FitReport r = run_optimizer(task, options.optimizer, options.learning_rate, d, theta, st);
    const double hold = has_hold ? holdout_loss_at(task, d, theta) : nan;
    if (i == 0) rep.objective_start = r.objective_start;  // the first run starts at the anchor
    rep.path.push_back(PathStep{lam, r.objective, hold, r.iterations});
    if (options.verbose) {
      std::fprintf(stderr, "boxwood fit: lambda %.0e, objective %.6g, holdout loss %.6g, %d iterations\n", lam,
                   r.objective, hold, r.iterations);
    }
    if (!has_hold || hold < best_hold) {
      best_hold = hold;
      best_theta = theta;
      best = r;
      best.holdout_loss = hold;
      fit_lambda = lam;
      no_improve = 0;
    } else {
      ++no_improve;
      if (options.strategy == Strategy::path && no_improve >= path_patience) break;
    }
  }

  if (has_hold && !(best_hold < hold_start)) {
    rep.no_gain = true;
    theta = theta_start;
    rep.objective = rep.objective_start;  // J at the start theta: the penalty is 0 there
    rep.holdout_loss = hold_start;
    rep.iterations = 0;
    rep.converged = true;
    rep.lambda = nan;
  } else {
    theta = best_theta;
    rep.objective = best.objective;
    rep.holdout_loss = best_hold;
    rep.iterations = best.iterations;
    rep.converged = best.converged;
    rep.lambda = fit_lambda;
  }
  return rep;
}

}  // namespace boxwood
