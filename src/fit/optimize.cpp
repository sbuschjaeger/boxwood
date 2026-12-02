// The losses, the optimizers (tree Newton, Adam, gradient descent) and the
// strategies for lambda of the leaf refit. They work on a FitData and know
// nothing about the ensemble (see refinable.cpp).

#include "fit/optimize.hpp"

#include "fit/losses.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <variant>

namespace boxwood {

void Squared::eval(const double* margin, const double* y, size_t n, uint32_t, double* loss, double* g, double* h,
                   double*) {
  for (size_t i = 0; i < n; ++i) {
    const double d = margin[i] - y[i];
    loss[i] = 0.5 * d * d;
    g[i] = d;
    h[i] = 1.0;
  }
}

void Logistic::eval(const double* margin, const double* y, size_t n, uint32_t, double* loss, double* g, double* h,
                    double*) {
  losses::logistic(margin, y, n, loss, g, h);
}

void Softmax::eval(const double* margin, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g,
                   double* h, double* scratch) {
  losses::softmax(margin, y, n, n_outputs, loss, g, h, scratch);
}

namespace {

/// b^t for t >= 0 by squaring and multiplying: IEEE multiplications only, so the same bits on every system (pow of
/// the math library is not), within a few ulp of b^t.
double integer_power(double b, int64_t t) {
  double result = 1.0;
  while (t > 0) {
    if ((t & 1) != 0) result *= b;
    b *= b;
    t >>= 1;
  }
  return result;
}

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

  RunResult result(double objective_start) const {
    return RunResult{objective_start, stop_.use_holdout ? best_objective_ : last_objective_, iters_, converged_};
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
  if (f.device) return f.device->holdout_loss_sum(theta.data()) / r.weight_sum;
  std::vector<double> chunk_loss(chunks_of(r.n), 0.0);
  for_each_item(f.threads, chunk_loss.size(), [&](size_t c) {
    const size_t i0 = c * fit_chunk, i1 = std::min(r.n, (c + 1) * fit_chunk);
    ChunkBuffers& b = chunk_buffers(n_outputs);
    // chunk_margins reads the training leaves of f; the holdout has its own.
    const uint32_t* leaf_begin = f.leaf_begin;
    for (size_t i = i0; i < i1; ++i) {
      double* m = &b.margin[(i - i0) * n_outputs];
      for (uint32_t k = 0; k < n_outputs; ++k) m[k] = theta[f.total + k];
      for (uint32_t t = 0; t < T; ++t) {
        const double* lv = theta.data() + leaf_begin[t] + static_cast<size_t>(r.leaf[i * T + t]) * n_outputs;
        for (uint32_t k = 0; k < n_outputs; ++k) m[k] += lv[k];
      }
    }
    Loss::eval(b.margin.data(), &r.y[i0 * n_outputs], i1 - i0, n_outputs, b.loss.data(), b.g.data(), b.h.data(),
               b.scratch.data());
    double sum = 0.0;
    for (size_t i = i0; i < i1; ++i) sum += r.weight[i] * b.loss[i - i0];
    chunk_loss[c] = sum;
  });
  double sum = 0.0;
  for (const double l : chunk_loss) sum += l;
  return sum / r.weight_sum;
}

/// The holdout loss the stop rule needs after an iteration (0 without a holdout).
template <class Loss>
double hold_for_stop(const FitData& f, std::span<const double> theta) {
  return f.stop.use_holdout ? holdout_loss<Loss>(f, theta) : 0.0;
}

/// From this many observations, a fit of several sweeps copies the leaf indices tree-major (see NewtonPasses).
constexpr size_t min_transposed = 256;

/// The per-observation part of TreeNewton on the CPU, one block at a time: the margins of all observations and the
/// loss derivatives at them, the gradient and curvature sums of a block, the loss of a trial step and its acceptance.
/// The observations go in chunks (see fit_chunk) on the fit's threads.
template <class Loss>
class NewtonPasses {
 public:
  NewtonPasses(const FitData& f, const std::vector<double>& theta) : f_(f) {
    const uint32_t K = f.n_outputs, T = f.n_trees;
    const size_t n = f.train.n;
    chunks_ = chunks_of(n);
    margin_.resize(n * K);
    g_.resize(n * K);
    h_.resize(n * K);
    trial_g_.resize(n * K);
    trial_h_.resize(n * K);
    if constexpr (Loss::line_search) trial_margin_.resize(n * K);
    chunk_loss_.resize(chunks_);
    for_each_item(f.threads, chunks_, [&](size_t c) {
      start_margins(f, theta.data(), f.train.leaf.data(), margin_.data(), c * fit_chunk,
                    std::min(n, (c + 1) * fit_chunk));
    });
    // A fit of several sweeps over enough observations reads the leaf indices tree by tree many times: a copy in
    // tree-major order (leaf_by_tree_[t * n + i]) makes those reads contiguous instead of strided by T. Built in
    // tiles, so both arrays stay in cache while it is copied.
    if (n >= min_transposed && f.stop.max_iter > 1 && T > 0) {
      constexpr size_t tile = 64;
      leaf_by_tree_.resize(n * T);
      for_each_item(f.threads, (n + tile - 1) / tile, [&](size_t row) {
        const size_t i0 = row * tile;
        for (size_t t0 = 0; t0 < T; t0 += tile) {
          for (size_t t = t0; t < std::min<size_t>(t0 + tile, T); ++t) {
            for (size_t i = i0; i < std::min(i0 + tile, n); ++i) leaf_by_tree_[t * n + i] = f.train.leaf[i * T + t];
          }
        }
      });
    }
    // The offset of every observation's leaf in the current block (0 for the bias), gathered once per block: the
    // strided bytes leaf[i * T + b] are read once instead of in every pass over the block.
    slot_.assign(n, 0);
    // With h = 1 (squared loss) the curvature sum of a leaf is its weight sum, the same in every sweep: computed
    // once, each leaf in the order of the observations, as on one thread (one tree per item).
    if constexpr (Loss::unit_curvature) {
      const std::vector<double>& s = f.train.weight;
      weight_sums_.assign(f.total + K, 0.0);
      for_each_item(f.threads, T, [&](size_t t) {
        add_weights(s.data(), f.train.leaf.data() + t, T, n, weight_sums_.data() + f.leaf_begin[t], K);
      });
      for (size_t i = 0; i < n; ++i) weight_sums_[f.total] += s[i];
    }
  }

  /// Makes block b (b = n_trees: the bias) the current one.
  void begin_block(uint32_t b) {
    const uint32_t T = f_.n_trees, K = f_.n_outputs;
    const size_t n = f_.train.n;
    if (b == T) {
      std::fill(slot_.begin(), slot_.end(), 0u);
    } else if (!leaf_by_tree_.empty()) {
      const uint8_t* leaf = leaf_by_tree_.data() + size_t{b} * n;
      uint32_t* slot = slot_.data();
      each_observation([=](size_t i) { slot[i] = uint32_t{leaf[i]} * K; });
    } else {
      const uint8_t* leaf = f_.train.leaf.data() + b;
      uint32_t* slot = slot_.data();
      each_observation([=](size_t i) { slot[i] = uint32_t{leaf[i * T]} * K; });
    }
  }

  /// The sums of weight * g and weight * h of the parameters [off, off + len) of the current block: per chunk in
  /// observation order, then the chunks in order.
  void sums(size_t off, size_t len, std::vector<double>& grad, std::vector<double>& curv) {
    const uint32_t K = f_.n_outputs;
    const std::vector<double>& s = f_.train.weight;
    constexpr bool unit = Loss::unit_curvature;
    chunk_grad_.assign(chunks_ * len, 0.0);
    if (!unit) chunk_curv_.assign(chunks_ * len, 0.0);
    const double* w = s.data();
    const double* g = g_.data();
    const double* h = h_.data();
    const uint32_t* slot = slot_.data();
    const size_t n = f_.train.n;
    for_each_item(f_.threads, chunks_, [&, w, g, h, slot, n](size_t c) {
      double* cg = chunk_grad_.data() + c * len;
      double* ch = unit ? nullptr : chunk_curv_.data() + c * len;
      const size_t i1 = std::min(n, (c + 1) * fit_chunk);
      for (size_t i = c * fit_chunk; i < i1; ++i) {
        for (uint32_t k = 0; k < K; ++k) {
          cg[slot[i] + k] += w[i] * g[i * K + k];
          if constexpr (!unit) ch[slot[i] + k] += w[i] * h[i * K + k];
        }
      }
    });
    grad.assign(chunk_grad_.begin(), chunk_grad_.begin() + len);
    for (size_t c = 1; c < chunks_; ++c) {
      for (size_t j = 0; j < len; ++j) grad[j] += chunk_grad_[c * len + j];
    }
    if constexpr (unit) {
      curv.assign(weight_sums_.begin() + off, weight_sums_.begin() + off + len);
    } else {
      curv.assign(chunk_curv_.begin(), chunk_curv_.begin() + len);
      for (size_t c = 1; c < chunks_; ++c) {
        for (size_t j = 0; j < len; ++j) curv[j] += chunk_curv_[c * len + j];
      }
    }
  }

  /// Mean weighted loss with the margins moved by c * step[slot[i] + k]; those margins and their derivatives become
  /// the trial ones (with a line search; without one, the margins stay in a chunk buffer).
  double data_loss(const std::vector<double>& step, double c) {
    const uint32_t K = f_.n_outputs;
    const FitObservations& r = f_.train;
    const double* margin = margin_.data();
    const double* st = step.data();
    const double* y = r.y.data();
    const double* w = r.weight.data();
    const uint32_t* slot = slot_.data();
    double* tg = trial_g_.data();
    double* th = trial_h_.data();
    double* trial = Loss::line_search ? trial_margin_.data() : nullptr;
    for_each_item(f_.threads, chunks_, [&, margin, st, y, w, slot, tg, th, trial](size_t chunk) {
      ChunkBuffers& b = chunk_buffers(K);
      const size_t i0 = chunk * fit_chunk, i1 = std::min(r.n, (chunk + 1) * fit_chunk);
      double* trial_margin = trial != nullptr ? trial + i0 * K : b.margin.data();
      for (size_t i = i0; i < i1; ++i) {
        for (uint32_t k = 0; k < K; ++k) trial_margin[(i - i0) * K + k] = margin[i * K + k] + c * st[slot[i] + k];
      }
      Loss::eval(trial_margin, &y[i0 * K], i1 - i0, K, b.loss.data(), &tg[i0 * K], &th[i0 * K], b.scratch.data());
      double sum = 0.0;
      for (size_t i = i0; i < i1; ++i) sum += w[i] * b.loss[i - i0];
      chunk_loss_[chunk] = sum;
    });
    return total_loss() / r.weight_sum;
  }

  /// The full step of a loss without a line search (squared loss, one output): moves the margins by step[slot[i]]
  /// and computes the loss and its derivative there in the same pass. The same operations as data_loss(step, 1.0)
  /// followed by accept(step, 1.0), so the same bits, with one pass over the observations instead of two.
  double full_step(const std::vector<double>& step) {
    static_assert(!Loss::line_search && Loss::unit_curvature, "for the squared loss");
    const FitObservations& r = f_.train;
    double* margin = margin_.data();
    double* g = g_.data();
    const double* st = step.data();
    const double* y = r.y.data();
    const double* w = r.weight.data();
    const uint32_t* slot = slot_.data();
    for_each_item(f_.threads, chunks_, [&, margin, g, st, y, w, slot](size_t chunk) {
      full_step_chunk(margin, g, st, y, w, slot, chunk * fit_chunk, std::min(r.n, (chunk + 1) * fit_chunk),
                      chunk_loss_[chunk]);
    });
    return total_loss() / r.weight_sum;
  }

  /// Moves the margins by c * step[slot[i] + k] (none for c = 0) and makes the trial derivatives the current ones.
  /// After data_loss(step, c) with a line search, the trial margins are those margins already: they become the
  /// current ones (the same values, so the same bits, without another pass).
  void accept(const std::vector<double>& step, double c) {
    const uint32_t K = f_.n_outputs;
    if constexpr (Loss::line_search) {
      if (c != 0.0) margin_.swap(trial_margin_);
      g_.swap(trial_g_);
      h_.swap(trial_h_);
      return;
    }
    if (c != 0.0) {
      double* margin = margin_.data();
      const double* st = step.data();
      const uint32_t* slot = slot_.data();
      each_observation([=](size_t i) {
        for (uint32_t k = 0; k < K; ++k) margin[i * K + k] += c * st[slot[i] + k];
      });
    }
    g_.swap(trial_g_);
    h_.swap(trial_h_);
  }

 private:
  /// Calls f(i) for every training observation, chunk by chunk on the fit's threads.
  template <class F>
  void each_observation(F f) {
    const size_t n = f_.train.n;
    for_each_item(f_.threads, chunks_, [&](size_t c) {
      const size_t i1 = std::min(n, (c + 1) * fit_chunk);
      for (size_t i = c * fit_chunk; i < i1; ++i) f(i);
    });
  }

  /// margin_from_theta for observations [i0, i1), with the same additions in the same order.
  static void start_margins(const FitData& f, const double* __restrict theta, const uint8_t* __restrict leaf,
                            double* __restrict margin, size_t i0, size_t i1) {
    const uint32_t K = f.n_outputs, T = f.n_trees;
    const uint32_t* __restrict leaf_begin = f.leaf_begin;
    for (size_t i = i0; i < i1; ++i) {
      double* m = margin + i * K;
      const uint8_t* x = leaf + i * T;
      for (uint32_t k = 0; k < K; ++k) m[k] = theta[f.total + k];
      for (uint32_t t = 0; t < T; ++t) {
        const double* lv = theta + leaf_begin[t] + static_cast<size_t>(x[t]) * K;
        for (uint32_t k = 0; k < K; ++k) m[k] += lv[k];
      }
    }
  }

  /// The weight sums of one tree's leaves (sums[leaf * n_outputs]), the observations in order; leaf[i * stride] is
  /// observation i's leaf.
  static void add_weights(const double* __restrict w, const uint8_t* __restrict leaf, size_t stride, size_t n,
                          double* __restrict sums, uint32_t n_outputs) {
    for (size_t i = 0; i < n; ++i) sums[size_t{leaf[i * stride]} * n_outputs] += w[i];
  }

  /// full_step for observations [i0, i1); the arrays do not overlap, which lets the compiler keep the loads ahead.
  static void full_step_chunk(double* __restrict margin, double* __restrict g, const double* __restrict step,
                              const double* __restrict y, const double* __restrict w, const uint32_t* __restrict slot,
                              size_t i0, size_t i1, double& loss) {
    double sum = 0.0;
    for (size_t i = i0; i < i1; ++i) {
      margin[i] += 1.0 * step[slot[i]];
      const double d = margin[i] - y[i];
      g[i] = d;
      sum += w[i] * (0.5 * d * d);
    }
    loss = sum;
  }

  /// The sum of the chunks' losses, in chunk order.
  double total_loss() const {
    double sum = 0.0;
    for (const double l : chunk_loss_) sum += l;
    return sum;
  }

  const FitData& f_;
  size_t chunks_ = 1;
  // F: the margins; g, h: the loss derivatives at F. trial_g, trial_h: the derivatives at the margins of the last
  // data_loss call.
  std::vector<double> margin_, g_, h_, trial_g_, trial_h_;
  std::vector<double> trial_margin_;  // with a line search: the margins of the last data_loss call
  std::vector<double> chunk_loss_, chunk_grad_, chunk_curv_;  // per chunk
  std::vector<uint32_t> slot_;
  std::vector<double> weight_sums_;
  std::vector<uint8_t> leaf_by_tree_;  // the leaf indices tree-major, for fits of several sweeps (or empty)
};

/// TreeNewton on the device: the same steps as tree_newton, with every sweep on the device (see
/// cuda::DeviceFit::newton_sweep), so the host waits for it once per sweep.
template <class Loss>
RunResult tree_newton_on_device(const FitData& f, std::vector<double>& theta) {
  const double pen = penalty(f, theta);
  const double objective_start =
      f.device->newton_start(theta.data(), f.anchor.data(), f.lambda, Loss::line_search, f.train.weight_sum, pen) + pen;
  double objective = objective_start;
  FitLoop loop(f.stop, theta, objective_start);
  while (loop.running()) {
    const double objective_before = objective;
    objective = f.device->newton_sweep(theta.data());
    if (!loop.step(theta, objective_before, objective, hold_for_stop<Loss>(f, theta))) break;
  }
  loop.restore_best(theta);
  return loop.result(objective_start);
}

/// TreeNewton. The blocks are the trees and, as block T, the bias (one leaf,
/// no penalty). A block's step is Newton's with the exact diagonal curvature
/// (each observation is in exactly one leaf of a tree); Logistic and Softmax halve it
/// while the objective increases (up to 10 times, else no step). The margins
/// of all observations are kept, and so are the loss derivatives at them: the loss at
/// an accepted step is evaluated with its derivatives, which the next block
/// sums. So a block step evaluates the loss once per observation (plus once per halving).
template <class Loss>
RunResult tree_newton(const FitData& f, std::vector<double>& theta) {
  if (f.device) return tree_newton_on_device<Loss>(f, theta);
  const uint32_t n_outputs = f.n_outputs, T = f.n_trees;
  const double weight_sum = f.train.weight_sum;
  NewtonPasses<Loss> passes(f, theta);
  const std::vector<double> no_step(n_outputs, 0.0);
  passes.begin_block(T);
  double data = passes.data_loss(no_step, 0.0);
  passes.accept(no_step, 0.0);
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
      passes.begin_block(b);
      passes.sums(off, len, grad, curv);
      const double lam = is_bias ? 0.0 : f.lambda;
      step.resize(len);
      for (size_t j = 0; j < len; ++j) {
        const double Gj = grad[j] / weight_sum + lam * (is_bias ? 0.0 : theta[off + j] - f.anchor[off + j]);
        const double Hj = curv[j] / weight_sum + lam;
        step[j] = Hj != 0.0 ? -Gj / Hj : 0.0;
      }
      if constexpr (!Loss::line_search) {
        // The squared loss takes every full step (one output: regression).
        const double data_c = passes.full_step(step);
        double pen_c = pen;
        for (size_t j = 0; is_bias == false && j < len; ++j) {
          const double d0 = theta[off + j] - f.anchor[off + j];
          const double d1 = d0 + 1.0 * step[j];
          pen_c += 0.5 * lam * (d1 * d1 - d0 * d0);
        }
        for (size_t j = 0; j < len; ++j) theta[off + j] += 1.0 * step[j];
        data = data_c;
        pen = pen_c;
        continue;
      }
      for (int bt = 0; bt <= (Loss::line_search ? 10 : 0); ++bt) {
        const double c = std::ldexp(1.0, -bt);
        const double data_c = passes.data_loss(step, c);
        double pen_c = pen;
        for (size_t j = 0; is_bias == false && j < len; ++j) {
          const double d0 = theta[off + j] - f.anchor[off + j];
          const double d1 = d0 + c * step[j];
          pen_c += 0.5 * lam * (d1 * d1 - d0 * d0);
        }
        if (!Loss::line_search || data_c + pen_c <= data + pen) {
          for (size_t j = 0; j < len; ++j) theta[off + j] += c * step[j];
          passes.accept(step, c);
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
  return loop.result(objective_start);
}

// ---------------------------------------------------------------------------
// Gradient descent and Adam: one pass gives the objective and its gradient;
// the optimizers step from the pass sums (see fit.hpp).

/// The iteration loop of gradient descent and Adam: J at the start from one
/// pass, then `iteration(sums, J)` until the stop rule ends. An iteration
/// moves theta, leaves the pass sums at the new theta in `sums` and returns
/// the new J. With a holdout the best iterate is put back into theta.
template <class Loss, class Iteration>
RunResult pass_loop(const FitData& f, std::vector<double>& theta, Iteration iteration) {
  PassSums sums = sum_pass<Loss>(f, theta);
  const double objective_start = objective_at(f, sums, theta);
  double objective = objective_start;
  FitLoop loop(f.stop, theta, objective_start);
  while (loop.running()) {
    const double objective_before = objective;
    objective = iteration(sums, objective_before);
    if (!loop.step(theta, objective_before, objective, hold_for_stop<Loss>(f, theta))) break;
  }
  loop.restore_best(theta);
  return loop.result(objective_start);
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
RunResult gradient_descent(const FitData& f, std::vector<double>& theta, double lr) {
  double eta = lr;
  return pass_loop<Loss>(f, theta, [&](PassSums& sums, double objective) {
    const std::vector<double> grad = gradient(f, sums, theta);
    for (int bt = 0; bt <= 30; ++bt, eta *= 0.5) {
      std::vector<double> trial(theta.size());
      for (size_t j = 0; j < trial.size(); ++j) trial[j] = theta[j] - eta * grad[j];
      PassSums ts = sum_pass<Loss>(f, trial);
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
/// step per pass. The state in `st` goes in and comes out, so a later run (the
/// next lambda of a path, or `update`) continues where this one ended.
template <class Loss>
RunResult adam(const FitData& f, std::vector<double>& theta, Adam& st) {
  const size_t P = f.total + f.n_outputs;
  if (st.m.size() != P || st.v.size() != P) {  // no usable state: start fresh
    st.m.assign(P, 0.0);
    st.v.assign(P, 0.0);
    st.t = 0;
  }
  const double eta = st.learning_rate;
  const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  return pass_loop<Loss>(f, theta, [&](PassSums& sums, double) {
    const std::vector<double> grad = gradient(f, sums, theta);
    ++st.t;
    const double c1 = 1.0 - integer_power(b1, st.t);
    const double c2 = 1.0 - integer_power(b2, st.t);
    for (size_t j = 0; j < P; ++j) {
      st.m[j] = b1 * st.m[j] + (1.0 - b1) * grad[j];
      st.v[j] = b2 * st.v[j] + (1.0 - b2) * grad[j] * grad[j];
      theta[j] -= eta * (st.m[j] / c1) / (std::sqrt(st.v[j] / c2) + eps);
    }
    sums = sum_pass<Loss>(f, theta);
    return objective_at(f, sums, theta);
  });
}

}  // namespace

double holdout_loss_at(Task task, const FitData& d, std::span<const double> theta) {
  return with_loss(task, [&](auto loss) { return holdout_loss<decltype(loss)>(d, theta); });
}

RunResult minimize(Task task, const FitData& d, Optimizer& optimizer, std::vector<double>& theta) {
  return with_loss(task, [&](auto loss) {
    using Loss = decltype(loss);
    if (Adam* a = std::get_if<Adam>(&optimizer)) return adam<Loss>(d, theta, *a);
    if (const GradientDescent* g = std::get_if<GradientDescent>(&optimizer)) {
      return gradient_descent<Loss>(d, theta, g->learning_rate);
    }
    return tree_newton<Loss>(d, theta);
  });
}

}  // namespace boxwood
