#pragma once

// The data of a leaf refit (FitData, in float64 and fit units), the losses, one
// pass over the observations, and minimize, which runs an optimizer on it.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "boxwood/refinable.hpp"
#include "cuda/device.hpp"
#include "thread_pool.hpp"

namespace boxwood {

/// The loss of a task with its gradient and curvature, one small struct per task. `eval` takes a batch of n
/// observations: from their margins and targets (n x n_outputs each, row-major) it writes the loss of each (n
/// values) and g = dloss/dF_k, h = d2loss/dF_k^2 (n x n_outputs); `scratch` holds n * n_outputs + n values. The
/// logistic and softmax losses use the exp and log of losses.hpp (the same bits on every CPU and system).
struct Squared {
  static constexpr bool line_search = false;    // the Newton step is exact
  static constexpr bool unit_curvature = true;  // h = 1 for every margin
  static void eval(const double* margin, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g,
                   double* h, double* scratch);
};

struct Logistic {
  static constexpr bool line_search = true;
  static constexpr bool unit_curvature = false;
  static void eval(const double* margin, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g,
                   double* h, double* scratch);
};

struct Softmax {
  static constexpr bool line_search = true;
  static constexpr bool unit_curvature = false;
  static void eval(const double* margin, const double* y, size_t n, uint32_t n_outputs, double* loss, double* g,
                   double* h, double* scratch);
};

/// The buffers of the loss of one chunk of observations (see fit_chunk), one set per thread: the margins, the
/// losses, the derivatives where the caller keeps none, and the scratch of Loss::eval.
struct ChunkBuffers {
  std::vector<double> margin, loss, g, h, scratch;
};

/// The calling thread's ChunkBuffers, with room for a chunk of n_outputs outputs.
inline ChunkBuffers& chunk_buffers(uint32_t n_outputs) {
  thread_local ChunkBuffers buffers;
  const size_t n = size_t{4096} * n_outputs;
  if (buffers.margin.size() < n) {
    buffers.margin.resize(n);
    buffers.loss.resize(4096);
    buffers.g.resize(n);
    buffers.h.resize(n);
    buffers.scratch.resize(n + 4096);
  }
  return buffers;
}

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

/// The threads of a CPU fit: the ensemble's pool (null: one thread) and their number (see set_threads).
struct FitThreads {
  ThreadPool* pool = nullptr;
  unsigned n = 1;
};

/// Calls f(item) for item = 0 .. n_items - 1, on up to the fit's threads, each taking a contiguous range. f must not
/// throw. The work of an item must not depend on which thread runs it, so the results do not depend on the threads.
template <class F>
void for_each_item(const FitThreads& threads, size_t n_items, F f) {
  const size_t parts = std::min<size_t>(threads.pool != nullptr ? threads.n : 1, n_items);
  if (parts <= 1) {
    for (size_t item = 0; item < n_items; ++item) f(item);
    return;
  }
  struct Call {
    const F& f;
    size_t n_items, parts;
  } call{f, n_items, parts};
  threads.pool->run(
      static_cast<unsigned>(parts),
      [](void* ctx, unsigned part) {
        const Call& c = *static_cast<const Call*>(ctx);
        for (size_t item = c.n_items * part / c.parts; item < c.n_items * (part + 1) / c.parts; ++item) c.f(item);
      },
      &call);
}

/// The observations of a chunk of a CPU fit. A sum over the observations adds those of each chunk in order, then
/// the chunks' sums in chunk order, so it depends on the number of observations only, not on the threads; a fit of
/// at most one chunk adds in observation order.
constexpr size_t fit_chunk = 4096;

/// The chunks of n observations (at least one).
inline size_t chunks_of(size_t n) { return std::max<size_t>(1, (n + fit_chunk - 1) / fit_chunk); }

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
  FitThreads threads;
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

/// The margins at theta of observations [i0, i1) (at most one chunk), into margin (row-major).
inline void chunk_margins(const FitData& f, const double* __restrict theta, const uint8_t* __restrict leaf, size_t i0,
                          size_t i1, double* __restrict margin) {
  const uint32_t K = f.n_outputs, T = f.n_trees;
  const uint32_t* __restrict leaf_begin = f.leaf_begin;
  for (size_t i = i0; i < i1; ++i) {
    double* m = margin + (i - i0) * K;
    const uint8_t* x = leaf + i * T;
    for (uint32_t k = 0; k < K; ++k) m[k] = theta[f.total + k];
    for (uint32_t t = 0; t < T; ++t) {
      const double* lv = theta + leaf_begin[t] + static_cast<size_t>(x[t]) * K;
      for (uint32_t k = 0; k < K; ++k) m[k] += lv[k];
    }
  }
}

/// The first part of a pass for observations [i0, i1): the losses and their derivatives at theta (into g and h,
/// the observations' rows); returns the weighted loss sum, in observation order.
template <class Loss>
inline double pass_chunk(const FitData& f, const double* theta, size_t i0, size_t i1, double* g, double* h) {
  const uint32_t K = f.n_outputs;
  const FitObservations& r = f.train;
  ChunkBuffers& b = chunk_buffers(K);
  chunk_margins(f, theta, r.leaf.data(), i0, i1, b.margin.data());
  Loss::eval(b.margin.data(), &r.y[i0 * K], i1 - i0, K, b.loss.data(), g + i0 * K, h + i0 * K, b.scratch.data());
  double sum = 0.0;
  for (size_t i = i0; i < i1; ++i) sum += r.weight[i] * b.loss[i - i0];
  return sum;
}

/// One pass over the training observations with parameters `theta`. First the loss and its derivatives of every
/// observation (in chunks, see fit_chunk), then the sums of the parameters: each thread takes a range of trees and
/// goes through the observations' rows, so each parameter adds its observations in observation order.
template <class Loss>
inline PassSums pass(const FitData& f, std::span<const double> theta) {
  const uint32_t K = f.n_outputs, T = f.n_trees;
  const FitObservations& r = f.train;
  const size_t n = r.n, chunks = chunks_of(n);
  PassSums out;
  out.g.assign(f.total + K, 0.0);
  out.h.assign(f.total + K, 0.0);
  out.weight_sum = r.weight_sum;
  if (f.threads.pool == nullptr || f.threads.n <= 1) {
    // One thread: one go per observation (its loss, then its sums), with the loss added per chunk as with threads,
    // so the bits are those of any number of threads.
    ChunkBuffers& b = chunk_buffers(K);
    for (size_t c = 0; c < chunks; ++c) {
      const size_t i0 = c * fit_chunk, i1 = std::min(n, (c + 1) * fit_chunk);
      chunk_margins(f, theta.data(), r.leaf.data(), i0, i1, b.margin.data());
      Loss::eval(b.margin.data(), &r.y[i0 * K], i1 - i0, K, b.loss.data(), b.g.data(), b.h.data(), b.scratch.data());
      double sum = 0.0;
      for (size_t i = i0; i < i1; ++i) {
        const double s = r.weight[i];
        const double* g = &b.g[(i - i0) * K];
        const double* h = &b.h[(i - i0) * K];
        sum += s * b.loss[i - i0];
        for (uint32_t t = 0; t < T; ++t) {
          const size_t base = f.leaf_begin[t] + static_cast<size_t>(r.leaf[i * T + t]) * K;
          for (uint32_t k = 0; k < K; ++k) {
            out.g[base + k] += s * g[k];
            out.h[base + k] += s * h[k];
          }
        }
        for (uint32_t k = 0; k < K; ++k) {
          out.g[f.total + k] += s * g[k];
          out.h[f.total + k] += s * h[k];
        }
      }
      out.loss += sum;
    }
    return out;
  }
  std::vector<double> g(n * K), h(n * K), chunk_loss(chunks, 0.0);
  for_each_item(f.threads, chunks, [&](size_t c) {
    chunk_loss[c] =
        pass_chunk<Loss>(f, theta.data(), c * fit_chunk, std::min(n, (c + 1) * fit_chunk), g.data(), h.data());
  });
  for (const double l : chunk_loss) out.loss += l;
  const size_t parts = std::min<size_t>(f.threads.pool != nullptr ? f.threads.n : 1, size_t{T} + 1);
  for_each_item(f.threads, parts, [&](size_t part) {
    const size_t t0 = (size_t{T} + 1) * part / parts, t1 = (size_t{T} + 1) * (part + 1) / parts;  // T: the bias
    const size_t trees_end = std::min<size_t>(t1, T);
    const bool bias = t1 > T;
    for (size_t i = 0; i < n; ++i) {
      const double s = r.weight[i];
      const uint8_t* row = &r.leaf[i * T];
      for (size_t t = t0; t < trees_end; ++t) {
        const size_t base = f.leaf_begin[t] + static_cast<size_t>(row[t]) * K;
        for (uint32_t k = 0; k < K; ++k) {
          out.g[base + k] += s * g[i * K + k];
          out.h[base + k] += s * h[i * K + k];
        }
      }
      if (bias) {
        for (uint32_t k = 0; k < K; ++k) {
          out.g[f.total + k] += s * g[i * K + k];
          out.h[f.total + k] += s * h[i * K + k];
        }
      }
    }
  });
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
