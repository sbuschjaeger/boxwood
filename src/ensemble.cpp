#include "boxwood/ensemble.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <type_traits>

#include "cityhash.hpp"
#include "kernel_tables.hpp"
#include "kernels/backend.hpp"
#include "kernels/kernels.hpp"
#include "thread_pool.hpp"

namespace boxwood {

namespace {

/// A partial vector group of at least this many observations is padded to a
/// full group instead of running through the scalar code.
constexpr size_t kMinPadded = 8;
/// Prediction starts a thread only for at least this many blocks.
constexpr size_t kMinBlocksPerThread = 4;

/// The int8 quantization of the leaf values w (all trees, leaf_begin gives
/// each tree's range), the only place the int8 rule lives. The trees form
/// blocks of kInt8TreeBlock; M = the largest |w| of a block, s = M / 127 (1 if
/// M is 0). Tree t of the block gets the step s / 2^d with the largest d <= 7
/// for which its largest |w| is at most M / 2^d, so a tree with small leaves
/// gets a finer step, and the codes round-half-away-from-zero(w / step)
/// clamped to [-127, 127]. Writes the codes to `q` and the steps to `step`.
void quantize_leaves(std::span<const float> w, std::span<const uint32_t> leaf_begin,
                     std::vector<int8_t>& q, std::vector<float>& step) {
  const size_t T = leaf_begin.size() - 1;
  std::vector<float> tree_max(T, 0.0f);
  for (size_t t = 0; t < T; ++t) {
    for (size_t j = leaf_begin[t]; j < leaf_begin[t + 1]; ++j) {
      tree_max[t] = std::max(tree_max[t], std::fabs(w[j]));
    }
  }
  q.resize(w.size());
  step.resize(T);
  for (size_t t0 = 0; t0 < T; t0 += kInt8TreeBlock) {
    const size_t t1 = std::min<size_t>(t0 + kInt8TreeBlock, T);
    const float M = *std::max_element(tree_max.begin() + t0, tree_max.begin() + t1);
    const float s = M > 0.0f ? M / 127.0f : 1.0f;
    for (size_t t = t0; t < t1; ++t) {
      int d = 0;
      while (d < 7 && tree_max[t] <= std::ldexp(M, -(d + 1))) ++d;
      step[t] = std::ldexp(s, -d);
      for (size_t j = leaf_begin[t]; j < leaf_begin[t + 1]; ++j) {
        const long r = std::lround(w[j] / step[t]);  // rounds half away from zero
        q[j] = static_cast<int8_t>(std::min<long>(std::max<long>(r, -127), 127));
      }
    }
  }
}

/// Grows v to at least n values (never shrinks it, so a reused buffer stops allocating).
template <class T>
void grow(std::vector<T>& v, size_t n) {
  if (v.size() < n) v.resize(n);
}

/// Checks the categorical columns of X (n_categorical spans of n values, or
/// dictionary-encoded: n_categorical spans of n codes, each less than its
/// dictionary's size). For a dictionary-encoded X, writes the hash of every
/// dictionary entry to hashes[c] (so each distinct value is hashed once) and
/// returns true.
bool dictionary_hashes(const Batch& X, size_t n_categorical, std::vector<std::vector<int32_t>>& hashes) {
  BW_CHECK(X.categorical.size() == n_categorical, "X.categorical size does not match n_categorical");
  if (X.categorical_codes.empty()) {
    for (const std::span<const std::string_view>& col : X.categorical) {
      BW_CHECK(col.size() == X.n, "a categorical column does not have n values");
    }
    return false;
  }
  BW_CHECK(X.categorical_codes.size() == n_categorical,
           "X.categorical_codes size does not match n_categorical");
  grow(hashes, n_categorical);
  for (size_t c = 0; c < n_categorical; ++c) {
    const std::span<const uint32_t> codes = X.categorical_codes[c];
    const size_t size = X.categorical[c].size();
    BW_CHECK(codes.size() == X.n, "a categorical code column does not have n codes");
    BW_CHECK(std::all_of(codes.begin(), codes.end(), [&](uint32_t code) { return code < size; }),
             "a categorical code is not less than its dictionary's size");
    hashes[c].clear();
    for (const std::string_view value : X.categorical[c]) hashes[c].push_back(static_cast<int32_t>(cat_hash(value)));
  }
  return true;
}

/// The workspace of predict_margin, predict and leaf_index without one: one per
/// thread, shared by all ensembles.
Workspace& thread_workspace() {
  thread_local Workspace ws;
  return ws;
}

}  // namespace

/// The buffers of one thread of a prediction call: the codes and categorical
/// hashes of a block, the zero-padded copies of a block's input and output, and
/// the kernels' scratch.
struct ThreadBuffers {
  std::vector<uint8_t> codes;
  std::vector<int32_t> hashes;
  std::vector<float> x_pad;
  std::vector<double> margins_pad;
  std::vector<uint8_t> leaves_pad;
  std::vector<uint64_t> level;
  std::vector<uint8_t> conds;
  std::vector<uint64_t> masks;
  std::vector<double> margins;
  std::vector<uint8_t> leaves;
  std::vector<int32_t> sums;

  /// Grows the buffers to what a block of the model `v` needs.
  void fit(const OTEView& v) {
    grow(codes, kBlockSize * v.n_features);
    grow(hashes, kBlockSize * v.n_categorical);
    grow(x_pad, kBlockSize * v.n_numeric);
    grow(margins_pad, kBlockSize * v.K);
    grow(leaves_pad, kBlockSize * v.n_trees);
    grow(level, (size_t{v.max_projection} + 1) * kBlockSize);
    grow(conds, size_t{32} * v.n_conds);
    grow(masks, size_t{v.n_conds});
    grow(margins, size_t{64} * v.K);
    grow(leaves, (size_t{v.n_trees} + 7) / 8 * 8);
    grow(sums, kBlockSize * v.K);
  }

  BlockScratch scratch() {
    return {level.data(), conds.data(), masks.data(), margins.data(), leaves.data(), sums.data()};
  }

  /// The padded output buffer of an output of type T.
  template <class T>
  std::vector<T>& out_pad() {
    if constexpr (std::is_same_v<T, double>) {
      return margins_pad;
    } else {
      return leaves_pad;
    }
  }
};

struct WorkspaceBuffers {
  std::vector<std::vector<int32_t>> dict_hash;  // per categorical column of a dictionary-encoded batch
  std::vector<ThreadBuffers> threads;           // one per thread of a call
};

Workspace::Workspace() : buffers_(std::make_unique<WorkspaceBuffers>()) {}
Workspace::~Workspace() = default;
Workspace::Workspace(Workspace&&) noexcept = default;
Workspace& Workspace::operator=(Workspace&&) noexcept = default;

void ObliviousTreeEnsemble::rebuild_derived() { tables_ = std::make_shared<const KernelTables>(*this); }

OTEView ObliviousTreeEnsemble::view() const {
  const KernelTables& t = *tables_;
  OTEView v;
  v.K = K_;
  v.n_trees = static_cast<uint32_t>(depth_.size());
  v.n_numeric_features = static_cast<uint32_t>(numeric_column_.size());
  v.n_features = v.n_numeric_features + static_cast<uint32_t>(onehot_column_.size()) +
                 static_cast<uint32_t>(ctr_table_.size());
  v.n_numeric = n_numeric_;
  v.n_categorical = n_categorical_;
  v.numeric_column = numeric_column_.data();
  v.border_begin = t.border_begin.data();
  v.border_heap = t.border_heap.data();
  v.nan_high = nan_high_.data();
  v.n_onehot = static_cast<uint32_t>(onehot_column_.size());
  v.onehot_column = onehot_column_.data();
  v.onehot_value_begin = t.onehot_value_begin.data();
  v.onehot_values = onehot_values_.data();
  v.n_projections = static_cast<uint32_t>(proj_size_.size());
  v.max_projection = t.max_projection;
  v.proj_elem_begin = t.proj_elem_begin.data();
  v.elem_kind = elem_kind_.data();
  v.elem_column = elem_column_.data();
  v.elem_border = elem_border_.data();
  v.elem_nan_high = elem_nan_high_.data();
  v.elem_value = elem_value_.data();
  v.n_tables = static_cast<uint32_t>(table_projection_.size());
  v.table_projection = table_projection_.data();
  v.table_slot_begin = t.table_slot_begin.data();
  v.table_slot_keys = t.table_slot_keys.data();
  v.table_empty_key = t.table_empty_key.data();
  v.table_ctr_begin = t.table_ctr_begin.data();
  v.table_ctrs = t.table_ctrs.data();
  v.table_order = t.table_order.data();
  v.table_shared = t.table_shared.data();
  v.n_ctr = static_cast<uint32_t>(ctr_table_.size());
  v.ctr_table = ctr_table_.data();
  v.ctr_slot_code_begin = t.ctr_slot_code_begin.data();
  v.ctr_slot_codes = t.ctr_slot_codes.data();
  v.depth = depth_.data();
  v.split_begin = t.split_begin.data();
  v.n_conds = static_cast<uint32_t>(t.cond_feature.size());
  v.cond_feature = t.cond_feature.data();
  v.cond_kind = t.cond_kind.data();
  v.cond_arg = t.cond_arg.data();
  v.split_cond = t.split_cond.data();
  v.slot_feature = t.slot_feature.empty() ? nullptr : t.slot_feature.data();
  v.slot_arg = t.slot_arg.data();
  v.slot_eq = t.slot_eq.data();
  v.leaf_type = leaf_type_;
  v.tree_mult = t.tree_mult.data();
  v.block_unit = t.block_unit.data();
  v.leaves_by_output = t.leaves_by_output.data();
  v.leaves_q_by_output = t.leaves_q_by_output.data();
  v.leaf_out_begin = t.leaf_out_begin.data();
  return v;
}

template <class T, class Kernel>
void ObliviousTreeEnsemble::for_each_block(const Batch& X, std::span<T> out, size_t out_per_obs, Workspace& ws,
                                          Kernel kernel) const {
  BW_CHECK(X.numeric.size() == X.n * n_numeric_, "X.numeric size does not match n * n_numeric");
  WorkspaceBuffers& w = *ws.buffers_;
  const bool dict = dictionary_hashes(X, n_categorical_, w.dict_hash);
  BW_CHECK(out.size() == X.n * out_per_obs, "output size does not match the number of observations");
  const Backend& be = backend_ != nullptr ? *backend_ : best_backend();
  const OTEView v = view();
  // Observations are encoded in blocks of kBlockSize, so the codes stay in cache for the
  // kernel. Each block writes only its own observations of the output, so threads can
  // take contiguous ranges of blocks, each with its own buffers.
  const auto run = [&](size_t thread, size_t block_begin, size_t block_end) {
    ThreadBuffers& buf = w.threads[thread];
    buf.fit(v);
    const BlockScratch scratch = buf.scratch();
    T* out_pad = buf.out_pad<T>().data();
    for (size_t i0 = block_begin * kBlockSize; i0 < std::min(X.n, block_end * kBlockSize); i0 += kBlockSize) {
      const size_t b = std::min(kBlockSize, X.n - i0);
      const float* Xb = X.numeric.data() + i0 * n_numeric_;
      T* out_b = out.data() + i0 * out_per_obs;
      // The SIMD kernels run observations that do not fill a vector group through the
      // scalar code, which is many times slower per observation. A partial group of
      // at least 8 observations is cheaper as a full group: the block is padded with
      // zero observations, and only the real observations are copied out.
      const size_t partial = b % be.group_size;
      const size_t n_obs = partial >= kMinPadded ? b + be.group_size - partial : b;
      if (n_obs != b) {
        std::copy(Xb, Xb + b * n_numeric_, buf.x_pad.begin());
        std::fill(buf.x_pad.begin() + b * n_numeric_, buf.x_pad.begin() + n_obs * n_numeric_, 0.0f);
        Xb = buf.x_pad.data();
      }
      // The backends see no strings: each categorical value goes in as its hash
      // (padding observations get hash 0).
      int32_t* hashes = buf.hashes.data();
      std::fill(hashes, hashes + n_obs * n_categorical_, 0);
      for (size_t c = 0; c < n_categorical_; ++c) {
        for (size_t i = 0; i < b; ++i) {
          hashes[i * n_categorical_ + c] = dict ? w.dict_hash[c][X.categorical_codes[c][i0 + i]]
                                                : static_cast<int32_t>(cat_hash(X.categorical[c][i0 + i]));
        }
      }
      be.encode(v, Xb, hashes, n_obs, scratch, buf.codes.data());
      kernel(be, v, buf.codes.data(), n_obs, scratch, n_obs != b ? out_pad : out_b);
      if (n_obs != b) std::copy(out_pad, out_pad + b * out_per_obs, out_b);
    }
  };
  // At least 4 blocks per thread, so starting a thread costs little next to
  // its work.
  const size_t blocks = (X.n + kBlockSize - 1) / kBlockSize;
  const size_t n_threads = std::clamp<size_t>(blocks / kMinBlocksPerThread, 1, threads_);
  if (w.threads.size() < n_threads) w.threads.resize(n_threads);
  if (n_threads == 1) {
    run(0, 0, blocks);
    return;
  }
  // Part t of the call runs on thread t of the pool (0 = this thread) with the
  // buffers of thread t of the workspace.
  struct Call {
    const decltype(run)& part;
    size_t blocks, n_threads;
  } call{run, blocks, n_threads};
  pool_->run(static_cast<unsigned>(n_threads), [](void* ctx, unsigned t) {
    const Call& c = *static_cast<const Call*>(ctx);
    c.part(t, c.blocks * t / c.n_threads, c.blocks * (t + 1) / c.n_threads);
  }, &call);
}

void ObliviousTreeEnsemble::predict_margin(const Batch& X, std::span<double> out) const {
  predict_margin(X, out, thread_workspace());
}

void ObliviousTreeEnsemble::predict_margin(const Batch& X, std::span<double> out, Workspace& ws) const {
  for_each_block(X, out, K_, ws,
                 [&](const Backend& be, const OTEView& v, const uint8_t* codes, size_t n_obs, const BlockScratch& s,
                     double* margins) {
                   for (size_t i = 0; i < n_obs; ++i) std::copy(bias_.begin(), bias_.end(), margins + i * K_);
                   be.accumulate(v, codes, n_obs, s, margins);
                 });
}

void ObliviousTreeEnsemble::predict(const Batch& X, std::span<double> out) const {
  predict(X, out, thread_workspace());
}

void ObliviousTreeEnsemble::predict(const Batch& X, std::span<double> out, Workspace& ws) const {
  predict_margin(X, out, ws);
  switch (task_) {
    case Task::Regression:
      break;
    case Task::Binary:
      for (double& m : out) m = 1.0 / (1.0 + std::exp(-m));
      break;
    case Task::Multiclass:
      for (size_t i = 0; i < X.n; ++i) {
        double* m = out.data() + i * K_;
        const double mx = *std::max_element(m, m + K_);
        double sum = 0.0;
        for (uint32_t k = 0; k < K_; ++k) {
          m[k] = std::exp(m[k] - mx);
          sum += m[k];
        }
        for (uint32_t k = 0; k < K_; ++k) m[k] /= sum;
      }
      break;
  }
}

void ObliviousTreeEnsemble::leaf_index(const Batch& X, std::span<uint8_t> out) const {
  leaf_index(X, out, thread_workspace());
}

void ObliviousTreeEnsemble::leaf_index(const Batch& X, std::span<uint8_t> out, Workspace& ws) const {
  for_each_block(X, out, depth_.size(), ws,
                 [](const Backend& be, const OTEView& v, const uint8_t* codes, size_t n_obs, const BlockScratch& s,
                    uint8_t* leaves) { be.leaf_index(v, codes, n_obs, s, leaves); });
}

Workspace ObliviousTreeEnsemble::make_workspace() const {
  Workspace ws;
  const OTEView v = view();
  ws.buffers_->threads.resize(threads_);
  for (ThreadBuffers& buf : ws.buffers_->threads) buf.fit(v);
  return ws;
}

void ObliviousTreeEnsemble::set_backend(std::string_view name) {
  if (name.empty()) {
    backend_ = nullptr;  // best_backend()
    return;
  }
  const Backend* b = find_backend(name);
  BW_CHECK(b != nullptr, "unknown or unavailable backend: " + std::string(name));
  backend_ = b;
}

void ObliviousTreeEnsemble::set_threads(unsigned n) {
  threads_ = n != 0 ? n : std::max(1u, std::thread::hardware_concurrency());
  pool_ = threads_ > 1 ? std::make_shared<ThreadPool>(threads_ - 1) : nullptr;
}

double ObliviousTreeEnsemble::leaf_value(size_t j, size_t tree) const {
  if (leaf_type_ == LeafType::Int8) return static_cast<double>(leaves_q_[j]) * leaf_scale_[tree];
  return leaves_[j];
}

std::vector<float> ObliviousTreeEnsemble::float_leaves() const {
  std::vector<float> w(tables_->leaf_begin.back());
  for (size_t t = 0; t < depth_.size(); ++t) {
    for (size_t j = tables_->leaf_begin[t]; j < tables_->leaf_begin[t + 1]; ++j) w[j] = static_cast<float>(leaf_value(j, t));
  }
  return w;
}

void ObliviousTreeEnsemble::store_leaves(std::vector<float> w) {
  if (leaf_type_ == LeafType::Int8) {
    // The tree ranges of w follow depth_, which can be newer than the tables.
    const std::vector<uint32_t> begin =
        prefix_sums(depth_.size(), [&](size_t t) { return (size_t{1} << depth_[t]) * K_; });
    quantize_leaves(w, begin, leaves_q_, leaf_scale_);
    leaves_.clear();
  } else {
    leaves_ = std::move(w);
    leaves_q_.clear();
    leaf_scale_.clear();
  }
  rebuild_derived();
}

void ObliviousTreeEnsemble::set_leaf_type(LeafType type) {
  std::vector<float> w = float_leaves();
  leaf_type_ = type;
  store_leaves(std::move(w));
}


Info ObliviousTreeEnsemble::info() const {
  Info i;
  i.task = task_;
  i.n_outputs = n_outputs();
  i.n_numeric = n_numeric_;
  i.n_categorical = n_categorical_;
  i.n_trees = n_trees();
  i.n_splits = static_cast<uint32_t>(split_feature_.size());
  i.tree_bytes = 0;
  for (const uint8_t d : depth_) i.tree_bytes += tree_bytes(d);
  i.leaf_type = leaf_type_;
  i.numeric_flat_index = numeric_flat_index_;
  i.categorical_flat_index = categorical_flat_index_;
  i.fit_lambda = fit_lambda_;
  i.fit_sigma = fit_sigma_;
  i.fit_optimizer = std::isnan(fit_lambda_)
      ? std::string()
      : optimizer_name(static_cast<OptimizerKind>(fit_optimizer_));
  return i;
}

const char* optimizer_name(OptimizerKind kind) {
  switch (kind) {
    case OptimizerKind::Adam:
      return "adam";
    case OptimizerKind::GradientDescent:
      return "gradient_descent";
    case OptimizerKind::TreeNewton:
      break;
  }
  return "tree_newton";
}

std::vector<double> ObliviousTreeEnsemble::leaves(uint32_t tree) const {
  BW_CHECK(tree < depth_.size(), "tree index out of range");
  std::vector<double> out;
  for (size_t j = tables_->leaf_begin[tree]; j < tables_->leaf_begin[tree + 1]; ++j) out.push_back(leaf_value(j, tree));
  return out;
}

std::vector<double> ObliviousTreeEnsemble::bias() const { return bias_; }

std::vector<ObliviousTreeEnsemble::Split> ObliviousTreeEnsemble::splits(uint32_t tree) const {
  BW_CHECK(tree < depth_.size(), "tree index out of range");
  const uint32_t F = static_cast<uint32_t>(numeric_column_.size());
  const uint32_t G = static_cast<uint32_t>(onehot_column_.size());
  std::vector<Split> out;
  for (uint32_t s = tables_->split_begin[tree]; s < tables_->split_begin[tree + 1]; ++s) {
    // split_feature_ counts split features; report the source and the index of
    // the feature inside that source.
    const uint32_t f = split_feature_[s];
    if (f < F) {
      out.push_back(Split{0, numeric_column_[f], split_kind_[s], split_arg_[s]});
    } else if (f < F + G) {
      out.push_back(Split{1, onehot_column_[f - F], split_kind_[s], split_arg_[s]});
    } else {
      out.push_back(Split{2, f - F - G, split_kind_[s], split_arg_[s]});
    }
  }
  return out;
}

}  // namespace boxwood
