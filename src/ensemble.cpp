#include "boxwood/ensemble.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <type_traits>

#include "cityhash.hpp"
#include "cuda/device.hpp"
#include "kernel_tables.hpp"
#include "kernels/backend.hpp"
#include "kernels/kernels.hpp"
#include "thread_pool.hpp"

namespace boxwood {

namespace {

/// A partial vector group of at least this many observations is padded to a
/// full group instead of running through the scalar code.
constexpr size_t min_padded = 8;
/// Prediction starts a thread only for at least this many blocks.
constexpr size_t min_blocks_per_thread = 4;

/// The int8 quantization of the leaf values w (all trees, leaf_begin gives
/// each tree's range), the only place the int8 rule lives. The trees form
/// blocks of kInt8TreeBlock; M = the largest |w| of a block, s = M / 127 (1 if
/// M is 0). Tree t of the block gets the step s / 2^d with the largest d <= 7
/// for which its largest |w| is at most M / 2^d, so a tree with small leaves
/// gets a finer step, and the codes round-half-away-from-zero(w / step)
/// clamped to [-127, 127]. Writes the codes to `q` and the steps to `step`.
void quantize_leaves(std::span<const float> values, std::span<const uint32_t> leaf_begin, std::vector<int8_t>& q,
                     std::vector<float>& step) {
  const size_t T = leaf_begin.size() - 1;
  std::vector<float> tree_max(T, 0.0f);
  for (size_t t = 0; t < T; ++t) {
    for (size_t j = leaf_begin[t]; j < leaf_begin[t + 1]; ++j) {
      tree_max[t] = std::max(tree_max[t], std::fabs(values[j]));
    }
  }
  q.resize(values.size());
  step.resize(T);
  for (size_t t0 = 0; t0 < T; t0 += int8_tree_block) {
    const size_t t1 = std::min<size_t>(t0 + int8_tree_block, T);
    const float M = *std::max_element(tree_max.begin() + t0, tree_max.begin() + t1);
    const float s = M > 0.0f ? M / 127.0f : 1.0f;
    for (size_t t = t0; t < t1; ++t) {
      int d = 0;
      while (d < 7 && tree_max[t] <= std::ldexp(M, -(d + 1))) ++d;
      step[t] = std::ldexp(s, -d);
      for (size_t j = leaf_begin[t]; j < leaf_begin[t + 1]; ++j) {
        const long r = std::lround(values[j] / step[t]);  // rounds half away from zero
        q[j] = static_cast<int8_t>(std::min<long>(std::max<long>(r, -127), 127));
      }
    }
  }
}

/// Grows `values` to at least n values (never shrinks it, so a reused buffer stops allocating).
template <class T>
void grow(std::vector<T>& values, size_t n) {
  if (values.size() < n) values.resize(n);
}

/// Checks the categorical columns of batch (n_categorical spans of n values, or
/// dictionary-encoded: n_categorical spans of n codes, each less than its
/// dictionary's size). For a dictionary-encoded batch, writes the hash of every
/// dictionary entry to hashes[c] (so each distinct value is hashed once) and
/// returns true.
bool dictionary_hashes(const Batch& batch, size_t n_categorical, std::vector<std::vector<int32_t>>& hashes) {
  BW_CHECK(batch.categorical.size() == n_categorical, "batch.categorical size does not match n_categorical");
  if (batch.categorical_codes.empty()) {
    for (const std::span<const std::string_view>& col : batch.categorical) {
      BW_CHECK(col.size() == batch.n, "a categorical column does not have n values");
    }
    return false;
  }
  BW_CHECK(batch.categorical_codes.size() == n_categorical,
           "batch.categorical_codes size does not match n_categorical");
  grow(hashes, n_categorical);
  for (size_t c = 0; c < n_categorical; ++c) {
    const std::span<const uint32_t> codes = batch.categorical_codes[c];
    const size_t size = batch.categorical[c].size();
    BW_CHECK(codes.size() == batch.n, "a categorical code column does not have n codes");
    BW_CHECK(std::all_of(codes.begin(), codes.end(), [&](uint32_t code) { return code < size; }),
             "a categorical code is not less than its dictionary's size");
    hashes[c].clear();
    for (const std::string_view value : batch.categorical[c])
      hashes[c].push_back(static_cast<int32_t>(cat_hash(value)));
  }
  return true;
}

/// Observations per chunk of a call on the CUDA backend: a multiple of block_size, at most about 64 MB of codes
/// and 2^20 observations (fewer leave the GPU idle: each thread walks all trees of one observation).
size_t device_chunk(size_t n_features) {
  const size_t blocks =
      std::clamp<size_t>((size_t{64} << 20) / (block_size * std::max<size_t>(n_features, 1)), 1, 4096);
  return blocks * block_size;
}

/// The workspace of predict_margin, predict and leaf_index without one: one per
/// thread, shared by all ensembles.
Workspace& thread_workspace() {
  thread_local Workspace workspace;
  return workspace;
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
  std::vector<uint32_t> cat_codes;

  /// Grows the buffers to what a block of the model `view` needs.
  void fit(const OteView& view) {
    grow(codes, block_size * view.n_features);
    grow(hashes, block_size * view.n_categorical);
    grow(x_pad, block_size * view.n_numeric);
    grow(margins_pad, block_size * view.n_outputs);
    grow(leaves_pad, block_size * view.n_trees);
    grow(level, (size_t{view.max_projection} + 1) * block_size);
    grow(conds, size_t{32} * view.n_conds);
    grow(masks, size_t{view.n_conds});
    grow(margins, size_t{64} * view.n_outputs);
    grow(leaves, (size_t{view.n_trees} + 7) / 8 * 8);
    grow(sums, block_size * view.n_outputs);
    grow(cat_codes, block_size * view.n_categorical);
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
  // The CTR tables of a dictionary-encoded call looked up by combination (see CtrCombinations).
  std::vector<const int32_t*> dict_hash_ptr;
  std::vector<std::vector<uint32_t>> combination_slots;  // per table
  std::vector<const uint32_t*> combination_slot_ptr;     // per table, null: by hash
  std::vector<uint32_t> combination_stride;              // per projection element
};

namespace {

/// A table is looked up by combination if its projection has at most this share of the call's observations as
/// combinations (each costs a hash and a probe once, instead of every observation of the call).
constexpr size_t combinations_per_observation_divisor = 4;
/// ... and at most this many combinations.
constexpr size_t max_combinations = size_t{1} << 22;
/// A smaller call keeps the lookup by hash: finding the combinations costs more than it saves.
constexpr size_t min_combination_call = 2048;

/// For a dictionary-encoded batch: the tables whose projections have few combinations of values get the slot of
/// every combination (see CtrCombinations). Returns whether any table does.
bool prepare_combinations(const OteView& view, const Batch& batch, WorkspaceBuffers& buffers) {
  const uint32_t n_elements = view.proj_elem_begin[view.n_projections];
  grow(buffers.combination_stride, n_elements);
  grow(buffers.combination_slots, view.n_tables);
  buffers.combination_slot_ptr.assign(view.n_tables, nullptr);
  buffers.dict_hash_ptr.clear();
  for (const std::vector<int32_t>& h : buffers.dict_hash) buffers.dict_hash_ptr.push_back(h.data());
  bool any = false;
  for (uint32_t q = 0; q < view.n_tables; ++q) {
    const uint32_t p = view.table_projection[q];
    size_t count = 1;
    for (uint32_t e = view.proj_elem_begin[p]; e < view.proj_elem_begin[p + 1] && count <= max_combinations; ++e) {
      buffers.combination_stride[e] = static_cast<uint32_t>(count);
      count *= view.elem_kind[e] == 0 ? std::max<size_t>(batch.categorical[view.elem_column[e]].size(), 1) : 2;
    }
    if (count > max_combinations || count * combinations_per_observation_divisor > batch.n) continue;
    std::vector<uint32_t>& slots = buffers.combination_slots[q];
    grow(slots, count);
    scalar::ctr_combination_slots(view, q, buffers.dict_hash_ptr.data(), buffers.combination_stride.data(), count,
                                  slots.data());
    buffers.combination_slot_ptr[q] = slots.data();
    any = true;
  }
  return any;
}

}  // namespace

Workspace::Workspace() : buffers_(std::make_unique<WorkspaceBuffers>()) {}
Workspace::~Workspace() = default;
Workspace::Workspace(Workspace&&) noexcept = default;
Workspace& Workspace::operator=(Workspace&&) noexcept = default;

void ObliviousTreeEnsemble::rebuild_derived() { tables_ = std::make_shared<const KernelTables>(*this); }

OteView ObliviousTreeEnsemble::kernel_view() const {
  const KernelTables& t = *tables_;
  OteView view;
  view.n_outputs = n_outputs_;
  view.n_trees = static_cast<uint32_t>(depth_.size());
  view.n_numeric_features = static_cast<uint32_t>(numeric_column_.size());
  view.n_features =
      view.n_numeric_features + static_cast<uint32_t>(onehot_column_.size()) + static_cast<uint32_t>(ctr_table_.size());
  view.n_numeric = n_numeric_;
  view.n_categorical = n_categorical_;
  view.numeric_column = numeric_column_.data();
  view.border_begin = t.border_begin.data();
  view.border_heap = t.border_heap.data();
  view.nan_high = nan_high_.data();
  view.n_onehot = static_cast<uint32_t>(onehot_column_.size());
  view.onehot_column = onehot_column_.data();
  view.onehot_value_begin = t.onehot_value_begin.data();
  view.onehot_values = onehot_values_.data();
  view.n_projections = static_cast<uint32_t>(proj_size_.size());
  view.max_projection = t.max_projection;
  view.proj_elem_begin = t.proj_elem_begin.data();
  view.elem_kind = elem_kind_.data();
  view.elem_column = elem_column_.data();
  view.elem_border = elem_border_.data();
  view.elem_nan_high = elem_nan_high_.data();
  view.elem_value = elem_value_.data();
  view.n_tables = static_cast<uint32_t>(table_projection_.size());
  view.table_projection = table_projection_.data();
  view.table_slot_begin = t.table_slot_begin.data();
  view.table_slot_keys = t.table_slot_keys.data();
  view.table_empty_key = t.table_empty_key.data();
  view.table_ctr_begin = t.table_ctr_begin.data();
  view.table_ctrs = t.table_ctrs.data();
  view.table_order = t.table_order.data();
  view.table_shared = t.table_shared.data();
  view.n_ctr = static_cast<uint32_t>(ctr_table_.size());
  view.ctr_table = ctr_table_.data();
  view.ctr_slot_code_begin = t.ctr_slot_code_begin.data();
  view.ctr_slot_codes = t.ctr_slot_codes.data();
  view.depth = depth_.data();
  view.split_begin = t.split_begin.data();
  view.n_conds = static_cast<uint32_t>(t.cond_feature.size());
  view.cond_feature = t.cond_feature.data();
  view.cond_kind = t.cond_kind.data();
  view.cond_arg = t.cond_arg.data();
  view.split_cond = t.split_cond.data();
  view.slot_feature = t.slot_feature.empty() ? nullptr : t.slot_feature.data();
  view.slot_arg = t.slot_arg.data();
  view.slot_eq = t.slot_eq.data();
  view.leaf_type = leaf_type_;
  view.tree_mult = t.tree_mult.data();
  view.block_unit = t.block_unit.data();
  view.leaves_by_output = t.leaves_by_output.data();
  view.leaves_q_by_output = t.leaves_q_by_output.data();
  view.leaf_out_begin = t.leaf_out_begin.data();
  return view;
}

template <class T, class Kernel>
void ObliviousTreeEnsemble::for_each_block(const Batch& batch, std::span<T> out, size_t out_per_obs,
                                           Workspace& workspace, Kernel kernel) const {
  BW_CHECK(batch.numeric.size() == batch.n * n_numeric_, "batch.numeric size does not match n * n_numeric");
  BW_CHECK(!batch.numeric_on_device, "numeric data in device memory needs set_backend(\"cuda\")");
  WorkspaceBuffers& buffers = *workspace.buffers_;
  const bool dict = dictionary_hashes(batch, n_categorical_, buffers.dict_hash);
  BW_CHECK(out.size() == batch.n * out_per_obs, "output size does not match the number of observations");
  const Backend& backend = backend_ != nullptr && !backend_->device ? *backend_ : best_backend();
  const OteView view = kernel_view();
  const bool combinations =
      dict && view.n_tables > 0 && batch.n >= min_combination_call && prepare_combinations(view, batch, buffers);
  // Observations are encoded in blocks of kBlockSize, so the codes stay in cache for the
  // kernel. Each block writes only its own observations of the output, so threads can
  // take contiguous ranges of blocks, each with its own buffers.
  const auto run = [&](size_t thread, size_t block_begin, size_t block_end) {
    ThreadBuffers& thread_buffers = buffers.threads[thread];
    thread_buffers.fit(view);
    BlockScratch scratch = thread_buffers.scratch();
    if (combinations) {
      scratch.cat_codes = thread_buffers.cat_codes.data();
      scratch.combinations = CtrCombinations{buffers.combination_slot_ptr.data(), buffers.combination_stride.data()};
    }
    T* out_pad = thread_buffers.out_pad<T>().data();
    for (size_t i0 = block_begin * block_size; i0 < std::min(batch.n, block_end * block_size); i0 += block_size) {
      const size_t n_real = std::min(block_size, batch.n - i0);
      const float* block_rows = batch.numeric.data() + i0 * n_numeric_;
      T* out_b = out.data() + i0 * out_per_obs;
      // The SIMD kernels run observations that do not fill a vector group through the
      // scalar code, which is many times slower per observation. A partial group of
      // at least 8 observations is cheaper as a full group: the block is padded with
      // zero observations, and only the real observations are copied out.
      const size_t partial = n_real % backend.group_size;
      const size_t n_obs = partial >= min_padded ? n_real + backend.group_size - partial : n_real;
      if (n_obs != n_real) {
        std::copy(block_rows, block_rows + n_real * n_numeric_, thread_buffers.x_pad.begin());
        std::fill(thread_buffers.x_pad.begin() + n_real * n_numeric_, thread_buffers.x_pad.begin() + n_obs * n_numeric_,
                  0.0f);
        block_rows = thread_buffers.x_pad.data();
      }
      // The backends see no strings: each categorical value goes in as its hash
      // (padding observations get hash 0).
      int32_t* hashes = thread_buffers.hashes.data();
      std::fill(hashes, hashes + n_obs * n_categorical_, 0);
      for (size_t c = 0; c < n_categorical_; ++c) {
        for (size_t i = 0; i < n_real; ++i) {
          hashes[i * n_categorical_ + c] = dict ? buffers.dict_hash[c][batch.categorical_codes[c][i0 + i]]
                                                : static_cast<int32_t>(cat_hash(batch.categorical[c][i0 + i]));
        }
      }
      if (combinations) {  // the dictionary codes too (padding observations get code 0)
        uint32_t* codes = thread_buffers.cat_codes.data();
        std::fill(codes, codes + n_obs * n_categorical_, 0u);
        for (size_t c = 0; c < n_categorical_; ++c) {
          for (size_t i = 0; i < n_real; ++i) codes[i * n_categorical_ + c] = batch.categorical_codes[c][i0 + i];
        }
      }
      backend.encode(view, block_rows, hashes, n_obs, scratch, thread_buffers.codes.data());
      kernel(backend, view, thread_buffers.codes.data(), n_obs, scratch, n_obs != n_real ? out_pad : out_b);
      if (n_obs != n_real) std::copy(out_pad, out_pad + n_real * out_per_obs, out_b);
    }
  };
  // At least 4 blocks per thread, so starting a thread costs little next to
  // its work.
  const size_t blocks = (batch.n + block_size - 1) / block_size;
  const size_t n_threads = std::clamp<size_t>(blocks / min_blocks_per_thread, 1, threads_);
  if (buffers.threads.size() < n_threads) buffers.threads.resize(n_threads);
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
  pool_->run(
      static_cast<unsigned>(n_threads),
      [](void* ctx, unsigned t) {
        const Call& c = *static_cast<const Call*>(ctx);
        c.part(t, c.blocks * t / c.n_threads, c.blocks * (t + 1) / c.n_threads);
      },
      &call);
}

bool ObliviousTreeEnsemble::on_device() const { return backend_ != nullptr && backend_->device; }

template <class F>
void ObliviousTreeEnsemble::for_each_range(size_t n, size_t min_per_thread, F f) const {
  const size_t n_threads = std::clamp<size_t>(n / std::max<size_t>(min_per_thread, 1), 1, threads_);
  if (n_threads == 1) {
    f(size_t{0}, n);
    return;
  }
  struct Call {
    const F& part;
    size_t n, n_threads;
  } call{f, n, n_threads};
  pool_->run(
      static_cast<unsigned>(n_threads),
      [](void* ctx, unsigned t) {
        const Call& c = *static_cast<const Call*>(ctx);
        c.part(c.n * t / c.n_threads, c.n * (t + 1) / c.n_threads);
      },
      &call);
}

template <class T>
void ObliviousTreeEnsemble::device_call(const Batch& batch, std::span<T> out, size_t out_per_obs,
                                        Workspace& workspace) const {
  BW_CHECK(batch.numeric.size() == batch.n * n_numeric_, "batch.numeric size does not match n * n_numeric");
  WorkspaceBuffers& buffers = *workspace.buffers_;
  const bool dict = dictionary_hashes(batch, n_categorical_, buffers.dict_hash);
  BW_CHECK(out.size() == batch.n * out_per_obs, "output size does not match the number of observations");
  const OteView view = kernel_view();
  const cuda::DeviceModel& model = tables_->device_model(view);
  // The host hashes the categorical values; the device encodes the features and evaluates the trees.
  const size_t C = n_categorical_;
  const size_t chunk_size = device_chunk((n_numeric_ + C) * sizeof(float) + view.n_features);
  for (size_t c0 = 0; c0 < batch.n; c0 += chunk_size) {
    const size_t n = std::min(chunk_size, batch.n - c0);
    cuda::Chunk chunk{batch.numeric.data() + c0 * n_numeric_, batch.numeric_on_device, nullptr, n};
    if (C > 0) {
      int32_t* hashes = cuda::host_hashes(n * C);
      for_each_range(n, block_size * min_blocks_per_thread, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
          for (size_t c = 0; c < C; ++c) {
            hashes[i * C + c] = dict ? buffers.dict_hash[c][batch.categorical_codes[c][c0 + i]]
                                     : static_cast<int32_t>(cat_hash(batch.categorical[c][c0 + i]));
          }
        }
      });
      chunk.categorical_hashes = hashes;
    }
    if constexpr (std::is_same_v<T, double>) {
      cuda::accumulate(model, chunk, bias_.data(), out.data() + c0 * out_per_obs);
    } else {
      cuda::leaf_index(model, chunk, out.data() + c0 * out_per_obs);
    }
  }
}

void ObliviousTreeEnsemble::predict_margin(const Batch& batch, std::span<double> out) const {
  predict_margin(batch, out, thread_workspace());
}

void ObliviousTreeEnsemble::predict_margin(const Batch& batch, std::span<double> out, Workspace& workspace) const {
  if (on_device()) {
    device_call(batch, out, n_outputs_, workspace);
    return;
  }
  for_each_block(batch, out, n_outputs_, workspace,
                 [&](const Backend& backend, const OteView& view, const uint8_t* codes, size_t n_obs,
                     const BlockScratch& scratch, double* margins) {
                   for (size_t i = 0; i < n_obs; ++i) std::copy(bias_.begin(), bias_.end(), margins + i * n_outputs_);
                   backend.accumulate(view, codes, n_obs, scratch, margins);
                 });
}

void ObliviousTreeEnsemble::predict(const Batch& batch, std::span<double> out) const {
  predict(batch, out, thread_workspace());
}

void ObliviousTreeEnsemble::predict(const Batch& batch, std::span<double> out, Workspace& workspace) const {
  predict_margin(batch, out, workspace);
  switch (task_) {
    case Task::regression:
      break;
    case Task::binary:
      for (double& m : out) m = 1.0 / (1.0 + std::exp(-m));
      break;
    case Task::multiclass:
      for (size_t i = 0; i < batch.n; ++i) {
        double* m = out.data() + i * n_outputs_;
        const double mx = *std::max_element(m, m + n_outputs_);
        double sum = 0.0;
        for (uint32_t k = 0; k < n_outputs_; ++k) {
          m[k] = std::exp(m[k] - mx);
          sum += m[k];
        }
        for (uint32_t k = 0; k < n_outputs_; ++k) m[k] /= sum;
      }
      break;
  }
}

void ObliviousTreeEnsemble::leaf_index(const Batch& batch, std::span<uint8_t> out) const {
  leaf_index(batch, out, thread_workspace());
}

void ObliviousTreeEnsemble::leaf_index(const Batch& batch, std::span<uint8_t> out, Workspace& workspace) const {
  if (on_device()) {
    device_call(batch, out, depth_.size(), workspace);
    return;
  }
  for_each_block(
      batch, out, depth_.size(), workspace,
      [](const Backend& backend, const OteView& view, const uint8_t* codes, size_t n_obs, const BlockScratch& scratch,
         uint8_t* leaves) { backend.leaf_index(view, codes, n_obs, scratch, leaves); });
}

Workspace ObliviousTreeEnsemble::make_workspace() const {
  Workspace workspace;
  const OteView view = kernel_view();
  workspace.buffers_->threads.resize(threads_);
  for (ThreadBuffers& thread_buffers : workspace.buffers_->threads) thread_buffers.fit(view);
  return workspace;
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
  if (leaf_type_ == LeafType::int8) return static_cast<double>(leaves_q_[j]) * leaf_scale_[tree];
  return leaves_[j];
}

std::vector<float> ObliviousTreeEnsemble::float_leaves() const {
  std::vector<float> values(tables_->leaf_begin.back());
  for (size_t t = 0; t < depth_.size(); ++t) {
    for (size_t j = tables_->leaf_begin[t]; j < tables_->leaf_begin[t + 1]; ++j)
      values[j] = static_cast<float>(leaf_value(j, t));
  }
  return values;
}

void ObliviousTreeEnsemble::store_leaves(std::vector<float> values) {
  if (leaf_type_ == LeafType::int8) {
    // The tree ranges of w follow depth_, which can be newer than the tables.
    const std::vector<uint32_t> begin =
        prefix_sums(depth_.size(), [&](size_t t) { return (size_t{1} << depth_[t]) * n_outputs_; });
    quantize_leaves(values, begin, leaves_q_, leaf_scale_);
    leaves_.clear();
  } else {
    leaves_ = std::move(values);
    leaves_q_.clear();
    leaf_scale_.clear();
  }
  rebuild_derived();
}

void ObliviousTreeEnsemble::set_leaf_type(LeafType type) {
  std::vector<float> values = float_leaves();
  leaf_type_ = type;
  store_leaves(std::move(values));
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
  return i;
}

uint64_t ObliviousTreeEnsemble::tree_bytes(uint32_t k) const {
  const bool q = leaf_type_ == LeafType::int8;
  const uint64_t split = sizeof(split_feature_[0]) + sizeof(split_kind_[0]) + sizeof(split_arg_[0]);
  const uint64_t leaf = q ? sizeof(leaves_q_[0]) : sizeof(leaves_[0]);
  return sizeof(depth_[0]) + k * split + (uint64_t{1} << k) * n_outputs_ * leaf + (q ? sizeof(leaf_scale_[0]) : 0);
}

std::vector<double> ObliviousTreeEnsemble::leaves(uint32_t tree) const {
  BW_CHECK(tree < depth_.size(), "tree index out of range");
  std::vector<double> out;
  for (size_t j = tables_->leaf_begin[tree]; j < tables_->leaf_begin[tree + 1]; ++j) out.push_back(leaf_value(j, tree));
  return out;
}

std::vector<double> ObliviousTreeEnsemble::bias() const { return bias_; }

std::vector<ObliviousTreeEnsemble::NumericBorders> ObliviousTreeEnsemble::numeric_borders() const {
  std::vector<NumericBorders> out;
  for (size_t f = 0; f < numeric_column_.size(); ++f) {
    const auto first = borders_.begin() + tables_->border_begin[f],
               last = borders_.begin() + tables_->border_begin[f + 1];
    out.push_back(NumericBorders{numeric_column_[f], std::vector<float>(first, last), nan_high_[f] != 0});
  }
  return out;
}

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
