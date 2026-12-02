#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "boxwood/error.hpp"

namespace boxwood {

struct OteView;           // defined in src/kernels/kernels.hpp
struct KernelTables;      // defined in src/kernel_tables.hpp
struct WorkspaceBuffers;  // defined in src/ensemble.cpp
class ThreadPool;         // defined in src/thread_pool.hpp
struct Backend;           // defined in src/kernels/backend.hpp

enum class Task : uint8_t { regression = 0, binary = 1, multiclass = 2 };

// float and double follow one rule throughout boxwood: what is compared or
// stored is float32, what is summed or fitted is float64. CatBoost compares the
// features with its borders in float32 and stores float32 leaves, so the
// features, borders and leaves are float32 (in double, a value at a border could
// fall into another leaf than in CatBoost). Margins add up thousands of leaf
// values and the fit needs the precision, so margins, targets, weights, the
// bias and all fit arithmetic are float64.

/// How the leaf values are stored: float32, or int8 codes with one float32
/// step per tree (the value of a leaf is q * step; see set_leaf_type).
enum class LeafType : uint8_t { float32 = 0, int8 = 1 };

/// A batch of observations. numeric: n x n_numeric float32, row-major, NaN = missing.
/// categorical: one span of n values per categorical feature, in CatBoost's
/// order of categorical_features. Or dictionary-encoded: categorical_codes
/// holds one span of n codes per categorical feature, categorical[c] is then
/// the dictionary of feature c and observation i has the value
/// categorical[c][categorical_codes[c][i]] (each distinct value is hashed
/// once, not once per observation).
struct Batch {
  std::span<const float> numeric;
  size_t n = 0;
  std::vector<std::span<const std::string_view>> categorical = {};
  std::span<const double> y = {};       // n values; Multiclass: n x K probabilities, row-major
  std::span<const double> weight = {};  // n values; empty = all 1
  std::vector<std::span<const uint32_t>> categorical_codes = {};
  // The CUDA backend: `numeric` points to device memory of the current CUDA
  // device (the categorical columns, y and weight stay in host memory).
  bool numeric_on_device = false;
};

/// The names of the backends available here: the CPU backends fastest first
/// ("avx512_vbmi", "avx512", "avx2" on x86-64, "neon" on AArch64, then "scalar"),
/// then "cuda" if boxwood was built with BOXWOOD_CUDA and there is a CUDA device.
/// The first one is the default of every ensemble (see
/// ObliviousTreeEnsemble::set_backend); "cuda" never is.
std::vector<std::string> available_backends();

/// Whether this build rounds a*b+c as a multiply and an add, as every platform
/// does, rather than fused. True unless boxwood was built with -DBOXWOOD_FMA=ON;
/// the results of a fit then differ in the last bits from other builds.
bool bit_exact();

/// Summary of the ensemble shape. The flat-index lists give the CatBoost column
/// (flat_feature_index) of every numeric and every categorical feature, so the
/// Python layer can pick the model's columns out of a frame. `leaf_type` is how
/// the leaf values are stored; `tree_bytes` is the part of to_bytes() the trees
/// take (depths, splits, leaves, int8 steps), the rest is the input encoding
/// (borders, one-hot values, CTR tables), the bias and the header.
struct Info {
  Task task;
  uint32_t n_outputs;
  uint32_t n_numeric;
  uint32_t n_categorical;
  uint32_t n_trees;
  uint32_t n_splits;
  uint64_t tree_bytes;
  LeafType leaf_type = LeafType::float32;
  std::vector<uint32_t> numeric_flat_index;
  std::vector<uint32_t> categorical_flat_index;
};

/// Scratch memory for ObliviousTreeEnsemble::predict_margin, predict and
/// leaf_index, so that a call allocates nothing: make one with make_workspace
/// and pass it to every call. A workspace grows (allocates) only when a call
/// needs more than it holds: a model with more features, split conditions or
/// trees, more threads, or larger categorical dictionaries. It carries nothing
/// from one call to the next, so one workspace can serve several ensembles, but
/// not two calls at the same time.
class Workspace {
 public:
  /// An empty workspace; the first call with it allocates what that call needs.
  Workspace();
  ~Workspace();
  Workspace(Workspace&&) noexcept;
  Workspace& operator=(Workspace&&) noexcept;

 private:
  friend class ObliviousTreeEnsemble;
  std::unique_ptr<WorkspaceBuffers> buffers_;
};

/// An oblivious tree ensemble imported from CatBoost.
///
/// The codes of an observation are one byte per split feature. Split features are
/// numbered: first the numeric ones, then the one-hot ones, then the CTR ones.
/// The leaf index of an observation in tree t is bit l = (split l of tree t is true),
/// index = sum_l bit_l * 2^l. The margin of an observation is bias + the sum of the leaf
/// values over all trees.
class ObliviousTreeEnsemble {
 public:
  /// Import the CatBoost JSON model `json`, with all of CatBoost's feature
  /// handling: numeric, one-hot and CTR features (including combinations).
  /// Throws Error if the model is malformed, has a tree of depth > 8, an
  /// unsupported loss, more than 255 borders per feature or per CTR, more than
  /// 255 one-hot values, or a split that does not match the feature data.
  static ObliviousTreeEnsemble from_catboost_json(std::string_view json);

  /// Load the model saved by to_bytes from `bytes`. Throws Error if the bytes are
  /// damaged, truncated, of another version, or internally inconsistent.
  static ObliviousTreeEnsemble from_bytes(std::span<const std::byte> bytes);

  /// Serialize to the format read by from_bytes; floats are copied raw, so a
  /// round trip is bit-exact.
  std::vector<std::byte> to_bytes() const;

  /// Write the raw margins of the observations of batch (bias + leaf sums) to `out`,
  /// n x K, row-major. The scratch memory is a workspace of the calling thread
  /// (one per thread, shared by all ensembles, kept until the thread ends), so
  /// repeated calls allocate nothing after the first.
  /// Throws Error if batch.numeric.size() != batch.n * n_numeric, batch.categorical does
  /// not hold n_categorical spans of n values (dictionary-encoded: if
  /// batch.categorical_codes does not hold n_categorical spans of n codes, each
  /// less than its dictionary's size), or out.size() != batch.n * K.
  void predict_margin(const Batch& batch, std::span<double> out) const;

  /// predict_margin with the scratch memory of `workspace` (see Workspace).
  /// Throws Error with the same shape rules as predict_margin.
  void predict_margin(const Batch& batch, std::span<double> out, Workspace& workspace) const;

  /// Write the task output of the margins of batch -- identity (regression), sigmoid
  /// (binary) or softmax (multiclass) -- to `out`, n x K, row-major, with the
  /// workspace of the calling thread (as predict_margin).
  /// Throws Error with the same shape rules as predict_margin.
  void predict(const Batch& batch, std::span<double> out) const;

  /// predict with the scratch memory of `workspace` (see Workspace).
  /// Throws Error with the same shape rules as predict_margin.
  void predict(const Batch& batch, std::span<double> out, Workspace& workspace) const;

  /// Write the leaf index of every observation of batch in every tree to `out`,
  /// n x n_trees, row-major, with the workspace of the calling thread (as
  /// predict_margin).
  /// Throws Error with the same shape rules as predict_margin.
  void leaf_index(const Batch& batch, std::span<uint8_t> out) const;

  /// leaf_index with the scratch memory of `workspace` (see Workspace).
  /// Throws Error with the same shape rules as predict_margin.
  void leaf_index(const Batch& batch, std::span<uint8_t> out, Workspace& workspace) const;

  /// A workspace with room for every call of this ensemble with its current
  /// thread count (see set_threads), so those calls allocate nothing; only a
  /// dictionary-encoded batch still allocates the first time, for the hashes
  /// of its dictionaries.
  Workspace make_workspace() const;

  /// The ensemble shape: task, K, n_numeric, n_categorical, number of trees,
  /// number of splits, and the CatBoost column of every feature.
  Info info() const;

  /// The number of outputs K (info().n_outputs, without building the whole Info).
  uint32_t n_outputs() const { return n_outputs_; }

  /// The number of trees (info().n_trees, without building the whole Info).
  uint32_t n_trees() const { return static_cast<uint32_t>(depth_.size()); }

  /// One split of a tree. `source` is 0 = numeric (index = numeric column),
  /// 1 = one-hot (index = categorical feature index) and 2 = CTR (index = CTR
  /// feature). `kind` is 0 for "code > arg" and 1 for "code == arg"; `arg` is
  /// the index of the border or value inside that feature.
  struct Split {
    uint8_t source;
    uint32_t index;
    uint8_t kind;
    uint8_t arg;
  };

  /// The splits of tree `tree`, ordered from the root level to the leaf level;
  /// empty for a depth-0 tree.
  /// Throws Error if tree >= the number of trees.
  std::vector<Split> splits(uint32_t tree) const;

  /// The leaf values of tree `tree` as stored (int8 leaves dequantized, exact
  /// in float64): 2^depth x K values, leaf-major (value k of leaf j at j*K + k).
  /// Throws Error if tree >= the number of trees.
  std::vector<double> leaves(uint32_t tree) const;

  /// The bias, K values.
  std::vector<double> bias() const;

  /// The borders of a numeric feature that the trees split on: its column of
  /// Batch::numeric, its borders in ascending order (a split with arg a tests
  /// x > borders[a]), and whether a missing value counts as above all borders.
  struct NumericBorders {
    uint32_t column;
    std::vector<float> borders;
    bool nan_high;
  };

  /// The borders of every numeric feature the trees split on, in the order of
  /// the numeric split features.
  std::vector<NumericBorders> numeric_borders() const;

  /// Choose the backend by name ("scalar", "avx2", "avx512", "avx512_vbmi",
  /// "neon", "cuda"); "" selects the best CPU backend. With "cuda" the device
  /// evaluates the trees of predict_margin, predict and leaf_index (bit-exact
  /// with the CPU backends) and runs the passes of a RefinableEnsemble's fit,
  /// prune and update; the CPU encodes the features. The choice is not
  /// serialized. Throws Error if the name is unknown or the backend is not
  /// available here.
  void set_backend(std::string_view name);

  /// Use `n` threads for predict_margin, predict and leaf_index, and for the
  /// fit, prune and update of a RefinableEnsemble (1 by default; 0 = one per
  /// hardware thread). Each thread takes a range of 256-observation blocks (a
  /// fit: of 4,096-observation chunks); small inputs use fewer threads. The
  /// results do not depend on the number of threads. n > 1 starts n - 1
  /// worker threads that wait between calls (the calling thread is the n-th),
  /// so a call starts no thread; copies of the ensemble share them until
  /// set_threads is called on one. A call that finds them busy with another
  /// call runs on its calling thread alone. The choice is not serialized.
  void set_threads(unsigned n);

  /// Change how the leaf values are stored. Float32 -> Int8 quantizes the
  /// float leaves in blocks of 64 consecutive trees: with M the largest
  /// absolute leaf value of a block, a tree gets the step (M / 127) / 2^d with
  /// the largest d <= 7 for which its own largest absolute leaf value is at
  /// most M / 2^d, and int8 codes q = round-half-away-from-zero(value / step)
  /// clamped to [-127, 127]; a leaf's value is q * step. Prediction sums the
  /// codes of a block as integers, which is exact, so int8 is faster than
  /// float32 and every backend gives the same bits. Int8 -> Float32 stores the
  /// dequantized values (rounded to float32). The leaf type is part of the
  /// serialized model.
  void set_leaf_type(LeafType type);

 private:
  friend struct KernelTables;      // built from the stored arrays
  friend class RefinableEnsemble;  // changes the leaves and cuts trees

  /// Build new derived arrays (KernelTables) from the stored arrays. Called
  /// after import, after from_bytes and whenever the model changes.
  void rebuild_derived();

  /// Calls f(member) for every stored member after the header (the leaves
  /// of the current leaf type), in the order of the serialized format, so
  /// to_bytes and from_bytes cannot disagree. Self is this class, const or not.
  template <class Self, class F>
  static void for_each_stored(Self& e, F f);

  /// Check that the stored arrays are consistent with the header counts. Called
  /// by from_bytes before rebuild_derived. Throws Error on any mismatch.
  void check_arrays() const;

  /// Free the spare capacity of the stored arrays (the import fills them with
  /// push_back; from_bytes allocates them at their size).
  void shrink_stored();

  /// The raw pointer view the kernels work on.
  OteView kernel_view() const;

  /// The value of leaf value j of tree t: the stored float for Float32,
  /// q * step (exact in float64) for Int8.
  double leaf_value(size_t j, size_t tree) const;
  /// All leaf values as floats, in the layout of the leaves.
  std::vector<float> float_leaves() const;
  /// Stores leaf values `w` (all trees, the layout of the leaves, sized by depth_)
  /// in the current leaf type, quantizing for Int8, and rebuilds the derived
  /// arrays. The one place where leaves are written.
  void store_leaves(std::vector<float> w);

  /// The bytes a tree of depth k adds to to_bytes() in the current leaf type:
  /// its depth, k splits, 2^k * K leaves and, for Int8, its step.
  uint64_t tree_bytes(uint32_t k) const;

  /// Checks the shapes of batch and of `out` (`out_per_obs` values per observation),
  /// encodes batch in observation blocks and calls kernel(backend, view, codes, n_obs,
  /// scratch, out_block) per block, where out_block holds the block's observations
  /// of `out`; all scratch memory comes from `workspace`. A CPU backend only.
  template <class T, class Kernel>
  void for_each_block(const Batch& batch, std::span<T> out, size_t out_per_obs, Workspace& workspace,
                      Kernel kernel) const;

  /// Calls f(begin, end) for ranges that cover [0, n), on up to the ensemble's
  /// threads, each with at least min_per_thread items (one range for small n).
  template <class F>
  void for_each_range(size_t n, size_t min_per_thread, F f) const;

  /// Whether the calls run on the CUDA backend (set_backend("cuda")).
  bool on_device() const;

  /// predict_margin (T = double, out_per_obs = K) or leaf_index (T = uint8_t,
  /// out_per_obs = n_trees) on the CUDA backend, in chunks of observations: the
  /// host hashes the categorical values, the device encodes the features and
  /// evaluates the trees.
  template <class T>
  void device_call(const Batch& batch, std::span<T> out, size_t out_per_obs, Workspace& workspace) const;

  Task task_ = Task::regression;
  uint32_t n_outputs_ = 1;
  uint32_t n_numeric_ = 0;      // columns of Batch.numeric
  uint32_t n_categorical_ = 0;  // columns of Batch.categorical

  // CatBoost column (flat_feature_index) of every feature, for the Python layer.
  std::vector<uint32_t> numeric_flat_index_;      // n_numeric
  std::vector<uint32_t> categorical_flat_index_;  // n_categorical

  // Numeric encoder, one entry per numeric split feature.
  std::vector<uint32_t> numeric_column_;  // column of Batch.numeric
  std::vector<uint32_t> border_count_;    // <= 255 per feature
  std::vector<uint8_t> nan_high_;         // 1 = NaN counts as above all borders
  std::vector<float> borders_;            // all features concatenated, ascending

  // One-hot encoder, one entry per categorical feature that has values.
  std::vector<uint32_t> onehot_column_;  // categorical feature index
  std::vector<uint8_t> onehot_count_;    // <= 255 per feature
  std::vector<int32_t> onehot_values_;   // the signed hashes from "values", concatenated

  // CTR projections: the elements that build the combination hash, structure
  // of arrays, the elements of all projections concatenated.
  std::vector<uint32_t> proj_size_;     // elements per projection
  std::vector<uint8_t> elem_kind_;      // 0 = category hash, 1 = float border, 2 = category equals value
  std::vector<uint32_t> elem_column_;   // categorical index (kinds 0, 2), numeric column (kind 1)
  std::vector<float> elem_border_;      // kind 1
  std::vector<uint8_t> elem_nan_high_;  // kind 1: the float feature's nan_value_treatment == "AsTrue"
  std::vector<int32_t> elem_value_;     // kind 2

  // CTR tables: the keys of each table, ascending; the statistics are folded
  // into the codes of the CTRs that use the table.
  std::vector<uint32_t> table_projection_;  // projection of each table
  std::vector<uint32_t> table_size_;        // keys per table
  std::vector<uint64_t> table_keys_;        // all concatenated, ascending within a table

  // CTR split features. The import computes the code of every table entry once,
  // so prediction is: projection hash -> hash table lookup of the key -> code.
  std::vector<uint32_t> ctr_table_;        // table of each CTR
  std::vector<uint8_t> ctr_default_code_;  // code of a key that is not in the table
  std::vector<uint8_t> ctr_codes_;         // table_size[ctr_table[r]] codes per CTR, in key order

  // Trees. The splits of tree t are consecutive; sum depth[t] entries.
  std::vector<uint8_t> depth_;           // 0..8; depth 0 = one leaf
  std::vector<uint32_t> split_feature_;  // index of the split feature
  std::vector<uint8_t> split_kind_;      // 0 = GT "code > arg", 1 = EQ "code == arg"
  std::vector<uint8_t> split_arg_;
  std::vector<float> leaves_;  // tree t: 2^depth[t] x K, leaf-major (j*K + k)
  LeafType leaf_type_ = LeafType::float32;
  std::vector<int8_t> leaves_q_;   // Int8: the quantized leaves, same layout as leaves_
  std::vector<float> leaf_scale_;  // Int8: the step of each tree (leaf value = q * step)
  std::vector<double> bias_;       // K

  // Derived, not serialized: shared by the copies of this ensemble, replaced as
  // a whole by rebuild_derived.
  std::shared_ptr<const KernelTables> tables_;

  // Derived, not serialized: the chosen backend; null = best_backend().
  const Backend* backend_ = nullptr;
  unsigned threads_ = 1;              // not serialized; see set_threads
  std::shared_ptr<ThreadPool> pool_;  // threads_ - 1 workers; null for one thread
};

}  // namespace boxwood
