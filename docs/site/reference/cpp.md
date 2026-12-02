# C++ API

Everything is in namespace `boxwood`, declared in `include/boxwood/ensemble.hpp` and
`include/boxwood/error.hpp`. The doc comments in the headers are the authoritative description; this page
collects them. See [Use boxwood from C++](../how-to/cpp.md) for a complete program.

## `ObliviousTreeEnsemble`

### Creating and saving

`static ObliviousTreeEnsemble from_catboost_json(std::string_view json)`
:   Import a CatBoost JSON model (`save_model(..., format="json")`) with all of CatBoost's feature handling:
    numeric, one-hot and CTR features, including combinations. Throws `Error` if the model is malformed, has a
    tree deeper than 8, an unsupported loss, more than 255 borders per feature or CTR, more than 255 one-hot
    values, or a split that does not match the feature data.

`static ObliviousTreeEnsemble from_bytes(std::span<const std::byte> bytes)`
:   Load a model saved by `to_bytes`. Throws `Error` if the bytes are damaged, truncated, of another version, or
    inconsistent.

`std::vector<std::byte> to_bytes() const`
:   Serialize the whole model ([format](format.md)); a round trip is bit-exact.

### Prediction

`void predict_margin(const Batch& X, std::span<double> out) const`
:   The raw margins (bias + leaf sums) of the observations of `X`, n × K, observation-major.

`void predict(const Batch& X, std::span<double> out) const`
:   The task output: identity (regression), sigmoid (binary) or softmax (multiclass), n × K.

`void leaf_index(const Batch& X, std::span<uint8_t> out) const`
:   The leaf of every observation in every tree, n × n_trees, observation-major.

All three throw `Error` if `X.numeric.size() != X.n * n_numeric`, the categorical columns do not have the right
count and length (dictionary-encoded: a code is not less than its dictionary's size), or `out` has the wrong size.

Each of the three also takes a `Workspace&` as last argument. Without one, a call uses a workspace of the calling
thread (one per thread, shared by all ensembles, kept until the thread ends), so repeated calls allocate nothing after
the first.

`Workspace make_workspace() const`
:   A workspace with room for every call of this ensemble with its current thread count, so those calls allocate
    nothing; only a dictionary-encoded batch still allocates on its first call, for the hashes of its dictionaries.

`class Workspace`
:   The scratch memory of the prediction functions. It grows (allocates) only when a call needs more than it holds:
    a model with more features, split conditions or trees, more threads, or larger dictionaries. It keeps nothing
    from one call to the next, so one workspace can serve several ensembles, but not two calls at the same time.
    Movable, not copyable.

`void set_backend(std::string_view name)`
:   `"scalar"`, `"avx2"`, `"avx512"`, `"avx512_vbmi"`, `"neon"`, `"cuda"`; `""` picks the best one for this CPU.
    With `"cuda"` the GPU evaluates the trees and, for a `RefinableEnsemble`, runs the passes of `fit`, `prune` and
    `update` ([Run on a GPU](../how-to/gpu.md)). Throws `Error` for an unknown or unavailable backend. Not
    serialized.

`void set_threads(unsigned n)`
:   Threads for the three prediction functions and for the fit, prune and update of a `RefinableEnsemble`
    (default 1; 0 = one per hardware thread). `n > 1` starts `n - 1`
    worker threads that wait between calls (the calling thread is the n-th), so a call starts no thread. Copies of
    the ensemble share the workers until `set_threads` is called on one; a call that finds them busy with another
    call runs on its calling thread alone. Results do not depend on the number of threads. Not serialized.

`void set_leaf_type(LeafType type)`
:   Store the leaves as `LeafType::float32` or `LeafType::int8` ([int8 rule](../explanations/numerics.md)). Part of the serialized
    model.

### Refinement: `RefinableEnsemble`

`#include "boxwood/refinable.hpp"`. `class RefinableEnsemble : public ObliviousTreeEnsemble` adds refinement to the
prediction class; `RefinableEnsemble(ObliviousTreeEnsemble model)` wraps a model. Each call works for one λ and one
σ on one batch: all of the data, a mini-batch or a window of a stream. Choosing λ (the strategies `fixed`, `path`,
`early_stop`) is the caller's part; the Python package does it in `ObliviousTreeEnsemble.fit`. See
[Refitting the leaves](../explanations/leaf-fit.md).

`FitResult fit(const Batch& data, const Batch& holdout, Optimizer& optimizer, double lambda, const StopRule& stop = {}, std::optional<double> sigma = std::nullopt)`
:   Minimize J on `data` from the current leaves until `stop` ends it, and store the result. An empty `holdout`
    (`n = 0`) means none; with one, the result reports the holdout loss before and after, and `stop.use_holdout`
    keeps the step with the lowest. `sigma` (regression): the scale of the targets, by default the weighted standard
    deviation of y (1 for classification); kept for `update`. The anchor is the leaves before the call. The features
    are read once, to compute the leaf indices
    (n × n_trees bytes, kept during the call), so the spans can point into memory-mapped files. Throws `Error` if
    `y` or `weight` have the wrong size, a weight is negative or all are 0, `lambda < 0`, a learning rate is not
    positive, `use_holdout` has no holdout observations, `sigma` is not positive or given for classification, or the
    features have the wrong shape (as in `predict_margin`).

`FitResult update(const Batch& data, Optimizer& optimizer, double lambda, int steps, std::optional<double> sigma = std::nullopt)`
:   Exactly `steps` steps on `data`, anchored at the current leaves: one call per batch of a stream. Adam continues
    from the state in its struct. Without `sigma`: the one of the last fit, prune or update, else 1 (never computed
    from the batch). Throws as `fit`, and if `steps < 1`.

`uint32_t prune(const Batch& data, double lambda, const Budget& budget, const StopRule& stop = {}, std::optional<double> sigma = std::nullopt)`
:   Cut every tree to its first levels so the ensemble fits `budget` (iterative hard thresholding of J in the level
    basis, see [Pruning](../explanations/pruning.md)); returns the number of trees removed. Refit the cut ensemble
    with `fit`. Throws as `fit`, and if not exactly one budget is given or `bytes` is smaller than the model without
    trees.

`std::optional<double> sigma() const`
:   The σ of the last fit, prune or update.

### Inspection

`Info info() const`
:   The shape of the ensemble.

`std::vector<Split> splits(uint32_t tree) const`
:   The splits of one tree from the root level down; empty for a depth-0 tree. Throws `Error` if `tree` is out
    of range.

## Data

```cpp
struct Batch {
  std::span<const float> numeric;            // n x n_numeric, observation-major, NaN = missing
  size_t n = 0;
  std::vector<std::span<const std::string_view>> categorical = {};  // per feature: n values, or a dictionary
  std::span<const double> y = {};            // fit / update: n values (multiclass: n x K probabilities)
  std::span<const double> weight = {};       // n values; empty = all 1
  std::vector<std::span<const uint32_t>> categorical_codes = {};    // optional: per feature n dictionary codes
};
```

## Options and results

```cpp
enum class Task : uint8_t { regression, binary, multiclass };
enum class LeafType : uint8_t { float32, int8 };

struct TreeNewton {};                                   // one Newton sweep over the trees and the bias per step
struct GradientDescent { double learning_rate = 1.0; }; // with backtracking
struct Adam { double learning_rate = 0.01; int64_t t = 0; std::vector<double> m, v; };  // state continues
using Optimizer = std::variant<TreeNewton, GradientDescent, Adam>;

struct StopRule {
  int max_iter = 200;         // steps per call
  double tol = 1e-3;          // relative drop of J that counts as converged
  bool use_holdout = false;   // keep the best step by holdout loss
  int patience = 10;          // steps without improvement before stopping
};

struct FitResult {
  double objective_start, objective;          // J at the start and at the result (fit units)
  double holdout_loss_start, holdout_loss;    // mean holdout loss; NaN without holdout
  double sigma;                               // the scale used
  int iterations;
  bool converged;
};

struct Budget { std::optional<uint64_t> splits, bytes; };  // exactly one

struct Info {
  Task task;
  uint32_t n_outputs, n_numeric, n_categorical, n_trees, n_splits;
  uint64_t tree_bytes;                        // the part of to_bytes() the trees take
  LeafType leaf_type;
  std::vector<uint32_t> numeric_flat_index, categorical_flat_index;  // CatBoost columns
};

struct ObliviousTreeEnsemble::Split {
  uint8_t source;   // 0 numeric, 1 one-hot, 2 CTR
  uint32_t index;   // numeric column, categorical feature or CTR feature
  uint8_t kind;     // 0: code > arg, 1: code == arg
  uint8_t arg;      // border or value index inside the feature
};
```

## Functions

`std::vector<std::string> available_backends()`
:   The CPU backends fastest first, then `"cuda"` if boxwood was built with `BOXWOOD_CUDA` and there is a CUDA
    device; the first is what `set_backend("")` picks.

`bool bit_exact()`
:   `true` unless boxwood was built with `BOXWOOD_FMA=ON`. Then the compiler may fuse multiply-adds, and results
    can differ in the last bits between platforms. See
    [Fused multiply-add](../explanations/numerics.md#fused-multiply-add).

## Errors

```cpp
class Error : public std::runtime_error { using std::runtime_error::runtime_error; };
```

The only exception the library throws, always at the API boundary. Kernels and hot loops do not check and do
not throw.
