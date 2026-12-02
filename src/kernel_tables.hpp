#pragma once

// The arrays an ensemble derives from its stored (serialized) arrays.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace boxwood {

class ObliviousTreeEnsemble;
struct OteView;
namespace cuda {
class DeviceModel;
}

/// begin[i] = sum of size(j) for j < i, for i = 0..n.
template <class Size>
std::vector<uint32_t> prefix_sums(size_t n, Size size) {
  std::vector<uint32_t> begin(n + 1, 0);
  for (size_t i = 0; i < n; ++i) begin[i + 1] = begin[i] + static_cast<uint32_t>(size(i));
  return begin;
}

/// Everything an ensemble derives from its stored arrays: the prefix sums of
/// its own lookups, and the layout the kernels read (split conditions, CTR hash
/// tables, border search trees, leaf tables). Built in one go from the stored
/// arrays and never changed afterwards, so the copies of an ensemble share one
/// instance; a change of the model builds new tables.
struct KernelTables {
  /// Builds the tables of `ensemble` from its stored arrays.
  explicit KernelTables(const ObliviousTreeEnsemble& ensemble);

  // Prefix sums.
  std::vector<uint32_t> border_begin;        // F + 1, into the borders
  std::vector<uint32_t> onehot_value_begin;  // G + 1, into the one-hot values
  std::vector<uint32_t> proj_elem_begin;     // P + 1, into the projection elements
  uint32_t max_projection = 0;               // the elements of the longest projection
  std::vector<uint32_t> split_begin;         // T + 1, into the split arrays
  std::vector<uint32_t> leaf_begin;          // T + 1, into the leaves; tree t has 2^depth[t] * K values

  // Each CTR table as an open-addressing hash table (see build_ctr_hash_tables
  // in kernel_tables.cpp).
  std::vector<uint32_t> table_slot_begin;     // Q + 1, into table_slot_keys
  std::vector<uint64_t> table_slot_keys;      // the keys by slot, empty_key at free slots
  std::vector<uint64_t> table_empty_key;      // Q: a value that is not a key of the table
  std::vector<uint32_t> table_ctr_begin;      // Q + 1, into table_ctrs
  std::vector<uint32_t> table_ctrs;           // the CTRs, grouped by table
  std::vector<uint32_t> table_order;          // Q: the hashing order of the tables (see OteView)
  std::vector<uint32_t> table_shared;         // Q: elements shared with the table before in that order
  std::vector<uint8_t> ctr_slot_codes;        // per CTR: the code of each slot of its table
  std::vector<uint32_t> ctr_slot_code_begin;  // R + 1, into ctr_slot_codes

  // The distinct split conditions, sorted, and the condition of each split.
  std::vector<uint32_t> cond_feature;
  std::vector<uint8_t> cond_kind;
  std::vector<uint8_t> cond_arg;
  std::vector<uint32_t> split_cond;
  // The splits in 8 slots per tree (see OteView::slot_feature).
  std::vector<uint8_t> slot_feature;
  std::vector<uint8_t> slot_arg;
  std::vector<uint64_t> slot_eq;

  // Each numeric split feature's borders as a breadth-first binary search tree
  // of 256 floats, for the binning of the kernels.
  std::vector<float> border_heap;  // F * 256

  // The leaf values of each tree and output stored contiguous (leaves[j*K + k]
  // over j), padded with zeros to at least 16 entries, so the SIMD backends can
  // look a leaf up with register permutes.
  std::vector<float> leaves_by_output;     // Float32
  std::vector<int8_t> leaves_q_by_output;  // Int8
  std::vector<uint32_t> leaf_out_begin;    // T*K + 1, into either table

  // Int8: each tree's multiplier and each block's unit (see OteView).
  std::vector<uint8_t> tree_mult;
  std::vector<double> block_unit;

  /// The trees of `view` (the view of these tables) on the CUDA device,
  /// uploaded at the first call; thread-safe.
  const cuda::DeviceModel& device_model(const OteView& view) const;

 private:
  mutable std::mutex device_mutex_;
  mutable std::shared_ptr<const cuda::DeviceModel> device_;

  /// The distinct split conditions, each split's condition, and the slots of
  /// the single-observation kernels (needs split_begin).
  void build_split_conditions(const ObliviousTreeEnsemble& ensemble);
  /// The hash tables of the CTR tables and each CTR's codes by slot, from the
  /// stored keys and codes (needs proj_elem_begin).
  void build_ctr_hash_tables(const ObliviousTreeEnsemble& ensemble);
};

}  // namespace boxwood
