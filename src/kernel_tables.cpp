// The derived arrays of an ensemble: prefix sums, split conditions, CTR hash
// tables, border search trees and leaf tables.

#include "kernel_tables.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <tuple>

#include "boxwood/ensemble.hpp"
#include "cuda/device.hpp"
#include "kernels/kernels.hpp"

namespace boxwood {

const cuda::DeviceModel& KernelTables::device_model(const OteView& view) const {
  const std::lock_guard<std::mutex> lock(device_mutex_);
  if (!device_) device_ = cuda::upload_model(view);
  return *device_;
}

void KernelTables::build_split_conditions(const ObliviousTreeEnsemble& ensemble) {
  struct Cond {
    uint32_t feature;
    uint8_t kind, arg;
    auto operator<=>(const Cond&) const = default;
  };
  std::vector<Cond> conds(ensemble.split_feature_.size());
  for (size_t s = 0; s < conds.size(); ++s)
    conds[s] = {ensemble.split_feature_[s], ensemble.split_kind_[s], ensemble.split_arg_[s]};
  std::sort(conds.begin(), conds.end());
  conds.erase(std::unique(conds.begin(), conds.end()), conds.end());
  cond_feature.resize(conds.size());
  cond_kind.resize(conds.size());
  cond_arg.resize(conds.size());
  for (size_t c = 0; c < conds.size(); ++c) {
    cond_feature[c] = conds[c].feature;
    cond_kind[c] = conds[c].kind;
    cond_arg[c] = conds[c].arg;
  }
  split_cond.resize(ensemble.split_feature_.size());
  for (size_t s = 0; s < split_cond.size(); ++s) {
    const Cond key{ensemble.split_feature_[s], ensemble.split_kind_[s], ensemble.split_arg_[s]};
    split_cond[s] = static_cast<uint32_t>(std::lower_bound(conds.begin(), conds.end(), key) - conds.begin());
  }

  // The slots of the single-observation kernels: the padding (other levels, other trees) is
  // feature 0 > 255, which is never true.
  const size_t n_features =
      ensemble.numeric_column_.size() + ensemble.onehot_column_.size() + ensemble.ctr_table_.size();
  const size_t padded = (ensemble.depth_.size() + 7) / 8 * 8;
  if (n_features > 256) return;
  slot_feature.assign(padded * 8, 0);
  slot_arg.assign(padded * 8, 255);
  slot_eq.assign(padded / 8, 0);
  for (size_t t = 0; t < ensemble.depth_.size(); ++t) {
    for (size_t l = 0; l < ensemble.depth_[t]; ++l) {
      const size_t s = split_begin[t] + l, slot = 8 * t + l;
      slot_feature[slot] = static_cast<uint8_t>(ensemble.split_feature_[s]);
      slot_arg[slot] = ensemble.split_arg_[s];
      if (ensemble.split_kind_[s] != 0) slot_eq[slot / 64] |= uint64_t{1} << (slot % 64);
    }
  }
}

void KernelTables::build_ctr_hash_tables(const ObliviousTreeEnsemble& ensemble) {
  const size_t Q = ensemble.table_size_.size();
  const size_t R = ensemble.ctr_table_.size();
  // Each table has a power of two of more than twice its keys slots: never
  // full, and at most half full, so most keys sit in their first slot (see
  // ctr_slots). The empty key is the smallest value that is not a key (the
  // keys are ascending).
  table_slot_begin = prefix_sums(Q, [&](size_t q) { return std::bit_ceil(ensemble.table_size_[q] * 2 + 1); });
  table_slot_keys.resize(table_slot_begin.back());
  table_empty_key.resize(Q);
  // pos[s] = the position of the key of slot s in its table's ascending keys
  // (where the codes of the CTRs are), free_slot at free slots.
  constexpr uint32_t free_slot = 0xFFFFFFFFu;
  std::vector<uint32_t> pos(table_slot_begin.back(), free_slot);
  std::vector<uint32_t> key_begin = prefix_sums(Q, [&](size_t q) { return ensemble.table_size_[q]; });
  for (size_t q = 0; q < Q; ++q) {
    const uint64_t* keys = ensemble.table_keys_.data() + key_begin[q];
    uint64_t empty = 0;
    for (uint32_t j = 0; j < ensemble.table_size_[q] && keys[j] == empty; ++j) ++empty;
    table_empty_key[q] = empty;
    uint64_t* slots = table_slot_keys.data() + table_slot_begin[q];
    const uint32_t mask = table_slot_begin[q + 1] - table_slot_begin[q] - 1;
    std::fill(slots, slots + mask + 1, empty);
    for (uint32_t j = 0; j < ensemble.table_size_[q]; ++j) {
      uint32_t s = ctr_slot(keys[j], mask);
      while (slots[s] != empty) s = (s + 1) & mask;
      slots[s] = keys[j];
      pos[table_slot_begin[q] + s] = j;
    }
  }
  // The hashing order of the tables (see OteView::table_order): sorted by
  // the elements of their projections, then the shared prefix lengths.
  const auto elem = [&](uint32_t i) {
    return std::tuple(ensemble.elem_kind_[i], ensemble.elem_column_[i], ensemble.elem_border_[i],
                      ensemble.elem_nan_high_[i], ensemble.elem_value_[i]);
  };
  const auto elems_of = [&](uint32_t q) {
    const uint32_t p = ensemble.table_projection_[q];
    return std::pair(proj_elem_begin[p], proj_elem_begin[p + 1]);
  };
  table_order.resize(Q);
  std::iota(table_order.begin(), table_order.end(), 0u);
  std::stable_sort(table_order.begin(), table_order.end(), [&](uint32_t a, uint32_t b) {
    const auto [a0, a1] = elems_of(a);
    const auto [b0, b1] = elems_of(b);
    for (uint32_t i = 0; a0 + i < a1 && b0 + i < b1; ++i) {
      if (elem(a0 + i) != elem(b0 + i)) return elem(a0 + i) < elem(b0 + i);
    }
    return a1 - a0 < b1 - b0;
  });
  table_shared.assign(Q, 0);
  for (size_t j = 1; j < Q; ++j) {
    const auto [a0, a1] = elems_of(table_order[j - 1]);
    const auto [b0, b1] = elems_of(table_order[j]);
    uint32_t n = 0;
    while (a0 + n < a1 && b0 + n < b1 && elem(a0 + n) == elem(b0 + n)) ++n;
    table_shared[j] = n;
  }

  // The CTRs grouped by table (a counting sort), and each CTR's code per slot
  // of its table: the stored code of the slot's key, the default code at a
  // free slot.
  std::vector<uint32_t> fill(Q, 0);
  for (const uint32_t q : ensemble.ctr_table_) ++fill[q];
  table_ctr_begin = prefix_sums(Q, [&](size_t q) { return fill[q]; });
  std::copy(table_ctr_begin.begin(), table_ctr_begin.end() - 1, fill.begin());
  table_ctrs.resize(R);
  for (uint32_t r = 0; r < R; ++r) table_ctrs[fill[ensemble.ctr_table_[r]]++] = r;
  ctr_slot_code_begin = prefix_sums(R, [&](size_t r) {
    const uint32_t q = ensemble.ctr_table_[r];
    return table_slot_begin[q + 1] - table_slot_begin[q];
  });
  ctr_slot_codes.resize(ctr_slot_code_begin.back());
  std::vector<uint32_t> code_begin =
      prefix_sums(R, [&](size_t r) { return ensemble.table_size_[ensemble.ctr_table_[r]]; });
  for (uint32_t r = 0; r < R; ++r) {
    const uint32_t q = ensemble.ctr_table_[r];
    for (uint32_t s = table_slot_begin[q]; s < table_slot_begin[q + 1]; ++s) {
      ctr_slot_codes[ctr_slot_code_begin[r] + s - table_slot_begin[q]] =
          pos[s] != free_slot ? ensemble.ctr_codes_[code_begin[r] + pos[s]] : ensemble.ctr_default_code_[r];
    }
  }
}

KernelTables::KernelTables(const ObliviousTreeEnsemble& ensemble) {
  const size_t T = ensemble.depth_.size();
  const size_t K = ensemble.n_outputs_;
  border_begin = prefix_sums(ensemble.border_count_.size(), [&](size_t f) { return ensemble.border_count_[f]; });
  onehot_value_begin = prefix_sums(ensemble.onehot_count_.size(), [&](size_t g) { return ensemble.onehot_count_[g]; });
  proj_elem_begin = prefix_sums(ensemble.proj_size_.size(), [&](size_t p) { return ensemble.proj_size_[p]; });
  for (const uint32_t n : ensemble.proj_size_) max_projection = std::max(max_projection, n);
  build_ctr_hash_tables(ensemble);
  split_begin = prefix_sums(T, [&](size_t t) { return ensemble.depth_[t]; });
  build_split_conditions(ensemble);
  leaf_begin = prefix_sums(T, [&](size_t t) { return (size_t{1} << ensemble.depth_[t]) * K; });

  // The binning of the kernels walks a complete binary search tree of 8
  // levels per feature, stored breadth-first (see scalar::bin_code): the
  // borders padded with +inf to 255 sorted values; node c of level l is the
  // sorted value at (2c + 1) * 2^(7-l) - 1, the middle of its range. Entry
  // 255 only pads the table to 256 floats.
  border_heap.assign(ensemble.numeric_column_.size() * 256, std::numeric_limits<float>::infinity());
  for (size_t f = 0; f < ensemble.numeric_column_.size(); ++f) {
    const size_t b0 = border_begin[f];
    const size_t nb = border_begin[f + 1] - b0;
    for (size_t l = 0; l < 8; ++l) {
      const size_t step = size_t{128} >> l;
      for (size_t c = 0; c < (size_t{1} << l); ++c) {
        const size_t pos = (2 * c + 1) * step - 1;
        if (pos < nb) border_heap[f * 256 + (size_t{1} << l) - 1 + c] = ensemble.borders_[b0 + pos];
      }
    }
  }

  // The leaf tables of the SIMD backends: for each tree and output, that
  // output's leaf values (or int8 codes) contiguous, padded with zeros to at
  // least 16 entries so a register lookup reads a full vector.
  leaf_out_begin =
      prefix_sums(T * K, [&](size_t i) { return std::max<size_t>(size_t{1} << ensemble.depth_[i / K], 16); });
  const bool int8 = ensemble.leaf_type_ == LeafType::int8;
  leaves_by_output.assign(int8 ? 0 : leaf_out_begin.back(), 0.0f);
  leaves_q_by_output.assign(int8 ? leaf_out_begin.back() : 0, 0);
  for (size_t t = 0; t < T; ++t) {
    for (size_t k = 0; k < K; ++k) {
      const size_t out = leaf_out_begin[t * K + k];
      for (size_t j = 0; j < (size_t{1} << ensemble.depth_[t]); ++j) {
        const size_t idx = leaf_begin[t] + j * K + k;
        if (int8) {
          leaves_q_by_output[out + j] = ensemble.leaves_q_[idx];
        } else {
          leaves_by_output[out + j] = ensemble.leaves_[idx];
        }
      }
    }
  }

  // Int8: the unit of each block of trees is its largest step / 128, and
  // tree t's multiplier is step[t] / unit (a power of two in 1 .. 128 by the
  // quantization rule, checked when bytes are loaded).
  if (int8) {
    for (size_t t0 = 0; t0 < T; t0 += int8_tree_block) {
      const size_t t1 = std::min<size_t>(t0 + int8_tree_block, T);
      const float largest = *std::max_element(ensemble.leaf_scale_.begin() + t0, ensemble.leaf_scale_.begin() + t1);
      const double unit = static_cast<double>(largest) / 128.0;
      block_unit.push_back(unit);
      for (size_t t = t0; t < t1; ++t) tree_mult.push_back(static_cast<uint8_t>(ensemble.leaf_scale_[t] / unit));
    }
  }
}

}  // namespace boxwood
