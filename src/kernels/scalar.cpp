// The scalar reference backend: plain C++ for one block of observations.

#include <algorithm>
#include <cmath>

#include "kernels/kernels.hpp"

namespace boxwood {
namespace scalar {
namespace {

/// Code of one value of numeric split feature f: the number of borders b with
/// x > b. The borders, padded with +inf to 255, are stored as a complete binary
/// search tree of 8 levels in breadth-first order (node h has the children
/// 2h + 1 and 2h + 2; level l holds the nodes 2^l - 1 .. 2^(l+1) - 2), so the
/// search has no branches and a SIMD backend can read a whole level from
/// registers. x > +inf is false and NaN compares false, so both walk left
/// where the real borders end (to 0 for NaN). NaN then gets border_count if
/// nan_high.
uint8_t bin_code(const OteView& view, uint32_t f, float x) {
  const float* t = view.border_heap + static_cast<size_t>(f) * 256;
  uint32_t h = 0;
  for (int l = 0; l < 8; ++l) h = 2 * h + 1 + (x > t[h] ? 1u : 0u);
  uint32_t code = h - 255;
  if (std::isnan(x) && view.nan_high[f] != 0) {
    code = view.border_begin[f + 1] - view.border_begin[f];
  }
  return static_cast<uint8_t>(code);
}

/// Leaf indices of observations [i0, n_obs) of a block in tree t, into idx[0, observations - i0):
/// bit l = split l is true (GT: code > arg, EQ: code == arg), index =
/// sum_l bit_l * 2^l. One pass over the codes per split, which the compiler
/// vectorizes.
void tree_leaves(const OteView& view, const uint8_t* codes, size_t n_obs, size_t i0, uint32_t t, uint8_t* idx) {
  const size_t n = n_obs - i0;
  std::fill(idx, idx + n, uint8_t{0});
  for (uint32_t l = 0; l < view.depth[t]; ++l) {
    const uint32_t cond = view.split_cond[view.split_begin[t] + l];
    const uint8_t* c = codes + static_cast<size_t>(view.cond_feature[cond]) * n_obs + i0;
    const uint8_t arg = view.cond_arg[cond];
    const uint8_t bit = static_cast<uint8_t>(1u << l);
    if (view.cond_kind[cond] != 0) {
      for (size_t i = 0; i < n; ++i) idx[i] |= c[i] == arg ? bit : uint8_t{0};
    } else {
      for (size_t i = 0; i < n; ++i) idx[i] |= c[i] > arg ? bit : uint8_t{0};
    }
  }
}

/// Observations up to this count take the backend's leaves_one instead of tree_leaves.
constexpr size_t few_observations = 8;

/// Calls f(t, idx) for every tree t in order, with idx the leaf indices of
/// observations [i0, n_obs) in tree t.
template <class F>
void for_each_tree(const OteView& view, const uint8_t* codes, size_t n_obs, size_t i0, F f) {
  uint8_t idx[block_size];
  for (uint32_t t = 0; t < view.n_trees; ++t) {
    tree_leaves(view, codes, n_obs, i0, t, idx);
    f(t, idx);
  }
}

/// Adds the leaf values of one observation, given its leaf index in every tree, to its K margins m, by the
/// rule of accumulate_tail. Each margin is summed in a local, as a chain of additions in tree order (or
/// block order for Int8).
void add_leaves_one(const OteView& view, const uint8_t* idx, double* m) {
  for (uint32_t k = 0; k < view.n_outputs; ++k) {
    double sum = m[k];
    if (view.leaf_type == LeafType::float32) {
      for (uint32_t t = 0; t < view.n_trees; ++t) {
        sum += static_cast<double>(view.leaves_by_output[view.leaf_out_begin[t * view.n_outputs + k] + idx[t]]);
      }
    } else {
      for (uint32_t t0 = 0; t0 < view.n_trees; t0 += int8_tree_block) {
        int32_t block = 0;
        for (uint32_t t = t0; t < std::min(t0 + int8_tree_block, view.n_trees); ++t) {
          block += view.leaves_q_by_output[view.leaf_out_begin[t * view.n_outputs + k] + idx[t]] * view.tree_mult[t];
        }
        sum += view.block_unit[t0 / int8_tree_block] * static_cast<double>(block);
      }
    }
    m[k] = sum;
  }
}

}  // namespace

void leaves_one(const OteView& view, const uint8_t* codes, size_t n_obs, size_t i, const BlockScratch& scratch,
                uint8_t* idx) {
  uint8_t* bit = scratch.conds;
  for (uint32_t c = 0; c < view.n_conds; ++c) {
    const uint8_t code = codes[size_t{view.cond_feature[c]} * n_obs + i];
    bit[c] = view.cond_kind[c] != 0 ? code == view.cond_arg[c] : code > view.cond_arg[c];
  }
  for (uint32_t t = 0; t < view.n_trees; ++t) {
    const uint32_t* split = view.split_cond + view.split_begin[t];
    uint32_t leaf = 0;
    for (uint32_t l = 0; l < view.depth[t]; ++l) leaf |= uint32_t{bit[split[l]]} << l;
    idx[t] = static_cast<uint8_t>(leaf);
  }
}

void encode_numeric_tail(const OteView& view, const float* rows, size_t n_obs, size_t i0, uint8_t* codes) {
  for (uint32_t f = 0; f < view.n_numeric_features; ++f) {
    const float* x = rows + view.numeric_column[f];
    uint8_t* c = codes + static_cast<size_t>(f) * n_obs;
    for (size_t i = i0; i < n_obs; ++i) c[i] = bin_code(view, f, x[i * view.n_numeric]);
  }
}

void accumulate_tail(const OteView& view, const uint8_t* codes, size_t n_obs, size_t i0, const BlockScratch& scratch,
                     double* margins, LeavesOne one) {
  if (n_obs - i0 <= few_observations) {
    for (size_t i = i0; i < n_obs; ++i) {
      one(view, codes, n_obs, i, scratch, scratch.leaves);
      add_leaves_one(view, scratch.leaves, margins + i * view.n_outputs);
    }
    return;
  }
  if (view.leaf_type == LeafType::float32) {
    for_each_tree(view, codes, n_obs, i0, [&](uint32_t t, const uint8_t* idx) {
      for (size_t i = i0; i < n_obs; ++i) {
        for (uint32_t k = 0; k < view.n_outputs; ++k) {
          const float w = view.leaves_by_output[view.leaf_out_begin[t * view.n_outputs + k] + idx[i - i0]];
          margins[i * view.n_outputs + k] += static_cast<double>(w);
        }
      }
    });
    return;
  }
  // The int8 sums of each block of kInt8TreeBlock trees, added to the margins
  // after the block's last tree.
  const size_t n = (n_obs - i0) * view.n_outputs;
  int32_t* sum = scratch.sums;
  std::fill(sum, sum + n, 0);
  for_each_tree(view, codes, n_obs, i0, [&](uint32_t t, const uint8_t* idx) {
    for (size_t i = 0; i < n_obs - i0; ++i) {
      for (uint32_t k = 0; k < view.n_outputs; ++k) {
        sum[i * view.n_outputs + k] +=
            view.leaves_q_by_output[view.leaf_out_begin[t * view.n_outputs + k] + idx[i]] * view.tree_mult[t];
      }
    }
    if ((t + 1) % int8_tree_block == 0 || t + 1 == view.n_trees) {
      const double unit = view.block_unit[t / int8_tree_block];
      for (size_t j = 0; j < n; ++j) margins[i0 * view.n_outputs + j] += unit * static_cast<double>(sum[j]);
      std::fill(sum, sum + n, 0);
    }
  });
}

void leaf_index_tail(const OteView& view, const uint8_t* codes, size_t n_obs, size_t i0, const BlockScratch& scratch,
                     uint8_t* out, LeavesOne one) {
  if (n_obs - i0 <= few_observations) {
    for (size_t i = i0; i < n_obs; ++i) {
      one(view, codes, n_obs, i, scratch, scratch.leaves);
      std::copy(scratch.leaves, scratch.leaves + view.n_trees, out + i * view.n_trees);
    }
    return;
  }
  for_each_tree(view, codes, n_obs, i0, [&](uint32_t t, const uint8_t* idx) {
    for (size_t i = i0; i < n_obs; ++i) out[i * view.n_trees + t] = idx[i - i0];
  });
}

void encode(const OteView& view, const float* rows, const int32_t* cat_hashes, size_t n_obs,
            const BlockScratch& scratch, uint8_t* codes) {
  encode_numeric_tail(view, rows, n_obs, 0, codes);
  encode_categorical(view, rows, cat_hashes, n_obs, ctr_lookup, scratch, codes);
}

void accumulate(const OteView& view, const uint8_t* codes, size_t n_obs, const BlockScratch& scratch, double* margins) {
  accumulate_tail(view, codes, n_obs, 0, scratch, margins, leaves_one);
}

void leaf_index(const OteView& view, const uint8_t* codes, size_t n_obs, const BlockScratch& scratch, uint8_t* out) {
  leaf_index_tail(view, codes, n_obs, 0, scratch, out, leaves_one);
}

}  // namespace scalar
}  // namespace boxwood
