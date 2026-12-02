// Categorical encoding shared by all backends: one-hot codes, projection hashes
// and CTR table lookups. No checks and no exceptions in this code.

#include "kernels/kernels.hpp"

#include <algorithm>

namespace boxwood {
namespace scalar {
namespace {

constexpr uint64_t mix = 0x4906BA494954CB65ULL;  // CatBoost's CalcHash multiplier
// CatBoost's step acc = M * (acc + M * v) is M * acc + M^2 * v (mod 2^64): two
// independent multiplies, and for a 0/1 part only one.
constexpr uint64_t mix2 = mix * mix;

/// Mixes element e of a projection into the hashes of the observations of a block:
/// out[i] = M * in[i] + M^2 * v_i. One pass over the observations per element, so the
/// element kind is decided once per element, not per observation.
void mix_element(const OteView& view, const float* rows, const int32_t* cat_hashes, size_t n_obs, uint32_t e,
                 const uint64_t* in, uint64_t* out) {
  const uint32_t col = view.elem_column[e];
  switch (view.elem_kind[e]) {
    case 0:  // category hash, sign-extended to 64 bits
      for (size_t i = 0; i < n_obs; ++i) {
        const int64_t h = cat_hashes[i * view.n_categorical + col];
        out[i] = mix * in[i] + mix2 * static_cast<uint64_t>(h);
      }
      break;
    // The bits of the two other kinds are data-dependent and often close to
    // a coin flip, so they are mixed in by a multiply, not a branch.
    case 1: {  // float border with the feature's NaN treatment
      // x > border is false for NaN; !(x <= border) is x > border or NaN.
      const float border = view.elem_border[e];
      const bool nan_high = view.elem_nan_high[e] != 0;
      for (size_t i = 0; i < n_obs; ++i) {
        const float x = rows[i * view.n_numeric + col];
        const uint64_t bit = nan_high ? !(x <= border) : x > border;
        out[i] = mix * in[i] + mix2 * bit;
      }
      break;
    }
    default: {  // category equals value
      const int32_t value = view.elem_value[e];
      for (size_t i = 0; i < n_obs; ++i) {
        const uint64_t bit = static_cast<uint64_t>(cat_hashes[i * view.n_categorical + col] == value);
        out[i] = mix * in[i] + mix2 * bit;
      }
      break;
    }
  }
}

}  // namespace

void ctr_slots(const OteView& view, uint32_t q, const uint64_t* hash, size_t n_obs, uint32_t* slot) {
  const uint64_t* keys = view.table_slot_keys + view.table_slot_begin[q];
  const uint32_t mask = view.table_slot_begin[q + 1] - view.table_slot_begin[q] - 1;
  const uint64_t empty = view.table_empty_key[q];
  // Most keys sit in their first slot. A probe loop per observation mispredicts its
  // exit whenever the probe count varies, so the probes go in rounds without
  // a branch per observation: each round moves every observation still in `more` one slot on
  // and keeps those whose key is not there yet. The table is never full, so
  // a probe ends at the key or a free slot. The probes of the observations are
  // independent, so their cache misses overlap.
  uint32_t more[block_size];
  uint32_t n_more = 0;
  for (size_t i = 0; i < n_obs; ++i) {
    const uint32_t s = ctr_slot(hash[i], mask);
    slot[i] = s;
    more[n_more] = static_cast<uint32_t>(i);
    n_more += (keys[s] != hash[i] && keys[s] != empty) ? 1u : 0u;
  }
  while (n_more > 0) {
    uint32_t n_next = 0;
    for (uint32_t m = 0; m < n_more; ++m) {
      const uint32_t i = more[m];
      const uint32_t s = (slot[i] + 1) & mask;
      slot[i] = s;
      more[n_next] = i;
      n_next += (keys[s] != hash[i] && keys[s] != empty) ? 1u : 0u;
    }
    n_more = n_next;
  }
}

void ctr_combination_slots(const OteView& view, uint32_t q, const int32_t* const* dict_hash, const uint32_t* stride,
                           size_t n_combinations, uint32_t* slots) {
  const uint32_t p = view.table_projection[q];
  const uint32_t first = view.proj_elem_begin[p], last = view.proj_elem_begin[p + 1];
  uint64_t keys[block_size];
  for (size_t c0 = 0; c0 < n_combinations; c0 += block_size) {
    const size_t n = std::min(block_size, n_combinations - c0);
    for (size_t j = 0; j < n; ++j) {
      // The values of the elements from the index: the elements are mixed in order, so the strides grow with the
      // element (the first element's value is index % range_0, and so on).
      size_t rest = c0 + j;
      uint64_t key = 0;
      for (uint32_t e = first; e < last; ++e) {
        const size_t range = (e + 1 < last ? stride[e + 1] : n_combinations) / stride[e];
        const size_t value = rest % range;
        rest /= range;
        const uint64_t v =
            view.elem_kind[e] == 0
                ? static_cast<uint64_t>(static_cast<int64_t>(dict_hash[view.elem_column[e]][value]))  // sign-extended
                : value;
        key = mix * key + mix2 * v;
      }
      keys[j] = key;
    }
    ctr_slots(view, q, keys, n, slots + c0);
  }
}

void ctr_codes_tail(const OteView& view, uint32_t q, const uint32_t* slot, size_t n_obs, size_t i0, uint8_t* codes) {
  for (uint32_t c = view.table_ctr_begin[q]; c < view.table_ctr_begin[q + 1]; ++c) {
    const uint32_t r = view.table_ctrs[c];
    const uint8_t* slot_codes = view.ctr_slot_codes + view.ctr_slot_code_begin[r];
    uint8_t* out = codes + static_cast<size_t>(view.n_numeric_features + view.n_onehot + r) * n_obs;
    for (size_t i = i0; i < n_obs; ++i) out[i] = slot_codes[slot[i]];
  }
}

void ctr_lookup(const OteView& view, uint32_t q, const uint64_t* hash, size_t n_obs, uint8_t* codes) {
  uint32_t slot[block_size];
  ctr_slots(view, q, hash, n_obs, slot);
  ctr_codes_tail(view, q, slot, n_obs, 0, codes);
}

void encode_categorical(const OteView& view, const float* rows, const int32_t* cat_hashes, size_t n_obs,
                        CtrLookup lookup, const BlockScratch& scratch, uint8_t* codes) {
  const uint32_t F = view.n_numeric_features;
  for (uint32_t g = 0; g < view.n_onehot; ++g) {
    const int32_t* b = view.onehot_values + view.onehot_value_begin[g];
    const int32_t* e = view.onehot_values + view.onehot_value_begin[g + 1];
    uint8_t* out = codes + static_cast<size_t>(F + g) * n_obs;
    for (size_t i = 0; i < n_obs; ++i) {
      const int32_t* hit = std::find(b, e, cat_hashes[i * view.n_categorical + view.onehot_column[g]]);
      out[i] = hit != e ? static_cast<uint8_t>(hit - b + 1) : 0;
    }
  }
  // Table by table: the projection hashes of all observations, then the lookup of
  // all observations. level[d * n_obs + i] is the hash of observation i over the first d
  // elements of the current projection (level 0: 0, the start of the hash);
  // the tables come in an order where each projection only adds the elements
  // after the prefix it shares with the one before (see table_order).
  uint64_t* level = scratch.level;
  std::fill(level, level + (size_t{view.max_projection} + 1) * n_obs, uint64_t{0});
  // `valid`: how many of the levels hold the hashes of the current table's first elements. A table looked up by
  // combination computes no levels, so the next table shares its prefix with the last table that did.
  uint32_t valid = 0;
  const CtrCombinations& combinations = scratch.combinations;
  for (uint32_t j = 0; j < view.n_tables; ++j) {
    const uint32_t q = view.table_order[j];
    const uint32_t p = view.table_projection[q];
    const uint32_t first = view.proj_elem_begin[p];
    const uint32_t size = view.proj_elem_begin[p + 1] - first;
    valid = std::min(valid, view.table_shared[j]);
    if (combinations.slots != nullptr && combinations.slots[q] != nullptr) {
      // The index of each observation's combination (see CtrCombinations), one pass over the observations per
      // element, then its slot.
      uint32_t index[block_size];
      std::fill(index, index + n_obs, 0u);
      for (uint32_t e = first; e < first + size; ++e) {
        const uint32_t col = view.elem_column[e];
        const uint32_t stride = combinations.stride[e];
        switch (view.elem_kind[e]) {
          case 0: {
            const uint32_t* c = scratch.cat_codes + col;
            for (size_t i = 0; i < n_obs; ++i) index[i] += c[i * view.n_categorical] * stride;
            break;
          }
          case 1: {
            const float border = view.elem_border[e];
            const bool nan_high = view.elem_nan_high[e] != 0;
            for (size_t i = 0; i < n_obs; ++i) {
              const float x = rows[i * view.n_numeric + col];
              index[i] += (nan_high ? !(x <= border) : x > border) ? stride : 0u;
            }
            break;
          }
          default: {
            const int32_t value = view.elem_value[e];
            for (size_t i = 0; i < n_obs; ++i)
              index[i] += cat_hashes[i * view.n_categorical + col] == value ? stride : 0u;
            break;
          }
        }
      }
      uint32_t slot[block_size];
      const uint32_t* slots = combinations.slots[q];
      for (size_t i = 0; i < n_obs; ++i) slot[i] = slots[index[i]];
      ctr_codes_tail(view, q, slot, n_obs, 0, codes);
      continue;
    }
    for (uint32_t d = valid; d < size; ++d) {
      mix_element(view, rows, cat_hashes, n_obs, first + d, level + d * n_obs, level + (d + 1) * n_obs);
    }
    valid = size;
    lookup(view, q, level + size * n_obs, n_obs, codes);
  }
}

}  // namespace scalar
}  // namespace boxwood
