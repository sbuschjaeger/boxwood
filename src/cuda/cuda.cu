// The CUDA backend (see device.hpp): the trees and the fit passes on the device.
//
// Every sum over observations runs in an order fixed by the number of
// observations alone: a CUDA block of a fixed size takes a fixed range of
// observations, and the partial sums of the blocks are added in block order.
// So the results do not depend on the GPU or on the scheduling, and a fit gives
// the same bits on every run. Prediction adds in tree order with explicit
// round-to-nearest operations (__dadd_rn, __dmul_rn), which the compiler does
// not fuse, so it gives the bits of the CPU backends.

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "boxwood/error.hpp"
#include "cuda/device.hpp"
#include "kernels/kernels.hpp"

namespace boxwood {
namespace cuda {

namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw Error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

/// Checks the launch of the kernel before it.
void check_launch(const char* kernel) { check(cudaGetLastError(), kernel); }

/// A device array that frees itself. resize keeps the allocation when it is
/// large enough (the contents are then undefined), so a reused array stops
/// allocating.
template <class T>
class DeviceArray {
 public:
  DeviceArray() = default;
  ~DeviceArray() { release(); }
  DeviceArray(DeviceArray&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(o.n_), cap_(o.cap_) {}
  DeviceArray& operator=(DeviceArray&& o) noexcept {
    if (this != &o) {
      release();
      p_ = std::exchange(o.p_, nullptr);
      n_ = o.n_;
      cap_ = o.cap_;
    }
    return *this;
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void resize(size_t n) {
    if (n > cap_) {
      release();
      check(cudaMalloc(&p_, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
      cap_ = n;
    }
    n_ = n;
  }
  void upload(const T* host, size_t n) {
    resize(n);
    if (n != 0) check(cudaMemcpy(p_, host, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy to the device");
  }
  void upload(const std::vector<T>& host) { upload(host.data(), host.size()); }
  void download(T* host, size_t n) const {
    if (n != 0) check(cudaMemcpy(host, p_, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy to the host");
  }
  void zero() {
    if (n_ != 0) check(cudaMemset(p_, 0, n_ * sizeof(T)), "cudaMemset");
  }
  T* get() const { return p_; }
  size_t size() const { return n_; }

 private:
  void release() {
    if (p_ != nullptr) cudaFree(p_);  // fails only at exit, when the context is gone
    p_ = nullptr;
    cap_ = n_ = 0;
  }
  T* p_ = nullptr;
  size_t n_ = 0;
  size_t cap_ = 0;
};

constexpr unsigned threads_per_block = 256;  // threads per block of the per-observation kernels
constexpr size_t max_sum_chunk = 1024;       // observations per warp in bin_sums_kernel, before the memory cap
constexpr size_t shared_hist_bytes = 48 * 1024;

unsigned blocks_for(size_t n, unsigned threads = threads_per_block) {
  return static_cast<unsigned>((n + threads - 1) / threads);
}

// ---------------------------------------------------------------------------
// The trees.

/// The trees as the kernels read them: per split its feature, kind (0: code >
/// arg, 1: code == arg) and arg.
struct Trees {
  uint32_t n_trees, n_outputs, n_features;
  bool int8;
  const uint32_t* split_begin;  // T + 1
  const uint8_t* depth;
  const uint32_t* feature;
  const uint8_t* kind;
  const uint8_t* arg;
  const float* leaves;             // Float32: leaves_by_output
  const int8_t* leaves_q;          // Int8: leaves_q_by_output
  const uint32_t* leaf_out_begin;  // T * K + 1
  const uint8_t* mult;             // Int8: T
  const double* unit;              // Int8: one per block of int8_tree_block trees
};

/// The numeric encoder: each numeric split feature's input column and border search tree (see
/// scalar::bin_code).
struct Encoder {
  uint32_t n_numeric_features, n_numeric;
  const uint32_t* column;       // F
  const float* heap;            // F * 256
  const uint8_t* nan_high;      // F
  const uint8_t* border_count;  // F
};

/// The categorical encoder (see scalar::encode_categorical): the one-hot features, the elements of the CTR
/// projections, the CTR hash tables and each CTR's code per slot.
struct CategoricalEncoder {
  uint32_t n_numeric_features, n_numeric, n_categorical, n_onehot, n_tables;
  const uint32_t* onehot_column;       // G
  const uint32_t* onehot_value_begin;  // G + 1
  const int32_t* onehot_values;
  const uint32_t* proj_elem_begin;  // P + 1
  const uint8_t* elem_kind;         // 0 = category hash, 1 = float border, 2 = category equals value
  const uint32_t* elem_column;
  const float* elem_border;
  const uint8_t* elem_nan_high;
  const int32_t* elem_value;
  const uint32_t* table_projection;  // Q
  const uint32_t* table_slot_begin;  // Q + 1
  const uint64_t* table_slot_keys;
  const uint64_t* table_empty_key;      // Q
  const uint32_t* table_ctr_begin;      // Q + 1
  const uint32_t* table_ctrs;           // the CTRs of each table
  const uint32_t* ctr_slot_code_begin;  // R + 1
  const uint8_t* ctr_slot_codes;
};

/// The codes of n observations on the device, feature-major: codes[f * n + i].
struct Codes {
  const uint8_t* codes;
  size_t n;
};

/// The codes of one observation.
struct ObsCodes {
  const uint8_t* codes;
  size_t stride;

  __device__ uint8_t operator[](uint32_t f) const { return codes[f * stride]; }
};

__device__ ObsCodes obs_codes(const Codes& c, size_t i) { return ObsCodes{c.codes + i, c.n}; }

/// The one-hot and CTR codes of n observations (codes[f * n + i] for the split features from n_numeric_features
/// on), from the signed 32-bit hashes of their categories (hashes: n x n_categorical) and, for the CTR elements
/// with a numeric border, their rows. The integer hashing and the float compares of scalar::encode_categorical,
/// so the codes are the same: the hash of a projection is acc = M * acc + M^2 * v over its elements, from 0.
__global__ void encode_categorical_kernel(CategoricalEncoder e, const int32_t* __restrict__ hashes,
                                          const float* __restrict__ rows, size_t n, uint8_t* __restrict__ codes) {
  constexpr uint64_t mix = 0x4906BA494954CB65ULL;  // CatBoost's CalcHash multiplier
  constexpr uint64_t mix2 = mix * mix;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  const int32_t* h = hashes + i * e.n_categorical;
  for (uint32_t g = 0; g < e.n_onehot; ++g) {
    const int32_t v = h[e.onehot_column[g]];
    const uint32_t b = e.onehot_value_begin[g], end = e.onehot_value_begin[g + 1];
    uint32_t code = 0;
    for (uint32_t j = b; j < end && code == 0; ++j) {
      if (e.onehot_values[j] == v) code = j - b + 1;
    }
    codes[size_t{e.n_numeric_features + g} * n + i] = static_cast<uint8_t>(code);
  }
  for (uint32_t q = 0; q < e.n_tables; ++q) {
    const uint32_t p = e.table_projection[q];
    uint64_t key = 0;
    for (uint32_t el = e.proj_elem_begin[p]; el < e.proj_elem_begin[p + 1]; ++el) {
      const uint32_t col = e.elem_column[el];
      uint64_t v;
      if (e.elem_kind[el] == 0) {
        v = static_cast<uint64_t>(static_cast<int64_t>(h[col]));  // sign-extended
      } else if (e.elem_kind[el] == 1) {
        const float x = rows[i * e.n_numeric + col];
        const float border = e.elem_border[el];
        v = e.elem_nan_high[el] != 0 ? !(x <= border) : x > border;
      } else {
        v = h[col] == e.elem_value[el];
      }
      key = mix * key + mix2 * v;
    }
    // Linear probing from ctr_slot (kernels.hpp); the table is never full, so a probe ends at the key or a free
    // slot.
    const uint64_t* keys = e.table_slot_keys + e.table_slot_begin[q];
    const uint32_t mask = e.table_slot_begin[q + 1] - e.table_slot_begin[q] - 1;
    const uint64_t empty = e.table_empty_key[q];
    uint32_t slot = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
    while (keys[slot] != key && keys[slot] != empty) slot = (slot + 1) & mask;
    for (uint32_t c = e.table_ctr_begin[q]; c < e.table_ctr_begin[q + 1]; ++c) {
      const uint32_t r = e.table_ctrs[c];
      codes[size_t{e.n_numeric_features + e.n_onehot + r} * n + i] = e.ctr_slot_codes[e.ctr_slot_code_begin[r] + slot];
    }
  }
}

/// The numeric codes of n observations (codes[f * n + i]) from their rows (n x n_numeric, row-major), by the rule of
/// scalar::bin_code: the number of borders b with x > b, found in the feature's search tree of 8 levels; NaN
/// compares false and walks to 0, then gets border_count if nan_high.
__global__ void encode_kernel(Encoder e, const float* __restrict__ rows, size_t n, uint8_t* __restrict__ numeric) {
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  const float* x = rows + i * e.n_numeric;
  for (uint32_t f = 0; f < e.n_numeric_features; ++f) {
    const float v = x[e.column[f]];
    const float* t = e.heap + size_t{f} * 256;
    uint32_t h = 0;
    for (int l = 0; l < 8; ++l) h = 2 * h + 1 + (v > t[h] ? 1u : 0u);
    uint32_t code = h - 255;
    if (isnan(v) && e.nan_high[f] != 0) code = e.border_count[f];
    numeric[size_t{f} * n + i] = static_cast<uint8_t>(code);
  }
}

/// The leaf index of every observation in every tree, tree-major (leaf[t * n + i]).
__global__ void leaf_kernel(Trees m, Codes codes, uint8_t* __restrict__ leaf) {
  const size_t n = codes.n;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  const ObsCodes c = obs_codes(codes, i);
  for (uint32_t t = 0; t < m.n_trees; ++t) {
    uint32_t idx = 0;
    const uint32_t s0 = m.split_begin[t];
    for (uint32_t l = 0; l < m.depth[t]; ++l) {
      const uint32_t s = s0 + l;
      const uint8_t v = c[m.feature[s]];
      const bool bit = m.kind[s] != 0 ? v == m.arg[s] : v > m.arg[s];
      idx |= uint32_t{bit} << l;
    }
    leaf[size_t{t} * n + i] = static_cast<uint8_t>(idx);
  }
}

/// margins = bias + the leaf values, by the rule of scalar::accumulate_tail: Float32 adds each tree's leaf in tree
/// order, Int8 adds unit * (the exact int32 sum of q * mult) per block of trees, in block order.
__global__ void accumulate_kernel(Trees m, const uint8_t* __restrict__ leaf, size_t n, const double* __restrict__ bias,
                                  double* __restrict__ margins) {
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  const uint32_t K = m.n_outputs;
  for (uint32_t k = 0; k < K; ++k) {
    double sum = bias[k];
    if (!m.int8) {
      for (uint32_t t = 0; t < m.n_trees; ++t) {
        const float w = m.leaves[m.leaf_out_begin[t * K + k] + leaf[size_t{t} * n + i]];
        sum = __dadd_rn(sum, static_cast<double>(w));
      }
    } else {
      for (uint32_t t0 = 0; t0 < m.n_trees; t0 += int8_tree_block) {
        int32_t block = 0;
        const uint32_t t1 = min(t0 + int8_tree_block, m.n_trees);
        for (uint32_t t = t0; t < t1; ++t) {
          block += int32_t{m.leaves_q[m.leaf_out_begin[t * K + k] + leaf[size_t{t} * n + i]]} * int32_t{m.mult[t]};
        }
        sum = __dadd_rn(sum, __dmul_rn(m.unit[t0 / int8_tree_block], static_cast<double>(block)));
      }
    }
    margins[i * K + k] = sum;
  }
}

/// The margins of at most max_outputs outputs straight from the codes, by the rule of accumulate_kernel, with the
/// sums in registers: no leaf indices go through memory.
template <uint32_t max_outputs>
__global__ void predict_kernel(Trees m, Codes codes, const double* __restrict__ bias, double* __restrict__ margins) {
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= codes.n) return;
  const ObsCodes c = obs_codes(codes, i);
  const uint32_t K = m.n_outputs;
  double sum[max_outputs];
  int32_t block[max_outputs];
#pragma unroll
  for (uint32_t k = 0; k < max_outputs; ++k) {
    sum[k] = k < K ? bias[k] : 0.0;
    block[k] = 0;
  }
  for (uint32_t t = 0; t < m.n_trees; ++t) {
    uint32_t idx = 0;
    const uint32_t s0 = m.split_begin[t];
    for (uint32_t l = 0; l < m.depth[t]; ++l) {
      const uint32_t s = s0 + l;
      const uint8_t v = c[m.feature[s]];
      const bool bit = m.kind[s] != 0 ? v == m.arg[s] : v > m.arg[s];
      idx |= uint32_t{bit} << l;
    }
    if (!m.int8) {
#pragma unroll
      for (uint32_t k = 0; k < max_outputs; ++k) {
        if (k < K) sum[k] = __dadd_rn(sum[k], static_cast<double>(m.leaves[m.leaf_out_begin[t * K + k] + idx]));
      }
    } else {
#pragma unroll
      for (uint32_t k = 0; k < max_outputs; ++k) {
        if (k < K) block[k] += int32_t{m.leaves_q[m.leaf_out_begin[t * K + k] + idx]} * int32_t{m.mult[t]};
      }
      if ((t + 1) % int8_tree_block == 0 || t + 1 == m.n_trees) {
        const double unit = m.unit[t / int8_tree_block];
#pragma unroll
        for (uint32_t k = 0; k < max_outputs; ++k) {
          sum[k] = __dadd_rn(sum[k], __dmul_rn(unit, static_cast<double>(block[k])));
          block[k] = 0;
        }
      }
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < max_outputs; ++k) {
    if (k < K) margins[i * K + k] = sum[k];
  }
}

/// predict_kernel for few observations: one warp per observation. Lane l evaluates tree t0 + l of every 32 trees, so
/// the loads of 32 trees overlap, and lane 0 adds their leaf values in tree order (int8: the block sums are exact
/// integers, added per block in block order), so the bits are those of predict_kernel.
template <uint32_t max_outputs>
__global__ void predict_warp_kernel(Trees m, Codes codes, const double* __restrict__ bias,
                                    double* __restrict__ margins) {
  const size_t i = (blockIdx.x * size_t{blockDim.x} + threadIdx.x) / 32;
  const unsigned lane = threadIdx.x % 32;
  if (i >= codes.n) return;  // the whole warp
  const ObsCodes c = obs_codes(codes, i);
  const uint32_t K = m.n_outputs;
  double sum[max_outputs];
  int32_t block[max_outputs];
#pragma unroll
  for (uint32_t k = 0; k < max_outputs; ++k) {
    sum[k] = k < K ? bias[k] : 0.0;
    block[k] = 0;
  }
  for (uint32_t t0 = 0; t0 < m.n_trees; t0 += 32) {
    const uint32_t t = t0 + lane;
    const uint32_t count = min(32u, m.n_trees - t0);
    double value[max_outputs];
    int32_t q[max_outputs];
    if (lane < count) {
      uint32_t idx = 0;
      const uint32_t s0 = m.split_begin[t];
      for (uint32_t l = 0; l < m.depth[t]; ++l) {
        const uint32_t s = s0 + l;
        const uint8_t v = c[m.feature[s]];
        const bool bit = m.kind[s] != 0 ? v == m.arg[s] : v > m.arg[s];
        idx |= uint32_t{bit} << l;
      }
#pragma unroll
      for (uint32_t k = 0; k < max_outputs; ++k) {
        if (k < K) {
          if (!m.int8) {
            value[k] = static_cast<double>(m.leaves[m.leaf_out_begin[t * K + k] + idx]);
          } else {
            q[k] = int32_t{m.leaves_q[m.leaf_out_begin[t * K + k] + idx]} * int32_t{m.mult[t]};
          }
        }
      }
    }
    for (uint32_t j = 0; j < count; ++j) {
#pragma unroll
      for (uint32_t k = 0; k < max_outputs; ++k) {
        if (k >= K) continue;
        if (!m.int8) {
          const double v = __shfl_sync(0xffffffffu, value[k], j);
          sum[k] = __dadd_rn(sum[k], v);
        } else {
          block[k] += __shfl_sync(0xffffffffu, q[k], j);
        }
      }
      const uint32_t tj = t0 + j;
      if (m.int8 && ((tj + 1) % int8_tree_block == 0 || tj + 1 == m.n_trees)) {
        const double unit = m.unit[tj / int8_tree_block];
#pragma unroll
        for (uint32_t k = 0; k < max_outputs; ++k) {
          sum[k] = __dadd_rn(sum[k], __dmul_rn(unit, static_cast<double>(block[k])));
          block[k] = 0;
        }
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (uint32_t k = 0; k < max_outputs; ++k) {
      if (k < K) margins[i * K + k] = sum[k];
    }
  }
}

/// Batches of fewer observations take predict_warp_kernel.
constexpr size_t max_warp_predict = 8192;

/// out (cols x rows) = the transpose of in (rows x cols), both row-major, in tiles of 32 x 32.
__global__ void transpose_kernel(const uint8_t* __restrict__ in, size_t rows, size_t cols, uint8_t* __restrict__ out) {
  __shared__ uint8_t tile[32][33];
  for (size_t r0 = size_t{blockIdx.x} * 32; r0 < rows; r0 += size_t{gridDim.x} * 32) {
    for (size_t c0 = size_t{blockIdx.y} * 32; c0 < cols; c0 += size_t{gridDim.y} * 32) {
      for (unsigned j = threadIdx.y; j < 32; j += blockDim.y) {
        const size_t r = r0 + j, c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[j][threadIdx.x] = in[r * cols + c];
      }
      __syncthreads();
      for (unsigned j = threadIdx.y; j < 32; j += blockDim.y) {
        const size_t c = c0 + j, r = r0 + threadIdx.x;
        if (r < rows && c < cols) out[c * rows + r] = tile[threadIdx.x][j];
      }
      __syncthreads();
    }
  }
}

void transpose(const uint8_t* in, size_t rows, size_t cols, uint8_t* out) {
  if (rows == 0 || cols == 0) return;
  const dim3 grid(std::min<size_t>((rows + 31) / 32, 65535), std::min<size_t>((cols + 31) / 32, 65535));
  transpose_kernel<<<grid, dim3(32, 8)>>>(in, rows, cols, out);
  check_launch("transpose_kernel");
}

/// The buffers of the prediction calls of one host thread.
struct Staging {
  int32_t* host = nullptr;  // pinned
  size_t host_count = 0;
  DeviceArray<float> rows;
  DeviceArray<int32_t> hashes;
  DeviceArray<uint8_t> codes, leaf, leaf_rows;
  DeviceArray<double> bias, margins;
  ~Staging() {
    if (host != nullptr) cudaFreeHost(host);
  }
};

Staging& staging() {
  thread_local Staging s;
  return s;
}

}  // namespace

class DeviceModel {
 public:
  explicit DeviceModel(const OteView& v) {
    n_numeric_features = v.n_numeric_features;
    n_numeric = v.n_numeric;
    std::vector<uint8_t> border_count(v.n_numeric_features);
    for (uint32_t f = 0; f < v.n_numeric_features; ++f) {
      border_count[f] = static_cast<uint8_t>(v.border_begin[f + 1] - v.border_begin[f]);
    }
    column_.upload(v.numeric_column, v.n_numeric_features);
    heap_.upload(v.border_heap, size_t{v.n_numeric_features} * 256);
    nan_high_.upload(v.nan_high, v.n_numeric_features);
    border_count_.upload(border_count);
    n_categorical = v.n_categorical;
    n_onehot = v.n_onehot;
    n_tables = v.n_tables;
    has_numeric_elements = std::find(v.elem_kind, v.elem_kind + v.proj_elem_begin[v.n_projections], uint8_t{1}) !=
                           v.elem_kind + v.proj_elem_begin[v.n_projections];
    onehot_column_.upload(v.onehot_column, v.n_onehot);
    onehot_value_begin_.upload(v.onehot_value_begin, size_t{v.n_onehot} + 1);
    onehot_values_.upload(v.onehot_values, v.onehot_value_begin[v.n_onehot]);
    const uint32_t n_elements = v.proj_elem_begin[v.n_projections];
    proj_elem_begin_.upload(v.proj_elem_begin, size_t{v.n_projections} + 1);
    elem_kind_.upload(v.elem_kind, n_elements);
    elem_column_.upload(v.elem_column, n_elements);
    elem_border_.upload(v.elem_border, n_elements);
    elem_nan_high_.upload(v.elem_nan_high, n_elements);
    elem_value_.upload(v.elem_value, n_elements);
    table_projection_.upload(v.table_projection, v.n_tables);
    table_slot_begin_.upload(v.table_slot_begin, size_t{v.n_tables} + 1);
    table_slot_keys_.upload(v.table_slot_keys, v.table_slot_begin[v.n_tables]);
    table_empty_key_.upload(v.table_empty_key, v.n_tables);
    table_ctr_begin_.upload(v.table_ctr_begin, size_t{v.n_tables} + 1);
    table_ctrs_.upload(v.table_ctrs, v.table_ctr_begin[v.n_tables]);
    ctr_slot_code_begin_.upload(v.ctr_slot_code_begin, size_t{v.n_ctr} + 1);
    ctr_slot_codes_.upload(v.ctr_slot_codes, v.ctr_slot_code_begin[v.n_ctr]);
    n_trees = v.n_trees;
    n_outputs = v.n_outputs;
    n_features = v.n_features;
    int8 = v.leaf_type == LeafType::int8;
    const uint32_t S = v.split_begin[v.n_trees];
    std::vector<uint32_t> feature(S);
    std::vector<uint8_t> kind(S), arg(S);
    for (uint32_t s = 0; s < S; ++s) {
      const uint32_t c = v.split_cond[s];
      feature[s] = v.cond_feature[c];
      kind[s] = v.cond_kind[c];
      arg[s] = v.cond_arg[c];
    }
    split_begin_.upload(v.split_begin, size_t{v.n_trees} + 1);
    depth_.upload(v.depth, v.n_trees);
    feature_.upload(feature);
    kind_.upload(kind);
    arg_.upload(arg);
    const size_t TK = size_t{v.n_trees} * v.n_outputs;
    leaf_out_begin_.upload(v.leaf_out_begin, TK + 1);
    if (int8) {
      leaves_q_.upload(v.leaves_q_by_output, v.leaf_out_begin[TK]);
      mult_.upload(v.tree_mult, v.n_trees);
      unit_.upload(v.block_unit, (size_t{v.n_trees} + int8_tree_block - 1) / int8_tree_block);
    } else {
      leaves_.upload(v.leaves_by_output, v.leaf_out_begin[TK]);
    }
  }

  Trees trees() const {
    return Trees{n_trees,        n_outputs,   n_features, int8,          split_begin_.get(), depth_.get(),
                 feature_.get(), kind_.get(), arg_.get(), leaves_.get(), leaves_q_.get(),    leaf_out_begin_.get(),
                 mult_.get(),    unit_.get()};
  }

  Encoder encoder() const {
    return Encoder{n_numeric_features, n_numeric, column_.get(), heap_.get(), nan_high_.get(), border_count_.get()};
  }

  CategoricalEncoder categorical_encoder() const {
    return CategoricalEncoder{n_numeric_features,
                              n_numeric,
                              n_categorical,
                              n_onehot,
                              n_tables,
                              onehot_column_.get(),
                              onehot_value_begin_.get(),
                              onehot_values_.get(),
                              proj_elem_begin_.get(),
                              elem_kind_.get(),
                              elem_column_.get(),
                              elem_border_.get(),
                              elem_nan_high_.get(),
                              elem_value_.get(),
                              table_projection_.get(),
                              table_slot_begin_.get(),
                              table_slot_keys_.get(),
                              table_empty_key_.get(),
                              table_ctr_begin_.get(),
                              table_ctrs_.get(),
                              ctr_slot_code_begin_.get(),
                              ctr_slot_codes_.get()};
  }

  uint32_t n_trees = 0, n_outputs = 0, n_features = 0, n_numeric_features = 0, n_numeric = 0;
  uint32_t n_categorical = 0, n_onehot = 0, n_tables = 0;
  bool int8 = false;
  bool has_numeric_elements = false;  // a CTR projection tests a numeric border

 private:
  DeviceArray<uint32_t> onehot_column_, onehot_value_begin_, proj_elem_begin_, elem_column_, table_projection_,
      table_slot_begin_, table_ctr_begin_, table_ctrs_, ctr_slot_code_begin_;
  DeviceArray<int32_t> onehot_values_, elem_value_;
  DeviceArray<uint8_t> elem_kind_, elem_nan_high_, ctr_slot_codes_;
  DeviceArray<float> elem_border_;
  DeviceArray<uint64_t> table_slot_keys_, table_empty_key_;
  DeviceArray<uint32_t> column_, split_begin_, feature_, leaf_out_begin_;
  DeviceArray<float> heap_;
  DeviceArray<uint8_t> nan_high_, border_count_, depth_, kind_, arg_, mult_;
  DeviceArray<float> leaves_;
  DeviceArray<int8_t> leaves_q_;
  DeviceArray<double> unit_;
};

bool available() {
  static const bool has_device = [] {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
  }();
  return has_device;
}

std::shared_ptr<const DeviceModel> upload_model(const OteView& view) { return std::make_shared<DeviceModel>(view); }

int32_t* host_hashes(size_t count) {
  Staging& s = staging();
  if (count > s.host_count) {
    if (s.host != nullptr) cudaFreeHost(s.host);
    s.host = nullptr;
    s.host_count = 0;
    check(cudaMallocHost(&s.host, std::max<size_t>(count, 1) * sizeof(int32_t)), "cudaMallocHost");
    s.host_count = count;
  }
  return s.host;
}

namespace {

/// The codes of a chunk on the device: the numeric ones binned there from the rows (copied there first if they
/// are in host memory), the categorical ones from the hashes of the categories (copied from the host).
Codes device_codes(const DeviceModel& model, Staging& s, const Chunk& chunk) {
  const size_t n = chunk.n;
  s.codes.resize(n * model.n_features);
  const bool categorical = model.n_features > model.n_numeric_features;
  const float* rows = chunk.rows;
  if ((model.n_numeric_features > 0 || model.has_numeric_elements) && !chunk.rows_on_device) {
    s.rows.upload(chunk.rows, n * model.n_numeric);
    rows = s.rows.get();
  }
  if (model.n_numeric_features > 0) {
    encode_kernel<<<blocks_for(n), threads_per_block>>>(model.encoder(), rows, n, s.codes.get());
    check_launch("encode_kernel");
  }
  if (categorical) {
    s.hashes.upload(chunk.categorical_hashes, n * model.n_categorical);
    encode_categorical_kernel<<<blocks_for(n), threads_per_block>>>(model.categorical_encoder(), s.hashes.get(), rows,
                                                                    n, s.codes.get());
    check_launch("encode_categorical_kernel");
  }
  return Codes{s.codes.get(), n};
}

/// The leaf indices of the chunk, tree-major, into s.leaf.
void device_leaves(const DeviceModel& model, Staging& s, const Codes& codes) {
  s.leaf.resize(codes.n * model.n_trees);
  leaf_kernel<<<blocks_for(codes.n), threads_per_block>>>(model.trees(), codes, s.leaf.get());
  check_launch("leaf_kernel");
}

}  // namespace

void accumulate(const DeviceModel& model, const Chunk& chunk, const double* bias, double* margins) {
  const size_t n = chunk.n;
  if (n == 0) return;
  Staging& s = staging();
  const uint32_t K = model.n_outputs;
  const Codes codes = device_codes(model, s, chunk);
  s.bias.upload(bias, K);
  s.margins.resize(n * K);
  const unsigned blocks = blocks_for(n);
  const Trees trees = model.trees();
  // Up to 16 outputs: one kernel from the codes, with the sums in registers. More: the leaf indices first, then
  // one output at a time.
  const unsigned warp_blocks = blocks_for(n * 32);
  if (n < max_warp_predict && K <= 4) {
    if (K == 1) {
      predict_warp_kernel<1><<<warp_blocks, threads_per_block>>>(trees, codes, s.bias.get(), s.margins.get());
    } else {
      predict_warp_kernel<4><<<warp_blocks, threads_per_block>>>(trees, codes, s.bias.get(), s.margins.get());
    }
  } else if (K == 1) {
    predict_kernel<1><<<blocks, threads_per_block>>>(trees, codes, s.bias.get(), s.margins.get());
  } else if (K <= 4) {
    predict_kernel<4><<<blocks, threads_per_block>>>(trees, codes, s.bias.get(), s.margins.get());
  } else if (K <= 16) {
    predict_kernel<16><<<blocks, threads_per_block>>>(trees, codes, s.bias.get(), s.margins.get());
  } else {
    device_leaves(model, s, codes);
    accumulate_kernel<<<blocks, threads_per_block>>>(trees, s.leaf.get(), n, s.bias.get(), s.margins.get());
  }
  check_launch("predict_kernel");
  s.margins.download(margins, n * K);
}

void leaf_index(const DeviceModel& model, const Chunk& chunk, uint8_t* out) {
  const size_t n = chunk.n;
  if (n == 0 || model.n_trees == 0) return;
  Staging& s = staging();
  device_leaves(model, s, device_codes(model, s, chunk));
  s.leaf_rows.resize(n * model.n_trees);
  transpose(s.leaf.get(), model.n_trees, n, s.leaf_rows.get());
  s.leaf_rows.download(out, n * model.n_trees);
}

// ---------------------------------------------------------------------------
// The fit.

namespace {

/// The loss of one observation at the margins F_k = margin[k] + c * step[k] (step null: F_k = margin[k]), as
/// Squared, Logistic and Softmax in optimize.cpp; writes g and h (K values each) when they are not null.
__device__ double eval_loss(Task task, uint32_t n_outputs, const double* margin, const double* step, double c,
                            const double* y, double* g, double* h) {
  const uint32_t K = n_outputs;
  const auto F = [&](uint32_t k) { return step != nullptr ? margin[k] + c * step[k] : margin[k]; };
  if (task == Task::regression) {
    const double d = F(0) - y[0];
    if (g != nullptr) {
      g[0] = d;
      h[0] = 1.0;
    }
    return 0.5 * d * d;
  }
  if (task == Task::binary) {
    const double f = F(0);
    const double e = exp(-fabs(f));
    const double sp = fmax(f, 0.0) + log1p(e);
    const double p = f >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
    if (g != nullptr) {
      g[0] = p - y[0];
      h[0] = p * (1.0 - p);
    }
    return sp - y[0] * f;
  }
  double mx = F(0);
  for (uint32_t k = 1; k < K; ++k) mx = fmax(mx, F(k));
  double sum = 0.0;
  for (uint32_t k = 0; k < K; ++k) sum += exp(F(k) - mx);
  const double lse = mx + log(sum);
  double loss = lse;
  for (uint32_t k = 0; k < K; ++k) {
    const double f = F(k);
    loss -= y[k] * f;
    if (g != nullptr) {
      const double p = exp(f - lse);
      g[k] = p - y[k];
      h[k] = p * (1.0 - p);
    }
  }
  return loss;
}

/// Sums the threads_per_block values of a block in a fixed tree; the result is in thread 0.
__device__ double block_sum(double v) {
  __shared__ double s[threads_per_block];
  __syncthreads();  // the threads have read the result of the call before
  s[threadIdx.x] = v;
  __syncthreads();
  for (unsigned stride = threads_per_block / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  return s[0];
}

/// margin (n x K) of the parameters theta: the bias, then each tree's leaf value in tree order.
__global__ void margins_kernel(size_t n, uint32_t n_outputs, uint32_t n_trees, const uint32_t* __restrict__ leaf_begin,
                               const uint8_t* __restrict__ leaf, const double* __restrict__ theta, size_t total,
                               double* __restrict__ margin) {
  const uint32_t K = n_outputs, T = n_trees;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  for (uint32_t k = 0; k < K; ++k) {
    double m = theta[total + k];
    for (uint32_t t = 0; t < T; ++t) m += theta[leaf_begin[t] + size_t{leaf[size_t{t} * n + i]} * K + k];
    margin[i * K + k] = m;
  }
}

/// The weighted loss of every observation at margin + c * step[slot] (slot: the observation's leaf in `block_leaf`
/// times K, or 0 without it), summed per block of threads_per_block observations into partial[blockIdx.x]; writes the
/// derivatives to g and h unless they are null.
__global__ void loss_kernel(Task task, size_t n, uint32_t n_outputs, const uint8_t* __restrict__ block_leaf,
                            const double* __restrict__ margin, const double* __restrict__ step, double c,
                            const double* __restrict__ y, const double* __restrict__ w, double* __restrict__ g,
                            double* __restrict__ h, double* __restrict__ partial) {
  const uint32_t K = n_outputs;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  double v = 0.0;
  if (i < n) {
    const uint32_t slot = block_leaf != nullptr ? uint32_t{block_leaf[i]} * K : 0;
    const double l = eval_loss(task, K, margin + i * K, step + slot, c, y + i * K, g != nullptr ? g + i * K : nullptr,
                               h != nullptr ? h + i * K : nullptr);
    v = w[i] * l;
  }
  const double s = block_sum(v);
  if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

/// out[0] = the sum of the n partial sums, in a fixed order (one block).
__global__ void sum_kernel(const double* __restrict__ partial, size_t n, double* __restrict__ out) {
  double v = 0.0;
  for (size_t p = threadIdx.x; p < n; p += threads_per_block) v += partial[p];
  const double s = block_sum(v);
  if (threadIdx.x == 0) out[0] = s;
}

/// The step sizes of TreeNewton's line search: 1, 1/2, ..., 2^-10 (see tree_newton in optimize.cpp).
constexpr int n_step_sizes = 11;

/// The scalars of a TreeNewton sweep, on the device, so a block step needs no round trip to the host.
struct NewtonState {
  double data;                   // the mean weighted loss at the margins
  double pen;                    // the penalty at theta
  int chosen;                    // the step size of the current block: 2^-chosen; -1: no step (or not decided yet)
  int undecided;                 // 1: the size 1 was rejected, the smaller ones are still to be tried
  double pen_at[n_step_sizes];   // the penalty after the step with each size
  double data_at[n_step_sizes];  // the mean weighted loss after it
};

/// The Newton step of a block from its sums (w * g, w * h interleaved, len parameters), as in tree_newton, and the
/// penalty after the step with every step size (summed over the parameters in order, as on the CPU). One block.
__global__ void newton_step_kernel(uint32_t len, double lam, double weight_sum, bool is_bias,
                                   const double* __restrict__ sums, const double* __restrict__ theta,
                                   const double* __restrict__ anchor, double* __restrict__ step, NewtonState* state) {
  for (uint32_t j = threadIdx.x; j < len; j += blockDim.x) {
    const double G = sums[2 * j] / weight_sum + lam * (is_bias ? 0.0 : theta[j] - anchor[j]);
    const double H = sums[2 * j + 1] / weight_sum + lam;
    step[j] = H != 0.0 ? -G / H : 0.0;
  }
  __syncthreads();
  if (threadIdx.x < n_step_sizes) {
    const double c = ldexp(1.0, -static_cast<int>(threadIdx.x));
    double pen = state->pen;
    for (uint32_t j = 0; !is_bias && j < len; ++j) {
      const double d0 = theta[j] - anchor[j];
      const double d1 = d0 + c * step[j];
      pen += 0.5 * lam * (d1 * d1 - d0 * d0);
    }
    state->pen_at[threadIdx.x] = pen;
  }
  if (threadIdx.x == 0) {
    state->chosen = -1;
    state->undecided = 0;
  }
}

/// The weighted loss of every observation after the step of the block with the step sizes 2^-first ..
/// 2^-(first + count - 1), summed per CUDA block into partial[blockIdx.x * count + q]. The derivatives after the
/// size 1 go to (g1, h1). With `gated`, only if the size 1 was rejected.
template <int count>
__global__ void step_losses_kernel(Task task, size_t n, uint32_t n_outputs, const uint8_t* __restrict__ block_leaf,
                                   const double* __restrict__ margin, const double* __restrict__ step, int first,
                                   const double* __restrict__ y, const double* __restrict__ w, double* __restrict__ g1,
                                   double* __restrict__ h1, double* __restrict__ partial, const NewtonState* state,
                                   bool gated) {
  if (gated && state->undecided == 0) return;
  const uint32_t K = n_outputs;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  double v[count];
  for (int q = 0; q < count; ++q) v[q] = 0.0;
  if (i < n) {
    const uint32_t slot = block_leaf != nullptr ? uint32_t{block_leaf[i]} * K : 0;
    for (int q = 0; q < count; ++q) {
      const int size = first + q;
      double* g = size == 0 ? g1 + i * K : nullptr;
      double* h = size == 0 ? h1 + i * K : nullptr;
      v[q] = w[i] * eval_loss(task, K, margin + i * K, step + slot, ldexp(1.0, -size), y + i * K, g, h);
    }
  }
  for (int q = 0; q < count; ++q) {
    const double s = block_sum(v[q]);
    if (threadIdx.x == 0) partial[size_t{blockIdx.x} * count + q] = s;
  }
}

/// The line search of a block from the partial loss sums of the step sizes 2^-first ..: the first size whose
/// objective is not above the current one (any size without a line search) becomes the step, as in tree_newton,
/// and theta of the block moves by it. If size 1 is rejected, the gated kernels try the smaller ones; if none is
/// taken, the block takes no step. One block.
template <int count>
__global__ void choose_step_kernel(const double* __restrict__ partial, size_t parts, int first, double weight_sum,
                                   bool line_search, uint32_t len, const double* __restrict__ step,
                                   double* __restrict__ theta, NewtonState* state, bool gated) {
  if (gated && state->undecided == 0) return;
  __shared__ int chosen;
  for (int q = 0; q < count; ++q) {
    double v = 0.0;
    for (size_t p = threadIdx.x; p < parts; p += blockDim.x) v += partial[p * count + q];
    const double s = block_sum(v);
    if (threadIdx.x == 0) state->data_at[first + q] = s / weight_sum;
  }
  if (threadIdx.x == 0) {
    chosen = -1;
    for (int q = 0; q < count && chosen < 0; ++q) {
      const int size = first + q;
      if (!line_search || state->data_at[size] + state->pen_at[size] <= state->data + state->pen) chosen = size;
    }
    if (chosen >= 0) {
      state->data = state->data_at[chosen];
      state->pen = state->pen_at[chosen];
    }
    state->chosen = chosen;
    state->undecided = chosen < 0 && first == 0 && line_search ? 1 : 0;
  }
  __syncthreads();
  if (chosen >= 0) {
    const double c = ldexp(1.0, -chosen);
    for (uint32_t j = threadIdx.x; j < len; j += blockDim.x) theta[j] += c * step[j];
  }
}

/// Takes the chosen step: margin += c * step[slot], and the derivatives there become the current ones (those of
/// size 1 are kept from step_losses_kernel; for a smaller size they are computed again, at the same margins).
__global__ void accept_step_kernel(Task task, size_t n, uint32_t n_outputs, const uint8_t* __restrict__ block_leaf,
                                   const double* __restrict__ step, const double* __restrict__ y,
                                   double* __restrict__ margin, double* __restrict__ g, double* __restrict__ h,
                                   const double* __restrict__ g1, const double* __restrict__ h1,
                                   const NewtonState* state) {
  const int size = state->chosen;
  if (size < 0) return;
  const uint32_t K = n_outputs;
  const size_t i = blockIdx.x * size_t{blockDim.x} + threadIdx.x;
  if (i >= n) return;
  const uint32_t slot = block_leaf != nullptr ? uint32_t{block_leaf[i]} * K : 0;
  const double c = ldexp(1.0, -size);
  for (uint32_t k = 0; k < K; ++k) margin[i * K + k] += c * step[slot + k];
  if (size == 0) {
    for (uint32_t k = 0; k < K; ++k) {
      g[i * K + k] = g1[i * K + k];
      h[i * K + k] = h1[i * K + k];
    }
  } else {
    eval_loss(task, K, margin + i * K, nullptr, 0.0, y + i * K, g + i * K, h + i * K);
  }
}

/// The sums of w * g and w * h per bin (slot + k) of the observations: one warp per chunk of `chunk`
/// observations adds them in observation order into its own histogram of 2 * bins values (shared memory, or with
/// shared = false its part of `partial`), which it writes to partial[blockIdx.x * 2 * bins ...]. With one output,
/// each lane loads the products of its observation first and the warp passes them on in registers, so the serial
/// additions do not wait for memory; with up to 32 outputs, lane k adds output k.
template <bool shared>
__global__ void bin_sums_kernel(size_t n, size_t chunk, uint32_t n_outputs, uint32_t bins,
                                const uint8_t* __restrict__ block_leaf, const double* __restrict__ w,
                                const double* __restrict__ g, const double* __restrict__ h,
                                double* __restrict__ partial) {
  const uint32_t K = n_outputs;
  extern __shared__ double smem[];
  const unsigned lane = threadIdx.x;
  double* hist = shared ? smem : partial + size_t{blockIdx.x} * 2 * bins;
  for (uint32_t j = lane; j < 2 * bins; j += 32) hist[j] = 0.0;
  __syncwarp();
  const size_t i0 = size_t{blockIdx.x} * chunk, i1 = min(n, i0 + chunk);
  for (size_t base = i0; base < i1; base += 32) {
    const size_t i = base + lane;
    const bool real = i < i1;
    const uint32_t my_slot = real && block_leaf != nullptr ? uint32_t{block_leaf[i]} * K : 0;
    const double my_w = real ? w[i] : 0.0;
    const unsigned count = static_cast<unsigned>(min(size_t{32}, i1 - base));
    if (K == 1) {
      const double my_g = real ? my_w * g[i] : 0.0, my_h = real ? my_w * h[i] : 0.0;
      for (unsigned j = 0; j < count; ++j) {
        const uint32_t slot = __shfl_sync(0xffffffffu, my_slot, j);
        const double gj = __shfl_sync(0xffffffffu, my_g, j), hj = __shfl_sync(0xffffffffu, my_h, j);
        if (lane == 0) {
          hist[2 * slot] += gj;
          hist[2 * slot + 1] += hj;
        }
      }
      __syncwarp();
      continue;
    }
    if (K <= 32) {
      // Lane k adds output k of every observation: the bins slot + k are its own, so the lanes need no barrier
      // between the observations, and the loads of the next observations can start early.
#pragma unroll 8
      for (unsigned j = 0; j < count; ++j) {
        const uint32_t slot = __shfl_sync(0xffffffffu, my_slot, j);
        const double wj = __shfl_sync(0xffffffffu, my_w, j);
        if (lane < K) {
          const size_t at = (base + j) * K + lane;
          hist[2 * (slot + lane)] += wj * g[at];
          hist[2 * (slot + lane) + 1] += wj * h[at];
        }
      }
      __syncwarp();
      continue;
    }
    for (unsigned j = 0; j < count; ++j) {
      const uint32_t slot = __shfl_sync(0xffffffffu, my_slot, j);
      const double wj = __shfl_sync(0xffffffffu, my_w, j);
      const size_t ij = base + j;
      for (uint32_t k = lane; k < K; k += 32) {
        hist[2 * (slot + k)] += wj * g[ij * K + k];
        hist[2 * (slot + k) + 1] += wj * h[ij * K + k];
      }
      __syncwarp();
    }
  }
  if (shared) {
    for (uint32_t j = lane; j < 2 * bins; j += 32) partial[size_t{blockIdx.x} * 2 * bins + j] = hist[j];
  }
}

/// out[j] = the sum of partial[p * width + j] over p = 0 .. parts - 1, one warp per j: lane l adds the parts l,
/// l + 32, ... in order, then the warp adds the 32 lane sums in a fixed tree.
__global__ void sum_parts_kernel(const double* __restrict__ partial, size_t parts, size_t width,
                                 double* __restrict__ out) {
  const size_t j = (blockIdx.x * size_t{blockDim.x} + threadIdx.x) / 32;
  const unsigned lane = threadIdx.x % 32;
  if (j >= width) return;
  double v = 0.0;
  for (size_t p = lane; p < parts; p += 32) v += partial[p * width + j];
  for (unsigned offset = 16; offset > 0; offset /= 2) v += __shfl_down_sync(0xffffffffu, v, offset);
  if (lane == 0) out[j] = v;
}

/// The observations of one set of a fit on the device.
struct DeviceObs {
  size_t n = 0;
  DeviceArray<uint8_t> leaf;  // T x n
  DeviceArray<double> y, w, margin;

  void upload(size_t n_obs, uint32_t n_trees, uint32_t n_outputs, const uint8_t* host_leaf, const double* host_y,
              const double* host_w) {
    const uint32_t T = n_trees, K = n_outputs;
    n = n_obs;
    DeviceArray<uint8_t> rows;
    rows.upload(host_leaf, n * T);
    leaf.resize(n * T);
    transpose(rows.get(), n, T, leaf.get());
    y.upload(host_y, n * K);
    w.upload(host_w, n);
    margin.resize(n * K);
  }
};

}  // namespace

struct DeviceFit::Impl {
  Task task;
  uint32_t n_outputs, n_trees;
  std::vector<uint32_t> leaf_begin;  // n_trees + 1
  size_t total;
  DeviceArray<uint32_t> device_leaf_begin;
  DeviceObs train, hold;
  // train, n x n_outputs: the loss derivatives at the margins, and after the step of size 1.
  DeviceArray<double> g, h, g1, h1;
  DeviceArray<double> theta, zeros;  // theta of pass and holdout_loss_sum
  DeviceArray<double> partial, loss_partial, result;
  DeviceArray<double> sums;  // pass: 2 values per parameter
  // TreeNewton: theta, the anchor, the step and the sums of the current block, and the scalars of the sweep.
  DeviceArray<double> newton_theta, anchor, step, block_sums;
  DeviceArray<NewtonState> state;
  double lambda = 0.0, weight_sum = 1.0;
  bool line_search = false;
  // One sweep as a CUDA graph, captured at the first sweep and replayed by the others: the kernels and their
  // arguments are the same in every sweep, and one launch of the graph costs less than its hundreds of kernels.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  void drop_graph() {
    if (graph_exec != nullptr) cudaGraphExecDestroy(graph_exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    graph_exec = nullptr;
    graph = nullptr;
  }
  ~Impl() { drop_graph(); }

  /// The observations per warp of bin_sums_kernel for `bins` bins: short chunks, so the warps fill the GPU and
  /// their serial sums are short, but long enough that the histograms of all warps stay below 64 MB. It depends on
  /// n and bins only.
  static size_t sum_chunk(size_t n, size_t bins) {
    size_t chunk = std::clamp<size_t>(std::bit_ceil(n / 4096 + 1), 32, max_sum_chunk);
    while (chunk < n && (n / chunk + 1) * 2 * bins * sizeof(double) > (size_t{64} << 20)) chunk *= 2;
    return chunk;
  }

  /// The kernels of one TreeNewton sweep, in stream order.
  void enqueue_sweep();

  /// The leaf row of block b in set `o` (null for the bias).
  const uint8_t* block_leaf(const DeviceObs& o, uint32_t b) const {
    return b < n_trees ? o.leaf.get() + size_t{b} * o.n : nullptr;
  }
  uint32_t block_len(uint32_t b) const { return b < n_trees ? leaf_begin[b + 1] - leaf_begin[b] : n_outputs; }

  /// The margins of set `o` at the parameters `device_theta`.
  void set_margins(DeviceObs& o, const double* device_theta) {
    if (o.n == 0) return;
    margins_kernel<<<blocks_for(o.n), threads_per_block>>>(o.n, n_outputs, n_trees, device_leaf_begin.get(),
                                                           o.leaf.get(), device_theta, total, o.margin.get());
    check_launch("margins_kernel");
  }

  /// The weighted loss sum of set `o` at margin + c * step (on the device), with derivatives into g, h.
  double loss_sum(const DeviceObs& o, uint32_t b, const double* device_step, double c, double* out_g, double* out_h) {
    if (o.n == 0) return 0.0;
    const unsigned blocks = blocks_for(o.n);
    partial.resize(blocks);
    loss_kernel<<<blocks, threads_per_block>>>(task, o.n, n_outputs, block_leaf(o, b), o.margin.get(), device_step, c,
                                               o.y.get(), o.w.get(), out_g, out_h, partial.get());
    check_launch("loss_kernel");
    result.resize(1);
    sum_kernel<<<1, threads_per_block>>>(partial.get(), blocks, result.get());
    check_launch("sum_kernel");
    double v = 0.0;
    result.download(&v, 1);
    return v;
  }

  /// The sums of w * g and w * h of block b over the training observations, interleaved (g, h) per parameter,
  /// into out (device, 2 * len values).
  void bin_sums(uint32_t b, double* out) {
    const uint32_t bins = block_len(b);
    const size_t n = train.n;
    const size_t chunk = sum_chunk(n, bins);
    const size_t parts = std::max<size_t>(1, (n + chunk - 1) / chunk);
    partial.resize(parts * 2 * bins);
    const size_t hist_bytes = size_t{2} * bins * sizeof(double);
    if (n == 0) {
      partial.zero();
    } else if (hist_bytes <= shared_hist_bytes) {
      bin_sums_kernel<true><<<static_cast<unsigned>(parts), 32, hist_bytes>>>(
          n, chunk, n_outputs, bins, block_leaf(train, b), train.w.get(), g.get(), h.get(), partial.get());
      check_launch("bin_sums_kernel");
    } else {
      bin_sums_kernel<false><<<static_cast<unsigned>(parts), 32>>>(n, chunk, n_outputs, bins, block_leaf(train, b),
                                                                   train.w.get(), g.get(), h.get(), partial.get());
      check_launch("bin_sums_kernel");
    }
    sum_parts_kernel<<<blocks_for(size_t{64} * bins), threads_per_block>>>(partial.get(), parts, size_t{2} * bins, out);
    check_launch("sum_parts_kernel");
  }
};

DeviceFit::DeviceFit(Task task, uint32_t n_outputs, uint32_t n_trees, const uint32_t* leaf_begin, size_t n,
                     const uint8_t* leaf, const double* y, const double* weight, size_t n_hold,
                     const uint8_t* hold_leaf, const double* hold_y, const double* hold_weight)
    : impl_(std::make_unique<Impl>()) {
  Impl& f = *impl_;
  f.task = task;
  f.n_outputs = n_outputs;
  f.n_trees = n_trees;
  f.leaf_begin.assign(leaf_begin, leaf_begin + n_trees + 1);
  f.total = leaf_begin[n_trees];
  f.device_leaf_begin.upload(f.leaf_begin);
  f.train.upload(n, n_trees, n_outputs, leaf, y, weight);
  if (n_hold > 0) f.hold.upload(n_hold, n_trees, n_outputs, hold_leaf, hold_y, hold_weight);
  for (DeviceArray<double>* a : {&f.g, &f.h, &f.g1, &f.h1}) a->resize(n * n_outputs);
  uint32_t max_len = n_outputs;
  for (uint32_t t = 0; t < n_trees; ++t) max_len = std::max(max_len, leaf_begin[t + 1] - leaf_begin[t]);
  f.step.resize(max_len);
  f.block_sums.resize(size_t{2} * max_len);
  f.loss_partial.resize(size_t{blocks_for(n)} * n_step_sizes);
  f.state.resize(1);
  const std::vector<double> zeros(n_outputs, 0.0);
  f.zeros.upload(zeros);
}

DeviceFit::~DeviceFit() = default;

double DeviceFit::newton_start(const double* theta, const double* anchor, double lambda, bool line_search,
                               double weight_sum, double penalty) {
  Impl& f = *impl_;
  f.drop_graph();  // its kernels have the arguments of the run before
  f.lambda = lambda;
  f.line_search = line_search;
  f.weight_sum = weight_sum;
  f.newton_theta.upload(theta, f.total + f.n_outputs);
  f.anchor.upload(anchor, f.total);
  f.set_margins(f.train, f.newton_theta.get());
  const double data = f.loss_sum(f.train, f.n_trees, f.zeros.get(), 0.0, f.g.get(), f.h.get()) / weight_sum;
  NewtonState start{};
  start.data = data;
  start.pen = penalty;
  start.chosen = -1;
  f.state.upload(&start, 1);
  return data;
}

void DeviceFit::Impl::enqueue_sweep() {
  const size_t n = train.n;
  const unsigned blocks = blocks_for(n);
  NewtonState* s = state.get();
  for (uint32_t b = 0; b <= n_trees; ++b) {
    const bool is_bias = b == n_trees;
    const uint32_t len = block_len(b);
    const size_t off = is_bias ? total : leaf_begin[b];
    double* theta_b = newton_theta.get() + off;
    const uint8_t* leaf = block_leaf(train, b);
    bin_sums(b, block_sums.get());
    newton_step_kernel<<<1, threads_per_block>>>(len, is_bias ? 0.0 : lambda, weight_sum, is_bias, block_sums.get(),
                                                 theta_b, is_bias ? nullptr : anchor.get() + off, step.get(), s);
    check_launch("newton_step_kernel");
    // The step size 1 first; the smaller sizes, all in one pass, only if it is rejected.
    const auto losses = [&]<int count>(int first, bool gated) {
      step_losses_kernel<count><<<blocks, threads_per_block>>>(task, n, n_outputs, leaf, train.margin.get(), step.get(),
                                                               first, train.y.get(), train.w.get(), g1.get(), h1.get(),
                                                               loss_partial.get(), s, gated);
      check_launch("step_losses_kernel");
      choose_step_kernel<count><<<1, threads_per_block>>>(loss_partial.get(), blocks, first, weight_sum, line_search,
                                                          len, step.get(), theta_b, s, gated);
      check_launch("choose_step_kernel");
    };
    losses.template operator()<1>(0, false);
    if (line_search) losses.template operator()<n_step_sizes - 1>(1, true);
    accept_step_kernel<<<blocks, threads_per_block>>>(task, n, n_outputs, leaf, step.get(), train.y.get(),
                                                      train.margin.get(), g.get(), h.get(), g1.get(), h1.get(), s);
    check_launch("accept_step_kernel");
  }
}

double DeviceFit::newton_sweep(double* theta) {
  Impl& f = *impl_;
  if (f.graph_exec == nullptr) {
    // Everything the kernels write is allocated before the capture, which allows no allocation.
    // (the largest of the blocks' histograms; a block with fewer bins needs no more).
    size_t most = 1;
    for (uint32_t b = 0; b <= f.n_trees; ++b) {
      const size_t bins = f.block_len(b), chunk = Impl::sum_chunk(f.train.n, bins);
      most = std::max(most, (f.train.n + chunk - 1) / chunk * 2 * bins);
    }
    f.partial.resize(most);
    check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    try {
      f.enqueue_sweep();
    } catch (...) {
      cudaGraph_t broken = nullptr;
      cudaStreamEndCapture(cudaStreamPerThread, &broken);
      if (broken != nullptr) cudaGraphDestroy(broken);
      throw;
    }
    check(cudaStreamEndCapture(cudaStreamPerThread, &f.graph), "cudaStreamEndCapture");
    check(cudaGraphInstantiate(&f.graph_exec, f.graph, 0), "cudaGraphInstantiate");
  }
  check(cudaGraphLaunch(f.graph_exec, cudaStreamPerThread), "cudaGraphLaunch");
  NewtonState end{};
  f.state.download(&end, 1);
  f.newton_theta.download(theta, f.total + f.n_outputs);
  return end.data + end.pen;
}

double DeviceFit::pass(const double* theta, double* grad, double* curv) {
  Impl& f = *impl_;
  f.theta.upload(theta, f.total + f.n_outputs);
  f.set_margins(f.train, f.theta.get());
  const double loss = f.loss_sum(f.train, f.n_trees, f.zeros.get(), 0.0, f.g.get(), f.h.get());
  const size_t P = f.total + f.n_outputs;
  f.sums.resize(2 * P);
  for (uint32_t b = 0; b <= f.n_trees; ++b) {
    const size_t off = b < f.n_trees ? f.leaf_begin[b] : f.total;
    f.bin_sums(b, f.sums.get() + 2 * off);
  }
  std::vector<double> both(2 * P);
  f.sums.download(both.data(), both.size());
  for (size_t j = 0; j < P; ++j) {
    grad[j] = both[2 * j];
    curv[j] = both[2 * j + 1];
  }
  return loss;
}

double DeviceFit::holdout_loss_sum(const double* theta) {
  Impl& f = *impl_;
  f.theta.upload(theta, f.total + f.n_outputs);
  f.set_margins(f.hold, f.theta.get());
  return f.loss_sum(f.hold, f.n_trees, f.zeros.get(), 0.0, nullptr, nullptr);
}

}  // namespace cuda
}  // namespace boxwood
