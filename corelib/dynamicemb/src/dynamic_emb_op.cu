/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
All rights reserved. # SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
******************************************************************************/

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "ATen/ATen.h"
#include "ATen/cuda/CUDAContext.h"
#include "cache_sgd_reduce.cuh"
#include "check.h"
#include "device_count.h"
#include "hier_output_dist/common/common.h"
#include "lookup_backward.h"
#include "lookup_forward.h"
#include "lookup_kernel.cuh"
#include "pooled_layout.cuh"
#include "torch_utils.h"
#include "utils.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <torch/torch.h>
#include <variant>

#include "table_operation/types.cuh"

namespace py = pybind11;
using namespace dyn_emb;

template <typename scalar_t>
__global__ void
compact_offsets(const scalar_t *offsets, scalar_t *features_offsets,
                const int64_t num_features, const int64_t batch_size) {
  for (int tid = threadIdx.x + blockIdx.x * blockDim.x; tid < num_features;
       tid += blockDim.x * gridDim.x) {
    features_offsets[tid] = offsets[tid * batch_size];
  }
  if (threadIdx.x == 0) {
    features_offsets[num_features] = offsets[num_features * batch_size];
  }
}

std::vector<int64_t> offsets_to_table_features_offsets(
    const at::Tensor &offsets, const std::vector<int> &table_offsets_in_feature,
    const int64_t batch_size, cudaStream_t stream) {
  int64_t table_num = table_offsets_in_feature.size() - 1;
  int64_t num_features = (offsets.numel() - 1) / batch_size;
  at::Tensor h_features_offsets =
      at::empty({num_features + 1},
                offsets.options().device(at::kCPU).pinned_memory(true));
  if (num_features == 0) {
    return {0, 0};
  }
  AT_DISPATCH_INTEGRAL_TYPES(offsets.scalar_type(), "compact_offsets", [&] {
    compact_offsets<<<num_features / 1024 + 1, 1024, 0, stream>>>(
        offsets.data_ptr<scalar_t>(), h_features_offsets.data_ptr<scalar_t>(),
        num_features, batch_size);
  });
  AT_CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<int64_t> table_features_offsets(table_offsets_in_feature.size(),
                                              0);
  for (int i = 0; i < table_offsets_in_feature.size(); ++i) {
    table_features_offsets[i] =
        h_features_offsets[table_offsets_in_feature[i]].item<int64_t>();
  }
  return table_features_offsets;
}

// API overloads share this implementation. The allocating overload is a
// gather, and an output row map can place a lookup directly into existing rows.
using MaybeTensor = std::optional<at::Tensor>;

static void read_row_map(const MaybeTensor &map, int64_t size, at::Device device,
                         const int64_t *&longs, const int32_t *&ints) {
  if (!map) return;
  TORCH_CHECK(map->device() == device && map->dim() == 1 && map->is_contiguous() &&
                  map->numel() == size,
              "row index must be a contiguous vector of length ", size,
              " on the device of the rows");
  if (map->scalar_type() == at::kInt) {
    ints = map->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(map->scalar_type() == at::kLong || map->scalar_type() == at::kUInt64,
                "row index must have int32, int64 or uint64 dtype");
    longs = static_cast<const int64_t *>(map->data_ptr());
  }
}

static bool embedding_dtype(at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16 ||
         dtype == at::kFloat8_e4m3fn;
}

void gather_embedding(at::Tensor input, at::Tensor output,
                      const MaybeTensor &index, const MaybeTensor &out_row,
                      const MaybeTensor &num_valid,
                      std::optional<int64_t> host_num_valid) {
  const auto device = input.device();
  TORCH_CHECK(input.is_cuda() && output.device() == device,
              "input and output must be on the same CUDA device");
  TORCH_CHECK(input.dim() == output.dim() && (input.dim() == 1 || input.dim() == 2),
              "input and output must both be 1-D or both be 2-D");
  const int64_t width = input.dim() == 1 ? 1 : input.size(1);
  TORCH_CHECK(input.dim() == 1 || (output.size(1) == width &&
                  (width <= 1 || (input.stride(1) == 1 && output.stride(1) == 1))),
              "input and output must have contiguous rows of the same width");
  TORCH_CHECK(output.size(0) <= 1 || output.stride(0) >= width,
              "output rows must not overlap");
  c10::cuda::CUDAGuard guard(device);
  RowMapping rows{};
  rows.input_rows = input.size(0);
  rows.output_rows = output.size(0);
  const int64_t capacity = index ? index->numel() :
                  (out_row ? out_row->numel() : rows.input_rows);
  TORCH_CHECK(index || rows.input_rows >= capacity, "input has too few rows");
  TORCH_CHECK(out_row || rows.output_rows == capacity,
              "output row count must match the number of entries");
  rows.host_limit = counted_host_limit(host_num_valid, capacity);
  rows.num_valid = counted_num_valid_ptr(num_valid, device);
  read_row_map(index, capacity, device, rows.src64, rows.src32);
  read_row_map(out_row, capacity, device, rows.dst64, rows.dst32);

  const bool raw = input.scalar_type() == output.scalar_type();
  TORCH_CHECK(raw || (embedding_dtype(input.scalar_type()) && embedding_dtype(output.scalar_type())),
              "dtype conversion is supported only for embedding types");
  const bool aligned = !(width % 4 || input.stride(0) % 4 || output.stride(0) % 4 ||
      reinterpret_cast<uintptr_t>(input.data_ptr()) % (4 * input.element_size()) ||
      reinterpret_cast<uintptr_t>(output.data_ptr()) % (4 * output.element_size()));
  dyn_emb::scatter_fused(
      input.data_ptr(), output.data_ptr(), rows, width, input.stride(0), output.stride(0),
      raw ? input.element_size() : 0, raw ? DataType::Float32 : get_data_type(input),
      raw ? DataType::Float32 : get_data_type(output), aligned,
      DeviceProp::getDeviceProp(device.index()).num_sms, at::cuda::getCurrentCUDAStream());
}

static at::Tensor gather_embedding_rows(at::Tensor input, at::Tensor index,
                                        const MaybeTensor &num_valid,
                                        std::optional<int64_t> host_num_valid) {
  TORCH_CHECK(input.dim() == 1 || input.dim() == 2, "input must be 1-D or 2-D");
  auto shape = input.sizes().vec();
  shape[0] = index.numel();
  auto output = at::empty(shape, input.options());
  gather_embedding(input, output, index, {}, num_valid, host_num_valid);
  return output;
}

using CachePoolingSource = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                      at::ScalarType>;
using PoolingSource = std::variant<at::Tensor, CachePoolingSource>;

void gather_embedding_pooled(
    const PoolingSource &input, at::Tensor output, at::Tensor inverse_index,
    at::Tensor offsets, PoolingMode pooling_mode, int total_D, int batch_size,
    const std::optional<at::Tensor> &D_offsets = std::nullopt, int max_D = 0,
    const std::optional<at::Tensor> &weights = std::nullopt,
    bool feature_dims_vec4 = false) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int num_slots = static_cast<int>(offsets.size(0)) - 1;

  // Nothing to pool: no bags at all, or a batch with no samples in it. The
  // output already has no rows to fill, so there is no kernel to launch. Note
  // this is not the same as an empty *key* set: a batch whose bags are all
  // empty still has rows, and they have to be written as zeros, which the
  // kernel does on its own.  Mirrors the early return in reduce_grads.
  if (num_slots <= 0 || batch_size <= 0 || output.numel() == 0) {
    return;
  }
  // offsets is F*B+1 entries, so this is a malformed input rather than an
  // empty one.  Check it before deriving anything from the shapes.
  TORCH_CHECK(num_slots % batch_size == 0, "offsets holds ", num_slots,
              " bags, which is not divisible by batch_size (", batch_size, ")");

  const auto *dense = std::get_if<at::Tensor>(&input);
  PooledCacheRows cache;
  DataType src_type;
  if (dense) {
    src_type = get_data_type(*dense);
  } else {
    const auto &[ptrs, widths, slots, ids, dtype] = std::get<CachePoolingSource>(input);
    for (const auto *t : {&ptrs, &widths, &slots, &ids}) {
      TORCH_CHECK(t->device() == output.device() && t->is_cuda() &&
                      t->dim() == 1 && t->is_contiguous() && t->scalar_type() == at::kLong,
                  "pooled cache row maps must be contiguous int64 vectors on the output GPU");
    }
    TORCH_CHECK(ptrs.numel() == widths.numel() && slots.numel() == ids.numel(),
                "pooled cache table maps and slot maps must have matching lengths");
    TORCH_CHECK(max_D > 0, "pooled cache reads require max_D");
    cache = {ptrs.data_ptr<int64_t>(), widths.data_ptr<int64_t>(),
             slots.data_ptr<int64_t>(), ids.data_ptr<int64_t>()};
    src_type = scalartype_to_datatype(dtype);
  }
  const auto dst_type = get_data_type(output);
  // One index type serves both: the descriptor reads the offsets and the
  // inverse indices through the same pointer type, so a mismatch here would
  // reinterpret one of them rather than convert it.  reduce_grads converts
  // instead; the forward has no reason to allocate, so it refuses.
  TORCH_CHECK(inverse_index.scalar_type() == offsets.scalar_type(),
              "inverse_index and offsets must have the same dtype, got ",
              inverse_index.scalar_type(), " vs ", offsets.scalar_type());
  const auto offset_type = get_data_type(offsets);

  int dim = !dense || D_offsets ? max_D : static_cast<int>(dense->size(1));
  int src_stride = dense ? static_cast<int>(dense->stride(0)) : 0;
  if (D_offsets.has_value()) {
    TORCH_CHECK(D_offsets.value().scalar_type() == at::kInt,
                "D_offsets must be int32, got ",
                D_offsets.value().scalar_type());
  }
  // The optional overload yields nullptr when there is none, which is exactly
  // what a uniform-dim layout wants.
  const int *d_D_offsets = get_pointer<const int>(D_offsets);
  const float *d_weights = nullptr;
  at::Tensor w;
  if (weights.has_value()) {
    w = weights.value().contiguous();
    TORCH_CHECK(w.scalar_type() == at::kFloat,
                "weights must be float32, got ", w.scalar_type());
    TORCH_CHECK(w.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(w.numel() == inverse_index.numel(),
                "weights.numel() (", w.numel(),
                ") must equal inverse_index.numel() (", inverse_index.numel(),
                ")");
    // MEAN divides the weighted sum by the pool size, which is neither a
    // weighted sum nor a weighted average -- reject it instead of silently
    // producing that.
    TORCH_CHECK(pooling_mode == PoolingMode::kSum,
                "weights require pooling_mode=SUM, got ",
                static_cast<int>(pooling_mode));
    d_weights = get_pointer<const float>(w);
  }
  // dim is the copy width and equals max_D either way: with D_offsets it is
  // max_D outright, without it it is the source row width, which is the
  // storage's max embedding dim -- the same number.
  const dyn_emb::PooledLayout layout{batch_size, num_slots / batch_size, total_D,
                                     dim, d_D_offsets};
  DISPATCH_INTEGER_DATATYPE_FUNCTION(offset_type, index_t, [&] {
    DISPATCH_VALUE_DATATYPE_FUNCTION(src_type, src_t, [&] {
      DISPATCH_VALUE_DATATYPE_FUNCTION(dst_type, dst_t, [&] {
        dyn_emb::scatter_combine<src_t, dst_t, index_t>(
            dense ? get_pointer<const src_t>(*dense) : nullptr,
            get_pointer<dst_t>(output),
            get_pointer<const index_t>(offsets),
            get_pointer<const index_t>(inverse_index),
            pooling_mode,
            layout, src_stride, feature_dims_vec4, stream, d_weights, cache);
      });
    });
  });
}
// For every key, the row of grads its gradient comes from, plus its pooling
// weight.
//
// offsets numbers bags in the input's order, grads in the output's, so the row
// is the transpose (see pooled_layout.cuh).  Doing it here, once per key, is
// what lets LocalReduce read grads directly instead of materializing a permuted
// copy of it.  One thread per bag; every key in a bag shares the bag's row but
// keeps its own weight.
template <typename index_t>
__global__ void
generate_grad_infos_pooled_kernel(const index_t *__restrict__ offsets,
                                  GradInfo<index_t> *__restrict__ grad_infos,
                                  PooledLayout layout,
                                  const float *__restrict__ weights,
                                  const index_t *__restrict__ inverse,
                                  index_t *__restrict__ sort_ids,
                                  int64_t capacity, const int64_t *num_input, index_t padding_id) {
  const int num_bags = layout.num_bags();
  const int64_t live = min(static_cast<int64_t>(offsets[num_bags]), counted_limit(num_input, capacity));
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < num_bags;
       s += gridDim.x * blockDim.x) {
    const index_t row = static_cast<index_t>(layout.output_index_of_input(s));
    const index_t end = min(offsets[s + 1], static_cast<index_t>(live));
    for (index_t j = offsets[s]; j < end; ++j) {
      grad_infos[j] = GradInfo<index_t>{row, weights ? weights[j] : 1.0f};
      sort_ids[j] = inverse[j];
    }
  }
  for (int64_t j = live + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       j < capacity; j += int64_t(gridDim.x) * blockDim.x) {
    sort_ids[j] = padding_id;
    grad_infos[j] = {0, 0.0f};
  }
}

// Sequence lookups already have one grads row per key, so the row is the key's
// own index (grad_rows[i] when the output rows were placed by a row map) and
// nothing is pooled, hence no weight.
template <typename index_t>
__global__ void
generate_grad_infos_sequence_kernel(int64_t num_keys,
                                    const int32_t *__restrict__ grad_rows,
                                    GradInfo<index_t> *__restrict__ grad_infos,
                                    const index_t *__restrict__ inverse, index_t *sort_ids,
                                    const int64_t *num_input, index_t padding_id) {
  const int64_t live = counted_limit(num_input, num_keys);
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < num_keys;
       i += (int64_t)gridDim.x * blockDim.x) {
    if (sort_ids) sort_ids[i] = i < live ? inverse[i] : padding_id;
    const int64_t row = i >= live ? 0 : (grad_rows ? grad_rows[i] : i);
    grad_infos[i] = GradInfo<index_t>{static_cast<index_t>(row), 1.0f};
  }
}

// ---------------------------------------------------------------------------
// Row fills
// ---------------------------------------------------------------------------

// Both fills write the rows that the first n entries of a batch select: entry i
// is row i of dst, or row indices[i] when there are indices (a negative one is
// skipped).  The batch is the rows of dst, or the entries of `indices`, and n is
// clamp(*num_valid, 0, batch).  dst is addressed through its row stride, so a
// column slice of a wider buffer -- the optimizer state of a value buffer -- is
// fine.  One thread per element, grid-stride, with a grid capped by the machine
// rather than by the batch, so that an empty batch is one cheap launch.

// `value` into every column of the selected rows.  With fp32_words dst holds
// an fp32 spread over four fp8 bytes or two 16-bit words, least significant
// first, matching the layout of the row-wise Adagrad accumulator (see
// RowWiseAdaGradState<weight_t, float>).
template <typename ValueT, typename ScalarT>
__global__ void
fill_rows_kernel(int64_t batch, int64_t num_rows, int64_t width, int64_t row_stride,
                 ValueT *__restrict__ dst, ScalarT value,
                 int64_t const *__restrict__ indices,
                 int64_t const *__restrict__ num_valid, bool fp32_words) {
  const int64_t num_task = counted_limit(num_valid, batch) * width;
  for (int64_t task =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       task < num_task; task += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t i = task / width;
    const int64_t col = task - i * width;
    const int64_t row = indices != nullptr ? indices[i] : i;
    if (row < 0 || row >= num_rows)
      continue;
    if constexpr (std::is_integral_v<ValueT>) {
      dst[row * row_stride + col] = static_cast<ValueT>(value);
    } else if (fp32_words) {
      const uint32_t bits = __float_as_uint(value);
      if constexpr (sizeof(ValueT) == 1) {
        reinterpret_cast<uint8_t *>(dst)[row * row_stride + col] =
            static_cast<uint8_t>(bits >> ((col & 3) * 8));
      } else {
        reinterpret_cast<uint16_t *>(dst)[row * row_stride + col] =
            static_cast<uint16_t>(bits >> ((col & 1) * 16));
      }
    } else {
      dst[row * row_stride + col] =
          TypeConvertFunc<ValueT, float>::convert(value);
    }
  }
}

// FTRL keeps `linear` then `accum`, each emb_dim wide, in a row's state region.
// A reset writes 0 in columns [0, e), `accum` in [e, 2e) and 0 elsewhere (the
// slack of a padded buffer). Widths come from table metadata, a per-entry
// vector, or half the state width for a single-table buffer.
template <typename ValueT>
__global__ void reset_ftrl_states_kernel(
    int64_t batch, int64_t width, int64_t row_stride, ValueT *__restrict__ dst,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ emb_dims, float accum,
    int64_t const *__restrict__ indices, int64_t const *__restrict__ num_valid) {
  const int64_t num_task = counted_limit(num_valid, batch) * width;
  for (int64_t task =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       task < num_task; task += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t i = task / width;
    const int64_t col = task - i * width;
    const int64_t row = indices != nullptr ? indices[i] : i;
    if (row < 0)
      continue;
    const int64_t e = emb_dims ? emb_dims[table_ids ? table_ids[row] : i] : width / 2;
    const float v = (col >= e && col < 2 * e) ? accum : 0.0f;
    dst[row * row_stride + col] = TypeConvertFunc<ValueT, float>::convert(v);
  }
}

// What a fill works through: `size` entries, entry i being row i of dst, or row
// indices[i] when `indices` is not null.
struct RowFillBatch {
  int64_t size;
  const int64_t *indices;
};

static RowFillBatch check_row_fill(const at::Tensor &dst,
                                   const std::optional<at::Tensor> &indices,
                                   const char *op) {
  TORCH_CHECK(dst.is_cuda(), op, ": dst must be a CUDA tensor");
  if (dst.dim() == 1) {
    TORCH_CHECK(dst.scalar_type() == at::kBool || dst.scalar_type() == at::kLong,
                op, ": 1-D destinations must be bool or int64");
    TORCH_CHECK(dst.size(0) <= 1 || dst.stride(0) > 0, op, ": overlapping rows");
  } else {
    TORCH_CHECK(dst.dim() == 2 && dst.stride(1) == 1,
                op, ": dst must have contiguous rows");
    TORCH_CHECK(embedding_dtype(dst.scalar_type()), op, ": unsupported embedding dtype");
  }
  if (indices.has_value() && indices.value().defined()) {
    const at::Tensor &idx = indices.value();
    TORCH_CHECK(idx.is_cuda() && idx.device() == dst.device(), op,
                ": indices must be a CUDA tensor on the device of dst");
    TORCH_CHECK(idx.scalar_type() == at::kLong, op,
                ": indices must be int64, got ", idx.scalar_type());
    TORCH_CHECK(idx.dim() == 1 && idx.is_contiguous(), op,
                ": indices must be a contiguous 1-D tensor");
    return RowFillBatch{idx.size(0),
                        static_cast<const int64_t *>(idx.data_ptr())};
  }
  return RowFillBatch{dst.size(0), nullptr};
}

// Fill the live indexed rows of an optimizer-state buffer or persistence mask.
void fill_rows(at::Tensor dst, py::object value,
               const MaybeTensor &num_valid,
               const MaybeTensor &indices, bool fp32_words,
               std::optional<int64_t> host_num_valid) {
  const RowFillBatch batch = check_row_fill(dst, indices, "fill_rows");
  TORCH_CHECK(!fp32_words || (dst.dim() == 2 && dst.element_size() <= 2),
              "fill_rows: fp32_words needs an 8-bit or 16-bit embedding dst");
  c10::cuda::CUDAGuard guard(dst.device());
  const auto *count = counted_num_valid_ptr(num_valid, dst.device());
  const int64_t width = dst.dim() == 1 ? 1 : dst.size(1);
  const int64_t limit = counted_host_limit(host_num_valid, batch.size);
  if (!limit || !width) return;
  constexpr int block = 256;
  const int grid = counted_grid((limit * width + block - 1) / block, block);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto launch = [&](auto *ptr, auto scalar) {
    fill_rows_kernel<<<grid, block, 0, stream>>>(
        limit, dst.size(0), width, dst.stride(0), ptr, scalar, batch.indices,
        count, fp32_words);
  };
  if (dst.scalar_type() == at::kBool) {
    launch(dst.data_ptr<bool>(), value.cast<double>() != 0);
  } else if (dst.scalar_type() == at::kLong) {
    launch(dst.data_ptr<int64_t>(), value.cast<int64_t>());
  } else {
    DISPATCH_VALUE_DATATYPE_FUNCTION(get_data_type(dst), ValueType, [&] {
      launch(get_pointer<ValueType>(dst), value.cast<float>());
    });
  }
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// Resets the FTRL state region dst[M, W] of the selected rows; see
// reset_ftrl_states_kernel for the layout.
void reset_ftrl_states(at::Tensor dst,
                       const std::optional<at::Tensor> &table_ids,
                       const std::optional<at::Tensor> &emb_dims, float accum,
                       const MaybeTensor &num_valid,
                       const std::optional<at::Tensor> &indices,
                       std::optional<int64_t> host_num_valid) {
  TORCH_CHECK(dst.dim() == 2, "reset_ftrl_states: dst must be 2-D");
  const RowFillBatch batch = check_row_fill(dst, indices, "reset_ftrl_states");
  if (table_ids) {
    TORCH_CHECK(emb_dims && table_ids->is_cuda() &&
                    table_ids->device() == dst.device() &&
                    table_ids->scalar_type() == at::kLong && table_ids->dim() == 1 &&
                    table_ids->is_contiguous() && table_ids->size(0) == dst.size(0),
                "reset_ftrl_states: table_ids require table widths and a contiguous "
                "int64 CUDA ID per row of dst");
  }
  if (emb_dims) {
    TORCH_CHECK(emb_dims->is_cuda() && emb_dims->device() == dst.device() &&
                    emb_dims->scalar_type() == at::kLong && emb_dims->dim() == 1 &&
                    emb_dims->is_contiguous() &&
                    (table_ids || emb_dims->size(0) == batch.size),
                "reset_ftrl_states: emb_dims must have a contiguous int64 CUDA "
                "width per table or selected row");
  }
  const int64_t *d_num_valid = counted_num_valid_ptr(num_valid, dst.device());
  const int64_t width = dst.size(1);
  const int64_t limit = counted_host_limit(host_num_valid, batch.size);
  if (limit <= 0 || width <= 0)
    return;
  constexpr int kBlockSize = 256;
  const int grid_size = counted_grid(
      (limit * width + kBlockSize - 1) / kBlockSize, kBlockSize);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  DISPATCH_VALUE_DATATYPE_FUNCTION(get_data_type(dst), ValueType, [&] {
    reset_ftrl_states_kernel<ValueType><<<grid_size, kBlockSize, 0, stream>>>(
        limit, width, dst.stride(0), get_pointer<ValueType>(dst),
        table_ids ? table_ids->data_ptr<int64_t>() : nullptr,
        emb_dims ? emb_dims->data_ptr<int64_t>() : nullptr, accum, batch.indices,
        d_num_valid);
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// A sequence gradient has unit weight. Keep only the source row and unique
// id in the radix worklist. Sorting the high bits preserves occurrence order.
template <typename IndexT>
__global__ void pack_sequence_gradient_rows(
    const IndexT *inverse, const int32_t *grad_rows, uint64_t *order, int64_t n,
    const int64_t *num_input, uint32_t padding_id) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    if (i < counted_limit(num_input, n)) {
      const uint32_t row = grad_rows ? grad_rows[i] : i;
      order[i] = (uint64_t(inverse[i]) << 32) | row;
    } else {
      order[i] = uint64_t(padding_id) << 32;
    }
  }
}

template <typename IndexT>
__global__ void unpack_sequence_gradient_rows(
    const uint64_t *order, IndexT *ids, GradInfo<IndexT> *infos, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const uint64_t packed = order[i];
    ids[i] = packed >> 32;
    infos[i] = {static_cast<IndexT>(uint32_t(packed)), 1.0f};
  }
}

at::Tensor
reduce_grads_impl(at::Tensor inverse_index, at::Tensor grads, int64_t num_unique,
             int batch_size, int64_t out_dim,
             const std::optional<at::Tensor> &offsets = std::nullopt,
             const std::optional<at::Tensor> &D_offsets = std::nullopt,
             PoolingMode pooling_mode = PoolingMode::kNone, int total_D = 0,
	     const std::optional<at::Tensor> &weights = std::nullopt,
             bool feature_dims_vec4 = false,
             const std::optional<at::Tensor> &grad_rows = std::nullopt,
             const SgdCacheTarget *cache_sgd = nullptr,
             const std::optional<at::Tensor> &num_input = std::nullopt) {
  // Pooled (offsets present): grads is [B, total_D], numbered in the output's
  // order, while offsets numbers bags in the input's.  grad_infos bridges the
  // two -- one entry per key, holding the grads row that key's gradient comes
  // from -- so LocalReduce reads grads in place and no permuted copy of it is
  // ever materialized.  Mixed dims only change how a feature's columns are
  // found (layout.col_begin/col_width vs a uniform stride); MEAN scaling is
  // fused into the stage-1 kernel either way.  See pooled_layout.cuh.
  //
  // Sequence (offsets absent): one grads row per key already, so the row is
  // just the key's index, or grad_rows[key] when the forward placed key i's
  // output row at grad_rows[i] (an output dist's row map): the sort by the
  // inverse index stays the same, so the sums are too.
  //
  // The pooling weight rides in the same GradInfo as the row, so the single
  // sort below carries it to the reduce; see GradInfo in lookup_backward.h for
  // why that beats sorting the weights separately.

  int64_t num_keys = inverse_index.size(0);

  if (!inverse_index.is_cuda() || !grads.is_cuda()) {
    throw std::runtime_error("All argument tensors should be on device");
  }

  auto device_ = inverse_index.device();
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto index_dtype = get_data_type(inverse_index);

  // Nothing to reduce.  No keys means no gradient reaches any row, and with no
  // unique rows there is nowhere to put one; num_unique is 0 whenever num_keys
  // is, so the answer really is an empty tensor rather than a shortcut.
  // Zeros rather than empty(): should a caller ever pass num_unique > 0 with no
  // keys, every row's gradient is genuinely zero, and handing back
  // uninitialized memory would feed garbage straight into the optimizer.
  // Mirrors the early return in gather_embedding_pooled.
  if (num_keys <= 0 || num_unique <= 0 || grads.numel() == 0) {
    return cache_sgd ? at::Tensor{} : at::zeros({num_unique, out_dim}, grads.options());
  }

  // num_unique may be a capacity: the rows that no key maps to stay undefined.
  // CUB sorts the host capacity. Padded occurrences sort together into a
  // row that the optimizer never sees. Its source gradient is always row 0.
  const auto *device_input = counted_num_valid_ptr(num_input, device_);
  const bool bounded = offsets.has_value() || device_input;
  const int64_t padding_id = num_unique;
  const int64_t output_rows = num_unique + static_cast<int>(bounded);
  at::Tensor unique_grads;
  if (!cache_sgd) unique_grads = at::empty({output_rows, out_dim}, grads.options());

  TORCH_CHECK(!grad_rows.has_value() ||
                  (!offsets.has_value() && grad_rows->is_cuda() &&
                   grad_rows->is_contiguous() &&
                   grad_rows->scalar_type() == at::kInt &&
                   grad_rows->numel() == num_keys),
              "grad_rows must be a contiguous CUDA int32 tensor of a row per "
              "key, on the sequence path");
  const int32_t *d_grad_rows =
      grad_rows.has_value() ? grad_rows->data_ptr<int32_t>() : nullptr;

  // Validated before anything reads it, since the grad_infos kernel below is
  // the first consumer.
  const float *d_weights = nullptr;
  at::Tensor w;
  if (weights.has_value()) {
    w = weights.value().contiguous();
    TORCH_CHECK(w.scalar_type() == at::kFloat, "weights must be float32, got ",
                w.scalar_type());
    TORCH_CHECK(w.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(w.numel() == num_keys, "weights.numel() (", w.numel(),
                ") must equal inverse_index.numel() (", num_keys, ")");
    TORCH_CHECK(offsets.has_value(),
                "weights are only supported for pooled (offsets) reduce");
    // Must match the forward: see gather_embedding_pooled.
    TORCH_CHECK(pooling_mode == PoolingMode::kSum,
                "weights require pooling_mode=SUM, got ",
                static_cast<int>(pooling_mode));
    d_weights = get_pointer<const float>(w);
  }

  // GradInfo::grad_index, the offsets and the inverse indices are all
  // IndexType, so the offsets are converted when the caller's type disagrees.
  // This is F*B+1 elements against num_keys of everything else, and it buys a
  // halving of the reduce's instantiations.
  std::optional<at::Tensor> offs_opt;
  if (offsets.has_value()) {
    at::Tensor o = offsets.value();
    if (o.scalar_type() != inverse_index.scalar_type()) {
      o = o.to(inverse_index.scalar_type());
    }
    offs_opt = o;
  }

  constexpr int kBlockSize = 256;
  auto &device_prop = DeviceProp::getDeviceProp();
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / kBlockSize);

  // Only meaningful on the pooled path; the sequence path never reads it.
  dyn_emb::PooledLayout layout{0, 0, 0, 0, nullptr};
  int num_slots = 0;
  if (offs_opt.has_value()) {
    const at::Tensor &offs = offs_opt.value();
    // PooledLayout numbers bags with ints, so the bag count has to fit in one.
    // grad_index is IndexType and no longer constrains this.
    TORCH_CHECK(offs.numel() - 1 <= std::numeric_limits<int32_t>::max(),
                "reduce_grads: ", offs.numel() - 1,
                " bags exceeds what PooledLayout (int) can number");
    num_slots = static_cast<int>(offs.numel() - 1);
    TORCH_CHECK(batch_size > 0, "batch_size must be greater than 0");
    TORCH_CHECK(num_slots % batch_size == 0, "num_slots (", num_slots,
                ") must be divisible by batch_size (", batch_size, ")");
    int num_features = num_slots / batch_size;
    if (D_offsets.has_value()) {
      TORCH_CHECK(D_offsets.value().scalar_type() == at::kInt,
                  "D_offsets must be int32, got ",
                  D_offsets.value().scalar_type());
      TORCH_CHECK(D_offsets.value().numel() == num_features + 1,
                  "D_offsets.numel() (", D_offsets.value().numel(),
                  ") must equal num_features + 1 (", num_features + 1, ")");
    }
    // nullopt gives nullptr, which is how the kernels tell mixed dims from
    // uniform ones.
    const int *d_D_ptr = get_pointer<const int>(D_offsets);
    layout = {batch_size, num_features, total_D, static_cast<int>(out_dim),
              d_D_ptr};
  }

  // grad_infos is packed, so it is sized in bytes rather than viewed as an
  // integer pair.  Everything downstream of it is typed on index_t, hence the
  // single dispatch covering the build, the sort and the reduce.
  int end_bit =
      (output_rows > 1)
          ? (64 - __builtin_clzll(static_cast<uint64_t>(output_rows - 1)))
          : 1;
  DISPATCH_INTEGER_DATATYPE_FUNCTION(index_dtype, index_t, [&] {
    using Info = dyn_emb::GradInfo<index_t>;

    if (!offs_opt && !cache_sgd && num_keys >= 65536 &&
        num_keys <= INT32_MAX && num_unique <= INT32_MAX && grads.size(0) <= INT32_MAX) {
      const int grid = (num_keys + kBlockSize - 1) / kBlockSize;
      auto keys = at::empty_like(inverse_index);
      auto order = at::empty_like(inverse_index);
      auto *in = reinterpret_cast<uint64_t *>(keys.data_ptr());
      auto *out = reinterpret_cast<uint64_t *>(order.data_ptr());
      pack_sequence_gradient_rows<<<grid, kBlockSize, 0, stream>>>(
          get_pointer<const index_t>(inverse_index), d_grad_rows, in, num_keys, device_input, padding_id);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      size_t bytes = 0;
      auto sort = [&](void *tmp) {
        return cub::DeviceRadixSort::SortKeys(tmp, bytes, in, out, num_keys, 32, 32 + end_bit, stream);
      };
      C10_CUDA_CHECK(sort(nullptr));
      auto tmp = at::empty({static_cast<int64_t>(bytes)}, keys.options().dtype(at::kByte));
      C10_CUDA_CHECK(sort(tmp.data_ptr()));
      // Reuse the original packed input allocation for the sorted unique IDs.
      auto infos = at::empty({int64_t(num_keys * sizeof(Info))}, keys.options().dtype(at::kByte));
      unpack_sequence_gradient_rows<<<grid, kBlockSize, 0, stream>>>(
          out, get_pointer<index_t>(keys), get_pointer<Info>(infos), num_keys);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      LocalReduce<index_t> reduce(device_, num_keys, out_dim, DataType::Float32);
      reduce.local_reduce(grads, unique_grads, infos, keys, stream);
      return;
    }

    // --- Generate grad_infos ---
    at::Tensor grad_infos =
        at::empty({static_cast<int64_t>(num_keys * sizeof(Info))},
                  at::TensorOptions().dtype(at::kByte).device(device_));
    auto *d_grad_infos = get_pointer<Info>(grad_infos);
    auto sort_ids = bounded ? at::empty_like(inverse_index) : inverse_index;
    const auto *inverse = get_pointer<const index_t>(inverse_index);
    auto *bounded_ids = bounded ? get_pointer<index_t>(sort_ids) : nullptr;

    if (offs_opt.has_value()) {
      // One thread per bag; see the kernel for why this is done up front.
      int slot_grid = static_cast<int>(
          std::min(((int64_t)num_slots + kBlockSize - 1) / kBlockSize,
                   (int64_t)max_grid_size));
      generate_grad_infos_pooled_kernel<index_t>
          <<<slot_grid, kBlockSize, 0, stream>>>(
              get_pointer<const index_t>(offs_opt.value()), d_grad_infos,
              layout, d_weights, inverse, bounded_ids, num_keys, device_input,
              static_cast<index_t>(padding_id));
    } else {
      int key_grid = static_cast<int>(
          std::min((num_keys + kBlockSize - 1) / kBlockSize,
                   (int64_t)max_grid_size));
      generate_grad_infos_sequence_kernel<index_t>
          <<<key_grid, kBlockSize, 0, stream>>>(num_keys, d_grad_rows,
                                                d_grad_infos, inverse, bounded_ids, device_input,
                                                static_cast<index_t>(padding_id));
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();

    // --- Sort (inverse_index, grad_infos) by inverse_index, so that every key
    //     landing on the same unique row ends up contiguous ---
    auto sorted_inverse_index = at::empty_like(inverse_index);
    auto sorted_grad_infos = at::empty_like(grad_infos);

    size_t temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, temp_storage_bytes, get_pointer<index_t>(sort_ids),
        get_pointer<index_t>(sorted_inverse_index), d_grad_infos,
        get_pointer<Info>(sorted_grad_infos), num_keys, 0, end_bit, stream);
    auto temp_storage =
        at::empty({static_cast<int64_t>(temp_storage_bytes)},
                  at::TensorOptions().dtype(at::kByte).device(device_));
    cub::DeviceRadixSort::SortPairs(
        temp_storage.data_ptr(), temp_storage_bytes,
        get_pointer<index_t>(sort_ids),
        get_pointer<index_t>(sorted_inverse_index), d_grad_infos,
        get_pointer<Info>(sorted_grad_infos), num_keys, 0, end_bit, stream);

    if (cache_sgd) {
      const int64_t chunks = (num_keys + 31) / 32;
      const int64_t resident_warps =
          int64_t(device_prop.num_sms) * device_prop.max_thread_per_sm / 32;
      // Same grouping as get_kernel_config_use_warp in LocalReduce stage 2.
      const int window = int(std::max<int64_t>(8, std::min<int64_t>(32,
          chunks <= resident_warps ? 1 : chunks / resident_warps + 1)));
      auto tails = at::empty({chunks}, inverse_index.options());
      auto partials = at::empty({chunks, 2, 64}, grads.options());
      auto *partial = reinterpret_cast<float4 *>(partials.data_ptr<float>());
      auto *tail = get_pointer<index_t>(tails);
      auto *ids = get_pointer<const index_t>(sorted_inverse_index);
      auto *infos = get_pointer<const Info>(sorted_grad_infos);
      mark_cache_gradient_groups_tiled<<<chunks, 128, 0, stream>>>(
          ids, infos, grads.data_ptr<float>(), num_keys, *cache_sgd, tail, partial);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      reduce_cache_groups_and_unpin_tiled<<<(chunks + 7) / 8, 128, 0, stream>>>(
          ids, tail, partial, chunks, *cache_sgd, window);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }

    // --- LocalReduce ---
    // MEAN scaling and the pooling weights are both fused inside the reduce
    // kernel, so no separate scaling pass is needed.
    LocalReduce<index_t> localReduceOp(device_, num_keys, out_dim,
                                       DataType::Float32);
    if (offs_opt.has_value()) {
      localReduceOp.local_reduce(grads, unique_grads, sorted_grad_infos,
                                 sorted_inverse_index, stream, layout,
                                 feature_dims_vec4, offs_opt, pooling_mode);
    } else {
      localReduceOp.local_reduce(grads, unique_grads, sorted_grad_infos,
                                 sorted_inverse_index, stream);
    }
  });

  return bounded && !cache_sgd ? unique_grads.narrow(0, 0, num_unique) : unique_grads;
}

// The first claimant already set exactly one bit per unique flat slot.
struct ClaimedPopcount {
  __device__ int operator()(uint32_t word) const { return __popc(word); }
};
__global__ void rank_claimed_slots(
    const uint64_t *saved, const uint32_t *bits, const int *ranks, int nwords,
    int64_t live, int n, LinearBucketTable<LinearBucket<int64_t>> table,
    const int64_t *bounds, int tables, uint64_t *order, int64_t *unique,
    int64_t *tids, int64_t *slots, int64_t *rows, int64_t *num_unique) {
  const int i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i == 0)
    *num_unique = ranks[nwords - 1] + __popc(bits[nwords - 1]);
  if (i >= n)
    return;
  int uid = n - 1;
  if (i < live) {
    const auto record = saved[i];
    const int flat = (record >> 32) & 0x7fffffffu;
    const int word = flat >> 5;
    uid = ranks[word] + __popc(bits[word] & ((1u << (flat & 31)) - 1u));
    if (record >> 63) {
      int t = 0;
      while (t + 1 < tables && bounds[t + 1] <= flat / 128)
        ++t;
      if (unique)
        unique[uid] = *table[flat / 128].keys(flat % 128);
      rows[uid] = uint32_t(record);
      tids[uid] = t;
      slots[uid] = int64_t(flat) - bounds[t] * 128;
    }
  }
  order[i] = (uint64_t(uid) << 32) | uint32_t(i);
}
auto reduce_claimed_hbm(at::Tensor saved, at::Tensor storage, int64_t live,
                        at::Tensor bounds, int64_t nslots, at::Tensor bitmap,
                        at::Tensor grads, bool refresh) {
  const int64_t n = saved.numel();
  TORCH_CHECK(n && n < INT_MAX && nslots > 0 && nslots < INT_MAX &&
              grads.size(0) == n && grads.size(1) == 128 &&
              grads.scalar_type() == at::kFloat);
  const int grid = (n + 255) / 256, nwords = (nslots + 31) / 32;
  auto device = saved.device();
  TORCH_CHECK(bitmap.numel() >= nwords);
  auto *bits = reinterpret_cast<const uint32_t *>(bitmap.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto order = at::empty_like(saved), sorted = at::empty_like(order);
  auto *before = reinterpret_cast<uint64_t *>(order.data_ptr()),
       *after = reinterpret_cast<uint64_t *>(sorted.data_ptr());
  auto unique = at::empty({refresh ? n : 0}, saved.options()),
       tids = at::empty_like(saved), slots = at::empty_like(saved),
       rows = at::empty_like(saved), count = at::empty({1}, saved.options());
  size_t sort_bytes = 0, scan_bytes = 0;
  const int end_bit = 64 - __builtin_clzll(n > 1 ? n - 1 : 1);
  auto sort = [&](void *p) {
    return cub::DeviceRadixSort::SortKeys(p, sort_bytes, before, after, int(n),
                                          32, 32 + end_bit, stream);
  };
  auto weights = thrust::make_transform_iterator(bits, ClaimedPopcount{});
  auto ranks = at::empty({nwords}, saved.options().dtype(at::kInt));
  auto scan = [&](void *p) {
    return cub::DeviceScan::ExclusiveSum(p, scan_bytes, weights,
                                         ranks.data_ptr<int>(), nwords, stream);
  };
  C10_CUDA_CHECK(sort(nullptr));
  C10_CUDA_CHECK(scan(nullptr));
  auto temp = at::empty({int64_t(std::max(sort_bytes, scan_bytes))},
                        saved.options().dtype(at::kByte));
  C10_CUDA_CHECK(scan(temp.data_ptr()));
  rank_claimed_slots<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint64_t *>(saved.data_ptr()), bits,
      ranks.data_ptr<int>(), nwords, live, n,
      LinearBucketTable<LinearBucket<int64_t>>(storage.data_ptr<uint8_t>(),
                                               nslots / 128, 128, 1, nullptr),
      bounds.data_ptr<int64_t>(), bounds.numel() - 1, before,
      refresh ? unique.data_ptr<int64_t>() : nullptr, tids.data_ptr<int64_t>(),
      slots.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
      count.data_ptr<int64_t>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(sort(temp.data_ptr()));
  auto infos = at::empty({n * int64_t(sizeof(GradInfo<int64_t>))},
                         saved.options().dtype(at::kByte));
  unpack_sequence_gradient_rows<<<grid, 256, 0, stream>>>(
      after, order.data_ptr<int64_t>(), get_pointer<GradInfo<int64_t>>(infos),
      n);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  auto summed = at::empty({n, 128}, grads.options());
  LocalReduce<int64_t> reduce(device, n, 128, DataType::Float32);
  reduce.local_reduce(grads, summed, infos, order, stream);
  return std::make_tuple(summed, unique, tids, slots, rows, count);
}

at::Tensor reduce_grads(at::Tensor inverse, at::Tensor grads, int64_t capacity,
                        int batch_size, int64_t out_dim, const std::optional<at::Tensor> &offsets,
                        const std::optional<at::Tensor> &D_offsets, PoolingMode mode,
                        int total_D, const std::optional<at::Tensor> &weights,
                        bool vec4, const std::optional<at::Tensor> &grad_rows,
                        const std::optional<at::Tensor> &num_input) {
  return reduce_grads_impl(inverse, grads, capacity, batch_size, out_dim, offsets,
                           D_offsets, mode, total_D, weights, vec4, grad_rows, nullptr, num_input);
}

void reduce_pooled_cache_sgd(at::Tensor inverse, at::Tensor grads, at::Tensor offsets,
    int batch_size, at::Tensor rows, at::Tensor slots, at::Tensor tids, at::Tensor tables,
    at::Tensor bucket_offsets, int64_t bucket_capacity, at::Tensor overflow_offsets,
    int64_t overflow_capacity, at::Tensor pins, at::Tensor num_valid, float lr) {
  TORCH_CHECK(grads.is_cuda() && grads.is_contiguous() && grads.scalar_type() == at::kFloat &&
              grads.dim() == 2 && grads.size(0) == batch_size && grads.size(1) % 64 == 0,
              "cache SGD requires contiguous pooled FP32 gradients, 64 columns per feature");
  const auto device = grads.device();
  const auto cap = rows.numel(), nt = tables.numel(), n = inverse.numel();
  const auto check = [&](const at::Tensor &t, int64_t len, at::ScalarType type) {
    TORCH_CHECK(t.is_contiguous() && t.device() == device && t.dim() == 1 &&
                t.numel() == len && t.scalar_type() == type, "invalid cache SGD metadata");
  };
  TORCH_CHECK((inverse.scalar_type() == at::kLong || inverse.scalar_type() == at::kUInt64) &&
              (offsets.scalar_type() == at::kInt || offsets.scalar_type() == at::kLong ||
               offsets.scalar_type() == at::kUInt64) && n <= std::numeric_limits<int32_t>::max(), "invalid cache SGD indices");
  check(inverse, n, inverse.scalar_type());
  check(offsets, int64_t(batch_size) * (grads.size(1) / 64) + 1, offsets.scalar_type());
  check(rows,cap,at::kLong); check(slots,cap,at::kLong); check(tids,cap,at::kLong);
  check(tables,nt,at::kLong); check(bucket_offsets,nt+1,at::kLong);
  check(overflow_offsets,nt,at::kLong); check(pins,pins.numel(),at::kInt);
  TORCH_CHECK(nt > 0 && bucket_capacity > 0 && overflow_capacity > 0 &&
              pins.numel() >= nt * overflow_capacity, "invalid cache SGD capacities");
  const c10::cuda::CUDAGuard guard(device);
  const SgdCacheTarget target{
      rows.data_ptr<int64_t>(), slots.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
      tables.data_ptr<int64_t>(), bucket_offsets.data_ptr<int64_t>(), bucket_capacity,
      overflow_offsets.data_ptr<int64_t>(), overflow_capacity, pins.numel() - nt * overflow_capacity,
      pins.numel(), pins.data_ptr<int32_t>(), cap, counted_num_valid_ptr(num_valid, device), lr};
  reduce_grads_impl(inverse, grads, cap, batch_size, 64, offsets, std::nullopt, PoolingMode::kSum,
                    grads.size(1), std::nullopt, true, std::nullopt, &target);
}

// ---------------------------------------------------------------------------
// Flat multi-table load / store
// ---------------------------------------------------------------------------

// NumRegions: 0 = contiguous, 1 = emb-only, 2 = two-region (emb + opt)
// When NumRegions==0, scalar_table_id is used directly (table_ids may be
// nullptr). Output row i takes entry entry_of_row[i] of indices and table_ids
// (entry i when entry_of_row is nullptr), and lies at row out_row[i] of output
// (row i when out_row is nullptr).
// Eight lanes transfer a 128-byte segment at a time. Each warp can service
// four independent rows, interleaving the four segments of their FP32 vectors.
__global__ void load_uniform_sequence_128(
    const int64_t *__restrict__ table_ptrs, int64_t table_stride,
    const int64_t *__restrict__ rows, const int64_t *__restrict__ table_ids,
    const int64_t *__restrict__ reverse, const int32_t *__restrict__ out_rows,
    uint4 *__restrict__ output, int64_t output_stride,
    int64_t capacity, const int64_t *__restrict__ count) {
  constexpr int lanes = 8;
  const int lane = threadIdx.x % lanes;
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x) / lanes;
  if (i >= counted_limit(count, capacity)) return;
  const int64_t entry = reverse[i];
  const int64_t row = rows[entry];
  if (row < 0) return;
  const auto *src = reinterpret_cast<const uint4 *>(table_ptrs[table_ids[entry]]) +
                    row * table_stride;
  auto *dst = output + (out_rows ? out_rows[i] : i) * output_stride;
  uint4 words[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) words[j] = src[j * lanes + lane];
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[j * lanes + lane] = words[j];
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void load_from_flat_table_kernel_vec4(
    int64_t batch, int64_t output_dim, int64_t output_stride,
    ValueT *__restrict__ output, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ table_ptrs,
    int64_t const *__restrict__ table_value_dims,
    int64_t const *__restrict__ table_emb_dims, int64_t max_emb_dim,
    int64_t scalar_table_id, int64_t const *__restrict__ entry_of_row,
    int32_t const *__restrict__ out_row,
    int64_t const *__restrict__ num_valid) {

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  auto copy_region_vec4 = [&](ValueT const *src, ValueT *dst, int64_t len) {
    Vec4T<ValueT> v;
    int64_t aligned = (len / VecSize) * VecSize;
    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < aligned; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      v.load(src + idx4);
      v.store(dst + idx4);
    }
    for (int64_t i = aligned + lane_id; i < len; i += kWarpSize) {
      dst[i] = src[i];
    }
  };

  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t emb_id = warp_num_per_block * blockIdx.x + warp_id_in_block;
       emb_id < n; emb_id += gridDim.x * warp_num_per_block) {
    int64_t entry = entry_of_row != nullptr ? entry_of_row[emb_id] : emb_id;
    IndexT index = indices[entry];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[entry];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base =
        reinterpret_cast<ValueT const *>(table_ptrs[table_id]) +
        static_cast<int64_t>(index) * vdim;
    const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
    ValueT *dst_base = output + row * output_stride;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < output_dim ? vdim : output_dim;
      copy_region_vec4(src_base, dst_base, copy_len);
    } else if constexpr (NumRegions == 1) {
      int64_t edim = table_emb_dims[table_id];
      int64_t emb_copy = edim < output_dim ? edim : output_dim;
      copy_region_vec4(src_base, dst_base, emb_copy);
    } else {
      int64_t edim = table_emb_dims[table_id];
      copy_region_vec4(src_base, dst_base, edim);
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        copy_region_vec4(src_base + edim, dst_base + max_emb_dim, opt_dim);
      }
    }
  }
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void load_from_flat_table_kernel(
    int64_t batch, int64_t output_dim, int64_t output_stride,
    ValueT *__restrict__ output, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ table_ptrs,
    int64_t const *__restrict__ table_value_dims,
    int64_t const *__restrict__ table_emb_dims, int64_t max_emb_dim,
    int64_t scalar_table_id, int64_t const *__restrict__ entry_of_row,
    int32_t const *__restrict__ out_row,
    int64_t const *__restrict__ num_valid) {

  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t emb_id = blockIdx.x; emb_id < n; emb_id += gridDim.x) {
    int64_t entry = entry_of_row != nullptr ? entry_of_row[emb_id] : emb_id;
    IndexT index = indices[entry];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[entry];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base =
        reinterpret_cast<ValueT const *>(table_ptrs[table_id]) +
        static_cast<int64_t>(index) * vdim;
    const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
    ValueT *dst_base = output + row * output_stride;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < output_dim ? vdim : output_dim;
      for (int64_t i = threadIdx.x; i < copy_len; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else if constexpr (NumRegions == 1) {
      int64_t edim = table_emb_dims[table_id];
      int64_t emb_copy = edim < output_dim ? edim : output_dim;
      for (int64_t i = threadIdx.x; i < emb_copy; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else {
      int64_t edim = table_emb_dims[table_id];
      for (int64_t i = threadIdx.x; i < edim; i += blockDim.x)
        dst_base[i] = src_base[i];
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        for (int64_t i = threadIdx.x; i < opt_dim; i += blockDim.x)
          dst_base[max_emb_dim + i] = src_base[edim + i];
      }
    }
  }
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void store_to_flat_table_kernel_vec4(
    int64_t batch, int64_t input_dim, int64_t input_stride,
    ValueT const *__restrict__ input, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ table_ptrs,
    int64_t const *__restrict__ table_value_dims,
    int64_t const *__restrict__ table_emb_dims, int64_t max_emb_dim,
    int64_t scalar_table_id, int64_t const *__restrict__ num_valid,
    int64_t const *__restrict__ input_rows, int64_t num_input_rows) {

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  auto copy_region_vec4 = [&](ValueT const *src, ValueT *dst, int64_t len) {
    Vec4T<ValueT> v;
    int64_t aligned = (len / VecSize) * VecSize;
    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < aligned; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      v.load(src + idx4);
      v.store(dst + idx4);
    }
    for (int64_t i = aligned + lane_id; i < len; i += kWarpSize) {
      dst[i] = src[i];
    }
  };

  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t emb_id = warp_num_per_block * blockIdx.x + warp_id_in_block;
       emb_id < n; emb_id += gridDim.x * warp_num_per_block) {
    IndexT index = indices[emb_id];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[emb_id];
    int64_t vdim = table_value_dims[table_id];
    const int64_t row = input_rows ? input_rows[emb_id] : emb_id;
    if (input_rows && (row < 0 || row >= num_input_rows))
      continue;
    ValueT const *src_base = input + row * input_stride;
    ValueT *dst_base = reinterpret_cast<ValueT *>(table_ptrs[table_id]) +
                       static_cast<int64_t>(index) * vdim;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < input_dim ? vdim : input_dim;
      copy_region_vec4(src_base, dst_base, copy_len);
    } else {
      int64_t edim = table_emb_dims[table_id];
      copy_region_vec4(src_base, dst_base, edim);
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        copy_region_vec4(src_base + max_emb_dim, dst_base + edim, opt_dim);
      }
    }
  }
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void store_to_flat_table_kernel(
    int64_t batch, int64_t input_dim, int64_t input_stride,
    ValueT const *__restrict__ input, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ table_ptrs,
    int64_t const *__restrict__ table_value_dims,
    int64_t const *__restrict__ table_emb_dims, int64_t max_emb_dim,
    int64_t scalar_table_id, int64_t const *__restrict__ num_valid,
    int64_t const *__restrict__ input_rows, int64_t num_input_rows) {

  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t emb_id = blockIdx.x; emb_id < n; emb_id += gridDim.x) {
    IndexT index = indices[emb_id];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[emb_id];
    int64_t vdim = table_value_dims[table_id];
    const int64_t row = input_rows ? input_rows[emb_id] : emb_id;
    if (input_rows && (row < 0 || row >= num_input_rows))
      continue;
    ValueT const *src_base = input + row * input_stride;
    ValueT *dst_base = reinterpret_cast<ValueT *>(table_ptrs[table_id]) +
                       static_cast<int64_t>(index) * vdim;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < input_dim ? vdim : input_dim;
      for (int64_t i = threadIdx.x; i < copy_len; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else {
      int64_t edim = table_emb_dims[table_id];
      for (int64_t i = threadIdx.x; i < edim; i += blockDim.x)
        dst_base[i] = src_base[i];
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        for (int64_t i = threadIdx.x; i < opt_dim; i += blockDim.x)
          dst_base[edim + i] = src_base[max_emb_dim + i];
      }
    }
  }
}

template <int NumRegions>
void load_from_flat_table_impl(
    at::Tensor table_ptrs, at::Tensor indices, int64_t const *table_ids_ptr,
    int64_t scalar_table_id, at::Tensor output, at::Tensor table_value_dims,
    at::Tensor table_emb_dims, int64_t max_emb_dim, bool all_dims_vec4,
    const MaybeTensor &num_valid, std::optional<int64_t> host_num_valid,
    c10::optional<at::Tensor> entry_of_row = c10::nullopt,
    c10::optional<at::Tensor> out_row = c10::nullopt,
    int64_t uniform_value_dim = 0) {
  const auto *d_num_valid = counted_num_valid_ptr(num_valid, indices.device());

  const int64_t capacity = entry_of_row ? entry_of_row->size(0) : indices.size(0);
  const int64_t num_total = counted_host_limit(host_num_valid, capacity);
  if (num_total == 0)
    return;

  TORCH_CHECK(output.dim() == 2, "output must be 2-D");
  TORCH_CHECK(output.size(0) == capacity, "output.size(0) must match ",
              entry_of_row.has_value() ? "entry_of_row" : "indices",
              ".size(0)");
  TORCH_CHECK(!entry_of_row.has_value() ||
                  (entry_of_row->is_cuda() && entry_of_row->is_contiguous() &&
                   entry_of_row->scalar_type() == at::kLong),
              "entry_of_row must be a contiguous CUDA int64 tensor");
  int64_t const *entry_of_row_ptr =
      entry_of_row.has_value() ? entry_of_row->data_ptr<int64_t>() : nullptr;
  TORCH_CHECK(!out_row.has_value() ||
                  (out_row->is_cuda() && out_row->is_contiguous() &&
                   out_row->scalar_type() == at::kInt &&
                   out_row->numel() == capacity),
              "out_row must be a contiguous CUDA int32 tensor of a row per "
              "output row");
  int32_t const *out_row_ptr =
      out_row.has_value() ? out_row->data_ptr<int32_t>() : nullptr;

  int64_t output_dim = output.size(1);
  int64_t output_stride = output.stride(0);

  auto val_type = get_data_type(output);
  auto index_type = get_data_type(indices);

  auto &device_prop = DeviceProp::getDeviceProp();

  constexpr int kWarpSize = 32;
  constexpr int BLOCK_SIZE_VEC = 64;
  constexpr int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  constexpr int MULTIPLIER = 4;
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  if constexpr (NumRegions == 1) {
    if (entry_of_row_ptr && output_dim == 128 && max_emb_dim == 128 &&
        uniform_value_dim >= 128 && uniform_value_dim % 4 == 0 &&
        output.scalar_type() == at::kFloat && indices.scalar_type() == at::kLong &&
        output.stride(1) == 1 && output_stride % 4 == 0 &&
        reinterpret_cast<uintptr_t>(output.data_ptr()) % alignof(uint4) == 0) {
      constexpr int threads = 256;
      constexpr int rows_per_block = threads / 8;
      const int blocks = (num_total + rows_per_block - 1) / rows_per_block;
      load_uniform_sequence_128<<<blocks, threads, 0, stream>>>(
          table_ptrs.data_ptr<int64_t>(), uniform_value_dim / 4,
          indices.data_ptr<int64_t>(), table_ids_ptr, entry_of_row_ptr, out_row_ptr,
          static_cast<uint4 *>(output.data_ptr()), output_stride / 4, num_total, d_num_valid);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      if (all_dims_vec4 && output_dim >= 4) {
        int grid_size;
        if (num_total / WARP_PER_BLOCK < max_grid_size) {
          grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
        } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
          grid_size = max_grid_size * MULTIPLIER;
        } else {
          grid_size = max_grid_size;
        }
        load_from_flat_table_kernel_vec4<NumRegions, IndexType, ValueType>
            <<<grid_size, BLOCK_SIZE_VEC, 0, stream>>>(
                num_total, output_dim, output_stride,
                get_pointer<ValueType>(output), get_pointer<IndexType>(indices),
                table_ids_ptr, get_pointer<int64_t>(table_ptrs),
                get_pointer<int64_t>(table_value_dims),
                get_pointer<int64_t>(table_emb_dims), max_emb_dim,
                scalar_table_id, entry_of_row_ptr, out_row_ptr, d_num_valid);
      } else {
        int block_size = output_dim < device_prop.max_thread_per_block
                             ? static_cast<int>(output_dim)
                             : device_prop.max_thread_per_block;
        if (block_size < 1)
          block_size = 1;
        const int grid_size = counted_grid(num_total, block_size);
        load_from_flat_table_kernel<NumRegions, IndexType, ValueType>
            <<<grid_size, block_size, 0, stream>>>(
                num_total, output_dim, output_stride,
                get_pointer<ValueType>(output), get_pointer<IndexType>(indices),
                table_ids_ptr, get_pointer<int64_t>(table_ptrs),
                get_pointer<int64_t>(table_value_dims),
                get_pointer<int64_t>(table_emb_dims), max_emb_dim,
                scalar_table_id, entry_of_row_ptr, out_row_ptr, d_num_valid);
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

void load_from_flat_table_contiguous(at::Tensor table_ptrs, at::Tensor indices,
                                     int64_t table_id, at::Tensor output,
                                     at::Tensor table_value_dims,
                                     at::Tensor table_emb_dims,
                                     int64_t max_emb_dim, bool all_dims_vec4,
                                     const MaybeTensor &num_valid,
                                     std::optional<int64_t> host_num_valid) {
  load_from_flat_table_impl<0>(table_ptrs, indices, nullptr, table_id, output,
                               table_value_dims, table_emb_dims, max_emb_dim,
                               all_dims_vec4, num_valid, host_num_valid);
}

void load_from_flat_table_emb(
    at::Tensor table_ptrs, at::Tensor indices, at::Tensor table_ids,
    at::Tensor output, at::Tensor table_value_dims, at::Tensor table_emb_dims,
    int64_t max_emb_dim, bool all_dims_vec4,
    c10::optional<at::Tensor> entry_of_row, c10::optional<at::Tensor> out_row,
    const MaybeTensor &num_valid,
    std::optional<int64_t> host_num_valid, int64_t uniform_value_dim) {
  load_from_flat_table_impl<1>(
      table_ptrs, indices, get_pointer<int64_t>(table_ids), 0, output,
      table_value_dims, table_emb_dims, max_emb_dim, all_dims_vec4, num_valid, host_num_valid,
      entry_of_row, out_row, uniform_value_dim);
}

void load_from_flat_table_value(
    at::Tensor table_ptrs, at::Tensor indices, at::Tensor table_ids,
    at::Tensor output, at::Tensor table_value_dims, at::Tensor table_emb_dims,
    int64_t max_emb_dim, bool all_dims_vec4,
    const MaybeTensor &num_valid,
    std::optional<int64_t> host_num_valid) {
  load_from_flat_table_impl<2>(
      table_ptrs, indices, get_pointer<int64_t>(table_ids), 0, output,
      table_value_dims, table_emb_dims, max_emb_dim, all_dims_vec4, num_valid, host_num_valid);
}

template <int NumRegions>
void store_to_flat_table_impl(at::Tensor table_ptrs, at::Tensor indices,
                              int64_t const *table_ids_ptr,
                              int64_t scalar_table_id, at::Tensor input,
                              at::Tensor table_value_dims,
                              at::Tensor table_emb_dims, int64_t max_emb_dim,
                              bool all_dims_vec4,
                              const MaybeTensor &num_valid,
                              const std::optional<at::Tensor> &input_rows,
                              std::optional<int64_t> host_num_valid) {
  const auto *d_num_valid = counted_num_valid_ptr(num_valid, indices.device());

  const int64_t capacity = indices.size(0);
  const int64_t num_total = counted_host_limit(host_num_valid, capacity);
  if (num_total == 0)
    return;

  TORCH_CHECK(input.dim() == 2, "input must be 2-D");
  TORCH_CHECK(input.stride(1) == 1, "input rows must be contiguous");
  if (input_rows) {
    TORCH_CHECK(input_rows->device() == indices.device() &&
                    input_rows->scalar_type() == at::kLong &&
                    input_rows->dim() == 1 && input_rows->is_contiguous() &&
                    input_rows->numel() == capacity,
                "input_rows must be a contiguous int64 vector on the indices "
                "device with one entry per destination");
  } else {
    TORCH_CHECK(input.size(0) == capacity,
                "input.size(0) must match indices.size(0)");
  }
  const int64_t *rows = input_rows ? input_rows->data_ptr<int64_t>() : nullptr;

  int64_t input_dim = input.size(1);
  int64_t input_stride = input.stride(0);

  auto val_type = get_data_type(input);
  auto index_type = get_data_type(indices);

  auto &device_prop = DeviceProp::getDeviceProp();

  constexpr int kWarpSize = 32;
  constexpr int BLOCK_SIZE_VEC = 64;
  constexpr int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  constexpr int MULTIPLIER = 4;
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      if (all_dims_vec4 && input_dim >= 4 && input_stride % 4 == 0 &&
          reinterpret_cast<uintptr_t>(input.data_ptr()) % (4 * sizeof(ValueType)) == 0) {
        int grid_size;
        if (num_total / WARP_PER_BLOCK < max_grid_size) {
          grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
        } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
          grid_size = max_grid_size * MULTIPLIER;
        } else {
          grid_size = max_grid_size;
        }
        store_to_flat_table_kernel_vec4<NumRegions, IndexType, ValueType>
            <<<grid_size, BLOCK_SIZE_VEC, 0, stream>>>(
                num_total, input_dim, input_stride,
                get_pointer<ValueType>(input), get_pointer<IndexType>(indices),
                table_ids_ptr, get_pointer<int64_t>(table_ptrs),
                get_pointer<int64_t>(table_value_dims),
                get_pointer<int64_t>(table_emb_dims), max_emb_dim,
                scalar_table_id, d_num_valid, rows, input.size(0));
      } else {
        int block_size = input_dim < device_prop.max_thread_per_block
                             ? static_cast<int>(input_dim)
                             : device_prop.max_thread_per_block;
        if (block_size < 1)
          block_size = 1;
        const int grid_size = counted_grid(num_total, block_size);
        store_to_flat_table_kernel<NumRegions, IndexType, ValueType>
            <<<grid_size, block_size, 0, stream>>>(
                num_total, input_dim, input_stride,
                get_pointer<ValueType>(input), get_pointer<IndexType>(indices),
                table_ids_ptr, get_pointer<int64_t>(table_ptrs),
                get_pointer<int64_t>(table_value_dims),
                get_pointer<int64_t>(table_emb_dims), max_emb_dim,
                scalar_table_id, d_num_valid, rows, input.size(0));
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_to_flat_table_contiguous(at::Tensor table_ptrs, at::Tensor indices,
                                    int64_t table_id, at::Tensor input,
                                    at::Tensor table_value_dims,
                                    at::Tensor table_emb_dims,
                                    int64_t max_emb_dim, bool all_dims_vec4,
                                    const MaybeTensor &num_valid,
                                    const std::optional<at::Tensor> &input_rows,
                                    std::optional<int64_t> host_num_valid) {
  store_to_flat_table_impl<0>(table_ptrs, indices, nullptr, table_id, input,
                              table_value_dims, table_emb_dims, max_emb_dim,
                              all_dims_vec4, num_valid, input_rows, host_num_valid);
}

void store_to_flat_table_value(
    at::Tensor table_ptrs, at::Tensor indices, at::Tensor table_ids,
    at::Tensor input, at::Tensor table_value_dims, at::Tensor table_emb_dims,
    int64_t max_emb_dim, bool all_dims_vec4,
    const MaybeTensor &num_valid,
    const std::optional<at::Tensor> &input_rows,
    std::optional<int64_t> host_num_valid) {
  store_to_flat_table_impl<2>(
      table_ptrs, indices, get_pointer<int64_t>(table_ids), 0, input,
      table_value_dims, table_emb_dims, max_emb_dim, all_dims_vec4, num_valid, input_rows, host_num_valid);
}

template <typename IndexT, typename ValueT>
__global__ void select_insert_failed_values_kernel_vec4(
    int64_t batch, int64_t stride, ValueT const *__restrict__ in_v_ptr,
    ValueT *__restrict__ out_v_ptr, IndexT *__restrict__ indices,
    int64_t const *__restrict__ num_valid) {

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  Vec4T<ValueT> emb;
  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t dst_idx = warp_num_per_block * blockIdx.x + warp_id_in_block;
       dst_idx < n; dst_idx += gridDim.x * warp_num_per_block) {
    IndexT in_idx = indices[dst_idx];
    if (in_idx >= 0) {
      continue;
    }
    IndexT in_idx_pos = -in_idx - 1;
    ValueT *dst = out_v_ptr + dst_idx * stride;
    ValueT const *src = in_v_ptr + in_idx_pos * stride;

    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < stride; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      emb.load(src + idx4);
      emb.store(dst + idx4);
    }

    if (lane_id == 0) {
      indices[dst_idx] = -1;
    }
  }
}

template <typename IndexT, typename ValueT>
__global__ void select_insert_failed_values_kernel(
    int64_t batch, int64_t stride, ValueT const *__restrict__ in_v_ptr,
    ValueT *__restrict__ out_v_ptr, IndexT *__restrict__ indices,
    int64_t const *__restrict__ num_valid) {

  const int64_t n = counted_limit(num_valid, batch);
  for (int64_t dst_idx = blockIdx.x; dst_idx < n; dst_idx += gridDim.x) {

    IndexT in_idx = indices[dst_idx];
    if (in_idx >= 0) {
      continue;
    }
    IndexT in_idx_pos = -in_idx - 1;
    ValueT *dst = out_v_ptr + dst_idx * stride;
    ValueT const *src = in_v_ptr + in_idx_pos * stride;

    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
      dst[i] = src[i];
    }

    if (threadIdx.x == 0) {
      indices[dst_idx] = -1;
    }
  }
}

void select_insert_failed_values(
    at::Tensor indices, at::Tensor input_values, at::Tensor evictd_values,
    const MaybeTensor &num_valid,
    std::optional<int64_t> host_num_valid) {
  const auto *d_num_valid = counted_num_valid_ptr(num_valid, indices.device());
  const int64_t num_total = counted_host_limit(host_num_valid, indices.numel());
  if (num_total == 0) {
    return;
  }

  int64_t dim = input_values.size(1);

  auto val_type = get_data_type(input_values);
  auto index_type = get_data_type(indices);

  constexpr int kWarpSize = 32;
  constexpr int MULTIPLIER = 4;
  constexpr int BLOCK_SIZE_VEC = 64;
  constexpr int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  auto &device_prop = DeviceProp::getDeviceProp();
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  int grid_size = 0;
  if (num_total / WARP_PER_BLOCK < max_grid_size) {
    grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
  } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
    grid_size = max_grid_size * MULTIPLIER;
  } else {
    grid_size = max_grid_size;
  }

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      auto in_v_ptr = get_pointer<ValueType>(input_values);
      auto out_v_ptr = get_pointer<ValueType>(evictd_values);
      auto index_ptr = get_pointer<IndexType>(indices);

      if (dim % 4 == 0) {
        select_insert_failed_values_kernel_vec4<IndexType, ValueType>
            <<<grid_size, BLOCK_SIZE_VEC, 0, stream>>>(
                num_total, dim, in_v_ptr, out_v_ptr, index_ptr, d_num_valid);
      } else {
        int block_size = dim < device_prop.max_thread_per_block
                             ? dim
                             : device_prop.max_thread_per_block;
        int grid_size = counted_grid(num_total, block_size);
        select_insert_failed_values_kernel<IndexType, ValueType>
            <<<grid_size, block_size, 0, stream>>>(
                num_total, dim, in_v_ptr, out_v_ptr, index_ptr, d_num_valid);
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// PYTHON WARP
void bind_dyn_emb_op(py::module &m) {

  py::enum_<dyn_emb::DataType>(m, "DynamicEmbDataType")
      .value("Float32", dyn_emb::DataType::Float32)
      .value("BFloat16", dyn_emb::DataType::BFloat16)
      .value("Float16", dyn_emb::DataType::Float16)
      .value("Float8", dyn_emb::DataType::Float8)
      .value("Int64", dyn_emb::DataType::Int64)
      .value("UInt64", dyn_emb::DataType::UInt64)
      .value("Int32", dyn_emb::DataType::Int32)
      .value("UInt32", dyn_emb::DataType::UInt32)
      .value("Size_t", dyn_emb::DataType::Size_t)
      .export_values();

  py::enum_<dyn_emb::EvictStrategy>(m, "EvictStrategy")
      .value("KLru", dyn_emb::EvictStrategy::kLru)
      .value("KLfu", dyn_emb::EvictStrategy::kLfu)
      .value("KEpochLru", dyn_emb::EvictStrategy::kEpochLru)
      .value("KEpochLfu", dyn_emb::EvictStrategy::kEpochLfu)
      .value("KCustomized", dyn_emb::EvictStrategy::kCustomized)
      .export_values();

  // Single source of truth for the pooling mode: DynamicEmbPoolingMode on the
  // Python side takes its values from here, the same way
  // DynamicEmbEvictStrategy does for EvictStrategy.  Python imports it under
  // the alias BagPoolingMode, since fbgemm already exports a PoolingMode.
  // Single source of truth for the key -> rank rule's numbering: the codes in
  // dynamicemb/input_dist.py are read from here, so the kernel and the host
  // cannot drift apart on what a 1 or a 2 means.
  py::enum_<dyn_emb::DistType>(m, "DistType")
      .value("KBlock", dyn_emb::DistType::kBlock)
      .value("KCyclic", dyn_emb::DistType::kCyclic)
      .value("KHashedCyclic", dyn_emb::DistType::kHashedCyclic)
      .value("KHashedBucket", dyn_emb::DistType::kHashedBucket)
      .export_values();

  py::enum_<dyn_emb::PoolingMode>(m, "PoolingMode")
      .value("KSum", dyn_emb::PoolingMode::kSum)
      .value("KMean", dyn_emb::PoolingMode::kMean)
      .value("KNone", dyn_emb::PoolingMode::kNone)
      .export_values();
  // Keep plain ints working at the boundary so existing callers -- and
  // DynamicEmbPoolingMode, which is an IntEnum -- can be passed straight through.
  py::implicitly_convertible<py::int_, dyn_emb::PoolingMode>();

  // Single source of truth for the bound of the hierarchical dist's
  // capacities (kMaxEntries): dynamicemb_config.py checks
  // output_dist_capacity against it. Bound here, in every build, since the
  // dist's own bindings (bind.cu) are built only with NCCL >= 2.30.7.
  m.def(
      "hier_output_dist_max_capacity",
      []() { return dyn_emb::hier_output_dist::kMaxEntries; },
      "Every capacity of the hierarchical dist stays below this many entries");

  m.def("reduce_pooled_cache_sgd", &reduce_pooled_cache_sgd);
  m.def("reduce_claimed_hbm", &reduce_claimed_hbm);
  m.def("reduce_grads", &reduce_grads, "reduce grads",
        py::arg("inverse_index"), py::arg("grads"), py::arg("num_unique"),
        py::arg("batch_size"), py::arg("out_dim"),
        py::arg("offsets") = py::none(), py::arg("D_offsets") = py::none(),
        py::arg("pooling_mode") = dyn_emb::PoolingMode::kNone,
        py::arg("total_D") = 0, py::arg("weights") = py::none(),
        py::arg("feature_dims_vec4") = false, py::arg("grad_rows") = py::none(),
        py::arg("num_input") = py::none());

  m.def("gather_embedding", &gather_embedding_rows,
        "Gather the live input rows at index into a new capacity-sized tensor.",
        py::arg("input"), py::arg("index"), py::kw_only(),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none());
  m.def("gather_embedding", &gather_embedding,
        "Copy live rows into output. Absent row maps are identity.",
        py::arg("input"), py::arg("output"), py::arg("index") = py::none(),
        py::arg("out_row") = py::none(), py::kw_only(),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none());

  m.def("gather_embedding_pooled", &gather_embedding_pooled,
        "Gather embedding with pooling (SUM/MEAN) based on the dedup inverse "
        "index and offsets.",
        py::arg("input"), py::arg("output"), py::arg("inverse_index"),
        py::arg("offsets"), py::arg("pooling_mode"), py::arg("total_D"),
        py::arg("batch_size"), py::arg("D_offsets") = py::none(),
        py::arg("max_D") = 0, py::arg("weights") = py::none(),
        py::arg("feature_dims_vec4") = false);

  m.def("load_from_flat_table_contiguous", &load_from_flat_table_contiguous,
        "Load from flat table: contiguous copy (NumRegions=0, single-table "
        "dump/load).",
        py::arg("table_ptrs"), py::arg("indices"), py::arg("table_id"),
        py::arg("output"), py::arg("table_value_dims"),
        py::arg("table_emb_dims"), py::arg("max_emb_dim"),
        py::arg("all_dims_vec4"), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("load_from_flat_table_emb", &load_from_flat_table_emb,
        "Load from flat table: emb-only copy (NumRegions=1, EMBEDDING mode); "
        "output row i takes entry entry_of_row[i] of indices and table_ids if "
        "entry_of_row is given, and lies at row out_row[i] (int32) of output "
        "if out_row is given.",
        py::arg("table_ptrs"), py::arg("indices"), py::arg("table_ids"),
        py::arg("output"), py::arg("table_value_dims"),
        py::arg("table_emb_dims"), py::arg("max_emb_dim"),
        py::arg("all_dims_vec4"), py::arg("entry_of_row") = py::none(),
        py::arg("out_row") = py::none(), py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none(), py::arg("uniform_value_dim") = 0);

  m.def("load_from_flat_table_value", &load_from_flat_table_value,
        "Load from flat table: 2-region copy (NumRegions=2, VALUE mode).",
        py::arg("table_ptrs"), py::arg("indices"), py::arg("table_ids"),
        py::arg("output"), py::arg("table_value_dims"),
        py::arg("table_emb_dims"), py::arg("max_emb_dim"),
        py::arg("all_dims_vec4"), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("store_to_flat_table_contiguous", &store_to_flat_table_contiguous,
        "Store to flat table: contiguous copy (NumRegions=0, single-table "
        "dump/load).",
        py::arg("table_ptrs"), py::arg("indices"), py::arg("table_id"),
        py::arg("input"), py::arg("table_value_dims"),
        py::arg("table_emb_dims"), py::arg("max_emb_dim"),
        py::arg("all_dims_vec4"), py::arg("num_valid") = py::none(),
        py::arg("input_rows") = py::none(), py::arg("host_num_valid") = py::none());

  m.def("store_to_flat_table_value", &store_to_flat_table_value,
        "Store to flat table: 2-region copy (NumRegions=2, VALUE mode).",
        py::arg("table_ptrs"), py::arg("indices"), py::arg("table_ids"),
        py::arg("input"), py::arg("table_value_dims"),
        py::arg("table_emb_dims"), py::arg("max_emb_dim"),
        py::arg("all_dims_vec4"), py::arg("num_valid") = py::none(),
        py::arg("input_rows") = py::none(), py::arg("host_num_valid") = py::none());

  m.def("select_insert_failed_values", &select_insert_failed_values,
        "select_insert_failed_values", py::arg("indices"),
        py::arg("input_values"), py::arg("evicted_values"),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none());

  // Row fills.  Entry i of the batch is row i of dst, or row indices[i] with
  // `indices` (a negative one is skipped); only the first num_valid entries are
  // live.  `fp32_words` writes `value` as an
  // fp32 over two 16-bit words or four bytes in an fp8 table, matching row-wise
  // Adagrad's accumulator. table_ids runs alongside the rows of dst.
  m.def("fill_rows", &fill_rows,
        "Fill the selected rows of dst[M, W] with a value.", py::arg("dst"),
        py::arg("value"), py::arg("num_valid") = py::none(),
        py::arg("indices") = py::none(), py::arg("fp32_words") = false,
        py::arg("host_num_valid") = py::none());

  m.def("reset_ftrl_states", &reset_ftrl_states,
        "Reset the linear and accumulator regions for each live row using a "
        "per-table width, per-entry width, or half the buffer width.",
        py::arg("dst"), py::arg("table_ids"), py::arg("emb_dims"),
        py::arg("accum"), py::arg("num_valid") = py::none(),
        py::arg("indices") = py::none(), py::arg("host_num_valid") = py::none());
}
