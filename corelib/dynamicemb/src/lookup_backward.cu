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

#include "check.h"
#include "lookup_backward.h"
#include "lookup_kernel.cuh"

using namespace dyn_emb;

namespace {

// Stage-1 no-vec reduce kernel.
// kMultiDim=false: uniform dim — source is in_grads[grad_index *
// max_vec_length]. kMultiDim=true:  multi-dim   — source is in_grads[b*total_D
// + D_offsets[f]],
//   vec_length = D_f.  Writes use max_vec_length stride.
// MEAN scaling (1/pool_size) is fused for both modes when pooling_mode is kMean,
// as is the pooling weight each key carries in its GradInfo.
template <typename grad_t, typename accum_t, typename index_t,
          int kWarpSize = 32, bool kMultiDim = false>
__global__ void multi_to_one_reduce_kernel1_no_vec(
    int64_t num_vec, int64_t max_vec_length, const grad_t *__restrict__ in_grads,
    grad_t *__restrict__ out_grads,
    const GradInfo<index_t> *__restrict__ grad_infos,
    const index_t *__restrict__ unique_ids,
    accum_t *__restrict__ partial_buffer,
    index_t *__restrict__ partial_unique_ids, PooledLayout layout,
    const index_t *__restrict__ offsets, PoolingMode pooling_mode) {

  const int block_id = blockIdx.x;
  int local_sample_num = kWarpSize;

  int global_index = block_id * local_sample_num;
  if (global_index >= num_vec)
    return;
  local_sample_num = local_sample_num < num_vec - global_index
                         ? local_sample_num
                         : num_vec - global_index;

  accum_t accum = 0;
  index_t tmp_dst_id;
  int vec_length = -1;
  for (int sp = 0; sp < local_sample_num; ++sp) {
    tmp_dst_id = unique_ids[global_index];
    const GradInfo<index_t> info = grad_infos[global_index];
    const index_t grad_index = info.grad_index;

    const grad_t *tmp_src;
    float scale = 1.0f;
    // grad_index numbers the bag in the output's order; offsets numbers it in
    // the input's, hence the conversion before every pool-size lookup.
    //
    // The pooled branches narrow it to int: a pooled row is a bag number,
    // bounded by PooledLayout's own int fields.  The uniform branch keeps the
    // full width, because there grad_index is a key's index into a sequence
    // lookup's gradient, which has no such bound.
    //
    // Deliberately not hoisted out of the branches: a sequence reduce arrives
    // with an empty layout, so feature_num is 0 and decoding grad_index would
    // divide by it.  It only ever takes the uniform branch with kNone, which is
    // why nothing here runs for it.
    if constexpr (kMultiDim) {
      const int row = static_cast<int>(grad_index);
      const int f = layout.feature_of_output(row);
      const int b = layout.sample_of_output(row);
      vec_length = layout.col_width(f);
      tmp_src = in_grads + (int64_t)b * layout.total_D + layout.col_begin(f);
      if (pooling_mode == PoolingMode::kMean) {
        const int bag = layout.input_index(f, b);
        index_t pool_size = offsets[bag + 1] - offsets[bag];
        if (pool_size > 0)
          scale = 1.0f / (float)pool_size;
      }
    } else {
      tmp_src = in_grads + static_cast<int64_t>(grad_index) * max_vec_length;
      vec_length = max_vec_length;
      if (pooling_mode == PoolingMode::kMean) {
        const int row = static_cast<int>(grad_index);
        const int f = layout.feature_of_output(row);
        const int b = layout.sample_of_output(row);
        const int bag = layout.input_index(f, b);
        index_t pool_size = offsets[bag + 1] - offsets[bag];
        if (pool_size > 0)
          scale = 1.0f / (float)pool_size;
      }
    }

    // 1.0f on every unweighted path, and multiplying by it is exact in fp32,
    // so this is unconditional.
    scale *= info.weight;

    if (threadIdx.x < vec_length)
      accum += (accum_t)(tmp_src[threadIdx.x]) * (accum_t)scale;

    // when key changes, write to dst and reset
    if (sp < local_sample_num - 1) {
      index_t new_id = unique_ids[global_index + 1];
      if (new_id != tmp_dst_id) {
        grad_t *tmp_dst = out_grads + tmp_dst_id * max_vec_length;
        if (threadIdx.x < max_vec_length)
          tmp_dst[threadIdx.x] = (grad_t)accum;
        accum = 0;
      }
    }
    global_index++;
  }

  if (vec_length != -1) {
    bool is_last = true;
    if (global_index < num_vec) {
      auto next_id = unique_ids[global_index];
      if (tmp_dst_id == next_id)
        is_last = false;
    }

    if (is_last) {
      grad_t *tmp_dst = out_grads + tmp_dst_id * max_vec_length;
      if (threadIdx.x < max_vec_length)
        tmp_dst[threadIdx.x] = (grad_t)accum;
      if (threadIdx.x == 0) {
        partial_unique_ids[blockIdx.x] = static_cast<index_t>(-1);
      }
    } else {
      accum_t *tmp_partial_ptr = partial_buffer + blockIdx.x * max_vec_length;
      if (threadIdx.x < max_vec_length)
        tmp_partial_ptr[threadIdx.x] = accum;
      if (threadIdx.x == 0) {
        partial_unique_ids[blockIdx.x] = tmp_dst_id;
      }
    }
  }
  return;
}

template <typename grad_t,  // element type of the gradients.
          typename accum_t, // element type of accumulator.
          typename index_t, int kWarpSize = 32>
__global__ void multi_to_one_reduce_kernel2_no_vec(
    int64_t partial_num_vec, int local_sample_num,
    const accum_t *__restrict__ partial_buffer,
    const index_t *__restrict__ partial_unique_ids,
    grad_t *__restrict__ out_grads, int vec_length) {

  const int block_id = blockIdx.x;
  const int block_num = gridDim.x;

  int global_index = local_sample_num * block_id;
  if (global_index >= partial_num_vec)
    return;
  local_sample_num = local_sample_num < partial_num_vec - global_index
                         ? local_sample_num
                         : partial_num_vec - global_index;
  if (local_sample_num < 0)
    local_sample_num = 0;

  accum_t accum = 0;
  index_t tmp_dst_id;
  bool if_accum = false;
  for (int sp = 0; sp < local_sample_num; ++sp) {

    tmp_dst_id = partial_unique_ids[global_index];
    // A live destination can exceed the occurrence count in a padded ID space.
    if_accum = tmp_dst_id != static_cast<index_t>(-1);
    if (if_accum) {
      const accum_t *tmp_src = partial_buffer + global_index * vec_length;
      if (threadIdx.x < vec_length)
        accum = tmp_src[threadIdx.x];
      grad_t *tmp_dst = out_grads + tmp_dst_id * vec_length;
      if (threadIdx.x < vec_length) {
        atomicAdd(tmp_dst + threadIdx.x, (grad_t)accum);
      }
    }
    global_index++;
  }

  return;
}

// Stage-1 vec4 reduce kernel.
// kMultiDim=false: uniform dim — source is in_grads[grad_index *
// max_vec_length]. kMultiDim=true:  multi-dim   — source is in_grads[b*total_D
// + D_offsets[f]],
//   vec_length = D_f.  Writes use max_vec_length stride.
// MEAN scaling (1/pool_size) is fused for both modes when pooling_mode is kMean,
// as is the pooling weight each key carries in its GradInfo.
template <typename grad_t, typename accum_t, typename index_t,
          int kMaxElemPerThread, int kWarpSize = 32, bool kMultiDim = false>
__global__ void multi_to_one_reduce_kernel1_vec4(
    int64_t num_vec, int64_t max_vec_length, const grad_t *__restrict__ in_grads,
    grad_t *__restrict__ out_grads,
    const GradInfo<index_t> *__restrict__ grad_infos,
    const index_t *__restrict__ unique_ids,
    accum_t *__restrict__ partial_buffer,
    index_t *__restrict__ partial_unique_ids, PooledLayout layout,
    const index_t *__restrict__ offsets, PoolingMode pooling_mode) {

  const int lane_id = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int warp_num = blockDim.x >> 5;
  int local_sample_num = kWarpSize;
  constexpr int copy_width = 4;

  int global_index = kWarpSize * (blockIdx.x * warp_num + warp_id);
  if (global_index >= num_vec)
    return;
  local_sample_num = local_sample_num < num_vec - global_index
                         ? local_sample_num
                         : num_vec - global_index;

  Vec4T<accum_t> accum[kMaxElemPerThread]; // init to 0 by constructor.
  index_t tmp_dst_id;
  int vec_length = -1;
  for (int sp = 0; sp < local_sample_num; ++sp) {
    tmp_dst_id = unique_ids[global_index];
    const GradInfo<index_t> info = grad_infos[global_index];
    const index_t grad_index = info.grad_index;

    const grad_t *tmp_src;
    float scale = 1.0f;
    // grad_index numbers the bag in the output's order; offsets numbers it in
    // the input's, hence the conversion before every pool-size lookup.
    //
    // The pooled branches narrow it to int: a pooled row is a bag number,
    // bounded by PooledLayout's own int fields.  The uniform branch keeps the
    // full width, because there grad_index is a key's index into a sequence
    // lookup's gradient, which has no such bound.
    //
    // Deliberately not hoisted out of the branches: a sequence reduce arrives
    // with an empty layout, so feature_num is 0 and decoding grad_index would
    // divide by it.  It only ever takes the uniform branch with kNone, which is
    // why nothing here runs for it.
    if constexpr (kMultiDim) {
      const int row = static_cast<int>(grad_index);
      const int f = layout.feature_of_output(row);
      const int b = layout.sample_of_output(row);
      vec_length = layout.col_width(f);
      tmp_src = in_grads + (int64_t)b * layout.total_D + layout.col_begin(f);
      if (pooling_mode == PoolingMode::kMean) {
        const int bag = layout.input_index(f, b);
        index_t pool_size = offsets[bag + 1] - offsets[bag];
        if (pool_size > 0)
          scale = 1.0f / (float)pool_size;
      }
    } else {
      tmp_src = in_grads + static_cast<int64_t>(grad_index) * max_vec_length;
      vec_length = max_vec_length;
      if (pooling_mode == PoolingMode::kMean) {
        const int row = static_cast<int>(grad_index);
        const int f = layout.feature_of_output(row);
        const int b = layout.sample_of_output(row);
        const int bag = layout.input_index(f, b);
        index_t pool_size = offsets[bag + 1] - offsets[bag];
        if (pool_size > 0)
          scale = 1.0f / (float)pool_size;
      }
    }

    // 1.0f on every unweighted path, and multiplying by it is exact in fp32,
    // so this is unconditional.
    scale *= info.weight;

    for (int i = 0; i < kMaxElemPerThread &&
                    (4 * kWarpSize * i + 4 * lane_id) < vec_length;
         ++i) {
      Vec4T<grad_t> src_elem;
      int idx4 = 4 * kWarpSize * i + 4 * lane_id;
      int n = min(vec_length - idx4, copy_width);
      src_elem.load(tmp_src + idx4, n);
      accum[i].accumulate_multiply(src_elem, scale);
    }

    // when key changes, write to dst and reset
    if (sp < local_sample_num - 1) {
      index_t new_id = unique_ids[global_index + 1];
      if (new_id != tmp_dst_id) {
        grad_t *tmp_dst = out_grads + tmp_dst_id * max_vec_length;
        for (int i = 0; i < kMaxElemPerThread &&
                        (4 * kWarpSize * i + 4 * lane_id) < max_vec_length;
             ++i) {
          int idx4 = 4 * kWarpSize * i + 4 * lane_id;
          int n = min((int)max_vec_length - idx4, copy_width);
          accum[i].store(tmp_dst + idx4, n);
          accum[i].reset();
        }
      }
    }
    global_index++;
  }

  if (vec_length != -1) {
    bool is_last = true;
    if (global_index < num_vec) {
      auto next_id = unique_ids[global_index];
      if (tmp_dst_id == next_id)
        is_last = false;
    }

    if (is_last) {
      grad_t *tmp_dst = out_grads + tmp_dst_id * max_vec_length;
      for (int i = 0; i < kMaxElemPerThread &&
                      (4 * kWarpSize * i + 4 * lane_id) < max_vec_length;
           ++i) {
        int idx4 = 4 * kWarpSize * i + 4 * lane_id;
        int n = min((int)max_vec_length - idx4, copy_width);
        accum[i].store(tmp_dst + idx4, n);
        accum[i].reset();
      }
      if (lane_id == 0) {
        partial_unique_ids[blockIdx.x * warp_num + warp_id] = static_cast<index_t>(-1);
      }
    } else {
      for (int i = 0; i < kMaxElemPerThread &&
                      (4 * kWarpSize * i + 4 * lane_id) < max_vec_length;
           ++i) {
        int idx4 = 4 * kWarpSize * i + 4 * lane_id;
        int n = min((int)max_vec_length - idx4, copy_width);
        accum[i].store(partial_buffer +
                           (blockIdx.x * warp_num + warp_id) * max_vec_length +
                           idx4,
                       n);
        accum[i].reset();
      }
      if (lane_id == 0) {
        partial_unique_ids[blockIdx.x * warp_num + warp_id] = tmp_dst_id;
      }
    }
  }
  return;
}

template <typename grad_t,  // element type of the gradients.
          typename accum_t, // element type of accumulator.
          typename index_t, int kMaxElemPerThread, int kWarpSize = 32>
__global__ void
multi_to_one_reduce_kernel2(int64_t partial_num_vec, int local_sample_num,
                            const accum_t *__restrict__ partial_buffer,
                            const index_t *__restrict__ partial_unique_ids,
                            grad_t *__restrict__ out_grads, int vec_length) {

  const int lane_id = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int warp_num = blockDim.x >> 5;
  constexpr int copy_width = 4;
  int global_index = local_sample_num * (blockIdx.x * warp_num + warp_id);
  if (global_index >= partial_num_vec)
    return;
  local_sample_num = local_sample_num < partial_num_vec - global_index
                         ? local_sample_num
                         : partial_num_vec - global_index;
  if (local_sample_num < 0)
    local_sample_num = 0;

  Vec4T<accum_t> accum[kMaxElemPerThread];
  index_t tmp_dst_id;
  bool if_accum = false;
  for (int sp = 0; sp < local_sample_num; ++sp) {
    tmp_dst_id = partial_unique_ids[global_index];
    // A live destination can exceed the occurrence count in a padded ID space.
    if_accum = tmp_dst_id != static_cast<index_t>(-1);
    if (if_accum) {
      const accum_t *tmp_src = partial_buffer + global_index * vec_length;
      for (int i = 0; i < kMaxElemPerThread &&
                      (4 * kWarpSize * i + 4 * lane_id) < vec_length;
           ++i) {
        Vec4T<accum_t> src_elem;
        int idx4 = 4 * kWarpSize * i + 4 * lane_id;
        int n = min(vec_length - idx4, copy_width);
        src_elem.load(tmp_src + idx4, n);
        accum[i].accumulate(src_elem);
      }

      // when key is change , write to dst
      if (sp < local_sample_num - 1) {
        index_t new_id = partial_unique_ids[global_index + 1];
        if (new_id != tmp_dst_id) {
          grad_t *tmp_dst = out_grads + tmp_dst_id * vec_length;
          for (int i = 0; i < kMaxElemPerThread &&
                          (4 * kWarpSize * i + 4 * lane_id) < vec_length;
               ++i) {
            int idx4 = 4 * kWarpSize * i + 4 * lane_id;
            int n = min(vec_length - idx4, copy_width);
            accum[i].atomic_store_accum(tmp_dst + idx4, n);
            accum[i].reset();
          }
        }
      }
    }
    global_index++;
  }

  if (if_accum) {
    grad_t *tmp_dst = out_grads + tmp_dst_id * vec_length;
    for (int i = 0; i < kMaxElemPerThread &&
                    (4 * kWarpSize * i + 4 * lane_id) < vec_length;
         ++i) {
      int idx4 = 4 * kWarpSize * i + 4 * lane_id;
      int n = min(vec_length - idx4, copy_width);
      accum[i].atomic_store_accum(tmp_dst + idx4, n);
    }
  }
  return;
}

template <int NUM_VECTOR_PER_WARP = 32>
inline void get_kernel_config_use_warp(
    const int num_sms, const int num_thread_per_sm, const int block_size,
    const int warp_size, const int num_vector, int *grid_size,
    int *num_vector_per_warp, const int multiple_num = 4) {
  int warp_num_per_sm = num_thread_per_sm / warp_size;
  int warp_num_per_block = block_size / warp_size;
  int saturate_num = num_sms * warp_num_per_sm * multiple_num;

  if (num_vector <= saturate_num) {
    *num_vector_per_warp = 1;
    *grid_size = (num_vector - 1) / warp_num_per_block + 1;
    return;
  }

  if (num_vector / saturate_num >= NUM_VECTOR_PER_WARP) {
    *num_vector_per_warp = NUM_VECTOR_PER_WARP;
    *grid_size =
        (num_vector - 1) / (NUM_VECTOR_PER_WARP * warp_num_per_block) + 1;
  } else {
    *num_vector_per_warp = num_vector / saturate_num + 1;
    *grid_size = (saturate_num - 1) / warp_num_per_block + 1;
  }
  return;
}

// Unified dispatch: when layout.mixed_D(), stage-1 uses kMultiDim=true
// addressing (source is grads[B, total_D], per-feature offsets via D_offsets).
// Otherwise kMultiDim=false (uniform-dim).
// MEAN scaling (1/pool_size) is fused in stage-1 for both modes when
// pooling_mode is kMean and d_offsets is provided, as is each key's pooling
// weight, which arrives inside sorted_grad_infos.
// Stage 2 is identical for both modes.
template <typename grad_t, typename accum_t, typename index_t,
          int kWarpSize = 32>
void multi_to_one_reduce(int64_t n, int64_t len_vec, const at::Tensor &in_grads,
                         at::Tensor &out_grads,
                         const at::Tensor &sorted_grad_infos,
                         const at::Tensor &unique_key_ids,
                         at::Tensor &partial_buffer,
                         at::Tensor &partial_unique_ids, cudaStream_t &stream,
                         PooledLayout layout = {0, 0, 0, 0, nullptr},
                         bool feature_dims_vec4 = false,
                         const index_t *d_offsets = nullptr,
                         PoolingMode pooling_mode = PoolingMode::kNone) {
  const bool multi_dim = layout.mixed_D();
  auto &device_prop = DeviceProp::getDeviceProp(in_grads.device().index());
  const uint64_t first_stage_key_num = n;
  const uint64_t second_stage_key_num = (n - 1) / kWarpSize + 1;
  constexpr uint64_t WGRAD_REDUCE_BLOCK_SIZE = 64;

  int grid_size = (first_stage_key_num - 1) / WGRAD_REDUCE_BLOCK_SIZE + 1;
  int block_size = WGRAD_REDUCE_BLOCK_SIZE;
  // Same 16-byte alignment requirement as the forward: in_grads + b*total_D +
  // col_begin(f) must be 4-element aligned, and under mixed dims col_begin
  // comes from D_offsets, which only feature_dims_vec4 can vouch for.
  const bool vec4_aligned =
      len_vec % 4 == 0 &&
      (!multi_dim || (layout.total_D % 4 == 0 && feature_dims_vec4));
  bool small_than_256 = len_vec <= 256;

  // Both are cast to grad_t, which is derived from out_grads alone.  The
  // index-typed tensors need no such check: partial_unique_ids is allocated
  // from IndexType and unique_key_ids is the caller's inverse index, which
  // IndexType came from.
  TORCH_CHECK(in_grads.dtype() == out_grads.dtype(),
              "in_grads and out_grads must have the same dtype, got ",
              in_grads.dtype(), " vs ", out_grads.dtype());

  // Common kernel args (same for both multi_dim and uniform).
  auto *p_in = get_pointer<const grad_t>(in_grads);
  auto *p_out = get_pointer<grad_t>(out_grads);
  auto *p_infos = get_pointer<const GradInfo<index_t>>(sorted_grad_infos);
  auto *p_unique = get_pointer<const index_t>(unique_key_ids);
  auto *p_partial = get_pointer<accum_t>(partial_buffer);
  auto *p_partial_ids = get_pointer<index_t>(partial_unique_ids);

  if (vec4_aligned && small_than_256) {
    if (len_vec <= 128) {
      // Stage 1
      if (multi_dim) {
        multi_to_one_reduce_kernel1_vec4<grad_t, accum_t, index_t, 1, kWarpSize, true>
            <<<grid_size, block_size, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      } else {
        multi_to_one_reduce_kernel1_vec4<grad_t, accum_t, index_t, 1, kWarpSize, false>
            <<<grid_size, block_size, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      }
      // Stage 2
      int second_grid_size =
          (second_stage_key_num - 1) / WGRAD_REDUCE_BLOCK_SIZE + 1;
      int second_local_sample = kWarpSize;
      get_kernel_config_use_warp(
          device_prop.num_sms, device_prop.max_thread_per_sm,
          WGRAD_REDUCE_BLOCK_SIZE, device_prop.warp_size, second_stage_key_num,
          &second_grid_size, &second_local_sample, 1);
      if (second_local_sample < 8)
        second_local_sample = 8;
      multi_to_one_reduce_kernel2<grad_t, accum_t, index_t, 1, kWarpSize>
          <<<second_grid_size, block_size, 0, stream>>>(
              second_stage_key_num, second_local_sample, p_partial,
              p_partial_ids, p_out, len_vec);
    } else if (len_vec <= 256) {
      // Stage 1
      if (multi_dim) {
        multi_to_one_reduce_kernel1_vec4<grad_t, accum_t, index_t, 2, kWarpSize, true>
            <<<grid_size, block_size, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      } else {
        multi_to_one_reduce_kernel1_vec4<grad_t, accum_t, index_t, 2, kWarpSize, false>
            <<<grid_size, block_size, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      }
      // Stage 2
      int second_grid_size =
          (second_stage_key_num - 1) / WGRAD_REDUCE_BLOCK_SIZE + 1;
      int second_local_sample = kWarpSize;
      get_kernel_config_use_warp(
          device_prop.num_sms, device_prop.max_thread_per_sm,
          WGRAD_REDUCE_BLOCK_SIZE, device_prop.warp_size, second_stage_key_num,
          &second_grid_size, &second_local_sample, 1);
      if (second_local_sample < 8)
        second_local_sample = 8;
      multi_to_one_reduce_kernel2<grad_t, accum_t, index_t, 2, kWarpSize>
          <<<second_grid_size, block_size, 0, stream>>>(
              second_stage_key_num, second_local_sample, p_partial,
              p_partial_ids, p_out, len_vec);
    } else {
      throw std::runtime_error("DynamicEmb aligned wgrad reduce does not "
                               "support emb vector size > 256");
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    if (len_vec <= 1024) {
      int grid_size_unaligned = (first_stage_key_num - 1) / kWarpSize + 1;
      int block_size_unaligned = ((len_vec - 1) / kWarpSize + 1) * kWarpSize;

      // Stage 1
      if (multi_dim) {
        multi_to_one_reduce_kernel1_no_vec<grad_t, accum_t, index_t, kWarpSize, true>
            <<<grid_size_unaligned, block_size_unaligned, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      } else {
        multi_to_one_reduce_kernel1_no_vec<grad_t, accum_t, index_t, kWarpSize, false>
            <<<grid_size_unaligned, block_size_unaligned, 0, stream>>>(
                n, len_vec, p_in, p_out, p_infos, p_unique, p_partial,
                p_partial_ids, layout, d_offsets, pooling_mode);
      }
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();

      // Stage 2
      int second_grid_size = (second_stage_key_num - 1) / kWarpSize + 1;
      int second_local_sample = kWarpSize;
      multi_to_one_reduce_kernel2_no_vec<grad_t, accum_t, index_t, kWarpSize>
          <<<second_grid_size, block_size_unaligned, 0, stream>>>(
              second_stage_key_num, second_local_sample, p_partial,
              p_partial_ids, p_out, len_vec);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      throw std::runtime_error(
          "DynamicEmb does not support emb vector size > 1024");
    }
  }
}

} // namespace

namespace dyn_emb {

template <typename IndexType>
LocalReduce<IndexType>::LocalReduce(c10::Device &device, int64_t num_key,
                                    int64_t len_vec, DataType accum_type)
    : device_(device), num_key_(num_key), len_vec_(len_vec),
      accum_type_(accum_type) {

  int64_t len_partial_buffer = (num_key - 1) / WarpSize + 1;
  partial_buffer =
      at::empty({static_cast<int64_t>(len_partial_buffer * len_vec)},
                at::TensorOptions()
                    .dtype(datatype_to_scalartype(accum_type_))
                    .device(device_));
  partial_unique_ids = at::empty(
      {static_cast<int64_t>(len_partial_buffer)},
      at::TensorOptions()
          .dtype(datatype_to_scalartype(IndexDataType<IndexType>::value))
          .device(device_));
}

template <typename IndexType>
void LocalReduce<IndexType>::local_reduce(
    const at::Tensor &in_grads, at::Tensor &out_grads,
    const at::Tensor &sorted_grad_infos, const at::Tensor &unique_key_ids,
    cudaStream_t &stream, const PooledLayout &layout, bool feature_dims_vec4,
    const std::optional<at::Tensor> &offsets, PoolingMode pooling_mode) {
  if (num_key_ == 0)
    return;
  if (out_grads.scalar_type() != in_grads.scalar_type()) {
    throw std::runtime_error(
        "Input grad's dtype mismatches with output grad's.");
  }
  const auto grad_type = get_data_type(out_grads);

  // The offsets share IndexType with the inverse indices; reduce_grads
  // converts them when the caller's disagree, so no dispatch on them here.
  DISPATCH_FLOAT_DATATYPE_FUNCTION(grad_type, grad_t, [&] {
    DISPATCH_FLOAT_ACCUM_TYPE_FUNC(accum_type_, accum_t, [&] {
      if (offsets.has_value()) {
        multi_to_one_reduce<grad_t, accum_t, IndexType, WarpSize>(
            num_key_, len_vec_, in_grads, out_grads, sorted_grad_infos,
            unique_key_ids, partial_buffer, partial_unique_ids, stream, layout,
            feature_dims_vec4, get_pointer<const IndexType>(offsets.value()),
            pooling_mode);
      } else {
        multi_to_one_reduce<grad_t, accum_t, IndexType, WarpSize>(
            num_key_, len_vec_, in_grads, out_grads, sorted_grad_infos,
            unique_key_ids, partial_buffer, partial_unique_ids, stream);
      }
    });
  });
}

// The only two types DISPATCH_INTEGER_DATATYPE_FUNCTION can hand out; keeping
// the instantiations here keeps the reduce kernels in this translation unit.
template class LocalReduce<int64_t>;
template class LocalReduce<uint64_t>;

} // namespace dyn_emb
