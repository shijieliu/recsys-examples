/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

#include "optimizer_kernel.cuh"
#include "cache_batch.cuh"
#include "cache_row_copy.cuh"
#include "segment_offsets.cuh"
#include "table_operation/kernels.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAEvent.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

namespace dyn_emb {
namespace {

constexpr int kEvalLanes = 8;
using Table = LinearBucketTable<LinearBucket<uint64_t>>;
using EvalMap = std::tuple<BackingLookupMap, CacheValueLayout>;
using OverflowMap = std::tuple<at::Tensor, int64_t, at::Tensor>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The aligned D128 result is written once. Give these stores lower L2
// retention priority than the table rows reused by subsequent lookups.
__device__ __forceinline__ void copy_streamed_eval_512(
    const uint8_t *src, uint8_t *dst, int lane) {
  const auto *from = reinterpret_cast<const uint4 *>(src) + lane;
  auto *to = reinterpret_cast<uint4 *>(dst) + lane;
  constexpr int vectors_per_lane = 512 / (kEvalLanes * sizeof(uint4));
  static_assert(512 % (kEvalLanes * sizeof(uint4)) == 0);
  uint4 vectors[vectors_per_lane];
#pragma unroll
  for (int i = 0; i < vectors_per_lane; ++i) vectors[i] = from[i * kEvalLanes];
  uint64_t hint;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
#pragma unroll
  for (int i = 0; i < vectors_per_lane; ++i) {
    const auto v = vectors[i];
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(to + i * kEvalLanes), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w),
                    "l"(hint) : "memory");
  }
}
#endif

// These views refer to the existing bucket and value buffers. The cache stores
// its values at local slot IDs. A backing table can map a global slot to a row.
struct EvalTier {
  Table table;
  const int64_t *buckets, *rows, *ptrs, *emb_dims, *value_dims;
  int64_t emb_dim, value_dim;

  template <int MainWidth = 0, int OverflowWidth = 0, bool Packed = false>
  __device__ int64_t find(uint64_t key, int64_t hash, int64_t tid,
                          Table overflow = {}, const int64_t *ovf_offsets = nullptr) const {
    // Specialize each probe's divisor only when dispatch validated its layout.
    Table main = table;
    if constexpr (MainWidth) main.bucket_capacity_ = MainWidth;
    if constexpr (OverflowWidth) overflow.bucket_capacity_ = OverflowWidth;
    int64_t bucket = 0, begin, cap;
    main.home_bucket(buckets, tid, hash, &bucket, &begin, &cap);
    if (!cap) return -1;
    int64_t slot;
    if constexpr (Packed)
      slot = find_packed_cache_slot<MainWidth, kEvalLanes>(main[bucket], key, hash);
    else
      slot = cache_warp_find<false, false, kEvalLanes>(main[bucket], key, hash);
    if (slot >= 0) {
      const int64_t width = main.bucket_capacity();
      return rows ? rows[bucket * width + slot] : (bucket - begin) * width + slot;
    }
    if (ovf_offsets) {
      slot = cache_warp_find<true, false, kEvalLanes>(overflow[tid], key, hash);
      if (slot >= 0) return ovf_offsets[tid] + slot;
    }
    return -1;
  }

  __device__ const uint8_t *address(int64_t tid, int64_t row, int64_t word_bytes) const {
    const int64_t stride = value_dims ? value_dims[tid] : value_dim;
    return reinterpret_cast<const uint8_t *>(ptrs[tid]) + row * stride * word_bytes;
  }

  __device__ int64_t width(int64_t tid, int64_t word_bytes) const {
    return (emb_dims ? emb_dims[tid] : emb_dim) * word_bytes;
  }
};

__device__ __forceinline__ int eval_range_table(const int64_t *ranges, int tables,
                                                int64_t i, int64_t base, int lane, int64_t stride);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
// Leave enough resident warps to cover cache-hit probe latency on Hopper.
constexpr int kMinCacheEvalBlocks = 6;
#else
constexpr int kMinCacheEvalBlocks = 1;
#endif

template <bool Segmented, int CacheWidth = 0, int BackingWidth = 0, bool Packed = false,
          bool SingleTier = false>
__global__ __launch_bounds__(256, kMinCacheEvalBlocks) void lookup_cached_embedding_rows_kernel(
    EvalTier primary, Table overflow, const int64_t *ovf_offsets, EvalTier backing,
    const uint64_t *keys, const int64_t *tids, const int64_t *num_valid,
    int64_t capacity, int64_t word_bytes, uint8_t *output, bool *missing, bool *hits,
    const uint8_t *defaults, int64_t default_stride, int tables, int64_t range_stride) {
  const int lane = threadIdx.x % kEvalLanes;
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kEvalLanes;
  auto live = counted_limit(num_valid, capacity);
  int64_t tid;
  if constexpr (Segmented) {
    const int warp_lane = threadIdx.x & 31;
    const int64_t warp_begin = i - warp_lane / kEvalLanes;
    live = min(live, tids[tables * range_stride]);
    if (warp_begin >= live) return;
    // Each warp handles four adjacent keys. Keep the full warp active for
    // the ballot before dropping out-of-prefix eight-lane groups.
    tid = eval_range_table(tids, tables, i, warp_begin, warp_lane, range_stride);
  }
  if (i >= live) return;
  if constexpr (!Segmented) tid = tids[i];
  const auto key = keys[i];
  const auto hash = Table::hash(key);
  const bool valid = Table::BucketType::is_valid(key);
  int64_t row = valid ? primary.find<CacheWidth, 3 * CacheWidth, Packed>(key, hash, tid, overflow, ovf_offsets) : -1;
  const bool hit = row >= 0;
  if (hits && !lane) hits[i] = hit;
  if constexpr (!SingleTier) {
    if (!hit && valid) row = backing.find<BackingWidth, 0, Packed>(key, hash, tid);
  }
  if (missing && !lane) missing[i] = row < 0;
  const uint8_t *src = nullptr;
  int64_t bytes;
  if (hit) {
    src = primary.address(tid, row, word_bytes);
    bytes = primary.width(tid, word_bytes);
  } else if (row >= 0) {
    src = backing.address(tid, row, word_bytes);
    bytes = backing.width(tid, word_bytes);
  } else {
    if (!defaults) return;
    src = defaults + tid * default_stride;
    bytes = primary.emb_dim * word_bytes;
  }
  auto *dst = output + i * primary.emb_dim * word_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Packed) {
    if (bytes == 512 && !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15)) {
      copy_streamed_eval_512(src, dst, lane);
      return;
    }
  }
#endif
  copy_cache_region(src, dst, bytes, lane, kEvalLanes);
}

// The first claimant owns its output through the primary copy and the mapped
// read. Stream ordering makes that output (including a default) visible here.
__global__ void copy_hybrid_duplicates(const int *duplicates, const int64_t *count,
                                       const int64_t *end, int capacity, uint8_t *output) {
  const int lane = threadIdx.x % kEvalLanes;
  const int i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kEvalLanes;
  if (i >= min(counted_limit(count, capacity), *end)) return;
  const int first = duplicates[i];
  if (first)
    copy_cache_region(output + int64_t(first - 1) * 512, output + int64_t(i) * 512,
                      512, lane, kEvalLanes);
}

// Most warps lie inside one table. For up to 32 tables, each lane reads
// one table end; the ballot skips all empty segments at the start of a warp.
// Only requests crossing the next boundary need a per-request upper bound.
__device__ __forceinline__ int eval_range_table(const int64_t *ranges, int tables,
                                                int64_t i, int64_t base, int lane, int64_t stride) {
  if (tables == 1) return 0;
  if (tables <= 32) {
    const auto end = lane < tables ? ranges[(lane + 1) * stride] : INT64_MAX;
    const int tid = __popc(__ballot_sync(0xffffffffu, end <= base));
    const auto table_end = __shfl_sync(0xffffffffu, static_cast<long long>(end), tid);
    if (i < table_end) return tid;
  }
  return binary_search_upper_bound(ranges, tables + 1, i, stride);
}

// Mapped row sorting uses one validity bit followed by 23 region bits.
// The latter group 64 KiB pages modulo 512 GiB. Aliasing changes only the
// read order: the pair retains every original address bit. The output bound
// is INT_MAX, so bit 31 of the output ordinal can hold the source bit that
// the validity mark displaces. A mapped address in region zero is still a hit.
constexpr int kMinMappedSortRows = 4096;
constexpr int kMappedRegionBegin = 16, kMappedRegionEnd = 40;
constexpr uint64_t kMappedValid = uint64_t{1} << (kMappedRegionEnd - 1);
constexpr uint32_t kSavedAddressBit = uint32_t{1} << 31;

// A storage probe uses one lane per key. The physical row may differ from its
// hash slot when the table owns a separate slot-to-row map.
__device__ __forceinline__ int64_t find_storage_row(
    EvalTier tier, uint64_t key, int64_t hash, int64_t tid) {
  int64_t bucket = 0, begin, capacity;
  tier.table.home_bucket(tier.buckets, tid, hash, &bucket, &begin, &capacity);
  if (!capacity) return -1;
  auto main = tier.table[bucket];
  const auto width = tier.table.bucket_capacity();
  const auto *rows = tier.rows ? tier.rows + bucket * width : nullptr;
  int64_t slot;
  if (width == 128) {
    slot = find_packed_slot<128>(main, key, hash, rows);
  } else if (width == 1024) {
    slot = find_packed_slot<1024>(main, key, hash, rows);
  } else {
    int64_t steps = 0;
    slot = hash % width;
    if (main.probe<1>(key, slot, steps) != Table::BucketType::ProbeResult::Existed) return -1;
  }
  if (slot < 0) return -1;
  return rows ? rows[slot] : (bucket - begin) * width + slot;
}
// Each lane probes its own key. An HBM miss tries to claim one transient map
// slot. The map stores original input positions, so a full table/key comparison
// distinguishes genuine repeats from collisions without another key buffer.
__global__ void lookup_hybrid_claims(
    EvalTier primary, EvalTier backing, const uint64_t *keys, const int64_t *ranges,
    const int64_t *count, int capacity, int word_bytes, uint8_t *output,
    const uint8_t *defaults, int64_t default_stride, int tables, int64_t range_stride,
    int *leaders, int mask, int *duplicates, int64_t *sources, int *ordinals) {
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int base = i - lane;
  const int live = min(counted_limit(count, capacity), ranges[tables * range_stride]);
  if (i >= live && i < capacity) {
    sources[i] = 0;
    ordinals[i] = 0;
  }
  if (blockIdx.x * blockDim.x >= live) return;
  const int tid = base < live ? eval_range_table(ranges, tables, i, base, lane, range_stride) : 0;
  const uint8_t *src = nullptr;
  const uint8_t *remote = nullptr;
  if (i < live) {
    const auto key = keys[i];
    int winner = 0;
    if (Table::BucketType::is_valid(key)) {
      const auto hash = Table::hash(key);
      const auto row = find_storage_row(primary, key, hash, tid);
      if (row >= 0) {
        src = primary.address(tid, row, word_bytes);
      } else {
        const uint32_t bucket = (static_cast<uint32_t>(hash) ^
            (static_cast<uint32_t>(tid) * 0x9e3779b9u)) & mask;
        const int first = atomicCAS(leaders + bucket, 0, i + 1);
        if (first && first - 1 >= ranges[tid * range_stride] &&
            first - 1 < ranges[(tid + 1) * range_stride] && keys[first - 1] == key) {
          winner = first;
        }
        if (!winner) {
          const auto host_row = find_storage_row(backing, key, hash, tid);
          if (host_row >= 0) remote = backing.address(tid, host_row, word_bytes);
        }
      }
    }
    duplicates[i] = winner;
    if (!winner && !src && !remote) src = defaults + tid * default_stride;
  }
  // A sparse block can issue its few mapped reads alongside its HBM copies.
  // Group denser requests (about one fifth of a 256-thread block) by address.
  const bool stage = __syncthreads_count(remote != nullptr) >= 50;
  if (i < live) {
    const auto address = stage ? reinterpret_cast<uint64_t>(remote) : 0;
    sources[i] = address ? address | kMappedValid : 0;
    ordinals[i] = uint32_t(i) | ((address & kMappedValid) ? kSavedAddressBit : 0);
  }
  if (remote && !stage) src = remote;
  for (int j = lane / kEvalLanes; j < 32; j += 32 / kEvalLanes) {
    const auto addr = __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(src), j);
    if (addr) {
      copy_cache_region(reinterpret_cast<const uint8_t *>(addr), output + int64_t(base + j) * 512,
                        512, lane % kEvalLanes, kEvalLanes);
    }
  }
}

// On a single HBM tier the hash probe is short. Use a different request per
// lane, then shuffle the 32 addresses into groups for coalesced output writes.
template <bool Segmented, bool AddressesOnly = false>
__global__ void lookup_hbm_embedding_rows_kernel(
    EvalTier tier, const uint64_t *keys, const int64_t *tids,
    const int64_t *count, int64_t capacity, int64_t word_bytes,
    uint8_t *output, bool *missing, const uint8_t *defaults, int64_t default_stride, int tables, int64_t range_stride,
    int64_t *source_addresses = nullptr, int *ordinals = nullptr) {
  const int lane = threadIdx.x & 31;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = i - lane;
  auto live = counted_limit(count, capacity);
  if constexpr (Segmented) live = min(live, tids[tables * range_stride]);
  if constexpr (AddressesOnly) {
    // CUB sorts capacity entries. An inactive suffix carries a null source.
    if (i < capacity) {
      ordinals[i] = i;
      if (i >= live) source_addresses[i] = 0;
    }
  }
  if (base >= live) return;

  int64_t table = 0;
  if constexpr (Segmented) table = eval_range_table(tids, tables, i, base, lane, range_stride);
  const uint8_t *src = nullptr;
  int64_t bytes = 0;
  if (i < live) {
    const auto key = keys[i];
    const auto tid = Segmented ? table : tids[i];
    if (Table::BucketType::is_valid(key)) {
      const int64_t hash = Table::hash(key);
      int64_t bucket = 0, begin, cap;
      tier.table.home_bucket(tier.buckets, tid, hash, &bucket, &begin, &cap);
      if (cap) {
        auto main = tier.table[bucket];
        const auto width = tier.table.bucket_capacity();
        int64_t slot = hash % width, steps = 0;
        bool found;
        if (width == 128) {
          slot = find_packed_slot<128>(main, key, hash, tier.rows ? tier.rows + bucket * 128 : nullptr);
          found = slot >= 0;
        } else {
          found = main.probe<1>(key, slot, steps) == Table::BucketType::ProbeResult::Existed;
        }
        if (found) {
          const auto row = tier.rows ? tier.rows[bucket * width + slot] : (bucket - begin) * width + slot;
          if (row >= 0) {
            src = tier.address(tid, row, word_bytes);
            bytes = tier.width(tid, word_bytes);
          }
        }
      }
    }
    if (missing) missing[i] = !src;
    if (!src && defaults) {
      src = defaults + tid * default_stride;
      bytes = tier.emb_dim * word_bytes;
    }
  }
  if constexpr (AddressesOnly) {
    if (i < live) source_addresses[i] = reinterpret_cast<int64_t>(src);
    return;
  }
  for (int j = lane / kEvalLanes; j < 32; j += 32 / kEvalLanes) {
    const auto addr = __shfl_sync(0xffffffff, reinterpret_cast<unsigned long long>(src), j);
    const auto width = __shfl_sync(0xffffffff, static_cast<long long>(bytes), j);
    if (addr) {
      auto *dst = output + (base + j) * tier.emb_dim * word_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (width == 512 && !((addr | reinterpret_cast<uintptr_t>(dst)) & 15)) {
        copy_streamed_eval_512(reinterpret_cast<const uint8_t *>(addr), dst, lane % kEvalLanes);
        continue;
      }
#endif
      copy_cache_region(reinterpret_cast<const uint8_t *>(addr), dst, width,
                        lane % kEvalLanes, kEvalLanes);
    }
  }
}

// Each lane holds one destination in a run and one stripe of the source row.
// Broadcast destinations while retaining the source stripe in its register.
template <typename T>
__device__ void fan_out_row(const T *src, T *out, int64_t width,
                            int dest, int copies, int lane) {
  for (int64_t base = 0; base < width; base += 32) {
    const auto element = base + lane;
    T value{};
    if (element < width) value = src[element];
    for (int j = 0; j < copies; ++j) {
      const int ordinal = __shfl_sync(0xffffffff, dest, j);
      if (element < width) out[ordinal * width + element] = value;
    }
  }
}

__device__ inline uint64_t mapped_address(uint64_t key, uint32_t position) {
  return (key & ~kMappedValid) | ((position & kSavedAddressBit) ? kMappedValid : 0);
}

// One warp copies one mapped source row to its original GPU destination.
// Evaluation supplies a compact int32 count; training may bound it on device.
template <bool Fixed512, bool Training = false, typename Count>
__global__ void read_mapped_rows(const int64_t *sources, const int *destinations,
                                 const Count *count, uint8_t *out, int64_t row_bytes, int capacity,
                                 const int64_t *check_bases = nullptr, int64_t tables = 0) {
  constexpr int warps = 4;
  const int64_t n = count ? min(int64_t(capacity), int64_t(*count)) : capacity;
  if (n <= 0) return;
  int blocks = gridDim.x;
  if constexpr (Training) {
    if (check_bases) {
      bool unaligned = false;
      for (int64_t table = threadIdx.x; table < tables; table += blockDim.x) {
        unaligned |= (check_bases[table] & 15) != 0;
      }
      // Sorted wide rows need fewer concurrent reads only on the vector path.
      if (!__syncthreads_or(unaligned)) blocks = max(1, blocks / 2);
      if (blockIdx.x >= blocks) return;
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int64_t i = int64_t(blockIdx.x) * warps + warp; i < n; i += int64_t(blocks) * warps) {
    const uint64_t key = static_cast<uint64_t>(sources[i]);
    // Sorted training rows place all misses last. Every later grid-stride
    // entry of this warp is also a miss. Small unsorted gathers skip individually.
    if constexpr (Training) {
      if (capacity >= kMinMappedSortRows && !key) return;
    }
    if (key) {
      const uint32_t packed_position = static_cast<uint32_t>(destinations[i]);
      const uint32_t position = Training ? packed_position & ~kSavedAddressBit : packed_position;
      const uint64_t address = Training
          ? mapped_address(key, packed_position) : key;
      const auto *src = reinterpret_cast<const uint8_t *>(address);
      if constexpr (Fixed512) {
        auto *dst = reinterpret_cast<uint4 *>(out) + int64_t(position) * 32;
        if (!(address & 15)) dst[lane] = reinterpret_cast<const uint4 *>(src)[lane];
        else copy_cache_region(src, reinterpret_cast<uint8_t *>(dst), 512, lane, 32);
      } else {
        auto *dst = out + int64_t(position) * row_bytes;
        copy_cache_region(src, dst, row_bytes, lane, 32);
      }
    }
  }
}

// The leaders are already present in their final GPU rows. Each warp fills
// up to 32 duplicate destinations from its leader, and gives the next tile
// independent work for a long run. No mapped value is read here.
template <bool Fixed512>
__global__ void distribute_mapped_eval_anchors(
    const int64_t *addresses, const int *ordinals, int n, uint8_t *out, int64_t row_bytes) {
  const int lane = threadIdx.x & 31;
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= n) return;
  const auto address = addresses[i];
  if (!address) return;
  const bool head = !i || addresses[i - 1] != address;
  if (!head && (i & 31)) return;
  const int64_t first = i + int(head);
  if (first >= n || (first >> 5) != (i >> 5) || addresses[first] != address) return;
  int64_t anchor = i;
  if (!head) {
    int64_t left = 0, right = i - 1;
    while (left < right) {
      const int64_t mid = left + (right - left) / 2;
      if (addresses[mid] < address) left = mid + 1;
      else right = mid;
    }
    anchor = left;
  }
  const int64_t q = first + lane;
  const bool same = q < n && (q >> 5) == (i >> 5) && addresses[q] == address;
  const int copies = __popc(__ballot_sync(0xffffffff, same));
  const int dest = same ? ordinals[q] : 0;
  const int64_t source_row = ordinals[anchor];
  if constexpr (Fixed512) {
    auto *vectors = reinterpret_cast<uint4 *>(out);
    fan_out_row(vectors + source_row * 32, vectors, 32, dest, copies, lane);
  } else if (!(row_bytes % 16)) {
    auto *vectors = reinterpret_cast<uint4 *>(out);
    const auto width = row_bytes / 16;
    fan_out_row(vectors + source_row * width, vectors, width, dest, copies, lane);
  } else {
    fan_out_row(out + source_row * row_bytes, out, row_bytes, dest, copies, lane);
  }
}

void copy_grouped_eval_rows(const at::Tensor &addresses, const at::Tensor &ordinals,
                            int64_t n, int64_t row_bytes, uint8_t *out, cudaStream_t stream) {
  auto sorted = at::empty_like(addresses);
  auto positions = at::empty_like(ordinals);
  auto count = at::empty({1}, ordinals.options());
  size_t sort_bytes = 0, select_bytes = 0;
  auto sort = [&](void *scratch) {
    return cub::DeviceRadixSort::SortPairs(
        scratch, sort_bytes, addresses.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
        ordinals.data_ptr<int>(), positions.data_ptr<int>(), n, 0, 64, stream);
  };
  // The pre-sort descriptors are free to hold the first pair of each run.
  auto select = [&](void *scratch) {
    return cub::DeviceSelect::UniqueByKey(
        scratch, select_bytes, sorted.data_ptr<int64_t>(), positions.data_ptr<int>(),
        addresses.data_ptr<int64_t>(), ordinals.data_ptr<int>(), count.data_ptr<int>(),
        static_cast<int>(n), stream);
  };
  C10_CUDA_CHECK(sort(nullptr));
  C10_CUDA_CHECK(select(nullptr));
  auto tmp = at::empty({int64_t(std::max(sort_bytes, select_bytes))}, addresses.options().dtype(at::kByte));
  C10_CUDA_CHECK(sort(tmp.data_ptr()));
  C10_CUDA_CHECK(select(tmp.data_ptr()));

  // Each of four warps handles a distinct row. One block per SM keeps
  // steady requests in flight across the host link without rereading a row.
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int copy_blocks = std::min<int64_t>(sms, (n + 3) / 4);
  auto launch = [&](auto fixed) {
    constexpr bool fixed512 = decltype(fixed)::value;
    read_mapped_rows<fixed512><<<copy_blocks, 128, 0, stream>>>(
        addresses.data_ptr<int64_t>(), ordinals.data_ptr<int>(), count.data_ptr<int>(), out, row_bytes, static_cast<int>(n));
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    distribute_mapped_eval_anchors<fixed512><<<(n + 7) / 8, 256, 0, stream>>>(
        sorted.data_ptr<int64_t>(), positions.data_ptr<int>(), n, out, row_bytes);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (row_bytes == 512) launch(std::true_type{});
  else launch(std::false_type{});
}

void check_vector(const at::Tensor &t, at::Device device, at::ScalarType dtype,
                  const char *name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.dim() == 1 &&
              t.is_contiguous(), "invalid ", name, " tensor for lookup_embedding_rows");
}

// The pure-host training buffer uses identity destinations. Hybrid training
// scatters each host hit into its HBM-miss position and publishes its score.
using TrainingScatter = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;
struct TrainingScatterView {
  const int64_t *out_rows, *scores;
  const bool *found;
  bool *out_found;
  int64_t *out_scores;
};

__global__ void describe_mapped_training_rows(
    const int64_t *bases, int64_t tables, const int64_t *rows, const int64_t *tids,
    TrainingScatterView scatter, int outputs, const int64_t *live, int bound,
    int64_t bytes, int64_t *addresses, int *positions) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= bound) return;
  int64_t address = 0;
  int destination = 0;
  if (i < counted_limit(live, bound) && rows[i] >= 0 && (!scatter.found || scatter.found[i])) {
    const int64_t tid = tids[i], row = scatter.out_rows ? scatter.out_rows[i] : i;
    if (tid >= 0 && tid < tables && row >= 0 && row < outputs) {
      destination = static_cast<int>(row);
      address = bases[tid] + rows[i] * bytes;
      if (scatter.found) {
        scatter.out_found[destination] = true;
        scatter.out_scores[destination] = scatter.scores[i];
      }
    }
  }
  const uint64_t raw = static_cast<uint64_t>(address);
  addresses[i] = raw ? raw | kMappedValid : 0;
  positions[i] = uint32_t(destination) | ((raw & kMappedValid) ? kSavedAddressBit : 0);
}

// The finalized buffer is disjoint from the host table, and training emits
// one update per distinct key. Physical addresses are resolved after insert
// or lookup, so rehashing cannot leave a stale write destination.
__global__ void write_mapped_rows(const int64_t *addresses, const int *positions,
                                  const int64_t *live, const uint8_t *values,
                                  int64_t bytes, int bound) {
  const int64_t n = counted_limit(live, bound);
  constexpr int lanes = 16, rows_per_block = 128 / lanes;
  const int lane = threadIdx.x % lanes;
  for (int64_t i = int64_t(blockIdx.x) * rows_per_block + threadIdx.x / lanes; i < n;
       i += int64_t(gridDim.x) * rows_per_block) {
    const uint64_t key = addresses[i];
    if (!key) {
      if (bound >= kMinMappedSortRows) return;  // Sorted invalid entries are last.
      continue;
    }
    const uint32_t packed = static_cast<uint32_t>(positions[i]);
    auto *dst = reinterpret_cast<uint8_t *>(mapped_address(key, packed));
    const auto *src = values + int64_t(packed & ~kSavedAddressBit) * bytes;
    copy_cache_region(src, dst, bytes, lane, lanes);
  }
}

using AdamRows = std::tuple<at::Tensor, at::Tensor>;

template <bool Store>
void transfer_mapped_training_rows(
    const at::Tensor &bases, const at::Tensor &rows, const at::Tensor &tids,
    const at::Tensor &values, const CacheOptionalTensor &num_valid,
    std::optional<int64_t> host_num_valid, const std::optional<TrainingScatter> &scatter,
    const CacheOptionalTensor &input_rows, AdamRows *described = nullptr) {
  const auto dev = values.device();
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.size(1) > 0 &&
              values.is_contiguous() && values.size(0) <= INT_MAX, "invalid mapped training value buffer");
  const c10::cuda::CUDAGuard guard(dev);
  auto check = [&](const at::Tensor &t, at::ScalarType dtype, int64_t size, const char *name) {
    check_vector(t, dev, dtype, name);
    TORCH_CHECK(t.numel() == size, "invalid length for ", name);
  };
  const int64_t capacity = rows.numel();
  check_vector(bases, dev, at::kLong, "mapped table pointers");
  check_vector(rows, dev, at::kLong, "physical row ids");
  check(tids, at::kLong, capacity, "table ids");
  TrainingScatterView dst{};
  if (scatter) {
    const auto &[out_rows, found, scores, out_found, out_scores] = *scatter;
    check(out_rows, at::kLong, capacity, "output rows");
    check(found, at::kBool, capacity, "source hits");
    check(scores, at::kLong, capacity, "source scores");
    check(out_found, at::kBool, values.size(0), "output hits");
    check(out_scores, at::kLong, values.size(0), "output scores");
    dst = {out_rows.data_ptr<int64_t>(), scores.data_ptr<int64_t>(), found.data_ptr<bool>(),
           out_found.data_ptr<bool>(), out_scores.data_ptr<int64_t>()};
  } else if (input_rows) {
    check(*input_rows, at::kLong, capacity, "input rows");
    dst.out_rows = input_rows->data_ptr<int64_t>();
  } else {
    TORCH_CHECK(values.size(0) == capacity, "identity transfer expects one value per row");
  }
  const int64_t bound = counted_host_limit(host_num_valid, capacity);
  const auto *live = counted_num_valid_ptr(num_valid, dev);
  TORCH_CHECK(bound <= INT_MAX, "too many mapped rows to sort");
  if (bound == 0) return;
  const int n = static_cast<int>(bound);
  const int64_t width = values.size(1) * values.element_size();
  auto sources = at::empty({n}, rows.options());
  auto positions = at::empty({n}, rows.options().dtype(at::kInt));
  auto stream = at::cuda::getCurrentCUDAStream();
  describe_mapped_training_rows<<<(bound + 255) / 256, 256, 0, stream>>>(
      bases.data_ptr<int64_t>(), bases.numel(), rows.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
      dst, values.size(0), live, n, width, sources.data_ptr<int64_t>(), positions.data_ptr<int>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  // Descending order keeps zero addresses for nonhits and the capacity tail
  // after real sources. The transfer kernel honors the original device count.
  if (n >= kMinMappedSortRows) {
    auto sorted = at::empty_like(sources);
    auto sorted_positions = at::empty_like(positions);
    size_t bytes = 0;
    auto sort = [&](void *tmp) {
      // Zero marks a miss or padding. Descending order puts live rows at the front.
      return cub::DeviceRadixSort::SortPairsDescending(
          tmp, bytes, reinterpret_cast<uint64_t *>(sources.data_ptr<int64_t>()),
          reinterpret_cast<uint64_t *>(sorted.data_ptr<int64_t>()),
          positions.data_ptr<int>(), sorted_positions.data_ptr<int>(), n,
          kMappedRegionBegin, kMappedRegionEnd, stream);
    };
    C10_CUDA_CHECK(sort(nullptr));
    auto tmp = at::empty({int64_t(bytes)}, rows.options().dtype(at::kByte));
    C10_CUDA_CHECK(sort(tmp.data_ptr()));
    sources = std::move(sorted);
    positions = std::move(sorted_positions);
  }
  if (described) {
    *described = {std::move(sources), std::move(positions)};
    return;
  }
  if constexpr (Store) {
    // Limit outstanding host pages so that stores from adjacent CTAs can
    // actually reuse a region before the next group reaches the PCIe link.
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    // A scattered GPU source benefits from a smaller region window.
    const int window = std::max(1, sms / (input_rows ? 8 : 4));
    const int blocks = std::min<int64_t>(window, (bound + 7) / 8);
    write_mapped_rows<<<blocks, 128, 0, stream>>>(
        sources.data_ptr<int64_t>(), positions.data_ptr<int>(), live,
        static_cast<const uint8_t *>(values.data_ptr()), width, n);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const bool aligned_out = (reinterpret_cast<uintptr_t>(values.data_ptr()) & 15) == 0;
  const bool wide_scatter = scatter && aligned_out && n >= kMinMappedSortRows &&
                            (width == 512 || width == 1536);
  const int blocks = std::min<int64_t>(at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                                       (int64_t(n) + 3) / 4);
  auto launch = [&](auto fixed) {
    read_mapped_rows<decltype(fixed)::value, true><<<blocks, 128, 0, stream>>>(
        sources.data_ptr<int64_t>(), positions.data_ptr<int>(), live,
        static_cast<uint8_t *>(values.data_ptr()), width, n,
        wide_scatter ? bases.data_ptr<int64_t>() : nullptr, bases.numel());
  };
  if (width == 512 && aligned_out) launch(std::true_type{});
  else launch(std::false_type{});
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_mapped_training_rows(const at::Tensor &bases, const at::Tensor &rows,
                                 const at::Tensor &tids, const at::Tensor &output,
                                 const CacheOptionalTensor &num_valid,
                                 std::optional<int64_t> host_num_valid,
                                 const std::optional<TrainingScatter> &scatter) {
  transfer_mapped_training_rows<false>(bases, rows, tids, output, num_valid, host_num_valid,
                                       scatter, std::nullopt);
}

void store_mapped_training_rows(const at::Tensor &bases, const at::Tensor &rows,
                                const at::Tensor &tids, const at::Tensor &values,
                                const CacheOptionalTensor &num_valid,
                                std::optional<int64_t> host_num_valid,
                                const CacheOptionalTensor &input_rows) {
  transfer_mapped_training_rows<true>(bases, rows, tids, values, num_valid, host_num_valid,
                                      std::nullopt, input_rows);
}

// The module serializes this lease with every writer which can change its source rows.
template <bool Update, bool WeightsOnly>
__global__ void visit_host_adam_rows(const int64_t *addresses, const int *positions,
                                     const int64_t *live, int bound, float4 *values,
                                     const float *grads, AdamVecOptimizer<float, float> adam) {
  const int lane = threadIdx.x % 32;
  const int64_t n = counted_limit(live, bound);
  for (int64_t i = int64_t(blockIdx.x) * 4 + threadIdx.x / 32; i < n; i += gridDim.x * 4) {
    const uint64_t key = addresses[i];
    if (!key) {
      if (bound >= kMinMappedSortRows) return;
      continue;
    }
    const uint32_t packed = positions[i];
    auto *host = reinterpret_cast<float4 *>(mapped_address(key, packed));
    const int64_t row = packed & ~kSavedAddressBit;
    float4 *snapshot = values + row * 96;
    if constexpr (WeightsOnly) {
      snapshot[lane] = host[lane];
    } else {
      snapshot[32 + lane] = host[32 + lane];
      snapshot[64 + lane] = host[64 + lane];
      if constexpr (Update) {
        adam.update4({grads + row * 128, reinterpret_cast<float *>(snapshot), 128, 128});
        host[lane] = snapshot[lane];
        host[32 + lane] = snapshot[32 + lane];
        host[64 + lane] = snapshot[64 + lane];
      }
    }
  }
}

void apply_host_adam_rows(const AdamRows &described, const at::Tensor &values,
                          const at::Tensor &count, const CacheOptionalTensor &gradient,
                          bool weights_only, double lr, double beta1, double beta2,
                          double eps, double decay, uint32_t step, bool finish) {
  const auto &[addresses, positions] = described;
  const auto dev = values.device();
  const c10::cuda::CUDAGuard guard(dev);
  check_vector(addresses, dev, at::kLong, "Adam row pointers");
  check_vector(positions, dev, at::kInt, "Adam row positions");
  const int64_t n = addresses.numel();
  TORCH_CHECK(n == positions.numel() && n <= INT_MAX && values.is_cuda() &&
              values.scalar_type() == at::kFloat && values.is_contiguous() &&
              values.dim() == 2 && values.size(0) >= n && values.size(1) == 384,
              "invalid host Adam snapshot");
  if (gradient) TORCH_CHECK(!weights_only && gradient->device() == dev &&
                            gradient->scalar_type() == at::kFloat && gradient->is_contiguous() &&
                            gradient->dim() == 2 && gradient->size(0) == values.size(0) &&
                            gradient->size(1) == 128, "invalid host Adam gradient");
  const auto *live = counted_num_valid_ptr(count, dev);
  if (!n) return;
  const int blocks = std::min<int64_t>((n + 3) / 4,
                                       at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto update, auto weights) {
    visit_host_adam_rows<decltype(update)::value, decltype(weights)::value><<<blocks, 128, 0, stream>>>(
      addresses.data_ptr<int64_t>(), positions.data_ptr<int>(), live, n,
      reinterpret_cast<float4 *>(values.data_ptr<float>()), gradient ? gradient->data_ptr<float>() : nullptr,
      {float(lr), float(beta1), float(beta2), float(eps), float(decay), step});
  };
  if (weights_only) launch(std::false_type{}, std::true_type{});
  else if (gradient) launch(std::true_type{}, std::false_type{});
  else launch(std::false_type{}, std::false_type{});
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (finish) {
    // The producer used the default stream and could not have been captured.
    // A caller may currently be capturing an unrelated nonblocking stream.
    // Synchronize just this producer event before exposing raw writable data.
    at::cuda::CUDAEvent ready;
    ready.record(stream);
    cudaStreamCaptureMode original = cudaStreamCaptureModeRelaxed;
    C10_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&original));
    const auto waited = cudaEventSynchronize(ready.event());
    const auto restored = cudaThreadExchangeStreamCaptureMode(&original);
    C10_CUDA_CHECK(restored);
    C10_CUDA_CHECK(waited);
  }
}

AdamRows borrow_host_adam_rows(const at::Tensor &bases, const at::Tensor &rows, const at::Tensor &tids,
                               const at::Tensor &values, const at::Tensor &count) {
  AdamRows described;
  TORCH_CHECK(rows.numel() > 0, "expected a nonempty Adam snapshot");
  transfer_mapped_training_rows<false>(bases, rows, tids, values, count, std::nullopt,
                                       std::nullopt, std::nullopt, &described);
  apply_host_adam_rows(described, values, count, std::nullopt, true, 0, 0, 0, 0, 0, 0, false);
  return described;
}

Table eval_table(const at::Tensor &storage, int64_t capacity, int64_t words,
                 const int64_t *global, at::Device device) {
  check_vector(storage, device, at::kByte, "hash storage");
  TORCH_CHECK(capacity > 0 && (words == 1 || words == 2), "invalid bucket layout");
  const auto slot_bytes = sizeof(uint64_t) + sizeof(DigestType) + words * sizeof(ScoreType);
  const auto bucket_bytes = capacity * slot_bytes;
  TORCH_CHECK(storage.numel() % bucket_bytes == 0, "incomplete bucket");
  return {storage.data_ptr<uint8_t>(), storage.numel() / bucket_bytes, capacity, words, global};
}

EvalTier eval_tier(const EvalMap &spec, at::Device device, int64_t tables) {
  const auto &[map, layout] = spec;
  const auto &[storage, buckets, capacity, rows, words, global] = map;
  const auto &[ptrs, edims, widths, edim, width, dtype] = layout;
  check_vector(buckets, device, at::kLong, "bucket offsets");
  check_vector(ptrs, device, at::kLong, "value pointers");
  TORCH_CHECK(tables > 0 && buckets.numel() == tables + 1 && ptrs.numel() == tables &&
              edim > 0 && width >= edim && capacity % Table::BucketType::VectorDim == 0,
              "invalid row or bucket dimensions");
  TORCH_CHECK(edims.has_value() == widths.has_value(), "expected both row dimensions");
  auto per_table = [&](const CacheOptionalTensor &tensor) -> const int64_t * {
    if (!tensor) return nullptr;
    check_vector(*tensor, device, at::kLong, "per-table metadata");
    TORCH_CHECK(tensor->numel() == tables, "invalid per-table metadata length");
    return tensor->data_ptr<int64_t>();
  };
  const auto table = eval_table(storage, capacity, words, per_table(global), device);
  if (rows) {
    check_vector(*rows, device, at::kLong, "slot-to-row map");
    TORCH_CHECK(rows->numel() == table.num_buckets_ * capacity, "invalid slot-to-row map length");
  }
  return {table, buckets.data_ptr<int64_t>(), rows ? rows->data_ptr<int64_t>() : nullptr,
          ptrs.data_ptr<int64_t>(), per_table(edims), per_table(widths), edim, width};
}

std::tuple<at::Tensor, CacheOptionalTensor, CacheOptionalTensor> lookup_embedding_rows(
    at::Tensor keys, const CacheOptionalTensor &tids, const EvalMap &primary_map,
    const std::optional<OverflowMap> &overflow_map, const std::optional<EvalMap> &backing_map,
    const CacheOptionalTensor &num_valid, std::optional<int64_t> host_num_valid, bool record_hits,
    const CacheOptionalTensor &defaults, const CacheOptionalTensor &table_ranges, bool group_host_rows) {
  TORCH_CHECK(keys.is_cuda() && (keys.scalar_type() == at::kLong || keys.scalar_type() == at::kUInt64),
              "expected 64-bit CUDA keys");
  const auto device = keys.device();
  const c10::cuda::CUDAGuard guard(device);
  check_vector(keys, device, keys.scalar_type(), "keys");
  const int64_t tables = std::get<1>(std::get<0>(primary_map)).numel() - 1;
  TORCH_CHECK(bool(tids) != bool(table_ranges), "supply either table ids or table ranges");
  const auto &table_rows = tids ? *tids : *table_ranges;
  if (tids) {
    check_vector(table_rows, device, at::kLong, "table ids");
  } else {
    TORCH_CHECK(table_rows.device() == device && table_rows.scalar_type() == at::kLong &&
                table_rows.dim() == 1, "expected a CUDA int64 vector of table ranges");
  }
  TORCH_CHECK(table_rows.numel() == (tids ? keys.numel() : tables + 1),
              "invalid table id or range length");
  const auto primary = eval_tier(primary_map, device, tables);
  const auto dtype = std::get<5>(std::get<1>(primary_map));
  EvalTier backing{};
  if (backing_map) {
    backing = eval_tier(*backing_map, device, tables);
    TORCH_CHECK(primary.emb_dim == backing.emb_dim && dtype == std::get<5>(std::get<1>(*backing_map)),
                "cache and backing embeddings must have the same shape and dtype");
  }
  Table overflow;
  const int64_t *ovf_offsets = nullptr;
  if (overflow_map) {
    const auto &[storage, cap, offsets] = *overflow_map;
    overflow = eval_table(storage, cap, primary.table.num_scores_, nullptr, device);
    check_vector(offsets, device, at::kLong, "overflow offsets");
    TORCH_CHECK(overflow.num_buckets_ == tables && offsets.numel() == tables,
                "expected one overflow bucket per table");
    ovf_offsets = offsets.data_ptr<int64_t>();
  }
  const int64_t n = counted_host_limit(host_num_valid, keys.numel());
  TORCH_CHECK(!group_host_rows || (table_ranges && defaults && !overflow_map && !record_hits &&
              !primary.emb_dims && (!backing_map || !backing.emb_dims) &&
              n < std::numeric_limits<int>::max()),
              "grouped host lookup requires uniform range-based rows and constant defaults");

  const auto *count = counted_num_valid_ptr(num_valid, device);
  auto output = at::empty({keys.numel(), primary.emb_dim}, keys.options().dtype(dtype));
  CacheOptionalTensor missing, hits;
  const uint8_t *default_ptr = nullptr;
  int64_t default_stride = 0;
  if (defaults) {
    TORCH_CHECK(defaults->device() == device && defaults->scalar_type() == dtype &&
                defaults->is_contiguous() && defaults->dim() == 2 &&
                (defaults->size(0) == 1 || defaults->size(0) == tables) &&
                defaults->size(1) == primary.emb_dim, "invalid eval default rows");
    default_ptr = static_cast<const uint8_t *>(defaults->data_ptr());
    default_stride = defaults->size(0) == 1 ? 0 : primary.emb_dim * output.element_size();
  }
  if (!defaults) {
    missing = at::empty_like(keys, keys.options().dtype(at::kBool));
  }
  auto *misses = missing ? missing->data_ptr<bool>() : nullptr;
  TORCH_CHECK(!record_hits || backing_map, "hit metrics require a cache");
  if (record_hits) hits = at::empty_like(keys, keys.options().dtype(at::kBool));
  if (n) {
    constexpr int threads = 256;
    const int blocks = (n + threads / kEvalLanes - 1) / (threads / kEvalLanes);
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto *input = reinterpret_cast<const uint64_t *>(keys.data_ptr());
    const auto *table_ids = table_rows.data_ptr<int64_t>();
    auto *out = static_cast<uint8_t *>(output.data_ptr());
    if (backing_map) {
      const auto launch = [&](auto segmented, auto fixed_capacity, auto packed) {
        constexpr bool from_ranges = decltype(segmented)::value;
        constexpr bool normal_cache = decltype(fixed_capacity)::value;
        lookup_cached_embedding_rows_kernel<from_ranges, normal_cache ? 1024 : 0,
                                            normal_cache ? 128 : 0, decltype(packed)::value>
            <<<blocks, threads, 0, stream>>>(
            primary, overflow, ovf_offsets, backing, input, table_ids, count, n,
            output.element_size(), out, misses, hits ? hits->data_ptr<bool>() : nullptr,
            default_ptr, default_stride, tables, table_rows.stride(0));
      };
      // Both fixed-width probes issue 16-byte loads from raw digest storage.
      // An eight-byte-offset view uses the four-byte cooperative probe.
      const auto addresses = reinterpret_cast<uintptr_t>(primary.table.storage_) |
                             reinterpret_cast<uintptr_t>(backing.table.storage_);
      const bool packed_digests = (addresses & 15) == 0;
      const bool full_vectors = primary.table.bucket_capacity_ % Table::BucketType::BufferDim == 0 &&
                                backing.table.bucket_capacity_ % Table::BucketType::BufferDim == 0;
      if (group_host_rows && primary.emb_dim * output.element_size() == 512 && packed_digests && full_vectors) {
        // Size the leader map for a low collision rate, capping it at 64 MiB.
        // A collision falls back to looking up the requested backing row.
        int slots = 1;
        while (slots < 4 * n && slots < (1 << 24)) slots <<= 1;
        auto leaders = at::zeros({slots}, keys.options().dtype(at::kInt));
        auto duplicates = at::empty({n}, leaders.options());
        auto sources = at::empty({n}, keys.options().dtype(at::kLong));
        auto ordinals = at::empty({n}, leaders.options());
        auto sorted = at::empty_like(sources);
        auto destinations = at::empty_like(ordinals);
        lookup_hybrid_claims<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            primary, backing, input, table_ids, count, n, output.element_size(), out, default_ptr,
            default_stride, tables, table_rows.stride(0), leaders.data_ptr<int>(), slots - 1,
            duplicates.data_ptr<int>(), sources.data_ptr<int64_t>(), ordinals.data_ptr<int>());
        DEMB_CUDA_KERNEL_LAUNCH_CHECK();
        size_t size = 0;
        auto sort = [&](void *temp) { return cub::DeviceRadixSort::SortPairsDescending(
            temp, size, reinterpret_cast<uint64_t *>(sources.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t *>(sorted.data_ptr<int64_t>()), ordinals.data_ptr<int>(),
            destinations.data_ptr<int>(), int(n), kMappedRegionBegin, kMappedRegionEnd, stream); };
        C10_CUDA_CHECK(sort(nullptr));
        auto tmp = at::empty({int64_t(size)}, keys.options().dtype(at::kByte));
        C10_CUDA_CHECK(sort(tmp.data_ptr()));
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        read_mapped_rows<true, true><<<sms, 128, 0, stream>>>(sorted.data_ptr<int64_t>(),
            destinations.data_ptr<int>(), static_cast<const int64_t *>(nullptr), out, 512, int(n));
        DEMB_CUDA_KERNEL_LAUNCH_CHECK();
        copy_hybrid_duplicates<<<blocks, threads, 0, stream>>>(duplicates.data_ptr<int>(), count,
            table_ids + tables * table_rows.stride(0), n, out);
      } else if (table_ranges && ovf_offsets && primary.table.bucket_capacity_ == 1024 &&
          backing.table.bucket_capacity_ == 128 && overflow.bucket_capacity_ == 3072) {
        // A contiguous byte view can be eight-byte aligned. It still has the
        // same bucket widths, but requires the four-byte digest loads.
        if (packed_digests)
          launch(std::true_type{}, std::true_type{}, std::true_type{});
        else
          launch(std::true_type{}, std::true_type{}, std::false_type{});
      } else if (table_ranges) {
        launch(std::true_type{}, std::false_type{}, std::false_type{});
      } else {
        launch(std::false_type{}, std::false_type{}, std::false_type{});
      }
    } else {
      TORCH_CHECK(!overflow_map, "direct HBM lookup expects a single map");
      TORCH_CHECK(primary.table.bucket_capacity_ % Table::BucketType::BufferDim == 0,
                  "direct HBM lookup requires a bucket with complete 16-byte digest vectors");
      const bool packed = (reinterpret_cast<uintptr_t>(primary.table.storage_) & 15) == 0;
      const auto launch = [&](auto segmented) {
        constexpr bool from_ranges = decltype(segmented)::value;
        if (packed) {
          lookup_hbm_embedding_rows_kernel<from_ranges><<<(n + threads - 1) / threads, threads, 0, stream>>>(
              primary, input, table_ids, count, n, output.element_size(), out, misses,
              default_ptr, default_stride, tables, table_rows.stride(0));
        } else {
          // Both scalar storage probes read 16 digest bytes at a time. The
          // cooperative probe reads aligned four-byte words from offset views.
          lookup_cached_embedding_rows_kernel<from_ranges, 0, 0, false, true><<<blocks, threads, 0, stream>>>(
              primary, {}, nullptr, {}, input, table_ids, count, n, output.element_size(), out,
              misses, nullptr, default_ptr, default_stride, tables, table_rows.stride(0));
        }
      };
      if (group_host_rows && packed) {
        auto addresses = at::empty({n}, keys.options().dtype(at::kLong));
        auto ordinals = at::empty({n}, keys.options().dtype(at::kInt));
        lookup_hbm_embedding_rows_kernel<true, true><<<(n + threads - 1) / threads, threads, 0, stream>>>(
            primary, input, table_ids, count, n, output.element_size(), nullptr, nullptr,
            default_ptr, default_stride, tables, table_rows.stride(0), addresses.data_ptr<int64_t>(),
            ordinals.data_ptr<int>());
        DEMB_CUDA_KERNEL_LAUNCH_CHECK();
        copy_grouped_eval_rows(addresses, ordinals, n, primary.emb_dim * output.element_size(), out, stream);
      } else if (table_ranges) launch(std::true_type{});
      else launch(std::false_type{});
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {output, defaults ? std::nullopt : missing, hits};
}
} // namespace
} // namespace dyn_emb

void bind_cache_eval(py::module &m) {
  m.def("_borrow_host_adam_rows", &dyn_emb::borrow_host_adam_rows);
  m.def("_apply_host_adam_rows", &dyn_emb::apply_host_adam_rows);
  m.def("gather_mapped_training_rows", &dyn_emb::gather_mapped_training_rows,
        py::arg("table_ptrs"), py::arg("rows"), py::arg("table_ids"), py::arg("output"),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none(),
        py::arg("scatter") = py::none());
  m.def("store_mapped_training_rows", &dyn_emb::store_mapped_training_rows,
        py::arg("table_ptrs"), py::arg("rows"), py::arg("table_ids"), py::arg("values"),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none(),
        py::arg("input_rows") = py::none());
  m.def("lookup_embedding_rows", &dyn_emb::lookup_embedding_rows, py::arg("keys"),
        py::arg("table_ids"), py::arg("primary_map"), py::arg("overflow"),
        py::arg("backing_map"), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none(), py::arg("record_cache_hits") = false,
        py::arg("defaults") = py::none(), py::arg("table_ranges") = py::none(),
        py::arg("group_host_rows") = false);
}
