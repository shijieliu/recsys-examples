// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include "cache_batch.cuh"
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <cub/device/device_radix_sort.cuh>
#include "cache_row_copy.cuh"
#include "cache_deterministic.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>

namespace dyn_emb {
namespace {

using at::Tensor;
using Opt = CacheOptionalTensor;
using MutationLayout =
    std::tuple<Tensor, Tensor, int64_t, Tensor, Opt, Opt, int64_t>;
using CacheCandidates = std::tuple<Tensor, Tensor, Opt, Tensor, Tensor>;
using BackingCandidates = std::tuple<Tensor, Tensor, Tensor, Tensor>;
// Keys, table IDs, optional padded values, live count and optional value rows.
using SpillBatch = std::tuple<Tensor, Tensor, Opt, Tensor, Opt>;
using ExchangeResult =
    std::tuple<int64_t, int64_t, int64_t, std::vector<SpillBatch>, Opt>;

struct CachePlacementError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Both tiers use the same hash insertion primitives. Only cache slots have
// an overflow region and pins. Backing slots can own separate value rows.
struct MutableMap {
  Tensor storage, offsets, sizes;
  int64_t bucket_capacity, num_scores, score_fn;
  Opt global_caps, pins, overflow, overflow_sizes, overflow_offsets;
  int64_t overflow_capacity = 0;

  Tensor lookup(Tensor keys, Tensor tids, Opt count = {}) const {
    return std::get<2>(table_lookup(
        storage, offsets, bucket_capacity, keys, tids, {}, ScorePolicyType::Const,
        overflow, overflow_capacity, overflow_offsets, num_scores, global_caps, count));
  }

  EvictionResult insert(Tensor keys, Tensor tids, Tensor count,
                        CacheScoreArg score_arg, bool spill, bool retain,
                        bool deterministic, Opt status = {},
                        std::optional<int64_t> host_n = {}) const {
    const auto &[scores, policy] = score_arg;
    Opt overflow_pins;
    if (overflow) {
      const auto ovf_slots = overflow_capacity * (offsets.numel() - 1);
      overflow_pins = pins->narrow(0, pins->numel() - ovf_slots, ovf_slots);
    }
    auto insert_batch = [&](Tensor k, Tensor t, Opt s, Opt n, Opt report,
                            std::optional<int64_t> host_limit) -> EvictionResult {
      if (overflow || spill) {
        return table_insert_and_evict(
            storage, offsets, bucket_capacity, sizes, k, t, s, policy, pins, {}, {},
            overflow, overflow_capacity, overflow_sizes, overflow_pins, overflow_offsets,
            num_scores, score_fn, {}, global_caps, n, report, host_limit);
      }
      if (retain) {
        auto [slots, evicted, ev_keys, ev_tids] = table_insert_collect_evicted(
            storage, offsets, bucket_capacity, sizes, k, t, s, policy, pins, {}, {},
            num_scores, score_fn, global_caps, n, host_limit);
        return {slots, evicted, ev_keys, Tensor(), Tensor(), ev_tids};
      }
      auto slots = table_insert(storage, offsets, bucket_capacity, sizes, k, t, s,
                                policy, pins, {}, {}, num_scores, score_fn,
                                global_caps, n, host_limit);
      return {slots, Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    };
    if (!deterministic)
      return insert_batch(keys, tids, scores, count, status, host_n);
    auto adjust_wave_pins = [&](Tensor slots, Tensor table_ids, int32_t delta, Opt n) {
      if (!overflow) return;
      const auto tables = offsets.numel() - 1;
      table_update_counter_with_layout(*pins, slots, delta, offsets, bucket_capacity,
                                      pins->numel() - tables * overflow_capacity, tables,
                                      table_ids, overflow_offsets, overflow_capacity, n);
    };
    auto result = deterministic_cache_insert(
        keys, tids, scores, count, overflow.has_value() || spill || retain,
        [&](Tensor k, Tensor t, Opt s) {
          auto wave = insert_batch(k, t, s, {}, {}, {});
          // The normal placement keeps the whole batch locked. Pin each
          // completed wave so later waves cannot evict this batch's own keys.
          adjust_wave_pins(std::get<0>(wave), t, 1, {});
          return wave;
        },
        [&](Tensor k, Tensor t) { return lookup(k, t); },
        [&](Tensor k, Tensor t) {
          auto b = bucketize_keys(k, t, offsets, sizes.numel(), bucket_capacity, global_caps);
          return std::make_tuple(b[0], b[1], b[2]);
        }, status);
    adjust_wave_pins(std::get<0>(result), tids, -1, count);
    return result;
  }
};

struct ValuePointers {
  const int64_t *ptrs, *emb_dims, *value_dims;
  int64_t max_emb;
};

ValuePointers value_pointers(const CacheValueLayout &layout) {
  const auto &[ptrs, edims, vdims, max_emb, max_value, dtype] = layout;
  return {ptrs.data_ptr<int64_t>(), edims ? edims->data_ptr<int64_t>() : nullptr,
          vdims ? vdims->data_ptr<int64_t>() : nullptr, max_emb};
}

struct SlotLayout {
  const int64_t *bucket_offsets;
  int64_t bucket_capacity;
  int64_t *rows, *row_counters;
  const int64_t *row_limits;
  int32_t *pins;
  const int64_t *overflow_offsets;
  int64_t overflow_capacity, total_main_slots;
};

__device__ int64_t resolve_row(SlotLayout map, int64_t tid, int64_t slot, bool allocate) {
  if (!map.rows || slot < 0)
    return slot;
  CUDA_KERNEL_ASSERT(slot < (map.bucket_offsets[tid + 1] - map.bucket_offsets[tid]) *
                                map.bucket_capacity);
  const int64_t flat = map.bucket_offsets[tid] * map.bucket_capacity + slot;
  int64_t row = map.rows[flat];
  if (row < 0) {
    CUDA_KERNEL_ASSERT(allocate);
    if (allocate) {
      row = static_cast<int64_t>(::atomicAdd(
          reinterpret_cast<unsigned long long *>(map.row_counters + tid), 1ULL));
      CUDA_KERNEL_ASSERT(row < map.row_limits[tid]);
      map.rows[flat] = row;
    }
  }
  return row;
}

constexpr int kThreads = 128;

__device__ __forceinline__ void publish_cache_slot(
    SlotLayout map, int64_t tid, int64_t slot, int64_t output_row,
    int64_t *unique_slots, int64_t output_size) {
  const int64_t overflow = map.overflow_offsets[tid];
  const int64_t flat = slot < overflow ? map.bucket_offsets[tid] * map.bucket_capacity + slot
                                      : map.total_main_slots + tid * map.overflow_capacity + slot - overflow;
  CUDA_KERNEL_ASSERT(output_row >= 0 && output_row < output_size);
  ::atomicAdd(map.pins + flat, 1);
  unique_slots[output_row] = slot;
}

// Assign each tile's destination pointers with contiguous metadata loads, then
// let all four warps issue independent reads from the staged value matrix.
// Keeping the row list in shared memory avoids an extra launch or global list.
template <int RowVectors>
__global__ void install_rows_tiled(ValuePointers table, SlotLayout map, const int64_t *slots,
                                   const int64_t *tids, const uint4 *staged,
                                   const int64_t *outputs, int64_t *unique_slots,
                                   int64_t output_size, int64_t count) {
  constexpr int tile_rows = cache_rows_per_tile<RowVectors>;
  constexpr int vectors_per_tile = tile_rows * RowVectors;
  static_assert(vectors_per_tile % kThreads == 0);
  constexpr int iterations = vectors_per_tile / kThreads;
  __shared__ uintptr_t dst[tile_rows];
  const int t = threadIdx.x;
  const int64_t begin = int64_t(blockIdx.x) * tile_rows;
  int64_t tid = 0, slot = -1;
  if (t < tile_rows) {
    const auto i = begin + t;
    if (i < count) {
      tid = tids[i];
      slot = slots[i];
    }
    dst[t] = slot < 0 ? 0 : uintptr_t(table.ptrs[tid]) + slot * RowVectors * sizeof(uint4);
  }
  // The staged input is contiguous. Fetch it while the threads assigned
  // to metadata resolve each destination, then reuse it after the barrier.
  uint4 payload[iterations];
#pragma unroll
  for (int j = 0; j < iterations; ++j) {
    const int item = j * kThreads + t;
    if (begin + item / RowVectors < count) payload[j] = staged[begin * RowVectors + item];
  }
  __syncthreads();
  if (t < tile_rows && slot >= 0 && unique_slots)
    publish_cache_slot(map, tid, slot, outputs[begin + t], unique_slots, output_size);
#pragma unroll
  for (int j = 0; j < iterations; ++j) {
    const uintptr_t to = dst[(j * kThreads + t) / RowVectors];
    if (!to) continue;
    const auto column = (j * kThreads + t) % RowVectors;
    if (to % alignof(uint4) == 0) {
      reinterpret_cast<uint4 *>(to)[column] = payload[j];
    } else {
      // The native binding also accepts raw pointers into sliced tensors.
      memcpy(reinterpret_cast<char *>(to) + column * sizeof(uint4), &payload[j], sizeof(uint4));
    }
  }
}


// A lane group copies the table's actual row width. Its leader assigns the
// backing slot's value row or publishes and pins a new cache slot.
template <typename Word, bool Cache>
__global__ void install_rows(ValuePointers table, SlotLayout map, const int64_t *slots,
                             const int64_t *tids, const Word *staged, int64_t stride,
                             const int64_t *input_rows, int64_t staged_rows,
                             const int64_t *out_rows, int64_t *unique_slots,
                             int64_t output_size, int64_t bound, const int64_t *count,
                             int lane_shift) {
  const int lanes = 1 << lane_shift;
  const int lane = threadIdx.x & (lanes - 1);
  const int64_t n = counted_limit(count, bound);
  const int groups_per_block = kThreads >> lane_shift;
  for (int64_t i = int64_t(blockIdx.x) * groups_per_block + (threadIdx.x >> lane_shift);
       i < n; i += int64_t(gridDim.x) * groups_per_block) {
    int64_t slot = slots[i];
    if (slot < 0) continue;
    const int64_t tid = tids[i], src = input_rows ? input_rows[i] : i;
    CUDA_KERNEL_ASSERT(src >= 0 && src < staged_rows);
    // Cache slots directly address their value rows. Backing insertions may
    // allocate a row, in which case the group needs its leader's result.
    int64_t row = slot;
    if constexpr (!Cache) {
      if (lane == 0)
        row = resolve_row(map, tid, slot, true);
      const unsigned mask = (~0u >> (32 - lanes)) << ((threadIdx.x & 31) - lane);
      row = __shfl_sync(mask, static_cast<long long>(row), 0, lanes);
    }
    const int64_t width = table.value_dims ? table.value_dims[tid] : stride;
    const int64_t emb = table.emb_dims ? table.emb_dims[tid] : table.max_emb;
    auto *dst = reinterpret_cast<Word *>(table.ptrs[tid]) + row * width;
    copy_cache_row(staged + src * stride, dst, width, emb, table.max_emb, emb,
                   lane, lanes);
    if constexpr (Cache) {
      if (lane == 0 && unique_slots)
        publish_cache_slot(map, tid, slot, out_rows[i], unique_slots, output_size);
    }
  }
}

// A backing victim (or rejected incoming key) leaves the two native tiers.
template <typename Word>
__global__ void copy_victims_to_spill(ValuePointers from, SlotLayout map,
                                      const int64_t *slots, const int64_t *tids,
                                      const int64_t *input_rows, const Word *staged,
                                      Word *spill, int64_t stride, int64_t bound,
                                      const int64_t *count, int lane_shift) {
  const int lanes = 1 << lane_shift, lane = threadIdx.x & (lanes - 1);
  const int groups = kThreads >> lane_shift;
  const int64_t n = counted_limit(count, bound);
  for (int64_t i = int64_t(blockIdx.x) * groups + (threadIdx.x >> lane_shift);
       i < n; i += int64_t(gridDim.x) * groups) {
    const int64_t tid = tids[i], slot = slots[i];
    const int64_t width = from.value_dims ? from.value_dims[tid] : stride;
    const int64_t emb = from.emb_dims ? from.emb_dims[tid] : from.max_emb;
    const Word *src = slot >= 0
        ? reinterpret_cast<const Word *>(from.ptrs[tid]) + resolve_row(map, tid, slot, false) * width
        : staged + input_rows[-slot - 1] * stride;
    copy_cache_row(src, spill + i * stride, width, emb, slot < 0 ? from.max_emb : emb,
                   from.max_emb, lane, lanes);
  }
}

// The backing probe already resolved both ends of each dirty cache row.
template <typename Word>
__global__ void copy_victims(ValuePointers from, const int64_t *sources,
                             const int64_t *targets, const int64_t *layout_tags,
                             Word *spill, int64_t stride, int64_t n, int lane_shift) {
  const int lanes = 1 << lane_shift, lane = threadIdx.x & (lanes - 1);
  const int groups = kThreads >> lane_shift;
  for (int64_t i = int64_t(blockIdx.x) * groups + (threadIdx.x >> lane_shift);
       i < n; i += int64_t(gridDim.x) * groups) {
    const auto *src = reinterpret_cast<const Word *>(sources[i]);
    auto *dst = reinterpret_cast<Word *>(targets[i]);
    if (!dst && !spill) continue;
    const int64_t tag = layout_tags ? layout_tags[i] : 0;
    auto *out = dst ? dst : spill + i * stride;
    if (!tag) {
      copy_cache_region(src, out, stride, lane, lanes);
    } else {
      const int64_t width = from.value_dims[tag - 1], emb = from.emb_dims[tag - 1];
      copy_cache_row(src, out, width, emb, emb, dst ? emb : from.max_emb, lane, lanes);
    }
  }
}

__global__ void copy_victims_dense_256(const int64_t *sources, const int64_t *targets,
                                      int64_t n) {
  const int lane = threadIdx.x & 15;
  constexpr int groups = kThreads / 16;
  const int64_t first = int64_t(blockIdx.x) * groups * 4 + threadIdx.x / 16;
  CacheTransfer transfers[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int64_t i = first + j * groups;
    transfers[j].src = i < n ? reinterpret_cast<const uint4 *>(sources[i]) : nullptr;
    transfers[j].dst = i < n ? reinterpret_cast<uint4 *>(targets[i]) : nullptr;
  }
  copy_cache_transfers(transfers, lane);
}

// Adjacent CTAs pull a tile of incoming rows and push a tile of dirty rows.
// Every warp issues whole 128-byte segments in each direction.
template <int RowVectors>
__global__ void exchange_backing_rows(const int64_t *incoming, uint4 *staged,
                                      int64_t n, const int64_t *dirty_sources,
                                      const int64_t *dirty_targets, int64_t victims,
                                      const int64_t *new_count) {
  if (new_count && *new_count) return;  // prepare already staged a mixed batch
  constexpr int tile_rows = cache_rows_per_tile<RowVectors>;
  constexpr int iterations = tile_rows * RowVectors / kThreads;
  static_assert(tile_rows * RowVectors % kThreads == 0);
  const bool writeback = dirty_sources && (blockIdx.x & 1);
  const int64_t tile = dirty_sources ? blockIdx.x / 2 : blockIdx.x;
  const int64_t first = tile * tile_rows;
  const int64_t limit = writeback ? victims : n;
  if (first >= limit) return;

  uint4 data[iterations];
  uint4 *targets[iterations];
#pragma unroll
  for (int j = 0; j < iterations; ++j) {
    const int vec = j * kThreads + threadIdx.x;
    const int64_t row = first + vec / RowVectors;
    targets[j] = nullptr;
    if (row >= limit) continue;
    const int column = vec % RowVectors;
    const auto *src = reinterpret_cast<const uint4 *>(
        writeback ? dirty_sources[row] : incoming[row]);
    auto *dst = writeback ? reinterpret_cast<uint4 *>(dirty_targets[row])
                          : staged + row * RowVectors;
    if (!src || !dst) continue;
    if ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) {
      memcpy(reinterpret_cast<char *>(dst) + column * sizeof(uint4),
             reinterpret_cast<const char *>(src) + column * sizeof(uint4), sizeof(uint4));
      continue;
    }
    targets[j] = dst + column;
    auto &v = data[j];
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" :
                 "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + column));
  }
#pragma unroll
  for (int j = 0; j < iterations; ++j) {
    if (targets[j]) *targets[j] = data[j];
  }
}

void transfer_backing_rows(const Tensor &incoming, Tensor &values, int64_t n,
                           const int64_t *dirty_sources, const int64_t *dirty_targets,
                           int64_t victims, const int64_t *new_count, cudaStream_t stream) {
  const auto launch = [&](auto row_vectors) {
    constexpr int width = decltype(row_vectors)::value;
    constexpr int tile_rows = cache_rows_per_tile<width>;
    const int64_t tiles = (std::max(n, victims) + tile_rows - 1) / tile_rows;
    exchange_backing_rows<width><<<dirty_sources ? 2 * tiles : tiles, kThreads, 0, stream>>>(
        incoming.data_ptr<int64_t>(), static_cast<uint4 *>(values.data_ptr()), n,
        dirty_sources, dirty_targets, victims, new_count);
  };
  if (values.size(1) * values.element_size() == 512)
    launch(std::integral_constant<int, 32>{});
  else
    launch(std::integral_constant<int, 96>{});
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// Sort transient address pairs; slot publication and retained keys still use
// the reservation's original row order.
std::pair<Tensor, Tensor> group_host_addresses(const Tensor &addresses, const Tensor &partners,
                                              cudaStream_t stream) {
  auto out_addresses = at::empty_like(addresses);
  auto out_partners = at::empty_like(partners);
  // Keep nearby mapped backing pages together. Skipping the page offset lets
  // CUB avoid spending radix passes ordering separate rows of the same page.
  constexpr int first_bit = 21, last_bit = 49;
  size_t bytes = 0;
  auto sort = [&](void *storage) {
    return cub::DeviceRadixSort::SortPairs(
        storage, bytes, addresses.data_ptr<int64_t>(), out_addresses.data_ptr<int64_t>(),
        partners.data_ptr<int64_t>(), out_partners.data_ptr<int64_t>(), addresses.numel(),
        first_bit, last_bit, stream);
  };
  C10_CUDA_CHECK(sort(nullptr));
  auto tmp = at::empty({static_cast<int64_t>(bytes)}, addresses.options().dtype(at::kByte));
  C10_CUDA_CHECK(sort(tmp.data_ptr()));
  return {out_addresses, out_partners};
}

// Order reads and writes by their shared 512 KiB host region, then by
// direction. The unsorted low bits retain the original row index, so we
// can find the full addresses and the staging row after one radix sort.
constexpr int kOrdinalBits = 33;
constexpr uint64_t kOrdinalMask = (uint64_t{1} << kOrdinalBits) - 1;
constexpr uint64_t kRegionMask = (uint64_t{1} << 30) - 1;

__global__ void encode_exchange_order(
    const int64_t *incoming, int64_t n, const int64_t *dirty, int64_t victims,
    uint64_t *order) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n + victims) return;
  const bool write = i >= n;
  const int64_t index = write ? i - n : i;
  const uint64_t address = write ? dirty[index] : incoming[index];
  const uint64_t region = (address >> 19) & kRegionMask;
  order[i] = (((region << 1) | write) << kOrdinalBits) | uint64_t(index);
}

Tensor group_exchange_rows(const Tensor &incoming, int64_t n, const Tensor &targets,
                           cudaStream_t stream) {
  const int64_t total = n + targets.numel();
  auto keys = at::empty({total}, incoming.options());
  auto sorted = at::empty_like(keys);
  auto *in = reinterpret_cast<uint64_t *>(keys.data_ptr<int64_t>());
  auto *out = reinterpret_cast<uint64_t *>(sorted.data_ptr<int64_t>());
  encode_exchange_order<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      incoming.data_ptr<int64_t>(), n, targets.data_ptr<int64_t>(), targets.numel(), in);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  size_t bytes = 0;
  auto sort = [&](void *storage) {
    return cub::DeviceRadixSort::SortKeys(storage, bytes, in, out, total, kOrdinalBits, 64, stream);
  };
  C10_CUDA_CHECK(sort(nullptr));
  auto tmp = at::empty({static_cast<int64_t>(bytes)}, incoming.options().dtype(at::kByte));
  C10_CUDA_CHECK(sort(tmp.data_ptr()));
  return sorted;
}

// Original occurrence -> unique row, live input count, table IDs, and the
// original cache-miss mask. The result owns its storage independently of cache.
using Sequence = std::optional<std::tuple<Tensor, Tensor, Tensor, Tensor>>;
struct CacheSequence {
  const int64_t *reverse, *count, *slots, *tids, *ptrs;
  const bool *misses;
  float *out;
  int64_t capacity, unique_capacity, num_tables;
};

template <bool Misses, int RowVectors>
__device__ void copy_sequence_rows(CacheSequence s, int block, int blocks) {
  constexpr int lanes = 8;
  const int groups = blockDim.x / lanes;
  const auto live = counted_limit(s.count, s.capacity);
  for (int64_t i = int64_t(block) * groups + threadIdx.x / lanes;
       i < live; i += int64_t(blocks) * groups) {
    const int64_t entry = s.reverse[i];
    CUDA_KERNEL_ASSERT(entry >= 0 && entry < s.unique_capacity);
    if (s.misses[entry] != Misses) continue;
    const int64_t tid = s.tids[entry], row = s.slots[entry];
    if (row < 0) continue;
    CUDA_KERNEL_ASSERT(tid >= 0 && tid < s.num_tables);
    constexpr int bytes = 128 * sizeof(float);
    const auto *src = reinterpret_cast<const uint8_t *>(s.ptrs[tid]) + row * (RowVectors * sizeof(uint4));
    auto *dst = reinterpret_cast<uint8_t *>(s.out) + i * bytes;
    copy_cache_region(src, dst, bytes, threadIdx.x % lanes, lanes);
  }
}

template <int RowVectors>
__global__ void finish_cache_sequence(CacheSequence sequence) {
  copy_sequence_rows<true, RowVectors>(sequence, blockIdx.x, gridDim.x);
}

// A warp issues the loads for four rows before consuming any of their data.
template <int RowVectors>
__device__ __forceinline__ void copy_exchange_rows(const uint4 *(&src)[4], uint4 *(&dst)[4], int lane) {
  constexpr int rows_per_warp = 4, stripes = RowVectors / 32;
  uint4 payload[rows_per_warp][stripes];
#pragma unroll
  for (int j = 0; j < rows_per_warp; ++j) {
    if (!src[j] || !dst[j]) continue;
    if ((reinterpret_cast<uintptr_t>(src[j]) | reinterpret_cast<uintptr_t>(dst[j])) & 15) {
#pragma unroll
      for (int v = 0; v < stripes; ++v) {
        const int offset = (v * 32 + lane) * sizeof(uint4);
        memcpy(reinterpret_cast<char *>(dst[j]) + offset,
               reinterpret_cast<const char *>(src[j]) + offset, sizeof(uint4));
      }
      dst[j] = nullptr;
    } else {
#pragma unroll
      for (int v = 0; v < stripes; ++v) {
        payload[j][v] = src[j][v * 32 + lane];
      }
    }
  }
#pragma unroll
  for (int j = 0; j < rows_per_warp; ++j) {
    if (!src[j] || !dst[j]) continue;
#pragma unroll
    for (int v = 0; v < stripes; ++v)
      dst[j][v * 32 + lane] = payload[j][v];
  }
}

// Retain the region-first sort. Within each contiguous window, readers and
// writers each get a stable list of ordinals and independent warps so a
// delayed mapped load cannot stall the warp issuing ready dirty writes.
template <int RowVectors, bool MomentsOnly = false, int Window = kThreads>
__device__ __forceinline__ void exchange_window_rows(const int64_t *incoming, const int64_t *order, uint4 *staged,
                                     int64_t n, const int64_t *dirty_sources,
                                     const int64_t *dirty_targets, int64_t victims, int exchange_blocks) {
  constexpr int warps = Window / 32, rows_per_warp = 4;
  __shared__ uint64_t ordinals[Window];
  __shared__ int reader_counts[warps];
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int64_t size = n + victims;
  for (int64_t start = int64_t(blockIdx.x) * Window; start < size;
       start += int64_t(exchange_blocks) * Window) {
    const int count = static_cast<int>(size - start < Window ? size - start : Window);
    const uint64_t encoded = threadIdx.x < count ? uint64_t(order[start + threadIdx.x]) : 0;
    const bool read = threadIdx.x < count && !((encoded >> kOrdinalBits) & 1);
    const unsigned peers = __ballot_sync(0xffffffffu, read);
    if (!lane) reader_counts[warp] = __popc(peers);
    __syncthreads();
    int preceding = __popc(peers & ((1u << lane) - 1)), readers = 0;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      const int k = reader_counts[w];
      if (w < warp) preceding += k;
      readers += k;
    }
    if (threadIdx.x < count) {
      const int destination = read ? preceding : readers + threadIdx.x - preceding;
      ordinals[destination] = encoded & kOrdinalMask;
    }
    __syncthreads();
    int reader_warps = readers ? warps : 0;
    if (readers && readers != count)
      reader_warps = min(warps - 1, max(1, (readers * warps + count / 2) / count));
    const bool pull = warp < reader_warps;
    const int active = pull ? reader_warps : warps - reader_warps;
    const int end = pull ? readers : count;
    const int begin = pull ? warp : readers + warp - reader_warps;
    for (int pos = begin; pos < end; pos += active * rows_per_warp) {
      const uint4 *src[rows_per_warp];
      uint4 *dst[rows_per_warp];
#pragma unroll
      for (int j = 0; j < rows_per_warp; ++j) {
        const int i = pos + j * active;
        src[j] = nullptr;
        dst[j] = nullptr;
        if (i < end) {
          const int64_t ix = ordinals[i];
          src[j] = reinterpret_cast<const uint4 *>(pull ? incoming[ix] : dirty_sources[ix]);
          dst[j] = pull ? staged + ix * RowVectors : reinterpret_cast<uint4 *>(dirty_targets[ix]);
          if constexpr (MomentsOnly) {
            if (pull && src[j]) {
              src[j] += 32;
              dst[j] += 32;
            }
          }
        }
      }
      if constexpr (MomentsOnly) {
        if (pull) copy_exchange_rows<64>(src, dst, lane);
        else copy_exchange_rows<96>(src, dst, lane);
      } else {
        copy_exchange_rows<RowVectors>(src, dst, lane);
      }
    }
    __syncthreads();
  }
}

// Nearby reads and dirty writes travel in the same worklist. A warp holds
// four rows in flight and each lane copies one vector per 512-byte stripe.
template <int RowVectors, bool GatherHits, bool SplitDirections, int Window = kThreads>
__global__ void exchange_ordered_rows(
    const int64_t *incoming, const int64_t *order, uint4 *staged, int64_t n,
    const int64_t *dirty_sources, const int64_t *dirty_targets, int64_t victims,
    int exchange_blocks, CacheSequence sequence = {}) {
  if constexpr (GatherHits) {
    if (blockIdx.x >= exchange_blocks) {
      copy_sequence_rows<false, RowVectors>(sequence, blockIdx.x - exchange_blocks, gridDim.x - exchange_blocks);
      return;
    }
  }
  if constexpr (SplitDirections) {
    exchange_window_rows<RowVectors, false, Window>(incoming, order, staged, n, dirty_sources,
                                     dirty_targets, victims, exchange_blocks);
    return;
  }
  constexpr int rows_per_warp = 4, warps = kThreads / 32;
  constexpr int rows_per_tile = rows_per_warp * warps;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t limit = n + victims;
  for (int64_t base = int64_t(blockIdx.x) * rows_per_tile; base < limit;
       base += int64_t(exchange_blocks) * rows_per_tile) {
    const uint4 *src[rows_per_warp];
    uint4 *dst[rows_per_warp];
#pragma unroll
    for (int j = 0; j < rows_per_warp; ++j) {
      const int64_t i = base + j * warps + warp;
      src[j] = nullptr;
      dst[j] = nullptr;
      if (i < limit) {
        const uint64_t key = uint64_t(order[i]);
        const bool push = (key >> kOrdinalBits) & 1;
        const int64_t index = key & kOrdinalMask;
        src[j] = reinterpret_cast<const uint4 *>(push ? dirty_sources[index] : incoming[index]);
        dst[j] = push ? reinterpret_cast<uint4 *>(dirty_targets[index]) : staged + index * RowVectors;
      }
    }
    copy_exchange_rows<RowVectors>(src, dst, lane);
  }
}

// At this point the hash map has reserved each destination, but its old value
// must remain available for dirty writeback. Publish the new slot and its pin
// independently of copying the physical row.
__global__ void publish_adam_slots(SlotLayout map, const int64_t *slots,
    const int64_t *tids, const int64_t *outputs, int64_t n, int64_t *unique_slots,
    int64_t unique_capacity, int64_t *miss_positions) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t slot = slots[i], entry = outputs[i];
  CUDA_KERNEL_ASSERT(slot >= 0 && entry >= 0 && entry < unique_capacity);
  miss_positions[entry] = i;
  publish_cache_slot(map, tids[i], slot, entry, unique_slots, unique_capacity);
}

// Read each nonresident weight exactly once. Independent blocks gather
// resident occurrences while the mapped reads wait on the host link.
__global__ void stage_adam_weights(const int64_t *incoming, const int64_t *order,
    int64_t work, uint4 *staged, int exchange_blocks, CacheSequence sequence) {
  if (blockIdx.x >= exchange_blocks) {
    copy_sequence_rows<false, 96>(sequence, blockIdx.x - exchange_blocks,
                                  gridDim.x - exchange_blocks);
    return;
  }
  constexpr int warps = kThreads / 32, rows_per_warp = 4;
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  for (int64_t start = int64_t(blockIdx.x) * warps * rows_per_warp + warp;
       start < work; start += int64_t(exchange_blocks) * warps * rows_per_warp) {
    CacheTransfer transfers[rows_per_warp]{};
#pragma unroll
    for (int j = 0; j < rows_per_warp; ++j) {
      const int64_t i = start + j * warps;
      if (i >= work) continue;
      const uint64_t encoded = order[i];
      if ((encoded >> kOrdinalBits) & 1) continue;
      const int64_t row = encoded & kOrdinalMask;
      transfers[j].src = reinterpret_cast<const uint4 *>(incoming[row]);
      transfers[j].dst = staged + row * 96;
    }
    copy_cache_transfers<32>(transfers, lane);
  }
}

template <int RowVectors>
__global__ void gather_staged_weights(CacheSequence seq, const int64_t *positions,
                                          const uint4 *staged) {
  constexpr int lanes = 8;
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / lanes;
  if (i >= counted_limit(seq.count, seq.capacity)) return;
  const auto entry = seq.reverse[i];
  CUDA_KERNEL_ASSERT(entry >= 0 && entry < seq.unique_capacity);
  if (!seq.misses[entry]) return;
  const uint4 *src = staged + positions[entry] * RowVectors;
  uint4 *dst = reinterpret_cast<uint4 *>(seq.out) + i * 32;
#pragma unroll
  for (int j = threadIdx.x % lanes; j < 32; j += lanes) dst[j] = src[j];
}

__global__ void exchange_adam_moments(const int64_t *incoming, const int64_t *order,
    uint4 *staged, int64_t n, const int64_t *sources, const int64_t *targets, int64_t victims) {
  exchange_window_rows<96, true>(incoming, order, staged, n, sources, targets,
                                 victims, gridDim.x);
}

// The cache owner materializes before exposing either tier to another caller.
// The descriptor owns each worklist and saved weight. The parent owns the
// actual value buffers until both the read and dirty write have been submitted.
struct DeferredAdamExchange {
  Tensor incoming, order, staged, sources, targets, ptrs, slots, tids;
  int64_t attempted;
  bool consumed = false;
};

void finish_cache_adam_exchange(DeferredAdamExchange &pending) {
  TORCH_CHECK(!pending.consumed, "cache Adam exchange has already been consumed");
  pending.consumed = true;
  const c10::cuda::CUDAGuard guard(pending.staged.device());
  auto stream = at::cuda::getCurrentCUDAStream(pending.staged.device().index());
  // Completion may run on the owner's promotion stream. Preserve the
  // temporary worklists even if Python drops this descriptor immediately.
  for (const Tensor *tensor : {&pending.incoming, &pending.order, &pending.staged,
       &pending.sources, &pending.targets, &pending.ptrs, &pending.slots, &pending.tids}) {
    c10::cuda::CUDACachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
  }
  const int grid = std::max(1, at::cuda::getCurrentDeviceProperties()->multiProcessorCount / 2);
  auto *staged = static_cast<uint4 *>(pending.staged.data_ptr());
  if (pending.staged.size(1) == 128) {
    const auto victims = pending.targets.numel();
    if (victims) {
      auto order = group_exchange_rows(pending.incoming, 0, pending.targets, stream);
      exchange_ordered_rows<32, false, false><<<grid, kThreads, 0, stream>>>(
          nullptr, order.data_ptr<int64_t>(), nullptr, 0,
          pending.sources.data_ptr<int64_t>(), pending.targets.data_ptr<int64_t>(), victims, grid);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    }
    constexpr int tile = cache_rows_per_tile<32>;
    ValuePointers table{pending.ptrs.data_ptr<int64_t>(), nullptr, nullptr, 128};
    install_rows_tiled<32><<<(pending.attempted + tile - 1) / tile, kThreads, 0, stream>>>(
        table, {}, pending.slots.data_ptr<int64_t>(), pending.tids.data_ptr<int64_t>(),
        staged, nullptr, nullptr, 0, pending.attempted);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  exchange_adam_moments<<<grid, kThreads, 0, stream>>>(pending.incoming.data_ptr<int64_t>(),
      pending.order.data_ptr<int64_t>(), staged, pending.attempted,
      pending.sources.data_ptr<int64_t>(), pending.targets.data_ptr<int64_t>(), pending.targets.numel());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  constexpr int tile = cache_rows_per_tile<96>;
  ValuePointers table{pending.ptrs.data_ptr<int64_t>(), nullptr, nullptr, 128};
  install_rows_tiled<96><<<(pending.attempted + tile - 1) / tile, kThreads, 0, stream>>>(
      table, {}, pending.slots.data_ptr<int64_t>(), pending.tids.data_ptr<int64_t>(),
      staged, nullptr, nullptr, 0, pending.attempted);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename F>
void launch_rows(const Tensor &values, int64_t bound, F &&kernel) {
  if (bound == 0) return;
  const int shift = cache_copy_lane_shift(values.size(1) * values.element_size());
  const int groups = kThreads >> shift;
  const int grid = counted_grid((bound + groups - 1) / groups, kThreads);
  switch (values.element_size()) {
    case 4: kernel(uint32_t{}, grid, shift); break;
    case 2: kernel(uint16_t{}, grid, shift); break;
    case 1: kernel(uint8_t{}, grid, shift); break;
    default: TORCH_CHECK(false, "unsupported cache value word size");
  }
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

ExchangeResult exchange_cache_storage(
    const CacheLookupMap &cache_map, const BackingLookupMap &backing_map,
    const CacheValueLayout &cache_values, const CacheValueLayout &backing_values,
    const MutationLayout &mutation_layout, const CacheScoreArg &cache_score,
    const CacheScoreArg &backing_score, const CacheCandidates &candidates,
    const BackingCandidates &new_backing, Tensor values, Tensor slot_indices,
    bool spill, bool retain, bool deterministic, Opt deferred_sources, bool backing_on_host,
    Sequence sequence, std::optional<pybind11::list> deferred_adam) {
  const auto &[cache_storage, cache_offsets, cache_cap, pins, overflow, ovf_cap,
               ovf_offsets, cache_words, cache_global] = cache_map;
  const auto &[back_storage, back_offsets, back_cap, rows, back_words, back_global] = backing_map;
  const auto &[cache_sizes, ovf_sizes, cache_fn, back_sizes, row_counts,
               row_limits, back_fn] = mutation_layout;
  const auto &[c_keys, c_tids, c_rows, output_rows, c_count] = candidates;
  const auto &[b_keys, b_tids, b_rows, b_count] = new_backing;
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.is_contiguous(),
              "exchange requires a contiguous CUDA matrix of staged values");
  const c10::cuda::CUDAGuard guard(values.device());
  TORCH_CHECK(values.scalar_type() == std::get<5>(cache_values) &&
                  values.scalar_type() == std::get<5>(backing_values) &&
                  values.size(1) == std::get<4>(cache_values) &&
                  values.size(1) == std::get<4>(backing_values) &&
                  std::get<3>(cache_values) == std::get<3>(backing_values),
              "cache and backing must share the staged row layout");
  const auto n = c_keys.numel();
  TORCH_CHECK(c_tids.numel() == n && output_rows.numel() == n &&
                  (!c_rows || c_rows->numel() == n) && b_tids.numel() == b_keys.numel() &&
                  b_rows.numel() == b_keys.numel() && (!rows || (row_counts && row_limits)),
              "inconsistent cache exchange row maps");
  TORCH_CHECK(!deterministic || (cache_words == 1 && back_words == 1 && (spill || !retain)),
              "deterministic exchange supports single-score tables without retained eviction keys");
  counted_num_valid_ptr(c_count, values.device());
  const auto *new_count = counted_num_valid_ptr(b_count, values.device());
  const auto *cache_tids = c_tids.data_ptr<int64_t>();
  const auto *back_tids = b_tids.data_ptr<int64_t>();
  const auto *cache_inputs = c_rows ? c_rows->data_ptr<int64_t>() : nullptr;
  const auto *back_inputs = b_rows.data_ptr<int64_t>();
  auto *unique_slots = slot_indices.data_ptr<int64_t>();
  const auto *outputs = output_rows.data_ptr<int64_t>();
  const int64_t num_tables = cache_offsets.numel() - 1;
  TORCH_CHECK(num_tables > 0 && back_offsets.numel() == num_tables + 1 &&
                  ovf_offsets.numel() == num_tables, "cache exchange table counts differ");
  // The two batches come from stable selection, and the raw metadata are
  // passed independently of a table owner. Check their host-visible shapes
  // and devices before the first operation that changes cache membership.
  const auto check = [&](const Tensor &t, at::ScalarType type, int64_t size) {
    TORCH_CHECK(t.device() == values.device() && t.dim() == 1 && t.is_contiguous() &&
                    t.scalar_type() == type && t.numel() == size,
                "incorrect cache exchange tensor device, dtype or shape");
  };
  CacheSequence seq{};
  Opt sequence_output;
  if (sequence) {
    const auto &[reverse, count, tids, misses] = *sequence;
    check(reverse, at::kLong, reverse.numel());
    check(tids, at::kLong, slot_indices.numel());
    check(misses, at::kBool, slot_indices.numel());
    const auto *live = counted_num_valid_ptr(count, values.device());
    TORCH_CHECK(std::get<5>(cache_values) == at::kFloat && std::get<3>(cache_values) == 128 &&
                (values.size(1) == 128 || values.size(1) == 384) &&
                std::get<4>(cache_values) == values.size(1) && !std::get<1>(cache_values) &&
                !std::get<2>(cache_values), "sequence output requires uniform FP32 D128 cache rows");
    seq = {reverse.data_ptr<int64_t>(), live, unique_slots, tids.data_ptr<int64_t>(),
           std::get<0>(cache_values).data_ptr<int64_t>(), misses.data_ptr<bool>(),
           nullptr, reverse.numel(), slot_indices.numel(), num_tables};
  }
  const auto same_keys = c_keys.scalar_type();
  TORCH_CHECK(same_keys == at::kLong || same_keys == at::kUInt64,
              "cache exchange requires 64-bit keys");
  check(c_keys, same_keys, n);
  check(b_keys, same_keys, b_keys.numel());
  const auto check_scores = [&](const CacheScoreArg &score, int64_t capacity,
                                int64_t words) {
    const auto &[s, policy] = score;
    TORCH_CHECK((words == 1 || words == 2) &&
                    (policy != ScorePolicyType::LruLfu || words == 2),
                "invalid cache exchange score layout");
    if (s) {
      TORCH_CHECK(s->scalar_type() == at::kUInt64 || s->scalar_type() == at::kLong,
                  "scores must contain 64-bit words");
      check(*s, s->scalar_type(), capacity);
    } else {
      TORCH_CHECK(policy != ScorePolicyType::Assign && policy != ScorePolicyType::Accumulate &&
                      policy != ScorePolicyType::LruLfu,
                  "insertion policy requires input scores");
    }
  };
  check_scores(cache_score, n, cache_words);
  check_scores(backing_score, b_keys.numel(), back_words);
  if (deferred_sources) {
    check(*deferred_sources, at::kLong, n);
    const auto row_bytes = values.size(1) * values.element_size();
    TORCH_CHECK(!spill && !deterministic && !c_rows && !std::get<2>(cache_values) &&
                    !std::get<2>(backing_values) && values.size(0) >= n &&
                    (row_bytes == 512 || row_bytes == 1536),
                "invalid deferred cache exchange");
  }
  check(c_tids, at::kLong, n);
  check(output_rows, at::kLong, n);
  if (c_rows) check(*c_rows, at::kLong, n);
  check(b_tids, at::kLong, b_keys.numel());
  check(b_rows, at::kLong, b_keys.numel());
  check(slot_indices, at::kLong, slot_indices.numel());
  check(cache_offsets, at::kLong, num_tables + 1);
  check(back_offsets, at::kLong, num_tables + 1);
  check(ovf_offsets, at::kLong, num_tables);
  check(cache_sizes, at::kInt, cache_sizes.numel());
  check(back_sizes, at::kInt, back_sizes.numel());
  check(ovf_sizes, at::kInt, num_tables);
  TORCH_CHECK(cache_cap > 0 && back_cap > 0 && ovf_cap > 0, "invalid bucket widths");
  const auto slot_bytes = [&](int64_t words) {
    return int64_t(c_keys.element_size() + sizeof(DigestType) + words * sizeof(ScoreType));
  };
  check(cache_storage, at::kByte, cache_sizes.numel() * cache_cap * slot_bytes(cache_words));
  check(overflow, at::kByte, num_tables * ovf_cap * slot_bytes(cache_words));
  check(back_storage, at::kByte, back_sizes.numel() * back_cap * slot_bytes(back_words));
  if (cache_global) check(*cache_global, at::kLong, num_tables);
  if (back_global) check(*back_global, at::kLong, num_tables);
  check(pins, at::kInt, cache_sizes.numel() * cache_cap + num_tables * ovf_cap);
  if (rows) {
    check(*rows, at::kLong, back_sizes.numel() * back_cap);
    check(*row_counts, at::kLong, num_tables);
    check(*row_limits, at::kLong, num_tables);
  }
  for (auto layout : {&cache_values, &backing_values}) {
    check(std::get<0>(*layout), at::kLong, num_tables);
    const auto &emb = std::get<1>(*layout), &widths = std::get<2>(*layout);
    TORCH_CHECK(emb.has_value() == widths.has_value(), "expected both per-table width tensors");
    if (emb) {
      check(*emb, at::kLong, num_tables);
      check(*widths, at::kLong, num_tables);
    }
  }
  MutableMap cache{cache_storage, cache_offsets, cache_sizes, cache_cap,
                   cache_words, cache_fn, cache_global, pins, overflow, ovf_sizes,
                   ovf_offsets, ovf_cap};
  MutableMap back{back_storage, back_offsets, back_sizes, back_cap,
                  back_words, back_fn, back_global, {}, {}, {}, {}};
  const ValuePointers cv = value_pointers(cache_values), bv = value_pointers(backing_values);
  const SlotLayout cm{cache_offsets.data_ptr<int64_t>(), cache_cap, nullptr, nullptr, nullptr,
                      pins.data_ptr<int32_t>(), ovf_offsets.data_ptr<int64_t>(), ovf_cap,
                      pins.numel() - num_tables * ovf_cap};
  const SlotLayout bm{back_offsets.data_ptr<int64_t>(), back_cap,
                      rows ? rows->data_ptr<int64_t>() : nullptr,
                      row_counts ? row_counts->data_ptr<int64_t>() : nullptr,
                      row_limits ? row_limits->data_ptr<int64_t>() : nullptr,
                      nullptr, nullptr, 0, 0};

  std::vector<SpillBatch> spills;
  spills.reserve(2);
  auto status = at::empty({4}, c_tids.options());
  auto host = at::empty({4}, c_tids.options().device(at::kCPU).pinned_memory(true));
  auto stream = at::cuda::getCurrentCUDAStream(values.device().index());
  const int64_t width_bytes = values.size(1) * values.element_size();
  CacheReadPrefix prefix_read{};
  if (deferred_sources && backing_on_host && !retain && (width_bytes == 512 || width_bytes == 1536) &&
      n >= kMinOrderedVictims) {
    prefix_read = {deferred_sources->data_ptr<int64_t>(), static_cast<uint4 *>(values.data_ptr()),
                   std::min<int64_t>(n, (24 << 20) / width_bytes),
                   std::max(1, at::cuda::getCurrentDeviceProperties()->multiProcessorCount / (width_bytes == 1536 ? 8 : 16)),
                   width_bytes == 1536};
  }
  try {
    auto ranked = !deterministic && std::get<1>(cache_score) == ScorePolicyType::GlobalTimer
                      ? try_ranked_cache_reservation(cache_map, cache_sizes, ovf_sizes,
                                                     c_keys, c_tids, c_count, b_count, status, prefix_read)
                      : std::nullopt;
    // Ranking publishes the admission count in the same D2H transfer as cache
    // placement. Backing insert, unlock and installation then see the exact
    // host bound, including zero when every cache miss already has a backing row.
    auto report = ranked ? status : status.narrow(0, 0, 3);
    auto [slots, ev_count, ev_keys, ev_slots, ignored, ev_tids] =
        ranked ? std::move(*ranked)
               : cache.insert(c_keys, c_tids, c_count, cache_score, false, false, deterministic, report);
    host.narrow(0, 0, report.numel()).copy_(report, true);
    stream.synchronize();
    const auto *counts = host.data_ptr<int64_t>();
    const int64_t attempted = counts[0], evicted = counts[1], refused = counts[2];
    TORCH_CHECK(attempted >= 0 && attempted <= n && refused >= 0 &&
                    refused <= evicted && evicted <= attempted, "invalid cache placement report");
    if (attempted == 0) {
      return {0, 0, 0, {}, std::nullopt};
    }

    const auto backing_limit = std::min(attempted, b_keys.numel());
    const int64_t backing_bound =
        ranked ? std::clamp<int64_t>(counts[3], 0, backing_limit) : backing_limit;
    const bool short_rows = width_bytes == 512;
    // Limit sorting to the large sparse exchanges of uniform rows.
    const bool order_duplex = backing_on_host && evicted >= kMinOrderedVictims &&
                              (short_rows || width_bytes == 1536) &&
                              attempted <= static_cast<int64_t>(kOrdinalMask) &&
                              evicted <= static_cast<int64_t>(kOrdinalMask);
    const bool duplex = deferred_sources && ranked && backing_bound == 0 &&
                        refused == 0 && evicted > 0 && (!short_rows || order_duplex);
    // Ranking stages an initial group of backing hits. Preparation already
    // staged every row of a mixed batch, and unranked reservations stage none.
    const int64_t prefix = ranked && counts[3] == 0 ? prefix_read.live_rows(attempted) : 0;
    const int64_t remaining = attempted - prefix;
    if (deferred_sources && !duplex && remaining && (!ranked || backing_bound == 0)) {
      // A fallback with no new backing rows may have prefetched some inputs.
      // The device predicate skips this read if preparation staged a mixed batch.
      auto sources = prefix ? deferred_sources->narrow(0, prefix, remaining) : *deferred_sources;
      auto staged = prefix ? values.narrow(0, prefix, remaining) : values;
      transfer_backing_rows(sources, staged, remaining, nullptr, nullptr, 0, ranked ? nullptr : new_count, stream);
    }
    auto [back_slots, back_count, back_keys, victim_slots, back_scores, victim_tids] =
        back.insert(b_keys, b_tids, b_count, backing_score, spill, retain,
                    deterministic, {}, backing_bound);
    if (spill) {
      auto displaced = at::empty({b_keys.numel(), values.size(1)}, values.options());
      launch_rows(values, backing_bound, [&](auto word, int grid, int shift) {
        using W = decltype(word);
        copy_victims_to_spill<W><<<grid, kThreads, 0, stream>>>(
            bv, bm, victim_slots.data_ptr<int64_t>(), victim_tids.data_ptr<int64_t>(),
            back_inputs, static_cast<const W *>(values.data_ptr()),
            static_cast<W *>(displaced.data_ptr()), values.stride(0), backing_bound,
            back_count.data_ptr<int64_t>(), shift);
      });
      spills.emplace_back(back_keys, victim_tids, displaced, back_count, Opt{});
    } else if (retain) {
      spills.emplace_back(back_keys, victim_tids, Opt{}, back_count, Opt{});
    }

    // All displaced backing rows have been copied out. Assign a row to each
    // admitted key that needs one and install its pre-staged value.
    launch_rows(values, backing_bound, [&](auto word, int grid, int shift) {
      using W = decltype(word);
      install_rows<W, false><<<grid, kThreads, 0, stream>>>(
          bv, bm, back_slots.data_ptr<int64_t>(), back_tids,
          static_cast<const W *>(values.data_ptr()), values.stride(0), back_inputs,
          values.size(0), nullptr, nullptr, 0, backing_bound, new_count, shift);
    });

    const int64_t victims = evicted - refused;
    if (victims > 0) {
      ev_keys = ev_keys.narrow(0, 0, evicted);
      ev_slots = ev_slots.narrow(0, 0, evicted);
      ev_tids = ev_tids.narrow(0, 0, evicted);
      if (refused) {
        // Negative entries report rejected inputs. They have no dirty row.
        auto [size, positions, fields] = flagged_compact(
            ev_slots.ge(0), {ev_keys, ev_slots, ev_tids}, ev_count, false, evicted);
        ev_keys = fields[0]->narrow(0, 0, victims);
        ev_slots = fields[1]->narrow(0, 0, victims);
        ev_tids = fields[2]->narrow(0, 0, victims);
      }
      // Resolve each victim's physical destination after backing insertions
      // have had a chance to evict it.
      auto addresses = lookup_backing_values(
          backing_map, backing_values, ev_keys, ev_tids, {std::nullopt, ScorePolicyType::Const},
          {}, {}, std::get<0>(cache_values), ev_slots);
      Tensor targets = addresses.backing, sources = *addresses.sources;
      if (!duplex && backing_on_host && !spill && !addresses.layout_tags &&
          victims >= 32768 && short_rows) {
        std::tie(targets, sources) = group_host_addresses(targets, sources, stream);
      }
      Opt gone_values;
      if (spill) gone_values = at::empty({victims, values.size(1)}, values.options());
      if (duplex && order_duplex) {
        // Each incoming key missed cache, and all true hits are pinned.
        // With no backing insert the victims and inputs own disjoint rows.
        auto incoming = prefix ? deferred_sources->narrow(0, prefix, remaining) : *deferred_sources;
        Tensor order;
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        // The caller owns the two tiers through the matching backward or
        // an earlier state access. No backing slot can be replaced in this
        // exchange, and every live miss has an existing, resolved source.
        if (deferred_adam && sequence && seq.capacity && ((!prefix && !short_rows) ||
            (short_rows && remaining >= 3 * kMinOrderedVictims && victims >= 3 * kMinOrderedVictims)) &&
            !spill && !retain && !cache_inputs && attempted <= values.size(0) &&
            !addresses.layout_tags && !bv.value_dims) {
          Opt positions;
          try {
            sequence_output = at::empty({seq.capacity, 128}, values.options());
            positions = at::empty_like(slot_indices);
          } catch (const c10::OutOfMemoryError &) {
            sequence_output.reset();
          }
          if (sequence_output) {
            seq.out = sequence_output->data_ptr<float>();
            auto *staged = static_cast<uint4 *>(values.data_ptr());
            publish_adam_slots<<<(attempted + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                cm, slots.data_ptr<int64_t>(), cache_tids, outputs, attempted, unique_slots,
                slot_indices.numel(), positions->data_ptr<int64_t>());
            DEMB_CUDA_KERNEL_LAUNCH_CHECK();
            // Finish a bounded number of dirty host writes on the owner's stream.
            // Miss output reads the staged incoming weights. Physical cache slots
            // keep the victim values until every writeback has completed.
            const int64_t tail = short_rows ? std::min<int64_t>(victims / 8, 12 * 2048) : 0;
            const int64_t forward_victims = victims - tail;
            order = group_exchange_rows(incoming, remaining, targets.narrow(0, 0, forward_victims), stream);
            constexpr int threads = 256, rows_per_block = threads / 8;
            const int gather_grid = (seq.capacity + rows_per_block - 1) / rows_per_block;
            if (short_rows) {
              constexpr int window = 512;
              const int blocks = std::max(1, sms / 11);
              exchange_ordered_rows<32, true, true, window><<<blocks + 2 * sms, window, 0, stream>>>(
                  incoming.data_ptr<int64_t>(), order.data_ptr<int64_t>(), staged + prefix * 32,
                  remaining, sources.data_ptr<int64_t>(), targets.data_ptr<int64_t>(), forward_victims,
                  blocks, seq);
              DEMB_CUDA_KERNEL_LAUNCH_CHECK();
              gather_staged_weights<32><<<gather_grid, threads, 0, stream>>>(
                  seq, positions->data_ptr<int64_t>(), staged);
              DEMB_CUDA_KERNEL_LAUNCH_CHECK();
              auto empty = slots.narrow(0, 0, 0);
              deferred_adam->append(DeferredAdamExchange{empty, empty, values,
                  sources.narrow(0, forward_victims, tail), targets.narrow(0, forward_victims, tail),
                  std::get<0>(cache_values), slots, c_tids, attempted});
            } else {
              const int readers = std::max(1, sms / 4);
              stage_adam_weights<<<readers + 2 * sms, kThreads, 0, stream>>>(
                  incoming.data_ptr<int64_t>(), order.data_ptr<int64_t>(), order.numel(),
                  staged, readers, seq);
              DEMB_CUDA_KERNEL_LAUNCH_CHECK();
              gather_staged_weights<96><<<gather_grid, threads, 0, stream>>>(
                  seq, positions->data_ptr<int64_t>(), staged);
              DEMB_CUDA_KERNEL_LAUNCH_CHECK();
              deferred_adam->append(DeferredAdamExchange{incoming, order, values,
                  sources, targets, std::get<0>(cache_values), slots, c_tids, attempted});
            }
            return {attempted, evicted, refused, std::move(spills), std::move(sequence_output)};
          }
        }
        order = group_exchange_rows(incoming, remaining, targets, stream);
        const auto exchange_rows = [&](auto vectors) {
          constexpr int width = decltype(vectors)::value;
          // Limit the number of sparse host regions in flight. Three-stripe
          // Adam rows benefit from twice as many blocks as single-stripe SGD rows.
          const auto launch = [&](auto gather) {
            constexpr bool enabled = decltype(gather)::value;
            const auto exchange = [&](auto split) {
              constexpr bool independent = decltype(split)::value;
              // Short rows need more host regions per window to keep the
              // reader and writer warps busy while limiting PCIe concurrency.
              constexpr bool wide_window = width == 32 && independent;
              constexpr int threads = wide_window ? 512 : kThreads;
              const int grid = std::max(1, sms / (wide_window ? 11 : (width == 32 ? 4 : 2)));
              const int blocks = enabled ? grid + 2 * sms : grid;
              exchange_ordered_rows<width, enabled, independent, threads><<<blocks, threads, 0, stream>>>(
                  incoming.data_ptr<int64_t>(), order.data_ptr<int64_t>(),
                  static_cast<uint4 *>(values.data_ptr()) + prefix * width, remaining,
                  sources.data_ptr<int64_t>(), targets.data_ptr<int64_t>(), victims, grid, seq);
            };
            // Partition large mixed worklists within each 128-row window.
            // Smaller exchanges retain their four independent rows per warp.
            if (remaining >= 3 * kMinOrderedVictims && victims >= 3 * kMinOrderedVictims)
              exchange(std::true_type{});
            else
              exchange(std::false_type{});
          };
          // For wide optimizer rows the host transfer uses more of the same
          // memory bandwidth as the gather. Only overlap the gather for the
          // bounded worklist whose first backing rows have already been read.
          if (sequence && seq.capacity && !retain && (width == 32 || prefix > 0)) {
            // Optional allocation can run out of space until the temporary
            // exchange buffers go out of scope. Forward can allocate later.
            try {
              sequence_output = at::empty({seq.capacity, 128}, values.options());
            } catch (const c10::OutOfMemoryError &) {
              sequence_output.reset();
            }
            if (sequence_output) {
              seq.out = sequence_output->data_ptr<float>();
              launch(std::true_type{});
              return;
            }
          }
          launch(std::false_type{});
        };
        if (short_rows) exchange_rows(std::integral_constant<int, 32>{});
        else exchange_rows(std::integral_constant<int, 96>{});
        DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      } else if (duplex) {
        // Unique miss keys and eviction victims identify disjoint backing
        // rows. With no backing insert, every source address is still valid.
        auto incoming = prefix ? deferred_sources->narrow(0, prefix, remaining) : *deferred_sources;
        auto staged = prefix ? values.narrow(0, prefix, remaining) : values;
        transfer_backing_rows(incoming, staged, remaining,
                              addresses.sources->data_ptr<int64_t>(),
                              addresses.backing.data_ptr<int64_t>(), victims, nullptr, stream);
      } else if (!spill && !addresses.layout_tags && values.size(1) * values.element_size() == 256) {
        constexpr int rows_per_block = kThreads / 16 * 4;
        copy_victims_dense_256<<<(victims + rows_per_block - 1) / rows_per_block,
                                 kThreads, 0, stream>>>(
            addresses.sources->data_ptr<int64_t>(), addresses.backing.data_ptr<int64_t>(), victims);
        DEMB_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        launch_rows(values, victims, [&](auto word, int grid, int shift) {
          using W = decltype(word);
          copy_victims<W><<<grid, kThreads, 0, stream>>>(
              cv, sources.data_ptr<int64_t>(), targets.data_ptr<int64_t>(),
              addresses.layout_tags ? addresses.layout_tags->data_ptr<int64_t>() : nullptr,
              gone_values ? static_cast<W *>(gone_values->data_ptr()) : nullptr,
              values.stride(0), victims, shift);
        });
      }
      if (spill || retain) {
        auto [gone_count, gone_rows, fields] = flagged_compact(
            addresses.backing.eq(0), {ev_keys, ev_tids}, {}, false, {});
        spills.emplace_back(*fields[0], *fields[1], gone_values, gone_count, gone_rows);
      }
    }
    // Dirty cache slots have reached backing or spill buffers. On partial
    // refusal the accepted rows still receive their values, but no new pin
    // belongs to this failed batch and no slot is published for backward.
    const auto row_bytes = values.stride(0) * values.element_size();
    // A null width vector guarantees contiguous uniformly sized rows. Keep
    // the gathered sources and ragged table layouts on the general copier.
    if (!cv.value_dims && !cache_inputs && attempted >= 4096 && attempted <= values.size(0) &&
        reinterpret_cast<uintptr_t>(values.data_ptr()) % alignof(uint4) == 0 &&
        (row_bytes == 256 || row_bytes == 512 || row_bytes == 1024 ||
         row_bytes == 1536 || row_bytes == 2048)) {
      const auto launch_tile = [&](auto row_vectors) {
        constexpr int width = decltype(row_vectors)::value;
        constexpr int rows_per_tile = cache_rows_per_tile<width>;
        const auto grid = (attempted + rows_per_tile - 1) / rows_per_tile;
        install_rows_tiled<width><<<grid, kThreads, 0, stream>>>(
            cv, cm, slots.data_ptr<int64_t>(), cache_tids,
            static_cast<const uint4 *>(values.data_ptr()), outputs,
            refused ? nullptr : unique_slots, slot_indices.numel(), attempted);
      };
      if (row_bytes == 256)
        launch_tile(std::integral_constant<int, 16>{});
      else if (row_bytes == 512)
        launch_tile(std::integral_constant<int, 32>{});
      else if (row_bytes == 1024)
        launch_tile(std::integral_constant<int, 64>{});
      else if (row_bytes == 1536)
        launch_tile(std::integral_constant<int, 96>{});
      else
        launch_tile(std::integral_constant<int, 128>{});
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      launch_rows(values, attempted, [&](auto word, int grid, int shift) {
        using W = decltype(word);
        install_rows<W, true><<<grid, kThreads, 0, stream>>>(
            cv, cm, slots.data_ptr<int64_t>(), cache_tids,
            static_cast<const W *>(values.data_ptr()), values.stride(0), cache_inputs,
            values.size(0), outputs, refused ? nullptr : unique_slots,
            slot_indices.numel(), attempted, nullptr, shift);
      });
    }
    if (sequence_output) {
      // All originally missed slots now hold their new values and pins.
      constexpr int threads = 256, rows_per_block = threads / 8;
      const auto blocks = (seq.capacity + rows_per_block - 1) / rows_per_block;
      if (short_rows)
        finish_cache_sequence<32><<<blocks, threads, 0, stream>>>(seq);
      else
        finish_cache_sequence<96><<<blocks, threads, 0, stream>>>(seq);
      DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {attempted, evicted, refused, std::move(spills), std::move(sequence_output)};
  } catch (const std::exception &e) {
    throw CachePlacementError(e.what());
  }
}
} // namespace
} // namespace dyn_emb

void bind_cache_exchange(pybind11::module &m) {
  using namespace dyn_emb;
  namespace py = pybind11;
  py::register_exception<CachePlacementError>(m, "CachePlacementError", PyExc_RuntimeError);
  py::class_<DeferredAdamExchange>(m, "_DeferredCacheAdamExchange");
  m.def("_finish_cache_adam_exchange", &finish_cache_adam_exchange);
  m.def("exchange_cache_storage", &exchange_cache_storage,
        "Return cache placement counts, storage spills, and an optional completed sequence output.",
        py::arg("cache_map"), py::arg("backing_map"), py::arg("cache_values"),
        py::arg("backing_values"), py::arg("mutation_layout"), py::arg("cache_score"),
        py::arg("backing_score"), py::arg("cache_candidates"), py::arg("new_backing"),
        py::arg("values"), py::arg("slot_indices"), py::arg("spill"), py::arg("retain"),
        py::arg("deterministic") = false, py::arg("deferred_sources") = py::none(), py::arg("backing_on_host") = false, py::arg("sequence") = py::none(),
        py::arg("deferred_adam") = py::none());
}
