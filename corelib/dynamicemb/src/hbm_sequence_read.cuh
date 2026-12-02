/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

#pragma once

namespace dyn_emb {
namespace {

constexpr int kEvalLanes = 8;
using Table = LinearBucketTable<LinearBucket<uint64_t>>;
using EvalMap = std::tuple<BackingLookupMap, CacheValueLayout>;
using OverflowMap = std::tuple<at::Tensor, int64_t, at::Tensor>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The aligned D128 result is written once. Give these stores lower L2
// retention priority than the table rows reused by subsequent lookups.
template <int Lanes = kEvalLanes>
__device__ __forceinline__ void copy_streamed_eval_512(const uint8_t *src,
                                                       uint8_t *dst, int lane) {
  const auto *from = reinterpret_cast<const uint4 *>(src) + lane;
  auto *to = reinterpret_cast<uint4 *>(dst) + lane;
  constexpr int vectors_per_lane = 512 / (Lanes * sizeof(uint4));
  static_assert(512 % (Lanes * sizeof(uint4)) == 0);
  uint4 vectors[vectors_per_lane];
#pragma unroll
  for (int i = 0; i < vectors_per_lane; ++i)
    vectors[i] = from[i * Lanes];
  uint64_t hint;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
#pragma unroll
  for (int i = 0; i < vectors_per_lane; ++i) {
    const auto v = vectors[i];
    asm volatile(
        "st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(
            to + i * Lanes),
        "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hint)
        : "memory");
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
                          Table overflow = {},
                          const int64_t *ovf_offsets = nullptr) const {
    // Specialize each probe's divisor only when dispatch validated its layout.
    Table main = table;
    if constexpr (MainWidth)
      main.bucket_capacity_ = MainWidth;
    if constexpr (OverflowWidth)
      overflow.bucket_capacity_ = OverflowWidth;
    int64_t bucket = 0, begin, cap;
    main.home_bucket(buckets, tid, hash, &bucket, &begin, &cap);
    if (!cap)
      return -1;
    int64_t slot;
    if constexpr (Packed)
      slot = find_packed_cache_slot<MainWidth, kEvalLanes>(main[bucket], key,
                                                           hash);
    else
      slot = cache_warp_find<false, false, kEvalLanes>(main[bucket], key, hash);
    if (slot >= 0) {
      const int64_t width = main.bucket_capacity();
      return rows ? rows[bucket * width + slot]
                  : (bucket - begin) * width + slot;
    }
    if (ovf_offsets) {
      slot = cache_warp_find<true, false, kEvalLanes>(overflow[tid], key, hash);
      if (slot >= 0)
        return ovf_offsets[tid] + slot;
    }
    return -1;
  }

  __device__ const uint8_t *address(int64_t tid, int64_t row,
                                    int64_t word_bytes) const {
    const int64_t stride = value_dims ? value_dims[tid] : value_dim;
    return reinterpret_cast<const uint8_t *>(ptrs[tid]) +
           row * stride * word_bytes;
  }

  __device__ int64_t width(int64_t tid, int64_t word_bytes) const {
    return (emb_dims ? emb_dims[tid] : emb_dim) * word_bytes;
  }
};

__device__ __forceinline__ int eval_range_table(const int64_t *ranges,
                                                int tables, int64_t i,
                                                int64_t base, int lane,
                                                int64_t stride);

// Most warps lie inside one table. For up to 32 tables, each lane reads
// one table end; the ballot skips all empty segments at the start of a warp.
// Only requests crossing the next boundary need a per-request upper bound.
__device__ __forceinline__ int eval_range_table(const int64_t *ranges,
                                                int tables, int64_t i,
                                                int64_t base, int lane,
                                                int64_t stride) {
  if (tables == 1)
    return 0;
  if (tables <= 32) {
    const auto end = lane < tables ? ranges[(lane + 1) * stride] : INT64_MAX;
    const int tid = __popc(__ballot_sync(0xffffffffu, end <= base));
    const auto table_end =
        __shfl_sync(0xffffffffu, static_cast<long long>(end), tid);
    if (i < table_end)
      return tid;
  }
  return binary_search_upper_bound(ranges, tables + 1, i, stride);
}

// Per-table divisors for the 128-slot HBM lookup. The multiply-high
// quotient can underestimate by one, so one subtraction gives the exact
// remainder, including non-power-of-two and globally sharded capacities.
struct HbmBucketGeometry {
  uint64_t begin, count, global_capacity, global_reciprocal, local_reciprocal;

  static __device__ __forceinline__ uint64_t remainder(uint64_t x, uint64_t d,
                                                       uint64_t reciprocal) {
    const auto r = x - __umul64hi(x, reciprocal) * d;
    return r >= d ? r - d : r;
  }

  __device__ __forceinline__ uint64_t bucket(uint64_t hash) const {
    const auto g = remainder(hash, global_capacity, global_reciprocal) >> 7;
    return begin + (g < count ? g : remainder(g, count, local_reciprocal));
  }
};

// On a single HBM tier the hash probe is short. Use a different request per
// lane, then shuffle the 32 addresses into groups for coalesced output writes.
template <bool Segmented, bool AddressesOnly = false, bool Claim = false>
__global__ void lookup_hbm_embedding_rows_kernel(
    EvalTier tier, const uint64_t *keys, const int64_t *tids,
    const int64_t *count, int64_t capacity, int64_t word_bytes, uint8_t *output,
    bool *missing, const uint8_t *defaults, int64_t default_stride, int tables,
    int64_t range_stride, int64_t *source_addresses = nullptr,
    int *ordinals = nullptr, uint32_t *bits = nullptr, int *pins = nullptr,
    unsigned long long *saved = nullptr, int *any_miss = nullptr,
    int *host_status = nullptr, const HbmBucketGeometry *geometry = nullptr) {
  const int lane = threadIdx.x & 31;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = i - lane;
  auto live = counted_limit(count, capacity);
  if constexpr (Segmented)
    live = min(live, tids[tables * range_stride]);
  if constexpr (AddressesOnly) {
    if constexpr (Claim)
      if (any_miss[2]) return;
    // CUB sorts capacity entries. An inactive suffix carries a null source.
    if (i < capacity) {
      if (ordinals)
        ordinals[i] = i;
      if constexpr (!Claim) {
        if (i >= live)
          source_addresses[i] = 0;
      }
    }
  }
  if constexpr (Claim) {
    if (i == 0) {
      any_miss[1] = live;
      if (host_status)
        cuda::atomic_ref<int, cuda::thread_scope_system>(host_status[1])
            .store(live, cuda::std::memory_order_release);
    }
  }
  if (base >= live)
    return;

  int64_t table = 0;
  if constexpr (Segmented)
    table = eval_range_table(tids, tables, i, base, lane, range_stride);
  if constexpr (Claim) {
    // All but the warps that cross a feature boundary share a value base.
    // Save one pointer per 32 requests. The gather takes row numbers from
    // the packed backward state instead of materializing a pointer per key.
    const int first_table = __shfl_sync(0xffffffffu, int(table), 0);
    const bool uniform = __all_sync(0xffffffffu, i >= live || table == first_table);
    if (lane == 0)
      source_addresses[base / 32] = uniform ? tier.ptrs[first_table] : 0;
  }
  const uint8_t *src = nullptr;
  int64_t bytes = 0;
  unsigned long long location = ~0ull;
  if (i < live) {
    const auto key = keys[i];
    const auto tid = Segmented ? table : tids[i];
    if (Table::BucketType::is_valid(key)) {
      const int64_t hash = Table::hash(key);
      int64_t bucket = 0, begin, cap;
      if constexpr (Claim) {
        tier.table.bucket_capacity_ = 128;
        const auto g = geometry[tid];
        begin = g.begin;
        cap = g.count * 128;
        if (cap) bucket = g.bucket(hash);
      } else {
        tier.table.home_bucket(tier.buckets, tid, hash, &bucket, &begin, &cap);
      }
      if (cap) {
        auto main = tier.table[bucket];
        const auto width = tier.table.bucket_capacity();
        int64_t slot = hash % width, steps = 0;
        bool found;
        if (width == 128) {
          slot = find_packed_slot<128>(
              main, key, hash, tier.rows ? tier.rows + bucket * 128 : nullptr);
          found = slot >= 0;
        } else {
          found = main.probe<1>(key, slot, steps) ==
                  Table::BucketType::ProbeResult::Existed;
        }
        if (found) {
          const auto row = tier.rows ? tier.rows[bucket * width + slot]
                                     : (bucket - begin) * width + slot;
          if (row >= 0) {
            if constexpr (!Claim) {
              src = tier.address(tid, row, word_bytes);
              bytes = tier.width(tid, word_bytes);
            }
            if constexpr (Claim) {
              const unsigned flat = bucket * 128 + slot;
              const unsigned mask = 1u << (flat & 31);
              auto *word = bits + (flat >> 5);
              bool owner = false;
              // A hot key may appear in many warps. The bits only go from
              // zero to one this call, so an observed set bit needs no RMW.
              cuda::atomic_ref<uint32_t, cuda::thread_scope_device> claim(
                  *word);
              if (!(claim.load(cuda::std::memory_order_relaxed) & mask))
                owner =
                    !(claim.fetch_or(mask, cuda::std::memory_order_relaxed) &
                      mask);
              if (owner) {
                using Score = ScorePolicy<ScorePolicyType::GlobalTimer>;
                Score::update(main.scores(slot), Score::get(nullptr, 0));
                ::atomicAdd(pins + flat, 1);
              }
              location = (static_cast<unsigned long long>(flat) << 32) |
                         static_cast<uint32_t>(row) |
                         (static_cast<unsigned long long>(owner) << 63);
            }
          }
        }
      }
    }
    if constexpr (Claim) {
      saved[i] = location;
      if (location == ~0ull) {
        cuda::atomic_ref<int, cuda::thread_scope_device> flag(*any_miss);
        if (!flag.load(cuda::std::memory_order_relaxed) &&
            !flag.exchange(1, cuda::std::memory_order_relaxed) && host_status)
          cuda::atomic_ref<int, cuda::thread_scope_system>(host_status[0])
              .store(1, cuda::std::memory_order_release);
      }
    }
    if (missing)
      missing[i] = !src;
    if (!src && defaults) {
      src = defaults + tid * default_stride;
      bytes = tier.emb_dim * word_bytes;
    }
  }
  if constexpr (AddressesOnly) {
    if constexpr (!Claim) {
      if (i < live)
        source_addresses[i] = reinterpret_cast<int64_t>(src);
    }
    return;
  }
  for (int j = lane / kEvalLanes; j < 32; j += 32 / kEvalLanes) {
    const auto addr =
        __shfl_sync(0xffffffff, reinterpret_cast<unsigned long long>(src), j);
    const auto width =
        __shfl_sync(0xffffffff, static_cast<long long>(bytes), j);
    if (addr) {
      auto *dst = output + (base + j) * tier.emb_dim * word_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (width == 512 && !((addr | reinterpret_cast<uintptr_t>(dst)) & 15)) {
        copy_streamed_eval_512(reinterpret_cast<const uint8_t *>(addr), dst,
                               lane % kEvalLanes);
        continue;
      }
#endif
      copy_cache_region(reinterpret_cast<const uint8_t *>(addr), dst, width,
                        lane % kEvalLanes, kEvalLanes);
    }
  }
}

void check_vector(const at::Tensor &t, at::Device device, at::ScalarType dtype,
                  const char *name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                  t.dim() == 1 && t.is_contiguous(),
              "invalid ", name, " tensor for lookup_embedding_rows");
}
Table eval_table(const at::Tensor &storage, int64_t capacity, int64_t words,
                 const int64_t *global, at::Device device) {
  check_vector(storage, device, at::kByte, "hash storage");
  TORCH_CHECK(capacity > 0 && (words == 1 || words == 2),
              "invalid bucket layout");
  const auto slot_bytes =
      sizeof(uint64_t) + sizeof(DigestType) + words * sizeof(ScoreType);
  const auto bucket_bytes = capacity * slot_bytes;
  TORCH_CHECK(storage.numel() % bucket_bytes == 0, "incomplete bucket");
  return {storage.data_ptr<uint8_t>(), storage.numel() / bucket_bytes, capacity,
          words, global};
}

EvalTier eval_tier(const EvalMap &spec, at::Device device, int64_t tables) {
  const auto &[map, layout] = spec;
  const auto &[storage, buckets, capacity, rows, words, global] = map;
  const auto &[ptrs, edims, widths, edim, width, dtype] = layout;
  check_vector(buckets, device, at::kLong, "bucket offsets");
  check_vector(ptrs, device, at::kLong, "value pointers");
  TORCH_CHECK(tables > 0 && buckets.numel() == tables + 1 &&
                  ptrs.numel() == tables && edim > 0 && width >= edim &&
                  capacity % Table::BucketType::VectorDim == 0,
              "invalid row or bucket dimensions");
  TORCH_CHECK(edims.has_value() == widths.has_value(),
              "expected both row dimensions");
  auto per_table = [&](const CacheOptionalTensor &tensor) -> const int64_t * {
    if (!tensor)
      return nullptr;
    check_vector(*tensor, device, at::kLong, "per-table metadata");
    TORCH_CHECK(tensor->numel() == tables, "invalid per-table metadata length");
    return tensor->data_ptr<int64_t>();
  };
  const auto table =
      eval_table(storage, capacity, words, per_table(global), device);
  if (rows) {
    check_vector(*rows, device, at::kLong, "slot-to-row map");
    TORCH_CHECK(rows->numel() == table.num_buckets_ * capacity,
                "invalid slot-to-row map length");
  }
  return {table,
          buckets.data_ptr<int64_t>(),
          rows ? rows->data_ptr<int64_t>() : nullptr,
          ptrs.data_ptr<int64_t>(),
          per_table(edims),
          per_table(widths),
          edim,
          width};
}

} // namespace
} // namespace dyn_emb
