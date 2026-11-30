// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include "cache_batch.cuh"
#include "cache_row_copy.cuh"
#include "table_operation/kernels.cuh"

namespace dyn_emb {
namespace {

// Production cache buckets have 1,024 slots. The ordinary insert path handles
// other widths and sparse batches without allocating a table-sized order.
constexpr int kThreads = 256;
constexpr int kSlotsPerThread = 4;
constexpr int kBucketSize = kThreads * kSlotsPerThread;
// A large cache normally receives only a handful of evictions per bucket.
// Keep those oldest slots in a short temporary list; a concentrated batch
// can exhaust the list and still use the normal exact LRU search.
constexpr int kShortList = 32;

struct RankedCacheLru {
  int limit;
  unsigned long long *tickets;
  int *slots;
  ScoreType *scores;

  template <int GroupSize, int BufferDim, typename Bucket>
  __device__ bool operator()(Bucket &bucket, typename Bucket::Iterator &iter,
                             typename Bucket::KeyType &key, ScoreType &score,
                             ScoreType *scratch, const int32_t *pins,
                             int64_t offset, uint64_t ts) const {
    const int64_t bid = offset / kBucketSize;
    // Each ticket is issued once while the entire batch's placements stay
    // locked. The common insertion code rechecks the pin and score after CAS.
    const auto rank = ::atomicAdd(tickets + bid, 1ULL);
    const int64_t first = bid * limit;
    if (rank < limit && scores[first + rank] != UINT64_MAX) {
      iter = slots[first + rank];
      score = scores[first + rank];
      key = reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(iter))
                ->load(cuda::std::memory_order_relaxed);
      if ((Bucket::is_valid(key) || key == Bucket::reclaimed_key()) &&
          *bucket.reduction_score(iter) == score)
        return true;
      // A concurrent mutation changed the snapshot. Re-evaluate eligibility.
    }
    // An exhausted ranking can have newly eligible victims (for example, a
    // concurrent backward released a pin). Recheck before trying overflow.
    score = UINT64_MAX;
    return DefaultEvictor{}.template operator()<GroupSize, BufferDim>(
        bucket, iter, key, score, scratch, pins, offset, ts);
  }
};

struct LruRange {
  ScoreType min, max;
};

struct MergeLruRange {
  __device__ LruRange operator()(LruRange a, LruRange b) const {
    return {min(a.min, b.min), max(a.max, b.max)};
  }
};

__device__ bool select_short_lru(const ScoreType (&scores)[kSlotsPerThread],
                                 const int (&slots)[kSlotsPerThread],
                                 const RankedCacheLru &ranked, int64_t bid, ScoreType &low) {
  using Reduce = cub::BlockReduce<LruRange, kThreads>;
  using Scan = cub::BlockScan<int, kThreads>;
  constexpr int candidates_per_lane = 4;
  constexpr int slot_bits = 10;
  static_assert(kBucketSize == (1 << slot_bits));
  using WarpSort = cub::WarpMergeSort<uint64_t, candidates_per_lane, 32>;
  __shared__ union {
    typename Reduce::TempStorage reduce;
    typename Scan::TempStorage scan;
    typename WarpSort::TempStorage warp_sort;
  } temp;
  __shared__ LruRange range;
  __shared__ uint64_t candidates[32 * candidates_per_lane];
  LruRange local{UINT64_MAX, 0};
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    local.min = min(local.min, scores[j]);
    if (scores[j] != UINT64_MAX) local.max = max(local.max, scores[j]);
  }
  const auto extrema = Reduce(temp.reduce).Reduce(local, MergeLruRange{});
  if (!threadIdx.x) range = extrema;
  __syncthreads();
  low = range.min;
  const auto span = range.min == UINT64_MAX ? 0 : range.max - low;
  // Start with the lowest 3/64 of the observed score span. This window fits
  // in one warp on typical training batches. Its actual count must be at
  // least 32, proving all older victims are inside, and at most 128.
  const auto cutoff = (span >> 5) + (span >> 6);
  if (!span || cutoff > (UINT64_MAX >> slot_bits)) return false;
  bool eligible[kSlotsPerThread];
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    eligible[j] = scores[j] != UINT64_MAX && scores[j] - low <= cutoff;
  int local_count = 0;
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) local_count += eligible[j];
  int offset, count;
  Scan(temp.scan).ExclusiveSum(local_count, offset, count);
  if (count >= kShortList && count <= 32 * candidates_per_lane) {
    // Use the physical slot as a tie-breaker. The cutoff check above leaves
    // room for these bits even when absolute timestamps occupy all 64 bits.
#pragma unroll
    for (int j = 0; j < kSlotsPerThread; ++j)
      if (eligible[j])
        candidates[offset++] = ((scores[j] - low) << slot_bits) | slots[j];
    __syncthreads();
    if (threadIdx.x < 32) {
      uint64_t items[candidates_per_lane];
#pragma unroll
      for (int j = 0; j < candidates_per_lane; ++j) {
        const int idx = threadIdx.x * candidates_per_lane + j;
        items[j] = idx < count ? candidates[idx] : UINT64_MAX;
      }
      WarpSort(temp.warp_sort).Sort(items, cuda::std::less<uint64_t>{});
      if (threadIdx.x < kShortList / candidates_per_lane) {
#pragma unroll
        for (int j = 0; j < candidates_per_lane; ++j) {
          const int64_t at = bid * kShortList + threadIdx.x * candidates_per_lane + j;
          ranked.slots[at] = items[j] & (kBucketSize - 1);
          ranked.scores[at] = low + (items[j] >> slot_bits);
        }
      }
    }
    return true;
  }
  return false;
}

// The absolute timestamps may straddle any binary boundary. Sort their
// distance from the oldest eligible score so that shifting the clock epoch
// cannot widen the radix key. Shared trailing zero bits can also be omitted.
struct MergeScoreBits {
  __device__ ScoreType operator()(ScoreType a, ScoreType b) const { return a | b; }
};

__device__ bool rank_short_lru(ScoreType (&scores)[kSlotsPerThread],
                               int (&slots)[kSlotsPerThread],
                               const RankedCacheLru &ranked, int64_t bid, ScoreType low) {
  using Reduce = cub::BlockReduce<ScoreType, kThreads>;
  using Sort = cub::BlockRadixSort<uint32_t, kThreads, kSlotsPerThread, int>;
  __shared__ union {
    typename Reduce::TempStorage reduce;
    typename Sort::TempStorage sort;
  } temp;
  __shared__ int shift, bits;
  ScoreType local = 0;
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    if (scores[j] != UINT64_MAX) local |= scores[j] - low;
  }
  const auto varying = Reduce(temp.reduce).Reduce(local, MergeScoreBits{});
  if (threadIdx.x == 0) {
    shift = varying ? __ffsll(varying) - 1 : 0;
    bits = varying ? 64 - __clzll(varying) - shift : 0;
  }
  __syncthreads();
  if (bits >= 32) return false;
  const uint32_t sentinel = uint32_t{1} << bits;
  uint32_t narrow[kSlotsPerThread];
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    narrow[j] = scores[j] == UINT64_MAX ? sentinel :
        static_cast<uint32_t>((scores[j] - low) >> shift);
  Sort(temp.sort).SortBlockedToStriped(narrow, slots, 0, bits + 1);
  if (threadIdx.x < kShortList) {
    const int64_t at = bid * kShortList + threadIdx.x;
    ranked.slots[at] = slots[0];
    ranked.scores[at] = narrow[0] == sentinel ? UINT64_MAX :
        low + (ScoreType(narrow[0]) << shift);
  }
  return true;
}

// Each warp reads four independent 512-byte stripes. For a full Adam row
// adjacent stripes belong to the weight and both optimizer moment vectors.
template <bool Placement, int Stripes>
__device__ void read_cache_prefix(CacheReadPrefix prefix, int64_t live) {
  constexpr int warps = kThreads / 32, rows_per_warp = 4;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t total = prefix.live_rows(live);
  // A longer placement has more time to overlap host reads. Let it take
  // three quarters of the prefix when the live input exceeds two prefixes.
  const int64_t ranked = Stripes == 3 ? total * 2 / 3 :
      (live > 2 * prefix.rows ? total / 4 : total / 2);
  const int64_t start = Placement ? ranked : 0;
  const int64_t rows = Placement ? total - ranked : ranked;
  for (int64_t first = int64_t(blockIdx.x) * warps * rows_per_warp + warp;
       first < rows * Stripes; first += int64_t(prefix.blocks) * warps * rows_per_warp) {
    CacheTransfer transfers[rows_per_warp];
#pragma unroll
    for (int j = 0; j < rows_per_warp; ++j) {
      const int64_t stripe = first + j * warps;
      const int64_t row = stripe / Stripes;
      const uint4 *source = row < rows ? reinterpret_cast<const uint4 *>(prefix.sources[start + row]) : nullptr;
      transfers[j].src = source ? source + (stripe % Stripes) * 32 : nullptr;
      transfers[j].dst = row < rows ? prefix.staged + (start * Stripes + stripe) * 32 : nullptr;
    }
    copy_cache_transfers<32>(transfers, lane);
  }
}

// Reader blocks stay off the placement worklist so PCIe latency cannot
// delay placement of the keys owned by the first blocks.
template <typename Table, typename Traits, typename... Args>
__global__ void place_cache_with_reads(CacheReadPrefix prefix,
                                      int64_t bound, const int64_t *count,
                                      const int64_t *backing_count, Args... args) {
  const int64_t live = counted_limit(count, bound);
  if (blockIdx.x < prefix.blocks) {
    if (live >= kMinOrderedVictims && !*backing_count) {
      if (prefix.wide) read_cache_prefix<true, 3>(prefix, live);
      else read_cache_prefix<true, 1>(prefix, live);
    }
    return;
  }
  insert_and_evict_body<Table, Traits, RankedCacheLru>(args..., prefix.blocks);
}

template <bool ReadPrefix, typename Table>
__global__ void rank_cache_victims(Table table, const int32_t *pins, int *sizes,
                                   int64_t bound, const int64_t *count, int64_t buckets,
                                   RankedCacheLru ranked, const int64_t *backing_count,
                                   int64_t *status, CacheReadPrefix prefix) {
  int64_t bid = blockIdx.x;
  const int64_t n = counted_limit(count, bound);
  if constexpr (ReadPrefix) {
    if (bid < prefix.blocks) {
      // Preparation has already initialized and staged mixed batches.
      if (n >= kMinOrderedVictims && !*backing_count) {
        if (prefix.wide) read_cache_prefix<false, 3>(prefix, n);
        else read_cache_prefix<false, 1>(prefix, n);
      }
      return;
    }
    bid -= prefix.blocks;
  }
  if (bid == 0 && threadIdx.x < 4)
    status[threadIdx.x] = threadIdx.x == 3 ? *backing_count : 0;
  if (!n) return;
  // A small live prefix can sit in a very large capacity-sized key buffer.
  // Skip scanning the whole table when even one candidate per bucket would
  // exceed the live batch.
  if (ranked.limit == kShortList && n < buckets) {
    if (threadIdx.x == 0) ranked.tickets[bid] = ranked.limit;
    return;
  }
  // When few keys arrive per bucket, most partially filled buckets admit
  // their requests in empty slots. If a concentrated or concurrent insert
  // fills a bucket, exhausted tickets select the exact current LRU fallback.
  if (ranked.limit == kShortList && n < 8 * buckets) {
    __shared__ int has_space;
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> used(sizes[bid]);
      has_space = used.load(cuda::memory_order_relaxed) < kBucketSize;
      if (has_space) ranked.tickets[bid] = ranked.limit;
    }
    __syncthreads();
    if (has_space) return;
  }
  if (threadIdx.x == 0) ranked.tickets[bid] = 0;
  using Bucket = typename Table::BucketType;
  using Sort = cub::BlockRadixSort<ScoreType, kThreads, kSlotsPerThread, int>;
  __shared__ typename Sort::TempStorage temp;
  ScoreType scores[kSlotsPerThread];
  int slots[kSlotsPerThread];
  auto bucket = table[bid];
  const int64_t base = bid * kBucketSize;
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    int slot = threadIdx.x * kSlotsPerThread + j;
    auto key = reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(slot))
                   ->load(cuda::std::memory_order_relaxed);
    const bool pinned = pins[base + slot] > 0;
    const bool available =
        !pinned && (Bucket::is_valid(key) || key == Bucket::reclaimed_key());
    slots[j] = slot;
    scores[j] = available ? *bucket.reduction_score(slot) : UINT64_MAX;
  }
  if (ranked.limit == kShortList) {
    ScoreType low;
    if (select_short_lru(scores, slots, ranked, bid, low) ||
        rank_short_lru(scores, slots, ranked, bid, low))
      return;
  }
  // Equal timestamps preserve the scalar reducer's physical slot tie-break.
  Sort(temp).SortBlockedToStriped(scores, slots);
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    const int rank = j * kThreads + threadIdx.x;
    if (rank < ranked.limit) {
      const int64_t at = bid * ranked.limit + rank;
      ranked.slots[at] = slots[j];
      ranked.scores[at] = scores[j];
    }
  }
}

} // namespace

std::optional<EvictionResult> try_ranked_cache_reservation(
    const CacheLookupMap &map, at::Tensor sizes, at::Tensor overflow_sizes,
    at::Tensor keys, at::Tensor tids, at::Tensor count, at::Tensor backing_count,
    at::Tensor status, CacheReadPrefix prefix) {
  const auto &[storage, offsets, capacity, pins, overflow, overflow_capacity,
               overflow_offsets, words, global_caps] = map;
  const int64_t n = keys.numel(), buckets = sizes.numel();
  // Ranking work and memory are proportional to the cache, so use it only
  // when the input can touch a substantial fraction of the slots.
  if (capacity != kBucketSize || words != 1 || n < 4 * kBucketSize ||
      buckets <= 0 || buckets > n / 16)
    return std::nullopt;
  const int limit = buckets <= (2 * n) / kBucketSize ? kBucketSize : kShortList;
  const auto index_options = tids.options();
  auto tickets = at::empty({buckets}, index_options);
  auto slots = at::empty({buckets * limit}, sizes.options());
  auto ranked_scores = at::empty({buckets * limit}, index_options);
  RankedCacheLru ranked{
      limit, reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
      slots.data_ptr<int>(),
      reinterpret_cast<ScoreType *>(ranked_scores.data_ptr())};
  auto indices = at::empty({n}, index_options);
  auto evicted_keys = at::empty_like(keys), evicted_slots = at::empty_like(indices);
  auto evicted_scores = at::empty_like(indices), evicted_tids = at::empty_like(tids);
  auto locks = at::empty_like(indices);
  auto evicted = status.narrow(0, 1, 1);
  const auto *live = count.data_ptr<int64_t>();
  const int64_t tables = offsets.numel() - 1;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  DISPATCH_KEY_TYPE(get_data_type(keys), Key, [&] {
    using Table = LinearBucketTable<LinearBucket<Key>>;
    constexpr int lanes_per_probe = 32;
    using Traits = InsertKernelTraits<kThreads, lanes_per_probe, 1, 1, 8,
                                      ScorePolicyType::GlobalTimer, false, true, true>;
    Table table(storage.data_ptr<uint8_t>(), buckets, capacity, words,
                global_caps ? global_caps->data_ptr<int64_t>() : nullptr);
    Table ovf(overflow.data_ptr<uint8_t>(), tables, overflow_capacity, words);
    auto *pins_ptr = pins.data_ptr<int32_t>();
    auto **key_slots = reinterpret_cast<Key **>(locks.data_ptr());
    auto *status_ptr = status.data_ptr<int64_t>();
    auto launch_rank = [&](auto read_prefix) {
      constexpr bool read = decltype(read_prefix)::value;
      const auto blocks = buckets + (read ? prefix.blocks : 0);
      rank_cache_victims<read><<<blocks, kThreads, 0, stream>>>(
          table, pins_ptr, sizes.data_ptr<int>(), n, live, buckets, ranked, backing_count.data_ptr<int64_t>(), status_ptr, prefix);
    };
    if (prefix.blocks) launch_rank(std::true_type{});
    else launch_rank(std::false_type{});
    constexpr int keys_per_block = kThreads / lanes_per_probe;
    const auto grid = counted_grid((n + keys_per_block - 1) / keys_per_block, kThreads);
    auto place = [&](auto... args) {
      if (prefix.blocks) {
        place_cache_with_reads<Table, Traits><<<grid + prefix.blocks, kThreads, 0, stream>>>(
            prefix, n, live, backing_count.data_ptr<int64_t>(), args...,
            uint64_t{0}, live, status_ptr, RefusedOutput::PackedStatus, ranked);
      } else {
        table_insert_and_evict_kernel<Table, Traits, RankedCacheLru><<<grid, kThreads, 0, stream>>>(
            args..., live, status_ptr, RefusedOutput::PackedStatus, ranked);
      }
    };
    place(table, offsets.data_ptr<int64_t>(), sizes.data_ptr<int>(), n, keys.data_ptr<Key>(),
          tids.data_ptr<int64_t>(), nullptr, indices.data_ptr<IndexType>(), nullptr, nullptr,
          key_slots, evicted.data_ptr<CounterType>(), evicted_keys.data_ptr<Key>(),
          evicted_scores.data_ptr<int64_t>(), evicted_slots.data_ptr<IndexType>(),
          evicted_tids.data_ptr<int64_t>(), pins_ptr, ovf, overflow_sizes.data_ptr<int>(),
          pins_ptr + buckets * capacity, overflow_offsets.data_ptr<int64_t>());
    table_unlock_kernel<Table><<<table_grid_size(n, kThreads), kThreads, 0, stream>>>(
        table, n, keys.data_ptr<Key>(), key_slots, live);
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  return EvictionResult{indices, evicted, evicted_keys, evicted_slots,
                        evicted_scores, evicted_tids};
}
} // namespace dyn_emb
