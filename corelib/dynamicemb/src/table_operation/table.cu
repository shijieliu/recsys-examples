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

#include "../cache_batch.cuh"
#include "../cache_row_copy.cuh"
#include "../segment_offsets.cuh"
#include "jit/jit_link.h"
#include "kernels.cuh"
#include "table.cuh"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda/atomic>

#include "../hbm_sequence_read.cuh"

namespace dyn_emb {

std::vector<at::Tensor> table_partition(at::Tensor storage,
                                        std::vector<torch::Dtype> dtypes,
                                        int64_t bucket_capacity,
                                        int64_t num_buckets) {

  int64_t num_types = dtypes.size();
  std::vector<at::Tensor> result;
  result.reserve(num_types);

  std::vector<int> bytes_offset;
  std::vector<int> bucket_bytes_offset;

  bytes_offset.reserve(num_types + 1);
  bucket_bytes_offset.reserve(num_types + 1);

  bytes_offset.push_back(0);
  bucket_bytes_offset.push_back(0);

  for (int64_t i = 0; i < num_types; i++) {
    auto scalar_type = static_cast<torch::ScalarType>(dtypes[i]);
    auto dtype_bytes = get_size(scalar_type);
    auto offset = bytes_offset.back() + dtype_bytes;
    bytes_offset.push_back(offset);

    auto array_bytes = dtype_bytes * bucket_capacity;
    auto array_offset = bucket_bytes_offset.back() + array_bytes;
    bucket_bytes_offset.push_back(array_offset);
  }

  int64_t bucket_bytes = bucket_bytes_offset.back();
  if (bucket_bytes * num_buckets != storage.numel() * storage.element_size()) {
    throw std::runtime_error(
        "Storage size mismatched with bucket_bytes * num_buckets");
  }

  for (int64_t i = 0; i < num_types; i++) {
    int64_t stride = bucket_bytes / (bytes_offset[i + 1] - bytes_offset[i]);
    void *raw_data = storage.data_ptr() + bucket_capacity * bytes_offset[i];
    result.push_back(at::from_blob(raw_data, {num_buckets, bucket_capacity},
                                   {stride, 1},
                                   storage.options().dtype(dtypes[i])));
  }
  return result;
}

std::vector<at::Tensor> tensor_partition(at::Tensor input,
                                         std::vector<int64_t> byte_range,
                                         std::vector<torch::Dtype> dtypes) {
  int num_partition = byte_range.size() - 1;
  std::vector<at::Tensor> result;
  result.reserve(num_partition);
  for (int i = 0; i < num_partition; i++) {
    auto raw_data = input.data_ptr() + byte_range[i];
    int64_t partition_size = byte_range[i + 1] - byte_range[i];
    auto scalar_type = static_cast<torch::ScalarType>(dtypes[i]);
    partition_size = partition_size / get_size(scalar_type);
    result.push_back(at::from_blob(raw_data, {partition_size},
                                   input.options().dtype(dtypes[i])));
  }
  return result;
}

// The caller owns the table access gate and supplies distinct training keys.
// Concurrent optimizer kernels may release pins, so increments remain atomic.
__global__ void probe_gated_hbm_keys(LinearBucketTable<LinearBucket<int64_t>> table,
                                    const int64_t *keys, const int64_t *ranges, int64_t tables,
                                    const int64_t *buckets, const int64_t *row_map, int32_t *pins,
                                    int64_t bound, int64_t *tids, int64_t *slots, int64_t *rows,
                                    bool *found) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= counted_limit(ranges + tables, bound)) return;
  const int64_t t = tables == 1 ? 0 : binary_search_upper_bound(ranges, tables, i);
  const int64_t key = keys[i];
  int64_t slot = -1, row = -1;
  using Bucket = LinearBucket<int64_t>;
  using Table = LinearBucketTable<Bucket>;
  if (Bucket::is_valid(key)) {
    const auto hash = Table::hash(key);
    int64_t bid = 0, begin = 0, size = 0;
    table.home_bucket(buckets, t, hash, &bid, &begin, &size);
    if (size) {
      auto bucket = table[bid];
      auto pos = find_packed_slot<128>(bucket, key, hash, row_map + bid * 128);
      if (pos >= 0) {
        using Policy = ScorePolicy<ScorePolicyType::GlobalTimer>;
        Policy::update(bucket.scores(pos), Policy::get(nullptr, 0));
        auto flat = bid * 128 + pos;
        slot = (bid - begin) * 128 + pos;
        row = row_map[flat];
        CUDA_KERNEL_ASSERT(row >= 0);
        ::atomicAdd(pins + flat, 1);
      }
    }
  }
  tids[i] = t;
  slots[i] = slot;
  rows[i] = row;
  found[i] = slot >= 0;
}

auto probe_hbm_training(const at::Tensor &keys, const at::Tensor &ranges,
                        const BackingLookupMap &map, const at::Tensor &pins,
                        std::optional<int64_t> host_num_valid) {
  const auto &[storage, offsets, width, row_map, words, caps] = map;
  const auto dev = keys.device();
  const auto tables = ranges.numel() - 1;
  const int64_t n = keys.numel(), slots_n = pins.numel();
  constexpr auto slot_bytes = sizeof(int64_t) + sizeof(DigestType) + sizeof(ScoreType);
  TORCH_CHECK(keys.is_cuda() && keys.is_contiguous() && keys.dim() == 1 &&
                  keys.scalar_type() == at::kLong && tables > 0,
              "expected CUDA int64 unique keys and table offsets");
  TORCH_CHECK(width == 128 && words == 1 && row_map && slots_n % width == 0 &&
                  storage.numel() % slot_bytes == 0 && storage.numel() / slot_bytes == slots_n,
              "expected 128-slot, single-score HBM buckets with one row and pin per slot");
  const auto check = [&](const at::Tensor &v, at::ScalarType type, int64_t count, const char *name) {
    TORCH_CHECK(v.device() == dev && v.dim() == 1 && v.is_contiguous() &&
                    v.scalar_type() == type && v.numel() == count, "invalid ", name);
  };
  check(ranges, at::kLong, tables + 1, "unique offsets");
  check(offsets, at::kLong, tables + 1, "bucket offsets");
  check(storage, at::kByte, storage.numel(), "hash storage");
  check(*row_map, at::kLong, slots_n, "slot-to-row map");
  check(pins, at::kInt, slots_n, "reference counters");
  if (caps) check(*caps, at::kLong, tables, "global capacities");
  const auto bound = std::clamp<int64_t>(host_num_valid.value_or(n), 0, n);
  c10::cuda::CUDAGuard guard(dev);
  auto slots = at::empty_like(keys), rows = at::empty_like(keys), tids = at::empty_like(keys);
  auto found = at::empty({n}, keys.options().dtype(at::kBool));
  if (bound) {
    using Table = LinearBucketTable<LinearBucket<int64_t>>;
    Table table(storage.data_ptr<uint8_t>(), slots_n / width, width, words,
                caps ? caps->data_ptr<int64_t>() : nullptr);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    probe_gated_hbm_keys<<<(bound + 255) / 256, 256, 0, stream>>>(
        table, keys.data_ptr<int64_t>(), ranges.data_ptr<int64_t>(), tables,
        offsets.data_ptr<int64_t>(), row_map->data_ptr<int64_t>(), pins.data_ptr<int32_t>(),
        bound, tids.data_ptr<int64_t>(), slots.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
        found.data_ptr<bool>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(tids, slots, rows, found);
}

namespace {

__global__ void release_hbm_owners(const unsigned long long *saved,
                                   const int64_t *live, int n, int *pins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || i >= *live)
    return;
  const auto code = saved[i];
  if (code != ~0ull && (code >> 63))
    ::atomicSub(pins + ((code >> 32) & 0x7fffffffu), 1);
}
void release_claimed_hbm_hits(at::Tensor saved, at::Tensor live,
                              at::Tensor pins) {
  auto stream = at::cuda::getCurrentCUDAStream(saved.device().index());
  release_hbm_owners<<<(saved.numel() + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const unsigned long long *>(saved.data_ptr()),
      live.data_ptr<int64_t>(), saved.numel(), pins.data_ptr<int>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// The status transfer precedes the wide row gather on the caller's stream.
// A hit-only caller can set up autograd while the output copy is running.
template <int Lanes>
__global__ void gather_claimed_rows(const int64_t *warp_bases,
                                   const uint64_t *saved, const int64_t *ranges,
                                   int tables, int64_t range_stride, EvalTier tier,
                                   uint8_t *out, const int *missing) {
  if (*missing)
    return;
  const int64_t i =
      (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / Lanes;
  if (i >= missing[1])
    return;
  const int lane = threadIdx.x % Lanes;
  int64_t base = warp_bases[i / 32];
  if (!base) {
    const int tid = binary_search_upper_bound(ranges, tables + 1, i, range_stride);
    base = tier.ptrs[tid];
  }
  const uint64_t row = uint32_t(saved[i]);
  const auto *src = reinterpret_cast<const uint8_t *>(base) + row * tier.value_dim * 4;
  auto *dst = out + i * 512;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (!(reinterpret_cast<uintptr_t>(src) & 15)) {
    copy_streamed_eval_512<Lanes>(src, dst, lane);
    return;
  }
#endif
  copy_cache_region(src, dst, 512, lane, Lanes);
}

// Bitmap initialization is already ordered before the first slot claim.
// One block also probes a stratified sample while the other blocks clear it.
__global__ void clear_and_sample_hbm_rows(EvalTier tier, const uint64_t *keys,
                                          const int64_t *ranges, int tables,
                                          int64_t stride, int64_t capacity,
                                          int *bits, int64_t words, int *status,
                                          int *host_status, HbmBucketGeometry *geometry) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < words)
    bits[i] = 0;
  for (int64_t t = i; t < tables; t += int64_t(gridDim.x) * blockDim.x) {
    const auto begin = tier.buckets[t];
    const auto count = tier.buckets[t + 1] - begin;
    const auto global = tier.table.global_capacities_;
    const uint64_t capacity =
        global && global[t] > 0 ? global[t] : count * 128;
    geometry[t] = {uint64_t(begin), uint64_t(count), capacity,
                   capacity ? UINT64_MAX / capacity : 0,
                   count ? UINT64_MAX / uint64_t(count) : 0};
  }
  if (blockIdx.x != 0)
    return;
  const int64_t live = min(capacity, ranges[tables * stride]);
  bool absent = false;
  if (live > 0) {
    // A digest absent from its whole bucket proves the key is missing.
    // A matching digest is only a hint; the full probe checks the key and row.
    // Each warp reads all 128 digest bytes for one stratified occurrence.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t at = (int64_t(2 * warp + 1) * live) / 16;
    const int tid = binary_search_upper_bound(ranges, tables + 1, at, stride);
    const auto key = keys[at];
    auto hash = Table::hash(key);
    int64_t bucket, begin, cap;
    tier.table.home_bucket(tier.buckets, tid, hash, &bucket, &begin, &cap);
    if (cap && Table::BucketType::is_valid(key)) {
      const auto *digest =
          reinterpret_cast<const uint32_t *>(tier.table[bucket].digests(0));
      const auto target = Table::BucketType::digest_to_vector(
          Table::BucketType::hashcode_to_digest(hash));
      absent = !__any_sync(0xffffffff, __vcmpeq4(digest[lane], target) != 0);
    } else {
      absent = true;
    }
  }
  const int skip = __syncthreads_or(absent);
  if (threadIdx.x == 0) {
    if (skip && host_status) {
      cuda::atomic_ref<int, cuda::thread_scope_system>(host_status[0])
          .store(2, cuda::std::memory_order_release);
      cuda::atomic_ref<int, cuda::thread_scope_system>(host_status[1])
          .store(live, cuda::std::memory_order_release);
    }
    status[2] = skip;
    status[0] = skip ? 2 : 0;
    status[1] = live;
  }
}

// Geometry and the tiny host status buffer are reused under the table gate.
struct HbmClaimPlan {
  EvalMap tensors;
  at::Tensor pins;
  EvalTier tier;
  at::Tensor host;
  at::cuda::CUDAEvent ready{cudaEventDisableTiming};
  int tables;
  at::Tensor geometry;
  int *mapped_status{nullptr};
  HbmClaimPlan(EvalMap map, at::Tensor counters)
      : tensors(std::move(map)), pins(std::move(counters)),
        tier(eval_tier(tensors, pins.device(),
                       std::get<0>(std::get<1>(tensors)).numel())),
        host(at::empty(
            {2}, at::TensorOptions().dtype(at::kInt).pinned_memory(true))),
        tables(static_cast<int>(std::get<0>(std::get<1>(tensors)).numel())) {
    c10::cuda::CUDAGuard guard(pins.device());
    geometry = at::empty(
        {tables, int64_t(sizeof(HbmBucketGeometry) / sizeof(int64_t))},
        pins.options().dtype(at::kLong));
    cudaPointerAttributes attributes{};
    C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, host.data_ptr()));
    mapped_status = static_cast<int *>(attributes.devicePointer);
    TORCH_CHECK(tables > 0 && pins.scalar_type() == at::kInt &&
                pins.is_contiguous() && pins.numel() < INT32_MAX &&
                tier.table.bucket_capacity_ == 128 && !tier.value_dims &&
                tier.emb_dim == 128 && (tier.value_dim == 128 || tier.value_dim == 384));
  }
};
auto claim_hbm_sequence(HbmClaimPlan &plan, at::Tensor keys, at::Tensor ranges,
                        int64_t range_step) {
  c10::cuda::CUDAGuard guard(keys.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto &pins = plan.pins;
  const int64_t n = keys.numel(), words = (pins.numel() + 31) / 32;
  TORCH_CHECK(keys.device() == pins.device() &&
              ranges.device() == keys.device() &&
              keys.scalar_type() == at::kLong && keys.is_contiguous() &&
              n > 0 && ranges.dim() == 1 && range_step > 0 &&
              ranges.numel() - 1 == plan.tables * range_step);
  auto scratch = at::empty({words + 3}, pins.options());
  auto *missing = scratch.data_ptr<int>() + words;
  plan.host.data_ptr<int>()[0] = 0;
  clear_and_sample_hbm_rows<<<std::max<int64_t>(1, (words + 255) / 256), 256, 0,
                              stream>>>(
      plan.tier, reinterpret_cast<const uint64_t *>(keys.data_ptr()),
      ranges.data_ptr<int64_t>(), plan.tables, ranges.stride(0) * range_step, n,
      scratch.data_ptr<int>(), words, missing, plan.mapped_status,
      reinterpret_cast<HbmBucketGeometry *>(plan.geometry.data_ptr()));
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  // Allocate every per-call result before the first kernel that can take a pin.
  auto output = at::empty({n, 128}, keys.options().dtype(at::kFloat));
  auto saved = at::empty_like(keys);
  auto warp_bases = at::empty({(n + 31) / 32}, keys.options());
  // Both status words have a single GPU writer. The caller reads them only
  // after the probe's completion event; the gate serializes plan reuse.
  lookup_hbm_embedding_rows_kernel<true, true, true>
      <<<(n + 127) / 128, 128, 0, stream>>>(
          plan.tier, reinterpret_cast<const uint64_t *>(keys.data_ptr()),
          ranges.data_ptr<int64_t>(), nullptr, n, 4, nullptr, nullptr, nullptr,
          0, plan.tables, ranges.stride(0) * range_step,
          warp_bases.data_ptr<int64_t>(), nullptr,
          reinterpret_cast<uint32_t *>(scratch.data_ptr()),
          pins.data_ptr<int>(),
          reinterpret_cast<unsigned long long *>(saved.data_ptr()), missing,
          plan.mapped_status,
          reinterpret_cast<const HbmBucketGeometry *>(plan.geometry.data_ptr()));
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (!plan.mapped_status)
    C10_CUDA_CHECK(cudaMemcpyAsync(plan.host.data_ptr(), missing,
                                   2 * sizeof(int), cudaMemcpyDeviceToHost,
                                   stream));
  plan.ready.record(stream);
  constexpr int gather_threads = 128, lanes = 16;
  constexpr int rows_per_block = gather_threads / lanes;
  gather_claimed_rows<lanes><<<(n + rows_per_block - 1) / rows_per_block, gather_threads, 0, stream>>>(
      warp_bases.data_ptr<int64_t>(), reinterpret_cast<const uint64_t *>(saved.data_ptr()),
      ranges.data_ptr<int64_t>(), plan.tables, ranges.stride(0) * range_step,
      plan.tier, reinterpret_cast<uint8_t *>(output.data_ptr()), missing);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  plan.ready.synchronize();
  return std::make_tuple(output, saved, plan.host.data_ptr<int>()[0] != 0,
                         plan.host.data_ptr<int>()[1], scratch,
                         plan.host.data_ptr<int>()[0] == 2);
}

__global__ void collect_claimed_hits(const uint64_t *saved,
                                     const int64_t *inverse,
                                     const int64_t *live, int n,
                                     const int64_t *buckets,
                                     const int64_t *tids, int64_t *slots,
                                     int64_t *rows, bool *found) {
  const int i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || i >= *live)
    return;
  const uint64_t s = saved[i];
  if (s == ~0ull || !(s >> 63))
    return;
  const int64_t uid = inverse[i];
  found[uid] = true;
  slots[uid] = int64_t((s >> 32) & 0x7fffffffu) - 128 * buckets[tids[uid]];
  rows[uid] = uint32_t(s);
}
auto collect_hbm_hits(at::Tensor saved, at::Tensor inverse, at::Tensor live,
                      at::Tensor buckets, at::Tensor tids) {
  auto slots = at::full_like(inverse, -1);
  auto rows = at::full_like(inverse, -1);
  auto found = at::zeros_like(inverse, inverse.options().dtype(at::kBool));
  auto stream = at::cuda::getCurrentCUDAStream();
  collect_claimed_hits<<<(saved.numel() + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint64_t *>(saved.data_ptr()),
      inverse.data_ptr<int64_t>(), live.data_ptr<int64_t>(), saved.numel(),
      buckets.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
      slots.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
      found.data_ptr<bool>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(tids, slots, rows, found);
}
} // namespace
} // namespace dyn_emb

namespace py = pybind11;

void bind_table_operation(py::module &m) {
  m.def("claim_hbm_sequence", &dyn_emb::claim_hbm_sequence);
  py::class_<dyn_emb::HbmClaimPlan>(m, "HbmClaimPlan")
      .def(py::init<dyn_emb::EvalMap, at::Tensor>());
  m.def("collect_hbm_hits", &dyn_emb::collect_hbm_hits);

  m.def("release_claimed_hbm_hits", &dyn_emb::release_claimed_hbm_hits);

  m.def("probe_hbm_training", &dyn_emb::probe_hbm_training,
        "Probe distinct keys under the training table gate, refresh timestamps and pin hits.",
        py::arg("unique_keys"), py::arg("unique_offsets"), py::arg("map"),
        py::arg("pins"), py::arg("host_num_valid") = py::none());

  m.def("tensor_partition", &dyn_emb::tensor_partition,
        "split the tensor into several sub-partitions.", py::arg("input"),
        py::arg("byte_range"), py::arg("dtypes"));

  m.def("table_partition", &dyn_emb::table_partition,
        "split the tensor into several sub-partitions.", py::arg("storage"),
        py::arg("dtypes"), py::arg("bucket_capacity"), py::arg("num_buckets"));

  m.def("table_lookup", &dyn_emb::table_lookup, "lookup the table",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("keys"), py::arg("table_ids"),
        py::arg("score_input"), py::arg("policy_type"),
        py::arg("ovf_storage") = py::none(), py::arg("ovf_bucket_capacity") = 0,
        py::arg("ovf_output_offsets") = py::none(), py::arg("num_scores") = 1,
        py::arg("table_global_capacities") = py::none(),
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("lookup_in_cache", &dyn_emb::lookup_in_cache,
        R"doc(Probe the cache for segmented keys and atomically pin each hit.

Return (miss_in_cache, slots, table_ids), each of shape (keys.numel(),).
In the live prefix, miss_in_cache is true and slots is -1 for a miss.
A hit has a table-local slot (including overflow) and a false miss flag.
table_ids identifies the input segment for both hits and misses.

The live length is the minimum of keys.numel(), key_table_offsets[-1],
and each supplied bound (host_num_valid, num_valid), clamped at zero.
Outputs beyond the live length are undefined.)doc",
        py::arg("keys"), py::arg("key_table_offsets"), py::arg("table_storage"),
        py::arg("table_bucket_offsets"), py::arg("bucket_capacity"),
        py::arg("counter"), py::arg("ovf_storage"), py::arg("ovf_bucket_capacity"),
        py::arg("ovf_output_offsets"), py::arg("score_input"),
        py::arg("policy_type"), py::arg("num_scores") = 1,
        py::arg("table_global_capacities") = py::none(), py::kw_only(),
        py::arg("num_valid") = py::none(), py::arg("host_num_valid") = py::none());

  m.def("table_insert", &dyn_emb::table_insert, "insert into the table",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("keys"),
        py::arg("table_ids"), py::arg("score_input"), py::arg("policy_type"),
        py::arg("counter"), py::arg("insert_results") = py::none(),
        py::arg("score_output") = py::none(), py::arg("num_scores") = 1,
        py::arg("score_fn_key") = 0,
        py::arg("table_global_capacities") = py::none(),
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_insert_collect_evicted", &dyn_emb::table_insert_collect_evicted,
        "insert into the table, retaining evicted (key, table_id)",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("keys"),
        py::arg("table_ids"), py::arg("score_input"), py::arg("policy_type"),
        py::arg("counter"), py::arg("insert_results") = py::none(),
        py::arg("score_output") = py::none(), py::arg("num_scores") = 1,
        py::arg("score_fn_key") = 0,
        py::arg("table_global_capacities") = py::none(),
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_insert_and_evict", &dyn_emb::table_insert_and_evict,
        "insert into the table", py::arg("table_storage"),
        py::arg("table_bucket_offsets"), py::arg("bucket_capacity"),
        py::arg("bucket_sizes"), py::arg("keys"), py::arg("table_ids"),
        py::arg("score_input"), py::arg("policy_type"), py::arg("counter"),
        py::arg("insert_results") = py::none(),
        py::arg("score_output") = py::none(),
        py::arg("ovf_storage") = py::none(), py::arg("ovf_bucket_capacity") = 0,
        py::arg("ovf_bucket_sizes") = py::none(),
        py::arg("ovf_counter") = py::none(),
        py::arg("ovf_output_offsets") = py::none(), py::arg("num_scores") = 1,
        py::arg("score_fn_key") = 0, py::arg("refused") = py::none(),
        py::arg("table_global_capacities") = py::none(),
        py::kw_only(), py::arg("num_valid") = py::none(), py::arg("insert_status") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_erase", &dyn_emb::table_erase, "erase keys from the table",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("keys"),
        py::arg("table_ids"), py::arg("indices") = py::none(),
        py::arg("num_scores") = 1,
        py::arg("table_global_capacities") = py::none(),
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_export_batch", &dyn_emb::table_export_batch,
        "export items[offset, offset + batch) from the table",
        py::arg("table_storage"), py::arg("bucket_capacity"), py::arg("batch"),
        py::arg("offset"), py::arg("key_dtype"),
        py::arg("threshold") = py::none(), py::arg("table_begin") = 0,
        py::arg("num_scores") = 1, py::arg("score_index") = 0);

  m.def("table_erase_by_score", &dyn_emb::table_erase_by_score,
        "erase the keys of the slots [begin, end) whose score is below the "
        "threshold, sparing slots a ref counter pins; adds [erased, spared] to "
        "counts",
        py::arg("table_storage"), py::arg("key_dtype"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("counter"),
        py::arg("threshold"), py::arg("begin"), py::arg("end"),
        py::arg("num_scores"), py::arg("score_index"), py::arg("counts"),
        py::call_guard<py::gil_scoped_release>());

  m.def("table_count_matched", &dyn_emb::table_count_matched,
        "count number of items in the table whose scores >= threshold",
        py::arg("table_storage"), py::arg("key_dtype"),
        py::arg("bucket_capacity"), py::arg("threshold"), py::arg("begin") = -1,
        py::arg("end") = -1, py::arg("num_scores") = 1,
        py::arg("score_index") = 0);

  m.def("table_copy_score_blocks", &dyn_emb::table_copy_score_blocks,
        "copy all score words for aligned (src_slot, dst_slot) pairs between "
        "two tables (used by rehash to preserve multi-word LruLfu scores)",
        py::arg("src_storage"), py::arg("src_bucket_capacity"),
        py::arg("dst_storage"), py::arg("dst_bucket_capacity"),
        py::arg("num_scores"), py::arg("src_bkt_begin"), py::arg("dst_bkt_begin"),
        py::arg("src_slots"), py::arg("dst_slots"), py::arg("key_dtype"));

  m.def("table_gather_score_blocks", &dyn_emb::table_gather_score_blocks,
        "gather all score words at the given slots into a [n, num_scores] tensor",
        py::arg("table_storage"), py::arg("bucket_capacity"),
        py::arg("num_scores"), py::arg("bkt_begin"), py::arg("slots"),
        py::arg("key_dtype"));

  m.def("table_scatter_score_blocks", &dyn_emb::table_scatter_score_blocks,
        "scatter a [n, num_scores] score block into the given slots",
        py::arg("table_storage"), py::arg("bucket_capacity"),
        py::arg("num_scores"), py::arg("bkt_begin"), py::arg("slots"),
        py::arg("values"), py::arg("key_dtype"));

  m.def("table_scatter_keys_at_slots", &dyn_emb::table_scatter_keys_at_slots,
        "write (key, score words) at exact table-relative slots; returns "
        "(status, same_key) where status is the slot written or -1 when the "
        "key's home bucket does not contain that slot",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("keys"),
        py::arg("table_ids"), py::arg("slots"), py::arg("scores"),
        py::arg("num_scores") = 1,
        py::arg("table_global_capacities") = py::none());

  m.def("bucketize_keys", &dyn_emb::bucketize_keys,
        "bucketize input keys into a dense tensor, and return the output keys, "
        "buckets offset, inverse indices. num_buckets must equal "
        "table_bucket_offsets[-1] (total bucket count across tables).",
        py::arg("keys"), py::arg("table_ids"), py::arg("table_bucket_offsets"),
        py::arg("num_buckets"), py::arg("bucket_capacity"),
        py::arg("table_global_capacities") = py::none());

  m.def("table_update_counter_with_layout",
        &dyn_emb::table_update_counter_with_layout,
        "update counters at per-table slot indices (conversion done in kernel)",
        py::arg("counter"), py::arg("slot_indices"), py::arg("delta"),
        py::arg("table_bucket_offsets"), py::arg("bucket_capacity"),
        py::arg("main_capacity"), py::arg("num_tables"),
        py::arg("table_ids") = py::none(),
        py::arg("overflow_output_offsets") = py::none(),
        py::arg("overflow_bucket_capacity") = 0,
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_resolve_rows", &dyn_emb::table_resolve_rows,
        "map table-relative hash slots to the value rows they own, "
        "allocating the next row of the table for a slot without one when "
        "allocate is set (asserting it is below the table's row limit)",
        py::arg("rows"), py::arg("row_counters"), py::arg("row_limits"),
        py::arg("table_bucket_offsets"), py::arg("bucket_capacity"),
        py::arg("slots"), py::arg("table_ids"), py::arg("allocate"),
        py::kw_only(), py::arg("num_valid") = py::none(),
        py::arg("host_num_valid") = py::none());

  m.def("table_collect_reclaimed_rows", &dyn_emb::table_collect_reclaimed_rows,
        "rows owned by the reclaimed slots of a bucket range; num_rows is "
        "how many there are",
        py::arg("keys"), py::arg("rows"), py::arg("bkt_begin"),
        py::arg("bkt_end"), py::arg("bucket_capacity"), py::arg("num_rows"));

  m.def("table_place_reclaimed_rows", &dyn_emb::table_place_reclaimed_rows,
        "place carried rows into free slots of a bucket range, marking the "
        "slots reclaimed (key and digest)",
        py::arg("keys"), py::arg("digests"), py::arg("rows"),
        py::arg("carried"), py::arg("bkt_begin"), py::arg("bkt_end"),
        py::arg("bucket_capacity"));

  m.def("table_restore_reclaimed_slots",
        &dyn_emb::table_restore_reclaimed_slots,
        "restore the reclaimed slots named by [n, 2] (slot, row), "
        "owning their rows, on a replica; a live key still in a slot is erased",
        py::arg("table_storage"), py::arg("table_bucket_offsets"),
        py::arg("bucket_capacity"), py::arg("bucket_sizes"), py::arg("rows"),
        py::arg("slot_index"), py::arg("table_id"), py::arg("num_scores"),
        py::arg("key_dtype"));

  // --- LruLfu eviction JIT (see jit_link.h) ---
  m.def(
      "demb_set_lex_fatbin",
      [](py::bytes lex) {
        std::string lex_s = lex;
        dyn_emb::demb_set_lex_fatbin(lex_s.data(), lex_s.size());
      },
      "Register the packaged default (Lex) LruLfu evict fatbin.",
      py::arg("lex"));
  m.def(
      "demb_register_score_function",
      [](int64_t key, py::bytes ltoir, py::bytes custom, int cc_major,
         int cc_minor) {
        std::string ltoir_s = ltoir, custom_s = custom;
        dyn_emb::demb_register_score_function(key, ltoir_s.data(),
                                              ltoir_s.size(), custom_s.data(),
                                              custom_s.size(), cc_major,
                                              cc_minor);
      },
      "Link a numba user_score_fn LTO-IR into the custom evict fatbin and cache "
      "it under key.",
      py::arg("key"), py::arg("ltoir"), py::arg("custom"), py::arg("cc_major"),
      py::arg("cc_minor"));

  py::enum_<dyn_emb::ScorePolicyType>(m, "ScorePolicy")
      .value("CONST", dyn_emb::ScorePolicyType::Const)
      .value("ASSIGN", dyn_emb::ScorePolicyType::Assign)
      .value("ACCUMULATE", dyn_emb::ScorePolicyType::Accumulate)
      .value("GLOBAL_TIMER", dyn_emb::ScorePolicyType::GlobalTimer)
      .value("LRU_LFU", dyn_emb::ScorePolicyType::LruLfu)
      .value("FLAG", dyn_emb::ScorePolicyType::Flag)
      .export_values();

  py::enum_<dyn_emb::InsertResult>(m, "InsertResult")
      .value("INSERT", dyn_emb::InsertResult::Insert)
      .value("RECLAIM", dyn_emb::InsertResult::Reclaim)
      .value("ASSIGN", dyn_emb::InsertResult::Assign)
      .value("EVICT", dyn_emb::InsertResult::Evict)
      .value("DUPLICATED", dyn_emb::InsertResult::Duplicated)
      .value("BUSY", dyn_emb::InsertResult::Busy)
      .value("ILLEGAL", dyn_emb::InsertResult::Illegal)
      .value("INIT", dyn_emb::InsertResult::Init)
      .export_values();
}
