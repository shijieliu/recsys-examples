// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <vector>
#if defined(__x86_64__) && defined(__linux__)
#include <immintrin.h>
#endif

namespace {
bool supports_host_writes() {
#if defined(__x86_64__) && defined(__linux__)
  return __builtin_cpu_supports("avx512f");
#else
  return false;
#endif
}

struct HostTable {
  uint8_t *base;
  int64_t rows;
};

#if defined(__x86_64__) && defined(__linux__)
__attribute__((target("avx512f")))
void scatter_rows(const std::vector<HostTable> &tables, const int64_t *locations,
                  const uint8_t *values, int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    const auto tid = locations[2 * i], row = locations[2 * i + 1];
    if (tid < 0 || static_cast<uint64_t>(tid) >= tables.size() ||
        row < 0 || row >= tables[tid].rows) continue;
    auto *dst = reinterpret_cast<__m512i *>(tables[tid].base + row * 512);
    for (int j = 0; j < 8; ++j) {
      _mm512_stream_si512(dst + j, _mm512_loadu_si512(values + i * 512 + j * 64));
    }
  }
  // Drain this thread's non-temporal stores before any subsequent device
  // launch, event publication, or release of the table access gate.
  _mm_sfence();
}
#endif

bool scatter_hybrid_host_rows(const std::vector<at::Tensor> &tables,
                              const at::Tensor &locations, const at::Tensor &values) {
#if defined(__x86_64__) && defined(__linux__)
  if (!supports_host_writes()) return false;
  TORCH_CHECK(locations.device().is_cpu() && locations.scalar_type() == at::kLong &&
              locations.dim() == 2 && locations.size(1) == 2 && locations.is_contiguous(),
              "expected contiguous CPU (table, row) pairs");
  TORCH_CHECK(values.device().is_cpu() && values.scalar_type() == at::kFloat &&
              values.dim() == 2 && values.size(1) == 128 && values.size(0) == locations.size(0) &&
              values.is_contiguous(), "expected one contiguous FP32 D128 row per location");
  std::vector<HostTable> mapped;
  mapped.reserve(tables.size());
  for (const auto &t : tables) {
    if (!t.is_cuda() || !t.is_contiguous() || t.scalar_type() != at::kFloat || t.numel() % 128)
      return false;
    cudaPointerAttributes attributes{};
    C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, t.data_ptr()));
    if (attributes.type != cudaMemoryTypeHost || !attributes.hostPointer ||
        (reinterpret_cast<uintptr_t>(attributes.hostPointer) & 63)) return false;
    mapped.push_back({static_cast<uint8_t *>(attributes.hostPointer), t.numel() / 128});
  }
  scatter_rows(mapped, locations.data_ptr<int64_t>(),
               static_cast<const uint8_t *>(values.data_ptr()), locations.size(0));
  return true;
#else
  return false;
#endif
}
} // namespace

void bind_hybrid_host_write(pybind11::module &m) {
  m.attr("_supports_hybrid_host_writes") = supports_host_writes();
  m.def("_scatter_hybrid_host_rows", &scatter_hybrid_host_rows,
        pybind11::call_guard<pybind11::gil_scoped_release>());
}
