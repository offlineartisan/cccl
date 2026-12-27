// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda/cmath>

#include "cccl_rattle.h"

template <typename Fn>
static double median_us(Fn&& fn, int rounds = 25) {
  volatile uint64_t sink = 0;
  for (int i = 0; i < 3; ++i) sink += fn();
  std::vector<double> times;
  times.reserve(rounds);
  for (int r = 0; r < rounds; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t s = fn();
    const auto t1 = std::chrono::steady_clock::now();
    sink += s;
    times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(times.begin(), times.end());
  return times[rounds / 2];
}

int main() {
  constexpr size_t N = 50000;
  std::vector<uint32_t> p32(N), d32(N), q32(N), r32(N);
  std::vector<uint32_t> p64(N);
  std::vector<uint64_t> d64(N), q64(N), r64(N);
  uint64_t rng = 0xdeadbeefcafebabeULL;
  auto next_u64 = [&]() {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };
  for (size_t i = 0; i < N; ++i) {
    uint64_t v = next_u64();
    uint32_t x = static_cast<uint32_t>(v) | 3u;
    if ((x & (x - 1)) == 0) x |= 1u;
    d32[i] = x;
    p32[i] = static_cast<uint32_t>(32 + cuda::ilog2(x));
    uint64_t y = v | 3ULL;
    if ((y & (y - 1)) == 0) y |= 1ULL;
    d64[i] = y;
    p64[i] = static_cast<uint32_t>(64 + cuda::ilog2(y));
  }

  const double rb32 = median_us([&]() {
    cccl_divmod_pow2_u32_batch_base(p32.data(), N, d32.data(), N, q32.data(), N, r32.data(), N, N);
    return static_cast<uint64_t>(q32[N - 1] ^ r32[N - 1]);
  });
  const double ro32 = median_us([&]() {
    cccl_divmod_pow2_u32_batch_opt(p32.data(), N, d32.data(), N, q32.data(), N, r32.data(), N, N);
    return static_cast<uint64_t>(q32[N - 1] ^ r32[N - 1]);
  });
  const double cpp32 = median_us([&]() {
    uint64_t s = 0;
    for (size_t i = 0; i < N; ++i) {
      cuda::fast_mod_div<uint32_t> f(d32[i]);
      s += 1000000000u / f;
    }
    return s;
  });

  const double rb64 = median_us([&]() {
    cccl_divmod_pow2_u64_batch_base(p64.data(), N, d64.data(), N, q64.data(), N, r64.data(), N, N);
    return q64[N - 1] ^ r64[N - 1];
  });
  const double ro64 = median_us([&]() {
    cccl_divmod_pow2_u64_batch_opt(p64.data(), N, d64.data(), N, q64.data(), N, r64.data(), N, N);
    return q64[N - 1] ^ r64[N - 1];
  });
  const double cpp64 = median_us([&]() {
    uint64_t s = 0;
    for (size_t i = 0; i < N; ++i) {
      cuda::fast_mod_div<uint64_t> f(d64[i]);
      s += 1000000000000ULL / f;
    }
    return s;
  });

  std::printf("50k calls (median of 25 rounds):\n");
  std::printf("  u32: rattle-base=%8.1f us | rattle-opt=%6.1f us (%6.1fx) | cpp-fmd=%8.1f us\n",
              rb32, ro32, rb32 / ro32, cpp32);
  std::printf("  u64: rattle-base=%8.1f us | rattle-opt=%6.1f us (%6.1fx) | cpp-fmd=%8.1f us\n",
              rb64, ro64, rb64 / ro64, cpp64);
  return 0;
}
