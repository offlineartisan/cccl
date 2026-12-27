// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda/cmath>
#include <cuda/std/limits>

#include "cccl_rattle.h"

namespace {

template <typename T>
void verify_fast_mod_div_vs_rattle(const char* label) {
  using U = cuda::std::make_unsigned_t<T>;
  constexpr int num_bits = sizeof(T) * 8;
  constexpr int digits = cuda::std::numeric_limits<T>::digits;
  constexpr T max_v = cuda::std::numeric_limits<T>::max();

  std::vector<T> divs;
  for (int i = 1; i <= 65 && i <= static_cast<int>(max_v < 65 ? max_v : 65); ++i) {
    divs.push_back(static_cast<T>(i));
  }
  for (int b = 1; b < digits; ++b) {
    const U p = U{1} << b;
    if (p - 1 >= 1 && p - 1 <= static_cast<U>(max_v)) divs.push_back(static_cast<T>(p - 1));
    if (p <= static_cast<U>(max_v)) divs.push_back(static_cast<T>(p));
    if (p + 1 <= static_cast<U>(max_v)) divs.push_back(static_cast<T>(p + 1));
  }
  divs.push_back(static_cast<T>(max_v - 1));
  divs.push_back(max_v);

  uint64_t rng = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(num_bits);
  auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };
  for (int i = 0; i < 1000; ++i) {
    U v = static_cast<U>(next_u64()) & static_cast<U>(max_v);
    if (v == 0) v = 1;
    divs.push_back(static_cast<T>(v));
  }

  for (T d : divs) {
    const U ud = static_cast<U>(d);
    const cuda::fast_mod_div<T> fmd(d);

    // Check Rattle base == Rattle opt at the exact power used by fast_mod_div
    int power = 0;
    if constexpr (cuda::std::is_signed_v<T>) {
      power = num_bits + cuda::ceil_ilog2(d) - 1;
    } else if (!cuda::is_power_of_two(d)) {
      power = num_bits + cuda::ilog2(d);
    } else {
      power = cuda::ilog2(d);
    }

    U rb[2] = {0, 0};
    U ro[2] = {0, 0};
    if constexpr (sizeof(U) == 1) {
      cccl_divmod_pow2_u8_base(static_cast<uint32_t>(power), ud, rb, 2);
      cccl_divmod_pow2_u8_opt(static_cast<uint32_t>(power), ud, ro, 2);
    } else if constexpr (sizeof(U) == 2) {
      cccl_divmod_pow2_u16_base(static_cast<uint32_t>(power), ud, rb, 2);
      cccl_divmod_pow2_u16_opt(static_cast<uint32_t>(power), ud, ro, 2);
    } else if constexpr (sizeof(U) == 4) {
      cccl_divmod_pow2_u32_base(static_cast<uint32_t>(power), ud, rb, 2);
      cccl_divmod_pow2_u32_opt(static_cast<uint32_t>(power), ud, ro, 2);
    } else if constexpr (sizeof(U) == 8) {
      cccl_divmod_pow2_u64_base(static_cast<uint32_t>(power), ud, rb, 2);
      cccl_divmod_pow2_u64_opt(static_cast<uint32_t>(power), ud, ro, 2);
    }
    assert(rb[0] == ro[0]);
    assert(rb[1] == ro[1]);
    const auto numerator = static_cast<__uint128_t>(1) << power;
    assert(rb[0] == static_cast<U>(numerator / ud));
    assert(rb[1] == static_cast<U>(numerator % ud));

    // Verify fast_mod_div division & modulo on edge dividends
    const T vals[] = {
      T{0}, T{1}, static_cast<T>(d - 1), d,
      d < max_v ? static_cast<T>(d + 1) : max_v,
      static_cast<T>(max_v - 1), max_v
    };
    for (T v : vals) {
      assert(v / fmd == v / d);
      assert(v % fmd == v % d);
      const auto qr = cuda::div(v, fmd);
      assert(qr.first == v / d);
      assert(qr.second == v % d);
    }
  }
  std::printf("  [PASS] %-8s (%zu divisors: Rattle vs wide reference, C++ division vs native)\n",
              label, divs.size());
}

} // namespace

int main() {
  // 1. Exhaustive u8 (all 255 divisors x all 16 powers = 4080 pairs)
  for (uint32_t p = 0; p < 16; ++p) {
    for (uint32_t d = 1; d <= 255; ++d) {
      uint8_t b[2] = {0, 0}, o[2] = {0, 0};
      cccl_divmod_pow2_u8_base(p, static_cast<uint8_t>(d), b, 2);
      cccl_divmod_pow2_u8_opt(p, static_cast<uint8_t>(d), o, 2);
      const uint32_t num = uint32_t{1} << p;
      assert(b[0] == o[0] && b[1] == o[1]);
      assert(b[0] == static_cast<uint8_t>(num / d));
      assert(b[1] == static_cast<uint8_t>(num % d));
    }
  }
  std::printf("  [PASS] exhaustive u8 (4080/4080 pairs exact)\n");

  // 2. Per-type parity against C++ cuda::fast_mod_div
  verify_fast_mod_div_vs_rattle<int8_t>("int8");
  verify_fast_mod_div_vs_rattle<uint8_t>("uint8");
  verify_fast_mod_div_vs_rattle<int16_t>("int16");
  verify_fast_mod_div_vs_rattle<uint16_t>("uint16");
  verify_fast_mod_div_vs_rattle<int32_t>("int32");
  verify_fast_mod_div_vs_rattle<uint32_t>("uint32");
  verify_fast_mod_div_vs_rattle<int64_t>("int64");
  verify_fast_mod_div_vs_rattle<uint64_t>("uint64");

  // 3. Batch FFI parity (u32 and u64, 4096 elements)
  constexpr size_t N = 4096;
  std::vector<uint32_t> p32(N), d32(N), qb32(N), rb32(N), qo32(N), ro32(N);
  std::vector<uint32_t> p64(N);
  std::vector<uint64_t> d64(N), qb64(N), rb64(N), qo64(N), ro64(N);
  uint64_t rng = 0x123456789abcdefULL;
  auto next_u64 = [&]() {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };
  for (size_t i = 0; i < N; ++i) {
    uint32_t x = static_cast<uint32_t>(next_u64()) | 3u;
    d32[i] = x;
    p32[i] = static_cast<uint32_t>(32 + cuda::ilog2(x));
    uint64_t y = next_u64() | 3ULL;
    d64[i] = y;
    p64[i] = static_cast<uint32_t>(64 + cuda::ilog2(y));
  }
  cccl_divmod_pow2_u32_batch_base(p32.data(), N, d32.data(), N, qb32.data(), N, rb32.data(), N, N);
  cccl_divmod_pow2_u32_batch_opt(p32.data(), N, d32.data(), N, qo32.data(), N, ro32.data(), N, N);
  cccl_divmod_pow2_u64_batch_base(p64.data(), N, d64.data(), N, qb64.data(), N, rb64.data(), N, N);
  cccl_divmod_pow2_u64_batch_opt(p64.data(), N, d64.data(), N, qo64.data(), N, ro64.data(), N, N);
  for (size_t i = 0; i < N; ++i) {
    assert(qb32[i] == qo32[i] && rb32[i] == ro32[i]);
    assert(qb64[i] == qo64[i] && rb64[i] == ro64[i]);
  }
  std::printf("  [PASS] batch u32 & u64 FFI (4096/4096 pairs exact)\n");
  std::printf("ALL FFI PARITY TESTS PASSED\n");
  return 0;
}
