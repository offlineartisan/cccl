// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <cub/detail/mdspan_utils.cuh>

#include <cstdint>
extern "C" uint64_t ARM(const uint32_t* dims, int n)
{
  uint64_t sum = 0;
  for (int i = 0; i < n; ++i)
  {
    auto p = dims + 4 * i;
    cuda::std::dextents<uint32_t, 4> e(p[0], p[1], p[2], p[3]);
    auto seq = cuda::std::make_index_sequence<4>{};
    auto a   = cub::detail::sub_sizes_fast_mod_div<true>(e, seq);
    auto b   = cub::detail::extents_fast_mod_div(e, seq);
    for (int j = 0; j < 4; ++j)
    {
      sum += (123456789u / a[j]) % b[j];
    }
  }
  return sum;
}
