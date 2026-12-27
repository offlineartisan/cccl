// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
extern "C" uint64_t shipped(const uint32_t*, int), candidate(const uint32_t*, int);
int main()
{
  std::mt19937 rng(123);
  uint32_t dims[50000];
  for (auto& x : dims)
  {
    x = 3 + rng() % 97;
  }
  double t[2][25];
  auto fn      = {shipped, candidate};
  uint64_t ref = shipped(dims, 12500);
  for (int r = -4; r < 25; r++)
  {
    for (int j = 0; j < 2; j++)
    {
      int k      = (r + j) & 1;
      auto start = std::chrono::steady_clock::now();
      auto v     = fn.begin()[k](dims, 12500);
      auto end   = std::chrono::steady_clock::now();
      assert(v == ref);
      if (r >= 0)
      {
        t[k][r] = std::chrono::duration<double, std::micro>(end - start).count();
      }
    }
  }
  for (auto& a : t)
  {
    std::sort(a, a + 25);
    printf("%.2f %.2f %.2f us\n", a[0], a[12], a[24]);
  }
}
