# Target Sheet — `NVIDIA/cccl` (`cuda::fast_mod_div::__divmod_pow2`)

## 1. Repository & Upstream Policy

- **Upstream repository:** `https://github.com/NVIDIA/cccl`
- **Base branch:** `main` (HEAD at analysis start: `c84e972`)
- **Root license:** Mixed permissive (`LICENSE`: libcu++ is `Apache-2.0 WITH LLVM-exception`, Thrust is `Apache-2.0`, CUB is `BSD-3-Clause`).
- **Target file licenses (SPDX verified):**
  - `libcudacxx/include/cuda/__cmath/fast_modulo_division.h`: `Apache-2.0 WITH LLVM-exception`
  - `libcudacxx/test/libcudacxx/cuda/cmath/fast_modulo_division.pass.cpp`: `Apache-2.0 WITH LLVM-exception`
  - `libcudacxx/include/cuda/std/__type_traits/make_nbit_int.h`: `Apache-2.0 WITH LLVM-exception`
  - `libcudacxx/include/cuda/std/cstdint`: `Apache-2.0 WITH LLVM-exception`
- **Copyleft status:** Permissive (`Apache-2.0 WITH LLVM-exception`). Publishing `rattle-opt` on the fork is permitted.
- **AI policy (quoted from `docs/contributors/index.rst:201-205`):**
  > "We welcome the use of AI tools to assist in code authoring and code review. However, the (human) CCCL maintainers must understand a contribution and its impact in order to own and maintain it. As the author, motivate your change and help the reviewer build a mental model of it, for example with drawings, benchmarks, or additional tests and documentation."
- **PR rules & template:** `.github/PULL_REQUEST_TEMPLATE.md` (`## Description`, `closes`, `## Checklist`). PR title is included in the CHANGELOG. No DCO `Signed-off-by` check in `.github/workflows/`.
- **Formatter:** `clang-format` (`.pre-commit-config.yaml` pins `v22.1.5`; local `clang-format 23.1.5` checked against `.clang-format`).
- **Coding conventions (`docs/cccl/development/coding_conventions.rst`):**
  - C++17 minimum for `libcudacxx/include/cuda/`.
  - Explicit header inclusions (no relying on transitive includes): add `#include <cuda/std/__type_traits/make_nbit_int.h>` and `#include <cuda/std/cstdint>`.
  - Full qualification (`::cuda::std::uint64_t`, `::cuda::std::__make_nbit_uint_t`).
  - Internal names prefixed with `__`.
  - Use CCCL macros (`_CCCL_HAS_INT128()`, `_CCCL_API`, `_CCCL_ASSERT`).
- **Work in flight:** `gh pr list --repo NVIDIA/cccl --search fast_modulo_division --state all` returned 1 open PR (`#11901`, "[cub] Use fast division for privatized histogram scaling"), which consumes `cuda::fast_mod_div` without touching `fast_modulo_division.h`. Zero open PRs conflict with `fast_modulo_division.h`.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 Host (GCC) | Double-width `uint32_t`/`uint64_t`/`__uint128_t` | `g++ 16.2.1 -O3 -std=c++17` | N/A (exact integer) | Minimal (`<= 64 B`) | Native run |
| Linux x86-64 Host (Clang) | Double-width `uint32_t`/`uint64_t`/`__uint128_t` | `clang++ 23.1.5 -O3 -std=c++17` | N/A (exact integer) | Minimal (`<= 64 B`) | Native run |
| Linux x86-64 + CUDA GPU | Double-width `uint32_t`/`uint64_t`/`__uint128_t` | `nvcc 13.5 -O3 -std=c++17 -arch=sm_75` (RTX 2080 Ti) | N/A (exact integer) | 0 bytes device stack frame, 0 spills | Native GPU run |
| No-`__int128` path (Windows MSVC / CUDA Tile simulation) | Double-width `N <= 32`, restoring loop `N >= 64` | `g++`/`clang++`/`nvcc` with `-DCCCL_DISABLE_INT128_SUPPORT` | N/A (exact integer) | Minimal | Native run (emulated macro) |
| ARM64 Linux (`aarch64`) | Double-width `uint32_t`/`uint64_t`/`__uint128_t` | `zig cc -target aarch64-linux-musl -O3` | N/A (exact integer) | Minimal | Emulated (`qemu-aarch64-static`, correctness only) |
| Windows MSVC x64 / NVRTC / Tile | Double-width `N <= 32`, restoring loop `N >= 64` | MSVC / NVRTC | N/A | N/A | Not tested natively (CI covers; fallback tested via `-DCCCL_DISABLE_INT128_SUPPORT`) |

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests |
|---|---|---|---|---|
| `_CCCL_HAS_INT128()` | `1` on Linux GCC/Clang/NVCC/NVRTC, `0` on MSVC & Tile | None (exact integer identity) | Enables `__uint128_t` fast path for 64-bit divisors (`sizeof == 8`) | `fast_modulo_division.pass.cpp` |
| `CCCL_DISABLE_INT128_SUPPORT` | Undefined (`_CCCL_HAS_INT128() == 1` on Linux) | None (exact integer identity) | Forces 64-bit divisors onto the restoring-loop fallback | Tested explicitly in our matrix |
| `_DivisorIsNeverOne` template param | `false` | Skips `divisor == 1` guard in signed `operator/` | Constructor still calls `__divmod_pow2` identically | `fast_modulo_division.pass.cpp` (`test_divisor_is_never_one`) |

## 4. Shipped-Build Impact Truth Table

Every shipped caller that constructs `cuda::fast_mod_div<T>` executes `fast_mod_div::__divmod_pow2` (except unsigned power-of-2 divisors, which return early):
- `libcudacxx/include/cuda/__cmath/fast_modulo_division.h:80,92` (`cuda::fast_mod_div<T>` constructor, host and device)
- `cub/cub/detail/mdspan_utils.cuh:62,72,82` (`sub_sizes_fast_mod_div`, `extents_fast_mod_div`) -> called in `cub/cub/device/device_for.cuh:1303-1304` on every `cub::DeviceFor::ForEachInExtents` launch
- `libcudacxx/include/cuda/__mdspan/__copy/tensor_iterator.h:46,58,96` (`__extents_fast_div_mod`, `__tensor_coord_iterator`)
- `cub/benchmarks/bench/scan/applications/P1/rabin-karp-second-fingerprinting.cu:260`

Who sees no change:
- Unsigned power-of-2 divisors (already return early before calling `__divmod_pow2`).
- 128-bit divisors (`__int128_t`, `__uint128_t`) and 64-bit divisors on platforms without `__int128` (`_CCCL_HAS_INT128() == 0`, e.g., Windows MSVC, CUDA Tile), which continue to execute the existing restoring binary division loop unchanged.
- `operator/` and `operator%` after construction (the precomputed `__multiplier`, `__shift`, and `__add` fields are bit-identical).

## 5. Numerical & API Contract

- **Regime:** **Regime A** (exact unsigned integer arithmetic over $\mathbb{N}$, 0 LSB / exact equality).
- **Contract of `__divmod_pow2(power, divisor)`:**
  - Preconditions: $0 \le \text{power} < 2N$, $1 \le \text{divisor} < 2^N$ where $N \in \{8, 16, 32, 64, 128\}$.
  - Postcondition:
    - $\text{quotient} = \lfloor 2^{\text{power}} / \text{divisor} \rfloor \bmod 2^N$
    - $\text{remainder} = 2^{\text{power}} \bmod \text{divisor}$
  - In particular, for the 64-bit modular mul-sub remainder formula: since $2^{\text{power}} = q_{\text{true}} \cdot d + r$ with $0 \le r < d < 2^{64}$ and $q = q_{\text{true}} \bmod 2^{64}$, reducing modulo $2^{64}$ yields
    $$((2^{\text{power}} \bmod 2^{64}) - (q \cdot d \bmod 2^{64})) \bmod 2^{64} = r.$$
- **Two references:**
  1. Previous implementation (frozen golden oracle SHA-256 `b95d98718dd885dcf94915d16c46b4e7baaacd78032b2de00062c64eb28bcf79`, 20,361 `(v, d, q, r)` cases across `int8`..`uint64`, plus exhaustive 8-bit/16-bit and targeted 128-bit checks).
  2. Independent reference: Python arbitrary-precision integer arithmetic (`v // d`, `v % d`, `(1 << p) // d`, `(1 << p) % d`).

## 6. Stack Frame Budget

- All functions in `fast_modulo_division.h` are small scalar integer routines (`<= 64 B` stack on host; `0 B` device stack frame and `0` register spills on `sm_75`).
- Hard fail threshold: any touched function frame growing by `> 4 KB` or introducing GPU local-memory spills.

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle_opt/`):** Proved 0-axiom Rattle kernels (`cccl_base`, `cccl_opt`, `cccl_bridge`) establishing exact Regime A equivalence between the bit-by-bit restoring binary division loop and the double-width / modular mul-sub algorithms for 8-bit, 16-bit, 32-bit, and 64-bit widths, plus direct C++ FFI parity & benchmark harness.
- **Native C++ / CUDA backport:** Clean, idiomatic C++17 change in `libcudacxx/include/cuda/__cmath/fast_modulo_division.h` (zero Rattle dependency). The Rattle proofs cover only the separate x86-64 Linux Rattle kernels in `rattle_opt/`, never the C++/CUDA backport.
