# Flow Ledger — `NVIDIA/cccl` (`cuda::fast_mod_div::__divmod_pow2`)

## 1. Rules & Policy Audit (Step 1)
- **Upstream:** `NVIDIA/cccl` (`main` @ `c84e972`)
- **License:** Root mixed permissive; `fast_modulo_division.h` and `fast_modulo_division.pass.cpp` are `Apache-2.0 WITH LLVM-exception`. `rattle-opt` MAY be published on the fork.
- **AI policy:** `docs/contributors/index.rst:201-205` — explicitly welcomes AI tools; requires clear motivation, benchmarks, and tests.
- **Issue-first rule:** `.github/PULL_REQUEST_TEMPLATE.md` has a comment suggesting a corresponding issue (`<!-- Every PR should have a corresponding issue... -->`), not a hard block; standalone description provided.
- **Open overlapping PRs:** None touching `fast_modulo_division.h` (`#11901` only uses `fast_mod_div` in CUB histogram).
- **Formatter:** `.clang-format` / `clang-format` (`v22.1.5` in pre-commit, `23.1.5` local).

## 2. Frozen Golden Oracle & Shipped Baselines (Step 1)
- **Golden oracle (20,361 cases across `int8`/`uint8`/`int16`/`uint16`/`int32`/`uint32`/`int64`/`uint64`):**
  - SHA-256: `b95d98718dd885dcf94915d16c46b4e7baaacd78032b2de00062c64eb28bcf79`
  - Independent Python arbitrary-precision check: `20361 / 20361` exact matches (`0` mismatches).
- **Existing upstream test suite (`fast_modulo_division.pass.cpp`):**
  - `g++ 16.2.1 -O3 -std=c++17`: PASS
  - `clang++ 23.1.5 -O3 -std=c++17`: PASS
  - `nvcc 13.5 -O3 -std=c++17 -arch=sm_75`: PASS
- **Shipped baseline on AMD Ryzen 9 7900X3D (x86-64 Linux, pinned CPU 0, median of 25 rounds, 50k scalar / 12.5k 4D setups):**
  - GCC 16.2.1 (`-O3 -std=c++17`):
    - `fast_mod_div<uint8_t>` : `1107.0 us`
    - `fast_mod_div<uint16_t>`: `3069.7 us`
    - `fast_mod_div<uint32_t>`: `11891.5 us`
    - `fast_mod_div<int32_t>` : `23108.5 us`
    - `fast_mod_div<uint64_t>`: `45932.6 us`
    - `fast_mod_div<int64_t>` : `31770.9 us`
    - `cub 4D mdspan u32` (`sub_sizes_fast_mod_div` + `extents_fast_mod_div`): `8172.3 us`
    - `cub 4D mdspan i64` (`sub_sizes_fast_mod_div` + `extents_fast_mod_div`): `9504.9 us`
    - `tensor_iter 4D u64` (`__extents_fast_div_mod`): `9494.6 us`
  - Clang 23.1.5 (`-O3 -std=c++17`):
    - `fast_mod_div<uint8_t>` : `5850.0 us`
    - `fast_mod_div<uint16_t>`: `18517.5 us`
    - `fast_mod_div<uint32_t>`: `30531.4 us`
    - `fast_mod_div<int32_t>` : `31861.9 us`
    - `fast_mod_div<uint64_t>`: `53435.7 us`
    - `fast_mod_div<int64_t>` : `78298.8 us`
    - `cub 4D mdspan u32`     : `10610.3 us`
    - `cub 4D mdspan i64`     : `20238.0 us`
    - `tensor_iter 4D u64`    : `25361.2 us`
- **GPU prototype benchmark on NVIDIA GeForce RTX 2080 Ti (`nvcc 13.5 -O3 -std=c++17 -arch=sm_75`, 8.39M compute-bound calls):**
  - `u32`: upstream `1219.4 us` -> wide(`uint64_t`) `126.6 us` (`9.63x`), 23 regs vs 22 regs, 0 spills.
  - `u64`: upstream `3749.1 us` -> `__uint128_t` mulsub `177.0 us` (`21.18x`, 30 regs, 0 spills); note `__uint128_t` `%` does NOT fuse with `/` in NVCC (`440.2 us`, 38 regs vs `268.6 us`, 30 regs for mulsub in isolated noinline test!).

## 3. Rattle Proofs & FFI Parity (Steps 2–3)

## 4. Native Backport, Multi-Target Verification & Complete Cost (Step 4)

## Resume measurements

The CCCL constructor calls the helper for signed inputs and for unsigned non-powers of two. CUB DeviceFor calls both sub_sizes_fast_mod_div and extents_fast_mod_div. The benchmark measures that setup and one coordinate computation per dimension. It does not time a CUDA launch or steady-state division in isolation.

On Ryzen 9 7900X3D, x86-64 Linux, CPU 0, -O3 -std=c++17, the benchmark alternated unmodified and candidate arms over 12,500 rank-four uint32 extents (each dimension 3 through 99), four warmups then 25 rounds. Checksums matched. GCC 16.2.1 medians were 6131.29 to 224.94 microseconds, 6240.76 to 240.06, and 6538.30 to 258.12. Clang 23.1.5 medians were 8142.46 to 392.28 and 7226.76 to 399.89 microseconds. Discarded the first Clang run because weak CUB symbols coalesced. Rename both arms' weak symbols with objcopy before linking. GCC emitted no weak CUB definitions. GCC object text fell from 2123 to 1344 bytes and stack from 160 to 56 bytes. Clang text fell from 2765 to 1711 bytes and stack stayed at 200 bytes. These figures apply to the benchmark wrapper.

The original target test passed with GCC and Clang, and the candidate also passed with GCC ASan/UBSan and NVCC sm_75. Disabling int128 with the default x86 long double failed in unrelated floating point storage. Adding -mlong-double-64 let the no-int128 fallback test pass. The C++ FFI harness passed against both headers for all eight signed/unsigned widths, 4080 exhaustive u8 cases and 4096 pairs each for the u32/u64 batch paths. The joined shared object is a test artifact outside the proof. Its only ud2 instructions are in runtime _panic and _overflow.

Bazel checked //base:cccl_base_test //opt:cccl_opt_test //:cccl_bridge with default proved libraries and no axiom declarations. Replacing the first bit by zero in each restoring loop or changing each wide numerator to zero failed the theorem checks. Restored both files and reran successfully. The native suite rejected a zero numerator, a quotient off by one and addition instead of subtraction in the remainder. The last mutation needed the new 251 / 7 regression. On RTX 2080 Ti, NVCC 13.5 -O3 -std=c++17 -arch=sm_75 tested 1048576 u32 and 1048576 u64 division/remainder pairs against native arithmetic, zero differences. Device checks used 20 / 32 registers with zero stack and spills.
