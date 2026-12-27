// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CCCL_RATTLE_H
#define CCCL_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Preconditions for scalar entry points:
// - `power < 2 * N` where N is the bit-width (8, 16, 32, 64)
// - `divisor > 0`
// - `out_ptr != NULL` and `out_len >= 2` (writes out[0] = quotient, out[1] = remainder)
void cccl_divmod_pow2_u8_base(uint32_t power, uint8_t divisor, uint8_t* out_ptr, size_t out_len);
void cccl_divmod_pow2_u8_opt(uint32_t power, uint8_t divisor, uint8_t* out_ptr, size_t out_len);

void cccl_divmod_pow2_u16_base(uint32_t power, uint16_t divisor, uint16_t* out_ptr, size_t out_len);
void cccl_divmod_pow2_u16_opt(uint32_t power, uint16_t divisor, uint16_t* out_ptr, size_t out_len);

void cccl_divmod_pow2_u32_base(uint32_t power, uint32_t divisor, uint32_t* out_ptr, size_t out_len);
void cccl_divmod_pow2_u32_opt(uint32_t power, uint32_t divisor, uint32_t* out_ptr, size_t out_len);

void cccl_divmod_pow2_u64_base(uint32_t power, uint64_t divisor, uint64_t* out_ptr, size_t out_len);
void cccl_divmod_pow2_u64_opt(uint32_t power, uint64_t divisor, uint64_t* out_ptr, size_t out_len);

// Preconditions for batch entry points:
// - All pointers non-NULL, non-aliasing, with lengths >= n
// - For each i < n: powers[i] < 64 (u32) or < 128 (u64), and divisors[i] > 0
void cccl_divmod_pow2_u32_batch_base(
    const uint32_t* powers_ptr, size_t powers_len,
    const uint32_t* divisors_ptr, size_t divisors_len,
    uint32_t* out_q_ptr, size_t out_q_len,
    uint32_t* out_r_ptr, size_t out_r_len,
    size_t n);

void cccl_divmod_pow2_u32_batch_opt(
    const uint32_t* powers_ptr, size_t powers_len,
    const uint32_t* divisors_ptr, size_t divisors_len,
    uint32_t* out_q_ptr, size_t out_q_len,
    uint32_t* out_r_ptr, size_t out_r_len,
    size_t n);

void cccl_divmod_pow2_u64_batch_base(
    const uint32_t* powers_ptr, size_t powers_len,
    const uint64_t* divisors_ptr, size_t divisors_len,
    uint64_t* out_q_ptr, size_t out_q_len,
    uint64_t* out_r_ptr, size_t out_r_len,
    size_t n);

void cccl_divmod_pow2_u64_batch_opt(
    const uint32_t* powers_ptr, size_t powers_len,
    const uint64_t* divisors_ptr, size_t divisors_len,
    uint64_t* out_q_ptr, size_t out_q_len,
    uint64_t* out_r_ptr, size_t out_r_len,
    size_t n);

#ifdef __cplusplus
}
#endif

#endif // CCCL_RATTLE_H
