/**********************************************************************************/
/* This file is part of spla project                                              */
/* https://github.com/SparseLinearAlgebra/spla                                    */
/**********************************************************************************/
/* MIT License                                                                    */
/*                                                                                */
/* Copyright (c) 2023 SparseLinearAlgebra                                         */
/*                                                                                */
/* Permission is hereby granted, free of charge, to any person obtaining a copy   */
/* of this software and associated documentation files (the "Software"), to deal  */
/* in the Software without restriction, including without limitation the rights   */
/* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell      */
/* copies of the Software, and to permit persons to whom the Software is          */
/* furnished to do so, subject to the following conditions:                       */
/*                                                                                */
/* The above copyright notice and this permission notice shall be included in all */
/* copies or substantial portions of the Software.                                */
/*                                                                                */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     */
/* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,       */
/* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE    */
/* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER         */
/* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,  */
/* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  */
/* SOFTWARE.                                                                      */
/**********************************************************************************/

#ifndef SPLA_BLOCK_RADIX_SORT_CL
#define SPLA_BLOCK_RADIX_SORT_CL

#include "common_def.cl"

#define SPLA_BLOCK_RADIX_BITS 4u
#define SPLA_BLOCK_RADIX_DIGITS 16u
#define SPLA_BLOCK_RADIX_COUNTER_LANES 8u
#define SPLA_BLOCK_RADIX_COUNTER_LANES_LOG 3u
#define SPLA_BLOCK_RADIX_PACKING_RATIO 2u
#define SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES 9u
#define SPLA_BLOCK_RADIX_RAKING_SEGMENT 9u

#define SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(name, key_type, payload_type, threads, slots) \
    typedef union {                                                                        \
        struct {                                                                           \
            union {                                                                        \
                ushort digit_counters[SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES][threads][SPLA_BLOCK_RADIX_PACKING_RATIO]; \
                uint   raking_grid[threads][SPLA_BLOCK_RADIX_RAKING_SEGMENT];             \
            } aliasable;                                                                   \
            uint scan_storage[threads];                                                    \
        } radix;                                                                           \
        struct {                                                                           \
            key_type     keys[slots];                                                      \
            payload_type payloads[slots];                                                  \
        } exchange;                                                                        \
    } name;

#define SPLA_DEFINE_BLOCK_RADIX_SORT(func, scratch_type, key_type, payload_type, threads, items, exchange_addr, slots) \
    static void func(volatile __local scratch_type* scratch,                                                        \
                     key_type                          keys[items],                                                  \
                     payload_type                      payloads[items],                                              \
                     const uint                        sort_bits,                                                    \
                     const uint                        thread_id) {                                                  \
        uint ranks[items];                                                                                          \
        uint digits[items];                                                                                         \
        uint prefixes[items];                                                                                       \
                                                                                                                    \
        for (uint bit = 0u; bit < sort_bits; bit += SPLA_BLOCK_RADIX_BITS) {                                        \
            const uint pass_bits = min(SPLA_BLOCK_RADIX_BITS, sort_bits - bit);                                     \
            const uint mask      = (1u << pass_bits) - 1u;                                                          \
                                                                                                                    \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {                                  \
                scratch->radix.aliasable.raking_grid[thread_id][lane] = 0u;                                         \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint digit = (uint) ((keys[i] >> bit) & mask);                                                \
                const uint lane  = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);                                   \
                const uint sub   = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;                                     \
                prefixes[i]      = (uint) scratch->radix.aliasable.digit_counters[lane][thread_id][sub];            \
                scratch->radix.aliasable.digit_counters[lane][thread_id][sub] = (ushort) (prefixes[i] + 1u);       \
                digits[i]        = digit;                                                                           \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            uint raking_partial = 0u;                                                                               \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {                                  \
                raking_partial += scratch->radix.aliasable.raking_grid[thread_id][lane];                            \
            }                                                                                                       \
                                                                                                                    \
            scratch->radix.scan_storage[thread_id] = raking_partial;                                                \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            for (uint offset = 1u; offset < threads; offset <<= 1u) {                                               \
                uint addend = 0u;                                                                                   \
                if (thread_id >= offset) {                                                                          \
                    addend = scratch->radix.scan_storage[thread_id - offset];                                       \
                }                                                                                                   \
                barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
                scratch->radix.scan_storage[thread_id] += addend;                                                   \
                barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
            }                                                                                                       \
                                                                                                                    \
            const uint block_aggregate   = scratch->radix.scan_storage[threads - 1u];                               \
            const uint block_prefix      = (block_aggregate & 0xffffu) << 16u;                                      \
            uint       exclusive_partial = (thread_id == 0u ? 0u : (scratch->radix.scan_storage[thread_id] - raking_partial)) + block_prefix; \
                                                                                                                    \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {                                  \
                const uint val = scratch->radix.aliasable.raking_grid[thread_id][lane];                             \
                scratch->radix.aliasable.raking_grid[thread_id][lane] = exclusive_partial;                          \
                exclusive_partial += val;                                                                           \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint digit = digits[i];                                                                       \
                const uint lane  = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);                                   \
                const uint sub   = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;                                     \
                ranks[i]         = prefixes[i] + (uint) scratch->radix.aliasable.digit_counters[lane][thread_id][sub]; \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint slot                 = exchange_addr(ranks[i]);                                          \
                scratch->exchange.keys[slot]     = keys[i];                                                         \
                scratch->exchange.payloads[slot] = payloads[i];                                                     \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint slot = exchange_addr(thread_id * items + i);                                             \
                keys[i]         = scratch->exchange.keys[slot];                                                     \
                payloads[i]     = scratch->exchange.payloads[slot];                                                 \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
        }                                                                                                           \
    }

#endif
