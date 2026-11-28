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
#define SPLA_BLOCK_RADIX_PACKED_COUNTERS 8u

#define SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(name, key_type, payload_type, threads, slots) \
    typedef union {                                                                        \
        struct {                                                                           \
            uint digits[SPLA_BLOCK_RADIX_DIGITS][threads];                                 \
        } radix;                                                                           \
        struct {                                                                           \
            key_type    keys[slots];                                                       \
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
            uint       packed[SPLA_BLOCK_RADIX_PACKED_COUNTERS];                                                    \
                                                                                                                    \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_PACKED_COUNTERS; ++lane) {                                 \
                packed[lane] = 0u;                                                                                  \
            }                                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint digit = (uint) ((keys[i] >> bit) & mask);                                                \
                const uint lane  = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);                                   \
                const uint sub   = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;                                     \
                prefixes[i]      = (packed[lane] >> (16u * sub)) & 0xffffu;                                         \
                packed[lane] += 1u << (16u * sub);                                                                  \
                digits[i] = digit;                                                                                  \
            }                                                                                                       \
            for (uint digit = 0u; digit < SPLA_BLOCK_RADIX_DIGITS; ++digit) {                                       \
                const uint lane = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);                                    \
                const uint sub  = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;                                      \
                scratch->radix.digits[digit][thread_id] = (packed[lane] >> (16u * sub)) & 0xffffu;                  \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            uint global_prefix[SPLA_BLOCK_RADIX_DIGITS];                                                             \
            uint running = 0u;                                                                                      \
            for (uint digit = 0u; digit < SPLA_BLOCK_RADIX_DIGITS; ++digit) {                                       \
                global_prefix[digit] = running;                                                                     \
                for (uint other = 0u; other < threads; ++other) {                                                  \
                    running += scratch->radix.digits[digit][other];                                                 \
                }                                                                                                   \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            uint same_prefix[SPLA_BLOCK_RADIX_DIGITS];                                                              \
            for (uint digit = 0u; digit < SPLA_BLOCK_RADIX_DIGITS; ++digit) {                                       \
                uint count = 0u;                                                                                    \
                for (uint other = 0u; other < thread_id; ++other) {                                                \
                    count += scratch->radix.digits[digit][other];                                                   \
                }                                                                                                   \
                same_prefix[digit] = count;                                                                         \
            }                                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                ranks[i] = global_prefix[digits[i]] + same_prefix[digits[i]] + prefixes[i];                         \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
                                                                                                                    \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint slot               = exchange_addr(ranks[i]);                                            \
                scratch->exchange.keys[slot]    = keys[i];                                                          \
                scratch->exchange.payloads[slot] = payloads[i];                                                     \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint slot = exchange_addr(thread_id * items + i);                                            \
                keys[i]         = scratch->exchange.keys[slot];                                                     \
                payloads[i]     = scratch->exchange.payloads[slot];                                                 \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
        }                                                                                                           \
    }

#endif
