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

#ifndef SPLA_SORT_RADIX_CL
#define SPLA_SORT_RADIX_CL

#include "common_def.cl"
#include "prefix_sum.cl"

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
            uint scan_storage[LM_SIZE(threads + 1u)];                                      \
        } radix;                                                                           \
        union {                                                                            \
            key_type     keys[slots];                                                      \
            payload_type payloads[slots];                                                  \
        } exchange;                                                                        \
    } name;

#define SPLA_DEFINE_BLOCK_RADIX_SORT(func, scratch_type, key_type, payload_type, threads, items, exchange_addr, slots) \
    static void func(__local scratch_type* scratch,                                                                 \
                     key_type                          keys[items],                                                  \
                     payload_type                      payloads[items],                                              \
                     const uint                        sort_bits,                                                    \
                     const uint                        thread_id) {                                                  \
        uint            ranks[items];                                                                               \
        __local ushort* counter_ptrs[items];                                                                        \
                                                                                                                    \
        for (uint bit = 0u; bit < sort_bits; bit += SPLA_BLOCK_RADIX_BITS) {                                        \
            if (bit > 0u) {                                                                                         \
                barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
            }                                                                                                       \
            const uint pass_bits = min(SPLA_BLOCK_RADIX_BITS, sort_bits - bit);                                     \
            const uint mask      = (1u << pass_bits) - 1u;                                                          \
                                                                                                                    \
            /* Reset each thread's own digit_counters column so no barrier is needed before counting. */            \
            _Pragma("unroll")                                                                                       \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES; ++lane) {                            \
                scratch->radix.aliasable.digit_counters[lane][thread_id][0] = 0;                                    \
                scratch->radix.aliasable.digit_counters[lane][thread_id][1] = 0;                                    \
            }                                                                                                       \
                                                                                                                    \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                const uint digit           = (uint) ((keys[i] >> bit) & mask);                                      \
                const uint lane            = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);                         \
                const uint sub             = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;                           \
                __local ushort* ctr_ptr    = &scratch->radix.aliasable.digit_counters[lane][thread_id][sub];        \
                counter_ptrs[i]            = ctr_ptr;                                                               \
                const uint pref            = (uint) (*ctr_ptr);                                                     \
                *ctr_ptr                   = (ushort) (pref + 1u);                                                  \
                ranks[i]                   = pref;                                                                  \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            /* MEMOIZE_OUTER_SCAN: load raking_grid once into registers, scan, and write back once. */              \
            uint cached[SPLA_BLOCK_RADIX_RAKING_SEGMENT];                                                           \
            uint raking_partial = 0u;                                                                               \
            _Pragma("unroll")                                                                                       \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {                                  \
                const uint val = scratch->radix.aliasable.raking_grid[thread_id][lane];                             \
                cached[lane]   = val;                                                                               \
                raking_partial += val;                                                                              \
            }                                                                                                       \
                                                                                                                    \
            uint block_aggregate   = 0u;                                                                            \
            uint exclusive_partial = spla_block_scan_sum_uint_scalar(                                               \
                    scratch->radix.scan_storage, raking_partial, &block_aggregate, threads, thread_id);             \
            const uint block_prefix = (block_aggregate & 0xffffu) << 16u;                                           \
            exclusive_partial += block_prefix;                                                                      \
                                                                                                                    \
            _Pragma("unroll")                                                                                       \
            for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {                                  \
                const uint val = cached[lane];                                                                      \
                scratch->radix.aliasable.raking_grid[thread_id][lane] = exclusive_partial;                          \
                exclusive_partial += val;                                                                           \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                ranks[i] += (uint) (*counter_ptrs[i]);                                                              \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                scratch->exchange.keys[exchange_addr(ranks[i])] = keys[i];                                          \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                keys[i] = scratch->exchange.keys[exchange_addr(thread_id * items + i)];                             \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                    \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                scratch->exchange.payloads[exchange_addr(ranks[i])] = payloads[i];                                  \
            }                                                                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
            _Pragma("unroll")                                                                                       \
            for (uint i = 0u; i < items; ++i) {                                                                      \
                payloads[i] = scratch->exchange.payloads[exchange_addr(thread_id * items + i)];                     \
            }                                                                                                       \
        }                                                                                                           \
    }

#if defined(SPLA_SORT_RADIX_ENABLE_KERNELS) && (SPLA_SORT_RADIX_ENABLE_KERNELS == 1)

#ifdef RADIX_SORT
// Number of different values in a mask, equals 1 << bits count
    #define BITS_VALS 4
// Mask used to fetch bits, mask equals (1 << bits count) - 1
    #define BITS_MASK 0x3
#endif

__kernel void radix_sort_local(__global const uint* g_keys,
                               __global uint*       g_offsets,
                               __global uint*       g_blocks_size,
                               const uint           n,
                               const uint           shift) {
    const uint gid     = get_global_id(0);
    const uint gpid    = get_group_id(0);
    const uint ngroups = get_num_groups(0);
    const uint lid     = get_local_id(0);

    __local struct {
        union {
            ushort digit_counters[SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES][BLOCK_SIZE][SPLA_BLOCK_RADIX_PACKING_RATIO];
            uint   raking_grid[BLOCK_SIZE][SPLA_BLOCK_RADIX_RAKING_SEGMENT];
        } aliasable;
        uint scan_storage[LM_SIZE(BLOCK_SIZE + 1u)];
    } s_radix;

    _Pragma("unroll")
    for (uint lane = 0u; lane < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++lane) {
        s_radix.aliasable.raking_grid[lid][lane] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint digit = 0u;
    uint lane  = 0u;
    uint sub   = 0u;
    if (gid < n) {
        digit                                                = (g_keys[gid] >> shift) & BITS_MASK;
        lane                                                 = digit & (SPLA_BLOCK_RADIX_COUNTER_LANES - 1u);
        sub                                                  = digit >> SPLA_BLOCK_RADIX_COUNTER_LANES_LOG;
        s_radix.aliasable.digit_counters[lane][lid][sub]     = 1u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint raking_partial = 0u;
    _Pragma("unroll")
    for (uint l = 0u; l < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++l) {
        raking_partial += s_radix.aliasable.raking_grid[lid][l];
    }

    uint block_aggregate   = 0u;
    uint exclusive_partial = spla_block_scan_sum_uint_scalar(
            s_radix.scan_storage, raking_partial, &block_aggregate, BLOCK_SIZE, lid);
    exclusive_partial += (block_aggregate & 0xffffu) << 16u;

    _Pragma("unroll")
    for (uint l = 0u; l < SPLA_BLOCK_RADIX_RAKING_SEGMENT; ++l) {
        const uint val                           = s_radix.aliasable.raking_grid[lid][l];
        s_radix.aliasable.raking_grid[lid][l]    = exclusive_partial;
        exclusive_partial                       += val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < BITS_VALS) {
        const uint active_in_block = min((uint) BLOCK_SIZE, n - gpid * (uint) BLOCK_SIZE);
        const uint start           = (uint) s_radix.aliasable.digit_counters[lid & 7u][0u][lid >> 3u];
        const uint next_start      = (lid == (BITS_VALS - 1u))
                                             ? active_in_block
                                             : (uint) s_radix.aliasable.digit_counters[(lid + 1u) & 7u][0u][(lid + 1u) >> 3u];
        g_blocks_size[lid * ngroups + gpid] = next_start - start;
    }

    if (gid < n) {
        g_offsets[gid] = (uint) s_radix.aliasable.digit_counters[lane][lid][sub] -
                         (uint) s_radix.aliasable.digit_counters[lane][0u][sub];
    }
}

__kernel void radix_sort_scatter(__global const uint* g_in_keys,
                                 __global const TYPE* g_in_values,
                                 __global uint*       g_out_keys,
                                 __global TYPE*       g_out_values,
                                 __global const uint* g_offsets,
                                 __global const uint* g_blocks_offsets,
                                 const uint           n,
                                 const uint           shift) {
    const uint gid     = get_global_id(0);
    const uint gpid    = get_group_id(0);
    const uint ngroups = get_num_groups(0);


    if (gid < n) {
        const uint key    = g_in_keys[gid];
        const TYPE values = g_in_values[gid];

        uint slot   = (key >> shift) & BITS_MASK;
        uint offset = g_blocks_offsets[slot * ngroups + gpid] + g_offsets[gid];

        g_out_keys[offset]   = key;
        g_out_values[offset] = values;
    }
}

#endif

#endif
