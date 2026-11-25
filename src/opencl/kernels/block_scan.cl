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

#include "common_def.cl"
#include "common_func.cl"

#ifndef SPLA_INT_MIN
#define SPLA_INT_MIN (-2147483647 - 1)
#endif

#define SPLA_BLOCK_SCAN_TREE(values, type, op, identity, size, threads, local_id)         \
    for (uint offset = 1; offset < size; offset <<= 1u) {                                 \
        const uint d = size / (offset * 2u);                                              \
        if (d * 2u > WARP_SIZE) {                                                         \
            barrier(CLK_LOCAL_MEM_FENCE);                                                 \
        }                                                                                 \
        for (uint task = local_id; task < d; task += threads) {                           \
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);                      \
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);                      \
            values[bi]   = op(values[bi], values[ai]);                                    \
        }                                                                                 \
    }                                                                                     \
                                                                                          \
    if (local_id == 0) {                                                                  \
        values[LM_ADDR(size - 1u)] = identity;                                            \
    }                                                                                     \
                                                                                          \
    for (uint offset = size >> 1u; offset > 0; offset >>= 1u) {                           \
        const uint d = size / (offset * 2u);                                              \
        if (d > WARP_SIZE) {                                                              \
            barrier(CLK_LOCAL_MEM_FENCE);                                                 \
        }                                                                                 \
        for (uint task = local_id; task < d; task += threads) {                           \
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);                      \
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);                      \
            const type tmp = values[ai];                                                  \
            values[ai]     = values[bi];                                                  \
            values[bi]     = op(values[bi], tmp);                                         \
        }                                                                                 \
    }                                                                                     \
                                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);

#define SPLA_DEFINE_BLOCK_SCAN(name, type, op, identity)                     \
    void name(volatile __local type* values,                                 \
              const uint            size,                                    \
              const uint            threads,                                 \
              const uint            local_id) {                              \
        SPLA_BLOCK_SCAN_TREE(values, type, op, identity, size, threads, local_id); \
    }

#define SPLA_BLOCK_SCAN_SUM_OP(a, b) ((a) + (b))
#define SPLA_BLOCK_SCAN_MAX_OP(a, b) max((a), (b))

SPLA_DEFINE_BLOCK_SCAN(spla_block_scan_sum_int, int, SPLA_BLOCK_SCAN_SUM_OP, 0)
SPLA_DEFINE_BLOCK_SCAN(spla_block_scan_max_int, int, SPLA_BLOCK_SCAN_MAX_OP, SPLA_INT_MIN)
SPLA_DEFINE_BLOCK_SCAN(spla_block_scan_sum_uint, uint, SPLA_BLOCK_SCAN_SUM_OP, 0u)
SPLA_DEFINE_BLOCK_SCAN(spla_block_scan_max_uint, uint, SPLA_BLOCK_SCAN_MAX_OP, 0u)

#undef SPLA_BLOCK_SCAN_MAX_OP
#undef SPLA_BLOCK_SCAN_SUM_OP

#if defined(BS_SIZE) && defined(BS_THREADS)

__kernel void spla_block_scan_sum_int_kernel(__global const int* g_values, __global int* g_result) {
    const uint lid = get_local_id(0);

    __local int s_values[LM_SIZE(BS_SIZE)];

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        s_values[LM_ADDR(slot)] = g_values[slot];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_block_scan_sum_int(s_values, BS_SIZE, BS_THREADS, lid);

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        g_result[slot] = s_values[LM_ADDR(slot)];
    }
}

__kernel void spla_block_scan_max_int_kernel(__global const int* g_values, __global int* g_result) {
    const uint lid = get_local_id(0);

    __local int s_values[LM_SIZE(BS_SIZE)];

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        s_values[LM_ADDR(slot)] = g_values[slot];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_block_scan_max_int(s_values, BS_SIZE, BS_THREADS, lid);

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        g_result[slot] = s_values[LM_ADDR(slot)];
    }
}

__kernel void spla_block_scan_sum_uint_kernel(__global const uint* g_values, __global uint* g_result) {
    const uint lid = get_local_id(0);

    __local uint s_values[LM_SIZE(BS_SIZE)];

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        s_values[LM_ADDR(slot)] = g_values[slot];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_block_scan_sum_uint(s_values, BS_SIZE, BS_THREADS, lid);

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        g_result[slot] = s_values[LM_ADDR(slot)];
    }
}

__kernel void spla_block_scan_max_uint_kernel(__global const uint* g_values, __global uint* g_result) {
    const uint lid = get_local_id(0);

    __local uint s_values[LM_SIZE(BS_SIZE)];

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        s_values[LM_ADDR(slot)] = g_values[slot];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_block_scan_max_uint(s_values, BS_SIZE, BS_THREADS, lid);

    for (uint slot = lid; slot < BS_SIZE; slot += BS_THREADS) {
        g_result[slot] = s_values[LM_ADDR(slot)];
    }
}

#endif
