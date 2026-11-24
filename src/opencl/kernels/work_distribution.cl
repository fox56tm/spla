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

#ifndef WD_INT_MIN
#define WD_INT_MIN (-2147483647 - 1)
#endif

#define WD_SCAN_TREE(values, op, identity, size)                                 \
    for (uint offset = 1; offset < size; offset <<= 1u) {                       \
        const uint d = size / (offset * 2u);                                    \
        if (d * 2u > WARP_SIZE) {                                               \
            barrier(CLK_LOCAL_MEM_FENCE);                                       \
        }                                                                       \
        for (uint task = lid; task < d; task += WD_THREADS) {                   \
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);            \
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);            \
            values[bi]   = op(values[bi], values[ai]);                          \
        }                                                                       \
    }                                                                           \
                                                                                \
    if (lid == 0) {                                                             \
        values[LM_ADDR(size - 1u)] = identity;                                  \
    }                                                                           \
                                                                                \
    for (uint offset = size >> 1u; offset > 0; offset >>= 1u) {                 \
        const uint d = size / (offset * 2u);                                    \
        if (d > WARP_SIZE) {                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                       \
        }                                                                       \
        for (uint task = lid; task < d; task += WD_THREADS) {                   \
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);            \
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);            \
            const int  tmp = values[ai];                                        \
            values[ai]     = values[bi];                                        \
            values[bi]     = op(values[bi], tmp);                               \
        }                                                                       \
    }                                                                           \
                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);

void wd_scan_sum(volatile __local int* values, const uint lid) {
#define WD_SCAN_SUM_OP(a, b) ((a) + (b))
    WD_SCAN_TREE(values, WD_SCAN_SUM_OP, 0, WD_SCAN_SUM_SIZE);
#undef WD_SCAN_SUM_OP
}

void wd_scan_max(volatile __local int* values, const uint lid) {
#define WD_SCAN_MAX_OP(a, b) max((a), (b))
    WD_SCAN_TREE(values, WD_SCAN_MAX_OP, WD_INT_MIN, WD_SCAN_MAX_SIZE);
#undef WD_SCAN_MAX_OP
}

__kernel void wd_scan_sum_kernel(__global const int* g_values,
                                 __global int*       g_result,
                                 const uint          num_items) {
    const uint lid = get_local_id(0);

    __local int s_values[LM_SIZE(WD_SCAN_SUM_SIZE)];

    const uint items_per_thread = WD_SCAN_SUM_SIZE / WD_THREADS;
    int        original[WD_SCAN_SUM_SIZE / WD_THREADS];
    for (uint j = 0; j < items_per_thread; ++j) {
        const uint index = lid + j * WD_THREADS;
        original[j] = index < num_items ? g_values[index + 1u] : 0;
        s_values[LM_ADDR(index)] = original[j];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    wd_scan_sum(s_values, lid);

    if (lid == 0) {
        g_result[0] = 0;
    }

    for (uint j = 0; j < items_per_thread; ++j) {
        const uint index = lid + j * WD_THREADS;
        if (index < num_items) {
            g_result[index + 1u] = s_values[LM_ADDR(index)] + original[j];
        }
    }
}

__kernel void wd_max_scan_kernel(__global const int* g_values, __global int* g_result) {
    const uint lid = get_local_id(0);

    __local int s_values[LM_SIZE(WD_SCAN_MAX_SIZE)];

    int original[WD_MAX_ELEMENTS_PER_THREAD_OUT];
    for (uint j = 0; j < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++j) {
        const uint index = lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + j;
        original[j] = g_values[index];
        s_values[LM_ADDR(index)] = original[j];
    }
    for (uint slot = lid; slot < WD_SCAN_MAX_SIZE; slot += WD_THREADS) {
        if (slot >= WD_THREADS * WD_MAX_ELEMENTS_PER_THREAD_OUT) {
            s_values[LM_ADDR(slot)] = WD_INT_MIN;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    wd_scan_max(s_values, lid);

    for (uint j = 0; j < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++j) {
        const uint index = lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + j;
        g_result[index] = max(s_values[LM_ADDR(index)], original[j]);
    }
}

void wd_initialize(volatile __local int* work_sum,
                   volatile __local int* scan,
                   __private int*        thread_work_count,
                   const uint            lid) {
#if WD_BLOCKIN == 0
    if (WD_ELEMENTS_PER_THREAD_IN > 1) {
        for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
            work_sum[LM_ADDR(lid + i * WD_THREADS + 1u)] = thread_work_count[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
            thread_work_count[i] = work_sum[LM_ADDR(lid * WD_ELEMENTS_PER_THREAD_IN + i + 1u)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif

    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        scan[LM_ADDR(lid * WD_ELEMENTS_PER_THREAD_IN + i)] = thread_work_count[i];
    }
    for (uint slot = lid; slot < WD_SCAN_SUM_SIZE; slot += WD_THREADS) {
        if (slot >= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN) {
            scan[LM_ADDR(slot)] = 0;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    wd_scan_sum(scan, lid);

    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        const uint slot   = lid * WD_ELEMENTS_PER_THREAD_IN + i;
        const int  prefix = scan[LM_ADDR(slot)] + thread_work_count[i];
        work_sum[LM_ADDR(slot + 1u)] = prefix;
        thread_work_count[i]         = prefix;
    }
    if (lid == 0) {
        work_sum[LM_ADDR(0)] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void wd_initialize_kernel(__global const int* g_counts,
                                   __global int*       g_work_sum,
                                   __global int*       g_thread_work_count) {
    const uint lid = get_local_id(0);

    __local int s_work_sum[LM_SIZE(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN + 1u)];
    __local int s_scan[LM_SIZE(WD_SCAN_SUM_SIZE)];

    int thread_work_count[WD_ELEMENTS_PER_THREAD_IN];
    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
#if WD_BLOCKIN == 0
        thread_work_count[i] = g_counts[lid + i * WD_THREADS];
#else
        thread_work_count[i] = g_counts[lid * WD_ELEMENTS_PER_THREAD_IN + i];
#endif
    }

    wd_initialize(s_work_sum, s_scan, thread_work_count, lid);

    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        g_thread_work_count[lid * WD_ELEMENTS_PER_THREAD_IN + i] = thread_work_count[i];
    }
    for (uint slot = lid; slot <= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN; slot += WD_THREADS) {
        g_work_sum[slot] = s_work_sum[LM_ADDR(slot)];
    }
}
