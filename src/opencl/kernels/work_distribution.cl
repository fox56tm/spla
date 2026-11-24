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

void wd_scan_sum(volatile __local int* values, const uint lid) {
    for (uint offset = 1; offset < WD_SCAN_SUM_SIZE; offset <<= 1u) {
        const uint d = WD_SCAN_SUM_SIZE / (offset * 2u);
        if (d * 2u > WARP_SIZE) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint task = lid; task < d; task += WD_THREADS) {
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);
            values[bi] += values[ai];
        }
    }

    if (lid == 0) {
        values[LM_ADDR(WD_SCAN_SUM_SIZE - 1u)] = 0;
    }

    for (uint offset = WD_SCAN_SUM_SIZE >> 1u; offset > 0; offset >>= 1u) {
        const uint d = WD_SCAN_SUM_SIZE / (offset * 2u);
        if (d > WARP_SIZE) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint task = lid; task < d; task += WD_THREADS) {
            const uint ai = LM_ADDR(offset * (2u * task + 1u) - 1u);
            const uint bi = LM_ADDR(offset * (2u * task + 2u) - 1u);
            const int  tmp = values[ai];
            values[ai] = values[bi];
            values[bi] += tmp;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);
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
