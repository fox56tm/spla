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
#include "block_scan.cl"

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
