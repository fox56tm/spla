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

#ifndef SPLA_REDUCE_CL
#define SPLA_REDUCE_CL

#include "common_def.cl"

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
    #ifdef cl_khr_subgroups
        #pragma OPENCL EXTENSION cl_khr_subgroups : enable
    #endif
#endif

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)

    // Warp-wide reduction using cl_khr_subgroups (0 barriers when sg_size >= warp_size,
    // 1 barrier to combine subgroup leaders in SLM when sg_size < warp_size).
    #define SPLA_DEFINE_WARP_REDUCE(name, type, op, sg_reduce, warp_size) \
        static inline type name(const type value, volatile __local type* scratch) { \
            const uint sg_size = get_sub_group_size(); \
            const type sg_val  = sg_reduce(value); \
            if (sg_size >= (warp_size)) { \
                return sg_val; \
            } \
            const uint local_id     = (uint) get_local_id(0); \
            const uint lane_id      = local_id % (warp_size); \
            const uint warp_id      = local_id / (warp_size); \
            const uint sg_lid       = get_sub_group_local_id(); \
            const uint sgs_per_warp = (warp_size) / sg_size; \
            const uint sg_in_warp   = lane_id / sg_size; \
            if (sg_lid == 0u) { \
                scratch[LM_ADDR(warp_id * sgs_per_warp + sg_in_warp)] = sg_val; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            type reduced = scratch[LM_ADDR(warp_id * sgs_per_warp)]; \
            for (uint s = 1u; s < sgs_per_warp; ++s) { \
                reduced = op(reduced, scratch[LM_ADDR(warp_id * sgs_per_warp + s)]); \
            } \
            return reduced; \
        }

#else

    // Barrier-safe SLM butterfly warp reduction fallback for OpenCL 1.2.
    #define SPLA_DEFINE_WARP_REDUCE(name, type, op, sg_reduce, warp_size) \
        static inline type name(const type value, volatile __local type* scratch) { \
            const uint local_id = (uint) get_local_id(0); \
            const uint lane_id  = local_id % (warp_size); \
            const uint base     = local_id - lane_id; \
            scratch[LM_ADDR(local_id)] = value; \
            barrier(CLK_LOCAL_MEM_FENCE); \
            type reduced = value; \
            for (uint offset = 1u; offset < (warp_size); offset <<= 1u) { \
                if (lane_id + offset < (warp_size)) { \
                    reduced = op(reduced, scratch[LM_ADDR(local_id + offset)]); \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                scratch[LM_ADDR(local_id)] = reduced; \
                barrier(CLK_LOCAL_MEM_FENCE); \
            } \
            return scratch[LM_ADDR(base)]; \
        }

#endif

#if defined(SPLA_REDUCE_ENABLE_KERNELS) && (SPLA_REDUCE_ENABLE_KERNELS == 1)

// Barrier-safe tree reduction in local memory.
void reduction_group(uint                   block_size,
                     uint                   lid,
                     volatile __local TYPE* s_sum) {
    if (BLOCK_SIZE >= block_size) {
        if (lid < (block_size / 2)) {
            s_sum[lid] = OP_BINARY(s_sum[lid], s_sum[lid + (block_size / 2)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void reduce(__global const TYPE* g_vec,
                     __global TYPE*       g_sum,
                     const TYPE           init,
                     const uint           n) {
    const uint gid   = get_group_id(0);
    const uint gsize = get_global_size(0);
    const uint lsize = get_local_size(0);
    const uint lid   = get_local_id(0);

    __local TYPE s_sum[BLOCK_SIZE];
    TYPE         sum = init;

    const uint gstart = gid * lsize;

    for (uint i = gstart + lid; i < n; i += gsize) {
        sum = OP_BINARY(sum, g_vec[i]);
    }

    s_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    reduction_group(1024, lid, s_sum);
    reduction_group(512, lid, s_sum);
    reduction_group(256, lid, s_sum);
    reduction_group(128, lid, s_sum);
    reduction_group(64, lid, s_sum);
    reduction_group(32, lid, s_sum);
    reduction_group(16, lid, s_sum);
    reduction_group(8, lid, s_sum);
    reduction_group(4, lid, s_sum);
    reduction_group(2, lid, s_sum);

    if (lid == 0) {
        g_sum[gid] = s_sum[0];
    }
}

#endif

#endif
