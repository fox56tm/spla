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

#ifndef SPLA_PREFIX_SUM_CL
#define SPLA_PREFIX_SUM_CL

#include "common_def.cl"
#include "common_func.cl"

#ifndef SPLA_INT_MIN
    #define SPLA_INT_MIN (-2147483647 - 1)
#endif

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
    #ifdef cl_khr_subgroups
        #pragma OPENCL EXTENSION cl_khr_subgroups : enable
    #endif
    #if defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)
        #ifdef cl_khr_subgroup_shuffle_relative
            #pragma OPENCL EXTENSION cl_khr_subgroup_shuffle_relative : enable
        #endif
    #endif
#endif

#define SPLA_BLOCK_SCAN_RAKING_THREADS 32u

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)

    // CUB BlockScanWarpScans specialization using cl_khr_subgroups:
    // 1) Subgroup-local exclusive scan + broadcast of subgroup aggregate.
    // 2) Last lane of each subgroup stores its aggregate to local scratch (1 barrier).
    // 3) Each thread accumulates preceding subgroup aggregates into sg_prefix and block_aggregate.
    #define SPLA_DEFINE_BLOCK_SCAN_SCALAR(name, type, op, sg_scan_exc, identity)          \
        static inline type name(__local type* scratch,                                    \
                                const type    input,                                      \
                                type*         block_aggregate,                            \
                                const uint    threads,                                    \
                                const uint    local_id) {                                 \
            (void) threads;                                                               \
            (void) local_id;                                                              \
            const uint sg_size        = get_sub_group_size();                             \
            const uint sg_log2        = 31u - (uint) clz(sg_size);                        \
            const uint sg_id          = local_id >> sg_log2;                              \
            const uint sg_lid         = local_id & (sg_size - 1u);                        \
            const uint num_sg         = get_num_sub_groups();                             \
            const type lane_exclusive = sg_scan_exc(input);                               \
            const type lane_inclusive = op(lane_exclusive, input);                        \
            if (sg_lid == sg_size - 1u) {                                                 \
                scratch[LM_ADDR(sg_id)] = lane_inclusive;                                 \
            }                                                                             \
            barrier(CLK_LOCAL_MEM_FENCE);                                                 \
            type agg       = scratch[LM_ADDR(0u)];                                        \
            type sg_prefix = identity;                                                    \
            for (uint s = 1u; s < num_sg; ++s) {                                          \
                if (sg_id == s) {                                                         \
                    sg_prefix = agg;                                                      \
                }                                                                         \
                agg = op(agg, scratch[LM_ADDR(s)]);                                       \
            }                                                                             \
            if (block_aggregate != 0) {                                                   \
                *block_aggregate = agg;                                                   \
            }                                                                             \
            if (sg_id == 0u) {                                                            \
                return sg_lid == 0u ? identity : lane_exclusive;                          \
            }                                                                             \
            return sg_lid == 0u ? sg_prefix : op(sg_prefix, lane_exclusive);              \
        }

#else

    // CUB BlockScanRaking 2-level raking fallback for OpenCL 1.2 (in-place in scratch[0..threads], size >= threads + 1):
    // - For threads <= 32: single-thread sequential scan in scratch (2 barriers).
    // - For threads > 32: 32 raking threads upsweep segments (saving last element in register),
    //   thread 0 scans 32 segment aggregates in-place, 32 raking threads downsweep segments (4 barriers).
    #define SPLA_DEFINE_BLOCK_SCAN_SCALAR(name, type, op, sg_scan_exc, identity) \
        static inline type name(__local type* scratch,                           \
                                const type    input,                             \
                                type*         block_aggregate,                   \
                                const uint    threads,                           \
                                const uint    local_id) {                        \
            scratch[LM_ADDR(local_id)] = input;                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                        \
            if (threads <= SPLA_BLOCK_SCAN_RAKING_THREADS) {                     \
                if (local_id == 0u) {                                            \
                    type running = identity;                                     \
                    for (uint i = 0u; i < threads; ++i) {                        \
                        const uint addr = LM_ADDR(i);                            \
                        const type val  = scratch[addr];                         \
                        scratch[addr]   = running;                               \
                        running         = op(running, val);                      \
                    }                                                            \
                    if (block_aggregate != 0) {                                  \
                        scratch[LM_ADDR(threads)] = running;                     \
                    }                                                            \
                }                                                                \
                barrier(CLK_LOCAL_MEM_FENCE);                                    \
                if (block_aggregate != 0) {                                      \
                    *block_aggregate = scratch[LM_ADDR(threads)];                \
                }                                                                \
                return scratch[LM_ADDR(local_id)];                               \
            }                                                                    \
            const uint seg_len  = threads / SPLA_BLOCK_SCAN_RAKING_THREADS;      \
            const uint base     = local_id * seg_len;                            \
            if (local_id < SPLA_BLOCK_SCAN_RAKING_THREADS) {                     \
                type upsweep = scratch[LM_ADDR(base)];                           \
                for (uint i = 1u; i < seg_len; ++i) {                            \
                    upsweep = op(upsweep, scratch[LM_ADDR(base + i)]);           \
                }                                                                \
                scratch[LM_ADDR(base + seg_len - 1u)] = upsweep;                 \
            }                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                        \
            if (local_id == 0u) {                                                \
                type running = identity;                                         \
                for (uint i = 0u; i < SPLA_BLOCK_SCAN_RAKING_THREADS; ++i) {     \
                    const uint addr = LM_ADDR(i * seg_len + seg_len - 1u);       \
                    const type val  = scratch[addr];                             \
                    scratch[addr]   = running;                                   \
                    running         = op(running, val);                          \
                }                                                                \
                if (block_aggregate != 0) {                                      \
                    scratch[LM_ADDR(threads)] = running;                         \
                }                                                                \
            }                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                        \
            if (local_id < SPLA_BLOCK_SCAN_RAKING_THREADS) {                     \
                type running = scratch[LM_ADDR(base + seg_len - 1u)];            \
                for (uint i = 0u; i + 1u < seg_len; ++i) {                       \
                    const uint addr = LM_ADDR(base + i);                         \
                    const type val  = scratch[addr];                             \
                    scratch[addr]   = running;                                   \
                    running         = op(running, val);                          \
                }                                                                \
                scratch[LM_ADDR(base + seg_len - 1u)] = running;                 \
            }                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                        \
            if (block_aggregate != 0) {                                          \
                *block_aggregate = scratch[LM_ADDR(threads)];                    \
            }                                                                    \
            return scratch[LM_ADDR(local_id)];                                   \
        }

#endif

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)

    #if defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)
        #define SPLA_BLOCK_SCAN_INTRA_SUBGROUP(type, partial, lane_exclusive, values, items, base, local_id, sg_lid, sg_size, op, identity) \
            type partial = thread_agg;                                                                                                      \
            for (uint step = 0u; (1u << step) < sg_size; ++step) {                                                                          \
                const uint offset = 1u << step;                                                                                             \
                union {                                                                                                                     \
                    type v;                                                                                                                 \
                    uint w[sizeof(type) / sizeof(uint)];                                                                                    \
                } shfl_src, shfl_dst;                                                                                                       \
                shfl_src.v = partial;                                                                                                       \
                for (uint k = 0u; k < (uint) (sizeof(type) / sizeof(uint)); ++k) {                                                          \
                    shfl_dst.w[k] = sub_group_shuffle_up(shfl_src.w[k], offset);                                                            \
                }                                                                                                                           \
                if (sg_lid >= offset) {                                                                                                     \
                    partial = op(shfl_dst.v, partial);                                                                                      \
                }                                                                                                                           \
            }                                                                                                                               \
            union {                                                                                                                         \
                type v;                                                                                                                     \
                uint w[sizeof(type) / sizeof(uint)];                                                                                        \
            } prev_src, prev_dst;                                                                                                           \
            prev_src.v = partial;                                                                                                           \
            for (uint k = 0u; k < (uint) (sizeof(type) / sizeof(uint)); ++k) {                                                              \
                prev_dst.w[k] = sub_group_shuffle_up(prev_src.w[k], 1u);                                                                    \
            }                                                                                                                               \
            const type lane_exclusive = sg_lid == 0u ? identity : prev_dst.v;
    #else
        #define SPLA_BLOCK_SCAN_INTRA_SUBGROUP(type, partial, lane_exclusive, values, items, base, local_id, sg_lid, sg_size, op, identity) \
            type partial = thread_agg;                                                                                                      \
            for (uint step = 0u; (1u << step) < sg_size; ++step) {                                                                          \
                const uint offset                  = 1u << step;                                                                            \
                values[LM_ADDR(base + items - 1u)] = partial;                                                                               \
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                                                     \
                if (sg_lid >= offset) {                                                                                                     \
                    partial = op(values[LM_ADDR((local_id - offset) * items + items - 1u)], partial);                                       \
                }                                                                                                                           \
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                                                     \
            }                                                                                                                               \
            values[LM_ADDR(base + items - 1u)] = partial;                                                                                   \
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                                                         \
            const type lane_exclusive = sg_lid == 0u ? identity : values[LM_ADDR((local_id - 1u) * items + items - 1u)];                    \
            barrier(CLK_LOCAL_MEM_FENCE);
    #endif

    // Scalar exclusive block scan for arbitrary associative operators (and custom types).
    #define SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP(name, type, op, identity)                                           \
        static inline type name(__local type* scratch,                                                           \
                                const type    input,                                                             \
                                type*         block_aggregate,                                                   \
                                const uint    threads,                                                           \
                                const uint    local_id) {                                                        \
            (void) threads;                                                                                      \
            const uint sg_size    = get_sub_group_size();                                                        \
            const uint sg_log2    = 31u - (uint) clz(sg_size);                                                   \
            const uint sg_id      = local_id >> sg_log2;                                                         \
            const uint sg_lid     = local_id & (sg_size - 1u);                                                   \
            const uint num_sg     = get_num_sub_groups();                                                        \
            const type thread_agg = input;                                                                       \
            SPLA_BLOCK_SCAN_INTRA_SUBGROUP(                                                                      \
                    type, partial, lane_exclusive, scratch, 1u, local_id, local_id, sg_lid, sg_size, op, identity) \
            if (sg_lid == sg_size - 1u) {                                                                        \
                scratch[LM_ADDR(sg_id)] = partial;                                                               \
            }                                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
            type agg       = scratch[LM_ADDR(0u)];                                                               \
            type sg_prefix = identity;                                                                           \
            for (uint s = 1u; s < num_sg; ++s) {                                                                 \
                if (sg_id == s) {                                                                                \
                    sg_prefix = agg;                                                                             \
                }                                                                                                \
                agg = op(agg, scratch[LM_ADDR(s)]);                                                              \
            }                                                                                                    \
            if (block_aggregate != 0) {                                                                          \
                *block_aggregate = agg;                                                                          \
            }                                                                                                    \
            if (sg_id == 0u) {                                                                                   \
                return lane_exclusive;                                                                           \
            }                                                                                                    \
            return op(sg_prefix, lane_exclusive);                                                                \
        }

    // Subgroup-based exclusive block scan for arbitrary associative operators (e.g. MmcPath).
    // Uses register-only sub_group_shuffle_up when cl_khr_subgroup_shuffle_relative is available,
    // or intra-subgroup SLM exchange otherwise, followed by a single subgroup-aggregate scan.
    #define SPLA_DEFINE_BLOCK_SCAN(name, type, op, identity)                                                     \
        void name(__local type* values, const uint size, const uint threads, const uint local_id) {              \
            const uint items      = size / threads;                                                              \
            const uint base       = local_id * items;                                                            \
            type       thread_agg = values[LM_ADDR(base)];                                                       \
            for (uint i = 1u; i < items; ++i) {                                                                  \
                thread_agg = op(thread_agg, values[LM_ADDR(base + i)]);                                          \
            }                                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
            const uint sg_size = get_sub_group_size();                                                           \
            const uint sg_log2 = 31u - (uint) clz(sg_size);                                                      \
            const uint sg_id   = local_id >> sg_log2;                                                            \
            const uint sg_lid  = local_id & (sg_size - 1u);                                                      \
            const uint num_sg  = get_num_sub_groups();                                                           \
            SPLA_BLOCK_SCAN_INTRA_SUBGROUP(                                                                      \
                    type, partial, lane_exclusive, values, items, base, local_id, sg_lid, sg_size, op, identity) \
            if (sg_lid == sg_size - 1u) {                                                                        \
                values[LM_ADDR(sg_id * items + items - 1u)] = partial;                                           \
            }                                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
            type agg       = values[LM_ADDR(items - 1u)];                                                        \
            type sg_prefix = identity;                                                                           \
            for (uint s = 1u; s < num_sg; ++s) {                                                                 \
                if (sg_id == s) {                                                                                \
                    sg_prefix = agg;                                                                             \
                }                                                                                                \
                agg = op(agg, values[LM_ADDR(s * items + items - 1u)]);                                          \
            }                                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
            type running = (sg_id == 0u) ? lane_exclusive : op(sg_prefix, lane_exclusive);                       \
            for (uint i = 0u; i + 1u < items; ++i) {                                                             \
                const uint addr = LM_ADDR(base + i);                                                             \
                const type val  = values[addr];                                                                  \
                values[addr]    = running;                                                                       \
                running         = op(running, val);                                                              \
            }                                                                                                    \
            values[LM_ADDR(base + items - 1u)] = running;                                                        \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
        }

#else

    #define SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP(name, type, op, identity) \
        SPLA_DEFINE_BLOCK_SCAN_SCALAR(name, type, op, 0, identity)

    #define SPLA_DEFINE_BLOCK_SCAN(name, type, op, identity) SPLA_DEFINE_BLOCK_SCAN_RAKING(name, type, op, identity)

#endif

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)

    #define SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(name, scalar_name, type, op, sg_scan_exc, identity) \
        SPLA_DEFINE_BLOCK_SCAN_SCALAR(scalar_name, type, op, sg_scan_exc, identity)             \
        void name(__local type* values,                                                         \
                  const uint    size,                                                           \
                  const uint    threads,                                                        \
                  const uint    local_id) {                                                     \
            const uint items      = size / threads;                                             \
            const uint base       = local_id * items;                                           \
            type       thread_agg = values[LM_ADDR(base)];                                      \
            for (uint i = 1u; i < items; ++i) {                                                 \
                thread_agg = op(thread_agg, values[LM_ADDR(base + i)]);                         \
            }                                                                                   \
            barrier(CLK_LOCAL_MEM_FENCE);                                                       \
            const uint sg_size        = get_sub_group_size();                                   \
            const uint sg_log2        = 31u - (uint) clz(sg_size);                              \
            const uint sg_id          = local_id >> sg_log2;                                    \
            const uint sg_lid         = local_id & (sg_size - 1u);                              \
            const uint num_sg         = get_num_sub_groups();                                   \
            const type lane_exclusive = sg_scan_exc(thread_agg);                                \
            const type lane_inclusive = op(lane_exclusive, thread_agg);                         \
            if (sg_lid == sg_size - 1u) {                                                       \
                values[LM_ADDR(sg_id * items + items - 1u)] = lane_inclusive;                   \
            }                                                                                   \
            barrier(CLK_LOCAL_MEM_FENCE);                                                       \
            type agg       = values[LM_ADDR(items - 1u)];                                       \
            type sg_prefix = identity;                                                          \
            for (uint s = 1u; s < num_sg; ++s) {                                                \
                if (sg_id == s) {                                                               \
                    sg_prefix = agg;                                                            \
                }                                                                               \
                agg = op(agg, values[LM_ADDR(s * items + items - 1u)]);                         \
            }                                                                                   \
            barrier(CLK_LOCAL_MEM_FENCE);                                                       \
            type running = (sg_id == 0u)                                                        \
                                   ? (sg_lid == 0u ? identity : lane_exclusive)                 \
                                   : (sg_lid == 0u ? sg_prefix : op(sg_prefix, lane_exclusive));\
            for (uint i = 0u; i + 1u < items; ++i) {                                            \
                const uint addr = LM_ADDR(base + i);                                            \
                const type val  = values[addr];                                                 \
                values[addr]    = running;                                                      \
                running         = op(running, val);                                             \
            }                                                                                   \
            values[LM_ADDR(base + items - 1u)] = running;                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                       \
        }

#else

    #define SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(name, scalar_name, type, op, sg_scan_exc, identity) \
        SPLA_DEFINE_BLOCK_SCAN_SCALAR(scalar_name, type, op, sg_scan_exc, identity)             \
        SPLA_DEFINE_BLOCK_SCAN_RAKING(name, type, op, identity)

#endif

#define SPLA_DEFINE_BLOCK_SCAN_RAKING(name, type, op, identity)                                  \
    void name(__local type* values,                                                              \
              const uint    size,                                                                \
              const uint    threads,                                                             \
              const uint    local_id) {                                                          \
        const uint items      = size / threads;                                                  \
        const uint base       = local_id * items;                                                \
        type       thread_agg = values[LM_ADDR(base)];                                           \
        for (uint i = 1u; i < items; ++i) {                                                      \
            thread_agg = op(thread_agg, values[LM_ADDR(base + i)]);                              \
        }                                                                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                            \
        values[LM_ADDR(base + items - 1u)] = thread_agg;                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                                            \
        if (threads <= SPLA_BLOCK_SCAN_RAKING_THREADS) {                                         \
            if (local_id == 0u) {                                                                \
                type running = identity;                                                         \
                for (uint i = 0u; i < threads; ++i) {                                            \
                    const uint addr = LM_ADDR(i * items + items - 1u);                           \
                    const type val  = values[addr];                                              \
                    values[addr]    = running;                                                   \
                    running         = op(running, val);                                          \
                }                                                                                \
            }                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                        \
        } else {                                                                                 \
            const uint seg_len = threads / SPLA_BLOCK_SCAN_RAKING_THREADS;                       \
            const uint r_base  = local_id * seg_len;                                             \
            if (local_id < SPLA_BLOCK_SCAN_RAKING_THREADS) {                                     \
                type upsweep = values[LM_ADDR(r_base * items + items - 1u)];                     \
                for (uint i = 1u; i < seg_len; ++i) {                                            \
                    upsweep = op(upsweep, values[LM_ADDR((r_base + i) * items + items - 1u)]);   \
                }                                                                                \
                values[LM_ADDR((r_base + seg_len - 1u) * items + items - 1u)] = upsweep;         \
            }                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                        \
            if (local_id == 0u) {                                                                \
                type running = identity;                                                         \
                for (uint i = 0u; i < SPLA_BLOCK_SCAN_RAKING_THREADS; ++i) {                     \
                    const uint addr = LM_ADDR((i * seg_len + seg_len - 1u) * items + items - 1u);\
                    const type val  = values[addr];                                              \
                    values[addr]    = running;                                                   \
                    running         = op(running, val);                                          \
                }                                                                                \
            }                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                        \
            if (local_id < SPLA_BLOCK_SCAN_RAKING_THREADS) {                                     \
                type running = values[LM_ADDR((r_base + seg_len - 1u) * items + items - 1u)];    \
                for (uint i = 0u; i + 1u < seg_len; ++i) {                                       \
                    const uint addr = LM_ADDR((r_base + i) * items + items - 1u);                \
                    const type val  = values[addr];                                              \
                    values[addr]    = running;                                                   \
                    running         = op(running, val);                                          \
                }                                                                                \
                values[LM_ADDR((r_base + seg_len - 1u) * items + items - 1u)] = running;         \
            }                                                                                    \
            barrier(CLK_LOCAL_MEM_FENCE);                                                        \
        }                                                                                        \
        type running = values[LM_ADDR(base + items - 1u)];                                       \
        for (uint i = 0u; i + 1u < items; ++i) {                                                 \
            const uint addr = LM_ADDR(base + i);                                                 \
            const type val  = values[addr];                                                      \
            values[addr]    = running;                                                           \
            running         = op(running, val);                                                  \
        }                                                                                        \
        values[LM_ADDR(base + items - 1u)] = running;                                            \
        barrier(CLK_LOCAL_MEM_FENCE);                                                            \
    }

/* Register-array exclusive block scan (CUB BlockScan::ExclusiveScan(input[ITEMS], output[ITEMS])). */
#define SPLA_DEFINE_BLOCK_SCAN_REG(name, scalar_name, type, op, identity, items)                 \
    static inline void name(__local type* scratch,                                               \
                            const type    input[items],                                          \
                            type          output[items],                                         \
                            const uint    threads,                                               \
                            const uint    local_id) {                                            \
        type thread_agg = input[0];                                                              \
        _Pragma("unroll")                                                                        \
        for (uint i = 1u; i < items; ++i) {                                                      \
            thread_agg = op(thread_agg, input[i]);                                               \
        }                                                                                        \
        type running = scalar_name(scratch, thread_agg, 0, threads, local_id);                   \
        _Pragma("unroll")                                                                        \
        for (uint i = 0u; i < items; ++i) {                                                      \
            const type val = input[i];                                                           \
            output[i]      = running;                                                            \
            running        = op(running, val);                                                   \
        }                                                                                        \
    }

#define SPLA_BLOCK_SCAN_SUM_OP(a, b) ((a) + (b))
#define SPLA_BLOCK_SCAN_MAX_OP(a, b) max((a), (b))

SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(spla_block_scan_sum_int,
                                spla_block_scan_sum_int_scalar,
                                int,
                                SPLA_BLOCK_SCAN_SUM_OP,
                                sub_group_scan_exclusive_add,
                                0)
SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(spla_block_scan_max_int,
                                spla_block_scan_max_int_scalar,
                                int,
                                SPLA_BLOCK_SCAN_MAX_OP,
                                sub_group_scan_exclusive_max,
                                SPLA_INT_MIN)
SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(spla_block_scan_sum_uint,
                                spla_block_scan_sum_uint_scalar,
                                uint,
                                SPLA_BLOCK_SCAN_SUM_OP,
                                sub_group_scan_exclusive_add,
                                0u)
SPLA_DEFINE_BLOCK_SCAN_SUBGROUP(spla_block_scan_max_uint,
                                spla_block_scan_max_uint_scalar,
                                uint,
                                SPLA_BLOCK_SCAN_MAX_OP,
                                sub_group_scan_exclusive_max,
                                0u)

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

#if defined(SPLA_PREFIX_SUM_ENABLE_KERNELS) && (SPLA_PREFIX_SUM_ENABLE_KERNELS == 1)

SPLA_DEFINE_BLOCK_SCAN(spla_prefix_sum_block_scan, TYPE, OP_BINARY, (TYPE) 0)

__kernel void prefix_sum_prescan_unroll(__global TYPE* g_values,
                                        __global TYPE* g_carry,
                                        const uint     n) {
    const uint gid    = get_group_id(0);
    const uint lid    = get_local_id(0);
    const uint gstart = gid * BLOCK_SIZE * 2u;

    __local TYPE s_values[LM_SIZE(BLOCK_SIZE * 2u)];

    const uint i0 = gstart + lid * 2u + 0u;
    const uint i1 = gstart + lid * 2u + 1u;
    const TYPE v0 = i0 < n ? g_values[i0] : (TYPE) 0;
    const TYPE v1 = i1 < n ? g_values[i1] : (TYPE) 0;

    s_values[LM_ADDR(lid * 2u + 0u)] = v0;
    s_values[LM_ADDR(lid * 2u + 1u)] = v1;
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_prefix_sum_block_scan(s_values, BLOCK_SIZE * 2u, BLOCK_SIZE, lid);

    if (get_num_groups(0) > 1u && lid == BLOCK_SIZE - 1u) {
        g_carry[gid] = OP_BINARY(s_values[LM_ADDR(BLOCK_SIZE * 2u - 1u)], v1);
    }

    if (i0 < n) {
        g_values[i0] = s_values[LM_ADDR(lid * 2u + 0u)];
    }
    if (i1 < n) {
        g_values[i1] = s_values[LM_ADDR(lid * 2u + 1u)];
    }
}

__kernel void prefix_sum_prescan(__global TYPE* g_values,
                                 __global TYPE* g_carry,
                                 const uint     n) {
    const uint gid    = get_group_id(0);
    const uint lid    = get_local_id(0);
    const uint gstart = gid * BLOCK_SIZE * 2u;

    __local TYPE s_values[LM_SIZE(BLOCK_SIZE * 2u)];

    const uint i0 = gstart + lid * 2u + 0u;
    const uint i1 = gstart + lid * 2u + 1u;
    const TYPE v0 = i0 < n ? g_values[i0] : (TYPE) 0;
    const TYPE v1 = i1 < n ? g_values[i1] : (TYPE) 0;

    s_values[LM_ADDR(lid * 2u + 0u)] = v0;
    s_values[LM_ADDR(lid * 2u + 1u)] = v1;
    barrier(CLK_LOCAL_MEM_FENCE);

    spla_prefix_sum_block_scan(s_values, BLOCK_SIZE * 2u, BLOCK_SIZE, lid);

    if (get_num_groups(0) > 1u && lid == BLOCK_SIZE - 1u) {
        g_carry[gid] = OP_BINARY(s_values[LM_ADDR(BLOCK_SIZE * 2u - 1u)], v1);
    }

    if (i0 < n) {
        g_values[i0] = s_values[LM_ADDR(lid * 2u + 0u)];
    }
    if (i1 < n) {
        g_values[i1] = s_values[LM_ADDR(lid * 2u + 1u)];
    }
}

__kernel void prefix_sum_propagate(__global TYPE*       g_values,
                                   __global const TYPE* g_carry,
                                   const uint           n) {
    const uint gid = get_global_id(0) + 2u * BLOCK_SIZE;
    const uint cid = gid / (2u * BLOCK_SIZE);

    if (gid < n) {
        g_values[gid] = OP_BINARY(g_values[gid], g_carry[cid]);
    }
}

#endif

#endif
