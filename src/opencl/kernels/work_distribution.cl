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

int wd_assign_prepare(volatile __local int* work_sum,
                      volatile __local int* work_offsets,
                      volatile __local int* scan,
                      __private int*        work_element_out,
                      const int             num_distribute,
                      const uint            lid) {
    for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {
        work_offsets[LM_ADDR(i * WD_THREADS + lid)] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        const uint slot = lid + i * WD_THREADS;
        const int  v    = work_sum[LM_ADDR(slot)];
        const int  vn   = work_sum[LM_ADDR(slot + 1u)];
        if (v < WD_THREADS * WD_MAX_ELEMENTS_PER_THREAD_OUT && v != vn) {
            work_offsets[LM_ADDR((uint)v)] = (int)slot;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int limit = min(num_distribute, work_sum[LM_ADDR(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN)]);

    for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {
        work_element_out[i] = work_offsets[LM_ADDR(lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + i)];
    }
    for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {
        scan[LM_ADDR(lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + i)] = work_element_out[i];
    }
    for (uint slot = lid; slot < WD_SCAN_MAX_SIZE; slot += WD_THREADS) {
        if (slot >= WD_THREADS * WD_MAX_ELEMENTS_PER_THREAD_OUT) {
            scan[LM_ADDR(slot)] = WD_INT_MIN;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    wd_scan_max(scan, lid);

    for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {
        work_element_out[i] = max(scan[LM_ADDR(lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + i)], work_element_out[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    return limit;
}

void wd_assign_consume(volatile __local int* work_sum, const int limit, const uint lid) {
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        const uint slot                  = lid + i * WD_THREADS;
        work_sum[LM_ADDR(slot + 1u)] = max(0, work_sum[LM_ADDR(slot + 1u)] - limit);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

int wd_assign_striped(volatile __local int* work_sum,
                      volatile __local int* work_offsets,
                      volatile __local int* scan,
                      __private int*        work_element_out,
                      __private int*        within_element_id,
                      const int             num_distribute,
                      const uint            lid) {
    const int limit = wd_assign_prepare(work_sum, work_offsets, scan, work_element_out, num_distribute, lid);

    for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {
        work_offsets[LM_ADDR(lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + i)] = work_element_out[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int out_elements = WD_MAX_ELEMENTS_PER_THREAD_OUT;
    for (int i = (int)WD_MAX_ELEMENTS_PER_THREAD_OUT - 1; i >= 0; --i) {
        const int q = i * (int)WD_THREADS + (int)lid;
        if (q < limit) {
            work_element_out[i]  = work_offsets[LM_ADDR((uint)q)];
            within_element_id[i] = work_sum[LM_ADDR((uint)work_element_out[i] + 1u)] - q - 1;
        } else {
            out_elements          = i;
            work_element_out[i]   = -1;
            within_element_id[i] = -1;
        }
    }

    wd_assign_consume(work_sum, limit, lid);
    return out_elements;
}

int wd_assign_blocked(volatile __local int* work_sum,
                      volatile __local int* work_offsets,
                      volatile __local int* scan,
                      __private int*        work_element_out,
                      __private int*        within_element_id,
                      const int             num_distribute,
                      const uint            lid) {
    const int limit = wd_assign_prepare(work_sum, work_offsets, scan, work_element_out, num_distribute, lid);

    int out_elements = WD_MAX_ELEMENTS_PER_THREAD_OUT;
    for (int i = (int)WD_MAX_ELEMENTS_PER_THREAD_OUT - 1; i >= 0; --i) {
        const int q = (int)(lid * WD_MAX_ELEMENTS_PER_THREAD_OUT) + i;
        within_element_id[i] = work_sum[LM_ADDR((uint)work_element_out[i] + 1u)] - q - 1;
        if (q >= limit) {
            out_elements = i;
        }
    }

    wd_assign_consume(work_sum, limit, lid);
    return out_elements;
}

#define WD_ASSIGN_KERNEL(name, helper)                                                    \
    __kernel void name(__global int*  g_work_sum,                                         \
                       __global int*  g_work_element_out,                                 \
                       __global int*  g_within_element_id,                                \
                       __global uint* g_out_elements,                                     \
                       const int      num_distribute) {                                   \
        const uint lid = get_local_id(0);                                                 \
                                                                                          \
        __local int s_work_sum[LM_SIZE(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN + 1u)];      \
        __local int s_work_offsets[LM_SIZE(WD_THREADS * WD_MAX_ELEMENTS_PER_THREAD_OUT)];  \
        __local int s_scan[LM_SIZE(WD_SCAN_MAX_SIZE)];                                    \
                                                                                          \
        for (uint slot = lid; slot <= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN;             \
             slot += WD_THREADS) {                                                        \
            s_work_sum[LM_ADDR(slot)] = g_work_sum[slot];                                 \
        }                                                                                 \
        barrier(CLK_LOCAL_MEM_FENCE);                                                     \
                                                                                          \
        int work_element_out[WD_MAX_ELEMENTS_PER_THREAD_OUT];                             \
        int within_element_id[WD_MAX_ELEMENTS_PER_THREAD_OUT];                            \
        const int out_elements = helper(s_work_sum,                                       \
                                        s_work_offsets,                                   \
                                        s_scan,                                          \
                                        work_element_out,                                 \
                                        within_element_id,                                \
                                        num_distribute,                                   \
                                        lid);                                             \
                                                                                          \
        g_out_elements[lid] = (uint)out_elements;                                         \
        for (uint i = 0; i < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++i) {                        \
            const uint index           = lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + i;        \
            g_work_element_out[index]  = work_element_out[i];                             \
            g_within_element_id[index] = within_element_id[i];                            \
        }                                                                                 \
        for (uint slot = lid; slot <= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN;             \
             slot += WD_THREADS) {                                                        \
            g_work_sum[slot] = s_work_sum[LM_ADDR(slot)];                                 \
        }                                                                                 \
    }

WD_ASSIGN_KERNEL(wd_assign_striped_kernel, wd_assign_striped)
WD_ASSIGN_KERNEL(wd_assign_blocked_kernel, wd_assign_blocked)

#undef WD_ASSIGN_KERNEL

int wd_work_available(volatile __local int* work_sum) {
    return work_sum[LM_ADDR(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN)];
}

void wd_remove_work(volatile __local int* work_sum, const int amount, const uint lid) {
    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
        const uint slot = lid + i * WD_THREADS;
        work_sum[LM_ADDR(slot + 1u)] = max(0, work_sum[LM_ADDR(slot + 1u)] - amount);
    }
}

__kernel void wd_state_kernel(__global int* g_work_sum,
                              __global int* g_result,
                              const int     op,
                              const int     amount) {
    const uint lid = get_local_id(0);

    __local int s_work_sum[LM_SIZE(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN + 1u)];

    for (uint slot = lid; slot <= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN; slot += WD_THREADS) {
        s_work_sum[LM_ADDR(slot)] = g_work_sum[slot];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (op == 0) {
        if (lid == 0) {
            g_result[0] = wd_work_available(s_work_sum);
        }
        return;
    }

    wd_remove_work(s_work_sum, amount, lid);

    if (op == 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
    } else {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            g_result[0] = wd_work_available(s_work_sum);
        }
    }

    for (uint slot = lid; slot <= WD_THREADS * WD_ELEMENTS_PER_THREAD_IN; slot += WD_THREADS) {
        g_work_sum[slot] = s_work_sum[LM_ADDR(slot)];
    }
}

__kernel void wd_consumer_smoke_kernel(__global const int* g_counts,
                                       __global int*       g_stream_slots,
                                       __global int*       g_stream_within,
                                       __global int*       g_result,
                                       const int           num_distribute) {
    const uint lid = get_local_id(0);

    __local int s_work_sum[LM_SIZE(WD_THREADS * WD_ELEMENTS_PER_THREAD_IN + 1u)];
    __local int s_scan_sum[LM_SIZE(WD_SCAN_SUM_SIZE)];
    __local int s_work_offsets[LM_SIZE(WD_THREADS * WD_MAX_ELEMENTS_PER_THREAD_OUT)];
    __local int s_scan_max[LM_SIZE(WD_SCAN_MAX_SIZE)];

    int counts[WD_ELEMENTS_PER_THREAD_IN];
    for (uint i = 0; i < WD_ELEMENTS_PER_THREAD_IN; ++i) {
#if WD_BLOCKIN == 0
        counts[i] = g_counts[lid + i * WD_THREADS];
#else
        counts[i] = g_counts[lid * WD_ELEMENTS_PER_THREAD_IN + i];
#endif
    }

    wd_initialize(s_work_sum, s_scan_sum, counts, lid);

    const int available = wd_work_available(s_work_sum);

    int work_element_out[WD_MAX_ELEMENTS_PER_THREAD_OUT];
    int within_element_id[WD_MAX_ELEMENTS_PER_THREAD_OUT];
#if WD_BLOCKOUT == 0
    const int out_elements = wd_assign_striped(s_work_sum,
                                               s_work_offsets,
                                               s_scan_max,
                                               work_element_out,
                                               within_element_id,
                                               num_distribute,
                                               lid);
#else
    const int out_elements = wd_assign_blocked(s_work_sum,
                                               s_work_offsets,
                                               s_scan_max,
                                               work_element_out,
                                               within_element_id,
                                               num_distribute,
                                               lid);
#endif
    (void)out_elements;

    const int limit = min(num_distribute, available);
    for (uint j = 0; j < WD_MAX_ELEMENTS_PER_THREAD_OUT; ++j) {
#if WD_BLOCKOUT == 0
        const uint q = j * WD_THREADS + lid;
#else
        const uint q = lid * WD_MAX_ELEMENTS_PER_THREAD_OUT + j;
#endif
        if (q < (uint)limit) {
            g_stream_slots[q]  = work_element_out[j];
            g_stream_within[q] = within_element_id[j];
        } else {
            g_stream_slots[q]  = -1;
            g_stream_within[q] = -1;
        }
    }

    if (lid == 0) {
        g_result[0] = wd_work_available(s_work_sum);
    }
}
