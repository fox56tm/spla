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
#include "prefix_sum.cl"

#ifndef SCAN_TYPE
    #define SCAN_TYPE uint
#endif

#ifndef OP_KIND
    #define OP_KIND 0
#endif

#ifndef LOAD_KIND
    #define LOAD_KIND 3
#endif

#ifndef STORE_KIND
    #define STORE_KIND 3
#endif

#ifndef SCAN_BLOCK_SIZE
    #define SCAN_BLOCK_SIZE 256
#endif

#ifndef SCAN_ITEMS_PER_THREAD
    #define SCAN_ITEMS_PER_THREAD 1u
#endif


#ifndef CASE_BITS
    #define CASE_BITS 10
#endif

#ifndef CASE_NUM
    #define CASE_NUM 3
#endif

#ifndef CASE_OFFSET
    #define CASE_OFFSET 0
#endif

#ifndef MAX_CHUNKS_CASE
    #define MAX_CHUNKS_CASE 0x80000000u
#endif

#ifndef CASE_DISTINCTION
    #define CASE_DISTINCTION 0x40000000u
#endif

#ifndef SCAN_MASK
    #define SCAN_MASK 0xffffffffu
#endif

#ifndef MERGE_MAX_ELEMENTS
    #define MERGE_MAX_ELEMENTS 512u
#endif

#ifndef MAX_MERGE_CHUNKS
    #define MAX_MERGE_CHUNKS 8u
#endif

#ifndef SIMPLE_MERGE_BLOCK_SIZE
    #define SIMPLE_MERGE_BLOCK_SIZE 128u
#endif

typedef struct {
    uint begin;
    uint end;
    uint count;
} AssignRange;

static inline SCAN_TYPE scan_identity(void) {
#if OP_KIND == 1
    AssignRange empty;
    empty.begin = 0xffffffffu;
    empty.end   = 0xffffffffu;
    empty.count = 0u;
    return empty;
#else
    return (SCAN_TYPE) 0;
#endif
}

static inline SCAN_TYPE scan_op(SCAN_TYPE a, SCAN_TYPE b) {
#if OP_KIND == 1
    if ((a.begin == 0xffffffffu) && (a.count == 0u)) {
        return b;
    }
    if ((b.begin == 0xffffffffu) && (b.count == 0u)) {
        return a;
    }
    if ((a.end == b.begin) && (a.count + b.count < MERGE_MAX_ELEMENTS) &&
        (b.end - a.begin < SIMPLE_MERGE_BLOCK_SIZE)) {
        AssignRange merged;
        merged.begin = a.begin;
        merged.end   = b.end;
        merged.count = a.count + b.count;
        return merged;
    }
    return b;
#else
    return (SCAN_TYPE) ((a & (SCAN_TYPE) (SCAN_MASK)) + b);
#endif
}

static inline SCAN_TYPE load_value(const uint                  id,
                                   const uint                  active_rows,
                                   __global const SCAN_TYPE*   g_source,
                                   __global const uint*        g_shared_rows,
                                   __global const uint*        g_max_per_row,
                                   __global const uint*        g_chunk_counter,
                                   __global const AssignRange* g_ranges) {
#if LOAD_KIND == 0
    const uint row      = g_shared_rows[id];
    const uint chunks   = g_chunk_counter[row];
    const uint max_rows = g_max_per_row[row];
    uint       type     = 2u;
    if ((chunks == 2u) && (max_rows < MERGE_MAX_ELEMENTS)) {
        type = 0u;
    } else if (((chunks & (~MAX_CHUNKS_CASE)) < MAX_MERGE_CHUNKS) && ((chunks & CASE_DISTINCTION) == 0u)) {
        type = 1u;
    }
    if ((type < CASE_OFFSET) || (type >= CASE_OFFSET + CASE_NUM)) {
        return (SCAN_TYPE) 0u;
    }
    const SCAN_TYPE marker = ((SCAN_TYPE) 1u << (CASE_BITS - 1u)) | (SCAN_TYPE) 1u;
    return marker << (CASE_BITS * (type - CASE_OFFSET));
#elif LOAD_KIND == 1
    AssignRange range;
    range.begin = id;
    range.end   = id + 1u;
    range.count = g_max_per_row[g_shared_rows[id]];
    return range;
#elif LOAD_KIND == 2
    if (id >= active_rows - 1u) {
        return (SCAN_TYPE) 0x80000001u;
    }
    const AssignRange current = g_ranges[id];
    const AssignRange next    = g_ranges[id + 1u];
    return (current.begin == next.begin) ? (SCAN_TYPE) 0u : (SCAN_TYPE) 0x80000001u;
#elif LOAD_KIND == 4
    if (id >= active_rows - 1u) {
        return (SCAN_TYPE) 0x80000001u;
    }
    __global const uint2* pairs   = (__global const uint2*) g_ranges;
    const uint2           current = pairs[id];
    const uint2           next    = pairs[id + 1u];
    return (current.x == next.x) ? (SCAN_TYPE) 0u : (SCAN_TYPE) 0x80000001u;
#else

    return g_source[id];
#endif
}

static inline void consume_value(const uint            id,
                                 const SCAN_TYPE       value,
                                 const uint            active_rows,
                                 __global SCAN_TYPE*   g_output,
                                 __global const uint*  g_shared_rows,
                                 __global const uint*  g_max_per_row,
                                 __global const uint*  g_chunk_counter,
                                 __global AssignRange* g_ranges,
                                 __global uint*        g_per_block_offsets,
                                 __global uint*        g_counters) {
#if STORE_KIND == 0
    const SCAN_TYPE mask   = (SCAN_TYPE) 1u << (CASE_BITS - 1u);
    const SCAN_TYPE select = mask - (SCAN_TYPE) 1u;
    if (id == active_rows - 1u) {
        for (uint i = 0u; i < CASE_NUM; ++i) {
            if ((i + CASE_OFFSET) < 3u) {
                g_counters[CASE_OFFSET + i] = (uint) ((value >> (CASE_BITS * i)) & select);
            }
        }
        g_counters[3]                         = 0u;
        g_per_block_offsets[active_rows * 3u] = 0u;
    }

    uint type   = 0xffffffffu;
    uint offset = 0u;
    for (uint i = 0u; i < CASE_NUM; ++i) {
        if ((value & (mask << (CASE_BITS * i))) != (SCAN_TYPE) 0u) {
            type   = i;
            offset = (uint) ((value >> (CASE_BITS * i)) & select);
        }
    }
    if (type == 0xffffffffu) {
        return;
    }
    type += CASE_OFFSET;
    g_per_block_offsets[active_rows * type + offset - 1u] = g_shared_rows[id];
#elif STORE_KIND == 1
    g_ranges[id] = value;
#elif STORE_KIND == 2
    if ((value & 0x80000000u) != 0u) {
        g_per_block_offsets[value & 0x7fffffffu] = id + 1u;
    }
    if (id == active_rows - 1u) {
        g_counters[3] = (uint) (value & 0x7fffffffu);
    }
#elif STORE_KIND == 4
    ((__global uint2*) g_output)[id] = (uint2) (value.begin, value.end);
#else
    (void) g_shared_rows;
    (void) g_max_per_row;
    (void) g_chunk_counter;
    (void) g_ranges;
    (void) g_per_block_offsets;
    (void) g_counters;
    g_output[id] = value;
#endif
}

SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP(spla_assign_block_scan_scalar, SCAN_TYPE, scan_op, scan_identity())


__kernel void assign_combine_blocks_prescan(__global const SCAN_TYPE*   g_source,
                                            __global SCAN_TYPE*         g_carry,
                                            __global const uint*        g_shared_rows,
                                            __global const uint*        g_max_per_row,
                                            __global const uint*        g_chunk_counter,
                                            __global const AssignRange* g_ranges,
                                            const uint                  n) {
    __local SCAN_TYPE partials[LM_SIZE(SCAN_BLOCK_SIZE + 1u)];
#if SCAN_ITEMS_PER_THREAD > 1u
    __local SCAN_TYPE s_exchange[LM_SIZE(SCAN_BLOCK_SIZE * SCAN_ITEMS_PER_THREAD)];
#endif

    const uint tid       = (uint) get_local_id(0);
    const uint block     = (uint) get_group_id(0);
    const uint tile_base = block * SCAN_BLOCK_SIZE * SCAN_ITEMS_PER_THREAD;

    /* Coalesced striped global load -> SLM transpose -> blocked register order. */
#if SCAN_ITEMS_PER_THREAD > 1u
    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
        const uint local_idx = tid + i * SCAN_BLOCK_SIZE;
        const uint gid       = tile_base + local_idx;
        s_exchange[LM_ADDR(local_idx)] =
                gid < n ? load_value(gid, n, g_source, g_shared_rows, g_max_per_row, g_chunk_counter, g_ranges)
                        : scan_identity();
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SCAN_TYPE aggregate = scan_identity();
    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
        aggregate = scan_op(aggregate, s_exchange[LM_ADDR(tid * SCAN_ITEMS_PER_THREAD + i)]);
    }
#else
    const uint      gid       = tile_base + tid;
    const SCAN_TYPE aggregate = gid < n ? load_value(gid, n, g_source, g_shared_rows, g_max_per_row, g_chunk_counter,
                                                     g_ranges)
                                        : scan_identity();
#endif

    SCAN_TYPE block_aggregate;
    (void) spla_assign_block_scan_scalar(partials, aggregate, &block_aggregate, SCAN_BLOCK_SIZE, tid);

    if (tid == 0u) {
        g_carry[block] = block_aggregate;
    }
}

__kernel void assign_combine_blocks_propagate(__global SCAN_TYPE*       g_output,
                                              __global const SCAN_TYPE* g_carry,
                                              __global const uint*      g_shared_rows,
                                              __global const uint*      g_max_per_row,
                                              __global const uint*      g_chunk_counter,
                                              __global AssignRange*     g_ranges,
                                              __global uint*            g_per_block_offsets,
                                              __global uint*            g_counters,
                                              const uint                n,
                                              const uint                active_rows) {
    __local SCAN_TYPE partials[LM_SIZE(SCAN_BLOCK_SIZE + 1u)];
#if SCAN_ITEMS_PER_THREAD > 1u
    __local SCAN_TYPE s_exchange[LM_SIZE(SCAN_BLOCK_SIZE * SCAN_ITEMS_PER_THREAD)];
#endif

    const uint      tid       = (uint) get_local_id(0);
    const uint      block     = (uint) get_group_id(0);
    const uint      tile_base = block * SCAN_BLOCK_SIZE * SCAN_ITEMS_PER_THREAD;
    const SCAN_TYPE carry     = (get_num_groups(0) == 1u) ? scan_identity() : g_carry[block];
    SCAN_TYPE       items[SCAN_ITEMS_PER_THREAD];

    /* Coalesced striped global load -> SLM transpose -> blocked register order. */
#if SCAN_ITEMS_PER_THREAD > 1u
    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
        const uint local_idx = tid + i * SCAN_BLOCK_SIZE;
        const uint gid       = tile_base + local_idx;
        s_exchange[LM_ADDR(local_idx)] =
                gid < n ? load_value(gid, active_rows, g_output, g_shared_rows, g_max_per_row, g_chunk_counter,
                                     g_ranges)
                        : scan_identity();
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SCAN_TYPE aggregate = scan_identity();
    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
        items[i]  = s_exchange[LM_ADDR(tid * SCAN_ITEMS_PER_THREAD + i)];
        aggregate = scan_op(aggregate, items[i]);
    }
#else
    const uint gid = tile_base + tid;
    items[0]       = gid < n ? load_value(gid, active_rows, g_output, g_shared_rows, g_max_per_row, g_chunk_counter,
                                          g_ranges)
                             : scan_identity();
    SCAN_TYPE aggregate = items[0];
#endif

    const SCAN_TYPE local_exclusive = spla_assign_block_scan_scalar(partials, aggregate, 0, SCAN_BLOCK_SIZE, tid);
    const SCAN_TYPE thread_prefix   = (get_num_groups(0) == 1u) ? local_exclusive : scan_op(carry, local_exclusive);

#if SCAN_ITEMS_PER_THREAD > 1u
    /* Ensure all threads finished reading s_exchange before transposing outputs back to striped order. */
    barrier(CLK_LOCAL_MEM_FENCE);
    SCAN_TYPE prefix = thread_prefix;
    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
#if STORE_KIND == 3
        s_exchange[LM_ADDR(tid * SCAN_ITEMS_PER_THREAD + i)] = prefix;
#else
        s_exchange[LM_ADDR(tid * SCAN_ITEMS_PER_THREAD + i)] = scan_op(prefix, items[i]);
#endif
        prefix = scan_op(prefix, items[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    _Pragma("unroll")
    for (uint i = 0u; i < SCAN_ITEMS_PER_THREAD; ++i) {
        const uint local_idx = tid + i * SCAN_BLOCK_SIZE;
        const uint gid       = tile_base + local_idx;
        if (gid < n) {
            const SCAN_TYPE value = s_exchange[LM_ADDR(local_idx)];
#if STORE_KIND == 3
            g_output[gid] = value;
#else
            consume_value(gid, value, active_rows, g_output, g_shared_rows, g_max_per_row, g_chunk_counter, g_ranges,
                          g_per_block_offsets, g_counters);
#endif
        }
    }
#else
    if (gid < n) {
#if STORE_KIND == 3
        g_output[gid] = thread_prefix;
#else
        const SCAN_TYPE value = scan_op(thread_prefix, items[0]);
        consume_value(gid, value, active_rows, g_output, g_shared_rows, g_max_per_row, g_chunk_counter, g_ranges,
                      g_per_block_offsets, g_counters);
#endif
    }
#endif
}

