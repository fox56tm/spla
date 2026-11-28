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

#ifndef SPLA_MXM_COMPUTE_SPGEMM_PART_CL
#define SPLA_MXM_COMPUTE_SPGEMM_PART_CL

#ifndef CSP_THREADS
#define CSP_THREADS 128u
#endif
#ifndef CSP_NNZ_PER_THREAD
#define CSP_NNZ_PER_THREAD 2u
#endif
#ifndef CSP_RETAIN_ELEMENTS_PER_THREAD
#define CSP_RETAIN_ELEMENTS_PER_THREAD 1u
#endif
#ifndef CSP_INPUT_ELEMENTS_PER_THREAD
#define CSP_INPUT_ELEMENTS_PER_THREAD 2u
#endif
#ifndef CSP_COMBINE_ELEMENTS_PER_THREAD
#define CSP_COMBINE_ELEMENTS_PER_THREAD 3u
#endif
#ifndef CSP_MERGE_MAX_PATH_OPTIONS
#define CSP_MERGE_MAX_PATH_OPTIONS 8u
#endif
#ifndef CSP_SORT_TYPE_MODE
#define CSP_SORT_TYPE_MODE 0u
#endif
#ifndef CSP_ROW_BITS
#define CSP_ROW_BITS 4u
#endif
#ifndef CSP_COL_BITS
#define CSP_COL_BITS 3u
#endif
#ifndef AROW_ENCODING
#define AROW_ENCODING 0
#endif
#ifndef CSP_INDEX_BITS
#define CSP_INDEX_BITS 32
#endif
#ifndef CSP_LEFT_TYPE
#define CSP_LEFT_TYPE int
#endif
#ifndef CSP_RIGHT_TYPE
#define CSP_RIGHT_TYPE int
#endif
#ifndef CSP_VALUE_TYPE
#define CSP_VALUE_TYPE int
#endif
#ifndef CSP_DIRECT_VALUE_TYPE
#define CSP_DIRECT_VALUE_TYPE CSP_VALUE_TYPE
#endif
#ifndef CSP_ADDITIVE_IDENTITY
#define CSP_ADDITIVE_IDENTITY 0
#endif
#ifndef CSP_ADD
#define CSP_ADD(a, b) ((a) + (b))
#endif
#ifndef CSP_MUL
#define CSP_MUL(a, b) ((a) * (b))
#endif

#if CSP_INDEX_BITS == 64
typedef ulong CspIndex;
#define UPDATE_VALUE_TYPE_64 1
#else
typedef uint CspIndex;
#endif

#define CSP_NNZ_PER_BLOCK (CSP_THREADS * CSP_NNZ_PER_THREAD)
#define CSP_TEMP_ITEMS_PER_BLOCK (CSP_THREADS * CSP_RETAIN_ELEMENTS_PER_THREAD)
#define CSP_COMBINE_ITEMS (CSP_THREADS * CSP_COMBINE_ELEMENTS_PER_THREAD)
#define CSP_COMBINE_SCAN_ITEMS 512u
#define CSP_MERGE_PATH_BITS 4u
#define CSP_MERGE_ELEMENTS_PER_THREAD (CSP_MERGE_MAX_PATH_OPTIONS * CSP_MERGE_PATH_BITS * 2u)
#define CSP_SAC_ROW_END_FLAG 0x10000u
#define CSP_SAC_ROW_COUNT_SHIFT 17u
#define CSP_MAX_CHUNKS_CASE 0x80000000u
#define CSP_GENERALIZED_CASE 0xC0000000u
#define CSP_CASE_DISTINCTION 0x40000000u
#define CSP_KEY_MASK(bits) ((((SacKey) 1) << (bits)) - (SacKey) 1)
#define CSP_KEY_ROW_SHIFT (CSP_COL_BITS)

#define AROW_INDEX_BITS CSP_INDEX_BITS
#define AROW_NNZ_PER_BLOCK CSP_NNZ_PER_BLOCK
#define AROW_THREADS CSP_THREADS

#define WD_THREADS CSP_THREADS
#define WD_ELEMENTS_PER_THREAD_IN CSP_NNZ_PER_THREAD
#define WD_MAX_ELEMENTS_PER_THREAD_OUT CSP_COMBINE_ELEMENTS_PER_THREAD
#define WD_SCAN_SUM_SIZE CSP_NNZ_PER_BLOCK
#define WD_SCAN_MAX_SIZE CSP_COMBINE_SCAN_ITEMS
#define WD_BLOCKIN 0

#define SAC_THREADS CSP_THREADS
#define SAC_ELEMENTS_PER_THREAD CSP_MERGE_ELEMENTS_PER_THREAD
#define SAC_VALUE_TYPE CSP_VALUE_TYPE
#define SAC_COL_BITS CSP_COL_BITS
#define SAC_ADD_VALUES(a, b) CSP_ADD(a, b)
#define SAC_ADDITIVE_IDENTITY CSP_ADDITIVE_IDENTITY
#define SAC_SAME_ELEMENT(a, b) ((a) == (b))
#define SAC_SAME_ROW(a, b) (((a) >> CSP_COL_BITS) == ((b) >> CSP_COL_BITS))
#define SAC_DEBUG_PRINT 0

#define CHUNK_INDEX_BITS CSP_INDEX_BITS
#define CHUNK_VALUE_TYPE CSP_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE CSP_DIRECT_VALUE_TYPE
#define CHUNK_MULTIPLIER_TYPE CSP_LEFT_TYPE

#define UPDATE_VALUE_TYPE CspIndex
#define UPDATE_VALUE_COUNT 8u

#include "a_row_storage.cl"
#include "work_distribution.cl"
#include "block_scan.cl"
#include "sort_and_combine_device.cl"
#include "chunk.cl"
#include "mxm_helper_functions.cl"

#if CSP_SORT_TYPE_MODE == 2u
#define CSP_KEY_BITS 64
#else
#define CSP_KEY_BITS 32
#endif

#define CSP_CONSUME_WORK(state, count, lid)                                                                            \
    {                                                                                                                  \
        if ((lid) == 0u) {                                                                                             \
            atomic_add(&(state), (uint) (count));                                                                      \
        }                                                                                                              \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                                   \
    }

typedef struct {
    AROW_INDEX_TYPE arow_row_ids[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    AROW_REFERENCE_TYPE arow_references[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    CspIndex a_col_ids[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    CSP_LEFT_TYPE a_values[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    uint a_work[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    uint direct_flags[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    CspIndex staged_row_ids[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    CspIndex staged_col_ids[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    CSP_VALUE_TYPE staged_values[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    uint staged_counts[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    AROW_ENCODED_ROW_TYPE current_row_ids[LM_SIZE(CSP_THREADS + 1u)];
    CspIndex current_col_ids[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    CSP_VALUE_TYPE current_values[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    uint current_counts[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
    CspIndex min_col;
    CspIndex max_col;
    CspIndex min_row;
    CspIndex max_row;
    uint block_start_end[2];
    uint chunk_pointer_position;
    uint chunk_counter;
    uint consumedwork;
    uint runflag;
    uint temp_data;
    uint last_row_count;
    uint first_row_count;
    uint alloc_data;
    uint emit_count;
    uint emit_end;
    uint emit_shared_last;
    uint emit_last_count;
    uint direct_chunk_rows;
    uint direct_alloc_failed;
    uint multi_chunk;
    uint splitting_row;
    uint restart_work;
    uint pointer_base;
    ulong chunk_start_offset;
} CspCommon;

typedef union {
    SacScratch sac;
    struct {
        CspIndex values[LM_SIZE(CSP_THREADS)];
    } minmax;
    struct {
        CspIndex columns[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        CSP_LEFT_TYPE values[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        AROW_ENCODED_ROW_TYPE rows[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        int work[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    } compact;
} CspScratch;

typedef struct {
    int work_sum[LM_SIZE(CSP_NNZ_PER_BLOCK + 1u)];
    int scan_sum[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    int work_offsets[LM_SIZE(CSP_COMBINE_ITEMS)];
    int scan_max[LM_SIZE(CSP_COMBINE_SCAN_ITEMS)];
    uint direct_scan[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    uint nondirect_scan[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    uint break_scan[LM_SIZE(CSP_COMBINE_SCAN_ITEMS)];
} CspWorkScratch;

static inline SacKey csp_make_key(const CspIndex row,
                                  const CspIndex col,
                                  const CspIndex min_row,
                                  const CspIndex min_col) {
    const SacKey key_row = (SacKey) (row - min_row);
    const SacKey key_col = (SacKey) (col - min_col);
    return (key_row << CSP_COL_BITS) | key_col;
}

static uint csp_last_row_count(volatile __local CspCommon* common, const uint end) {
    for (uint write = end; write > 0u; --write) {
        const uint addr = LM_ADDR(write - 1u);
        if (common->current_counts[addr] != 0u) {
            return common->staged_counts[addr];
        }
    }
    return 0u;
}

static uint csp_next_split_end(volatile __local CspCommon* common, const uint start, const uint limit) {
    if (start >= limit || common->direct_chunk_rows == 0u) {
        return limit;
    }

    const uint start_row = (uint) spla_arow_decode_row(common->arow_row_ids,
                                                       common->staged_row_ids[LM_ADDR(start)]);
    uint direct_index = 0u;
    while (direct_index < common->direct_chunk_rows) {
        const uint direct_row = (uint) spla_arow_decode_row(
                common->arow_row_ids,
                spla_arow_get_encoded_row(common->arow_row_ids, common->arow_references, direct_index));
        if (direct_row > start_row) {
            break;
        }
        ++direct_index;
    }
    if (direct_index >= common->direct_chunk_rows) {
        return limit;
    }

    const uint split_row = (uint) spla_arow_decode_row(
            common->arow_row_ids,
            spla_arow_get_encoded_row(common->arow_row_ids, common->arow_references, direct_index));
    const uint max_row = (uint) spla_arow_decode_row(common->arow_row_ids, common->max_row);
    if (split_row <= start_row || split_row >= max_row) {
        return limit;
    }

    for (uint write = start + 1u; write < limit; ++write) {
        const uint prev_row = (uint) spla_arow_decode_row(common->arow_row_ids,
                                                          common->staged_row_ids[LM_ADDR(write - 1u)]);
        const uint row = (uint) spla_arow_decode_row(common->arow_row_ids,
                                                     common->staged_row_ids[LM_ADDR(write)]);
        if (prev_row < split_row && row >= split_row) {
            return write;
        }
    }
    return limit;
}

static int csp_emit_chunk_range(volatile __local CspCommon* common,
                                __global uchar* chunks,
                                __global uint* chunk_alloc,
                                __global uint* chunk_pointer_alloc,
                                __global ulong* chunks_pointers,
                                __global uint* output_row_count,
                                __global ulong* output_row_list_heads,
                                __global uint* output_row_chunk_count,
                                __global uint* shared_rows_tracker,
                                __global uint* shared_rows_alloc,
                                __global uint* run_flags,
                                __global uint* completion_status,
                                __global uint* chunk_counter,
                                __global uint* chunk_pointer_position,
                                const uint group,
                                const uint lid,
                                const uint start,
                                const uint end,
                                const int shared_last,
                                const uint runflag,
                                const uint capacity,
                                const uint pointer_capacity) {
    if (lid == 0u) {
        int worstcase_rem = 0;
        common->chunk_start_offset = spla_chunk_complete_alloc(end - start,
                                                               chunk_alloc,
                                                               chunk_pointer_alloc,
                                                               chunks_pointers,
                                                               pointer_capacity,
                                                               chunk_pointer_position,
                                                               capacity,
                                                               &worstcase_rem,
                                                               run_flags + group,
                                                               1);
        if (common->chunk_start_offset == CHUNK_INVALID_OFFSET) {
            completion_status[group] = runflag;
            chunk_counter[group]     = common->chunk_counter;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common->chunk_start_offset == CHUNK_INVALID_OFFSET) {
        return 0;
    }

    __global uchar* header = spla_chunk_header(chunks, (uint) common->chunk_start_offset);
    for (uint write = start + lid; write < end; write += CSP_THREADS) {
        const uint addr  = LM_ADDR(write);
        const uint row  = (uint) common->staged_row_ids[addr];
        const uint count = common->staged_counts[addr];
        spla_chunk_values(header, end - start)[write - start]  = common->staged_values[addr];
        spla_chunk_indices(header, end - start)[write - start] = (ChunkIndex) common->staged_col_ids[addr];
        if (count != 0u) {
            atomic_add(output_row_count + row, count);
        }
    }

    if (lid == 0u) {
        const uint    headers       = shared_last != 0 ? 2u : 1u;
        uint          first_count   = 0u;
        for (uint write = start; write < end; ++write) {
            const uint addr = LM_ADDR(write);
            if (common->current_counts[addr] != 0u) {
                first_count = common->staged_counts[addr];
                break;
            }
        }
        const uint    last_count    = csp_last_row_count(common, end);
        const uint    sorting_bits  = 32u - (uint) clz((uint) CSP_NNZ_PER_BLOCK);
        const CspIndex first_row    = common->staged_row_ids[LM_ADDR(start)];
        for (uint slot = 0u; slot < headers; ++slot) {
            const ChunkSortType sort_key = ((ChunkSortType) group << sorting_bits) | (common->chunk_counter + slot);
            spla_chunk_place(chunks,
                             (uint) common->chunk_start_offset,
                             end - start,
                             (ChunkIndex) first_row,
                             first_count,
                             last_count,
                             sort_key);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < (shared_last != 0 ? 2u : 1u)) {
        const uint row = lid == 0u ? (uint) common->staged_row_ids[LM_ADDR(start)]
                                   : (uint) common->staged_row_ids[LM_ADDR(end - 1u)];
        spla_chunk_add_potentially_shared_row(row,
                                              chunks,
                                              common->chunk_start_offset,
                                              lid == 0u ? 1 : 0,
                                              output_row_list_heads,
                                              shared_rows_tracker,
                                              shared_rows_alloc,
                                              0);
        atomic_add(output_row_chunk_count + row, 1u);
    }
    if (lid == 0u) {
        common->chunk_counter += shared_last != 0 ? 2u : 1u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    return 1;
}

__kernel void spla_mxm_compute_spgemm_part_kernel(__global const CSP_LEFT_TYPE*  values_a,
                                                   __global const CspIndex*       indices_a,
                                                   __global const uint*           offsets_a,
                                                   __global const CSP_RIGHT_TYPE* values_b,
                                                   __global const CspIndex*       indices_b,
                                                   __global const uint*           offsets_b,
                                                   __global const uint*           starting_ids,
                                                   __global const uint*           nnz,
                                                   const uint                     rows,
                                                   __global uchar*                chunks,
                                                   __global uint*                 chunk_alloc,
                                                   __global uint*                 chunk_worst_case,
                                                   const uint                     capacity,
                                                   __global ulong*                chunks_pointers,
                                                   __global uint*                 chunk_pointer_alloc,
                                                   const uint                     chunk_pointer_capacity,
                                                   __global uint*                 output_row_count,
                                                   __global ulong*                output_row_list_heads,
                                                   __global uint*                 output_row_chunk_count,
                                                   __global uint*                 shared_rows_tracker,
                                                   __global uint*                 shared_rows_alloc,
                                                   __global const uint*           expected_row_overlap,
                                                   __global const uint*           expected_row_overlap_inv,
                                                   __global uint*                 run_flags,
                                                   __global uint*                 completion_status,
                                                   __global uint*                 chunk_counter,
                                                   __global uint*                 chunk_pointer_position,
                                                   __global const CspIndex*       direct_indices_base,
                                                   __global const CSP_DIRECT_VALUE_TYPE* direct_values_base,
                                                   const uint                     cut_off,
                                                   const uint                     pointer_mask,
                                                   const uint                     status_mask) {
    const uint lid   = (uint) get_local_id(0);
    const uint group = (uint) get_group_id(0);

    __local CspCommon common;
    __local CspScratch scratch;
    __local CspWorkScratch work_scratch;

    (void) rows;
    (void) pointer_mask;
    (void) chunk_worst_case;
    (void) expected_row_overlap;
    (void) expected_row_overlap_inv;
    if (lid < 2u) {
        common.block_start_end[lid] = starting_ids[group + lid];
    }
    if (lid == 0u) {
        common.chunk_pointer_position = 0u;
        common.chunk_counter          = chunk_counter[group];
        common.runflag                = run_flags[group] != 0u ? 0xFFFFFFFFu : completion_status[group];
        common.consumedwork           = (common.runflag & 0x80000000u) == 0u ? common.runflag : 0u;
        common.restart_work           = common.runflag;
        common.temp_data              = 0u;
        common.last_row_count         = 0u;
        common.first_row_count        = 0u;
        common.alloc_data             = 0u;
        common.emit_count             = 0u;
        common.emit_last_count        = 0u;
        common.direct_chunk_rows      = 0u;
        common.direct_alloc_failed    = 0u;
        common.multi_chunk            = 0u;
        common.splitting_row          = (uint) -1;
        common.min_col                = (CspIndex) -1;
        common.max_col                = 0u;
        common.min_row                = (CspIndex) -1;
        common.max_row                = 0u;
    }
    if (lid == 1u) {
        atomic_or(run_flags + group, status_mask);
    }

    spla_arow_clear(common.arow_row_ids, common.arow_references, lid);

    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.runflag == 0xFFFFFFFFu) {
        if (lid == 0u) {
            completion_status[group] = common.runflag;
        }
        return;
    }

    const uint group_nnz_start = group * CSP_NNZ_PER_BLOCK;
    const int  worknnz         = (int) min(CSP_NNZ_PER_BLOCK, nnz[group] - group_nnz_start);
    const uint first_row       = common.block_start_end[0];
    const uint end_row         = common.block_start_end[1];

    for (uint row = first_row + lid; row <= end_row; row += CSP_THREADS) {
        const uint begin = offsets_a[row] - group_nnz_start;
        const uint end   = offsets_a[row + 1u] - group_nnz_start;
        spla_arow_store_reference(common.arow_row_ids, begin, row);
        for (uint offset = begin; offset < end; ++offset) {
            spla_arow_store_row(common.arow_row_ids, common.arow_references, offset, begin, row);
        }
    }

    const CspIndex restart_row = (common.runflag & 0x80000000u) != 0u
                                         ? spla_arow_restart_row_decode(common.runflag & ~0x80000000u, (CspIndex) first_row)
                                         : (CspIndex) -1;
    uint direct_offsets[CSP_NNZ_PER_THREAD];
    uint direct_slots[CSP_NNZ_PER_THREAD];
    uint local_direct_failed = 0u;

    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        direct_offsets[i]   = 0u;
        direct_slots[i]     = 0u;
        if (position < (uint) worknnz) {
            const uint global_position = group_nnz_start + position;
            const CspIndex column      = (CspIndex) indices_a[global_position];
            const uint b_begin         = offsets_b[(uint) column];
            const uint b_end           = offsets_b[(uint) column + 1u];
            uint       b_length        = b_end - b_begin;
            const AROW_ENCODED_ROW_TYPE encoded =
                    spla_arow_get_encoded_row(common.arow_row_ids, common.arow_references, position);
            const CspIndex row = spla_arow_decode_row(common.arow_row_ids, encoded);
            if (restart_row != (CspIndex) -1 && row < restart_row) {
                atomic_add(&common.consumedwork, b_length);
                b_length = 0u;
            }
            const uint direct = b_length >= cut_off ? 1u : 0u;
            common.a_col_ids[LM_ADDR(position)]    = column;
            common.a_values[LM_ADDR(position)]     = values_a[global_position];
            common.a_work[LM_ADDR(position)]       = direct != 0u ? 0u : b_length;
            common.direct_flags[LM_ADDR(position)] = direct;
            if (direct != 0u && common.runflag == 0u) {
                uint chunk_offset = 0u;
                if (!spla_direct_chunk_alloc(chunk_alloc, capacity, &chunk_offset, 1)) {
                    local_direct_failed = 1u;
                }
                direct_offsets[i] = chunk_offset;
                direct_slots[i]   = atomic_add(&common.chunk_pointer_position, 1u);
            }
        } else {
            common.a_col_ids[LM_ADDR(position)]    = (CspIndex) -1;
            common.a_work[LM_ADDR(position)]       = 0u;
            common.direct_flags[LM_ADDR(position)] = 0u;
        }
    }

    if (local_direct_failed != 0u) {
        atomic_or(&common.direct_alloc_failed, 1u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.runflag == 0u && common.chunk_pointer_position != 0u) {
        if (lid == 0u) {
            const uint num_chunks      = common.chunk_pointer_position;
            common.pointer_base        = atomic_add(chunk_pointer_alloc, num_chunks);
            common.chunk_pointer_position = common.pointer_base;
            if (common.pointer_base + num_chunks >= chunk_pointer_capacity) {
                atomic_or(run_flags + group, CHUNK_FAIL_POINTERS);
                if (common.pointer_base < chunk_pointer_capacity) {
                    *chunk_pointer_position = common.pointer_base;
                }
                atomic_or(&common.direct_alloc_failed, 1u);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (common.direct_alloc_failed != 0u) {
            if (lid == 0u) {
                completion_status[group] = run_flags[group];
                chunk_counter[group]     = common.chunk_counter;
            }
            return;
        }

        const uint sorting_bits = 32u - (uint) clz((uint) CSP_NNZ_PER_BLOCK);
        for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
            const uint position = lid + i * CSP_THREADS;
            if (common.direct_flags[LM_ADDR(position)] == 0u) {
                continue;
            }
            const uint     column   = (uint) common.a_col_ids[LM_ADDR(position)];
            const uint     b_begin  = offsets_b[column];
            const uint     b_num    = offsets_b[column + 1u] - b_begin;
            const ulong    indices_offset = (ulong) ((__global const uchar*) (indices_b + b_begin) -
                                                   (__global const uchar*) direct_indices_base);
            const ulong    values_offset  = (ulong) ((__global const uchar*) (values_b + b_begin) -
                                                   (__global const uchar*) direct_values_base);
            const AROW_ENCODED_ROW_TYPE encoded = spla_arow_get_encoded_row(common.arow_row_ids,
                                                                            common.arow_references,
                                                                            position);
            const uint row = (uint) spla_arow_decode_row(common.arow_row_ids, encoded);
            const ChunkSortType sort_key = ((ChunkSortType) group << sorting_bits)
                                           | (lid + i * CSP_THREADS + CSP_NNZ_PER_BLOCK);
            spla_direct_chunk_place(chunks,
                                    (uint) direct_offsets[i],
                                    b_num,
                                    (ChunkIndex) row,
                                    indices_offset,
                                    values_offset,
                                    (CHUNK_MULTIPLIER_TYPE) common.a_values[LM_ADDR(position)],
                                    sort_key);
            chunks_pointers[common.pointer_base + direct_slots[i]] = (ulong) direct_offsets[i];
            spla_chunk_add_potentially_shared_row(row,
                                                  chunks,
                                                  (ulong) direct_offsets[i],
                                                  1,
                                                  output_row_list_heads,
                                                  shared_rows_tracker,
                                                  shared_rows_alloc,
                                                  1);
            atomic_add(output_row_chunk_count + row, 1u);
            if (CSP_INPUT_ELEMENTS_PER_THREAD * CSP_THREADS * CSP_MERGE_MAX_PATH_OPTIONS >= b_num) {
                atomic_or(output_row_chunk_count + row, CSP_MAX_CHUNKS_CASE);
            } else {
                atomic_or(output_row_chunk_count + row, CSP_GENERALIZED_CASE);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint local_direct_rows = 0u;
    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        const uint direct  = common.direct_flags[LM_ADDR(position)];
        local_direct_rows += direct;
        work_scratch.direct_scan[LM_ADDR(position)]    = direct;
        work_scratch.nondirect_scan[LM_ADDR(position)] = direct == 0u ? 1u : 0u;
    }
    atomic_add(&common.direct_chunk_rows, local_direct_rows);
    spla_block_scan_sum_uint(work_scratch.direct_scan, CSP_NNZ_PER_BLOCK, CSP_THREADS, lid);
    spla_block_scan_sum_uint(work_scratch.nondirect_scan, CSP_NNZ_PER_BLOCK, CSP_THREADS, lid);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        const uint is_direct = common.direct_flags[LM_ADDR(position)];
        const uint target    = is_direct != 0u
                                       ? work_scratch.direct_scan[LM_ADDR(position)]
                                       : common.direct_chunk_rows + work_scratch.nondirect_scan[LM_ADDR(position)];
        scratch.compact.columns[LM_ADDR(target)] = common.a_col_ids[LM_ADDR(position)];
        scratch.compact.values[LM_ADDR(target)]  = common.a_values[LM_ADDR(position)];
        scratch.compact.rows[LM_ADDR(target)]    =
                spla_arow_get_encoded_row(common.arow_row_ids, common.arow_references, position);
        scratch.compact.work[LM_ADDR(target)]    = (int) common.a_work[LM_ADDR(position)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int thread_work[CSP_NNZ_PER_THREAD];
    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        common.a_col_ids[LM_ADDR(position)] = scratch.compact.columns[LM_ADDR(position)];
        common.a_values[LM_ADDR(position)]  = scratch.compact.values[LM_ADDR(position)];
        spla_arow_store_encoded_row(common.arow_row_ids, common.arow_references, position,
                                    scratch.compact.rows[LM_ADDR(position)]);
        thread_work[i] = scratch.compact.work[LM_ADDR(position)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    wd_initialize(work_scratch.work_sum, work_scratch.scan_sum, thread_work, lid);
    if (common.restart_work != 0u && (common.restart_work & 0x80000000u) == 0u) {
        wd_remove_work(work_scratch.work_sum, (int) common.restart_work, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    while (wd_work_available(work_scratch.work_sum) > 0) {
        if (lid == 0u) {
            common.min_col = (CspIndex) -1;
            common.max_col = 0u;
            common.min_row = (CspIndex) -1;
            common.max_row = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int   local_entry[CSP_COMBINE_ELEMENTS_PER_THREAD];
        int   element_b[CSP_COMBINE_ELEMENTS_PER_THREAD];
        const int assigned = wd_assign_striped(work_scratch.work_sum,
                                               work_scratch.work_offsets,
                                               work_scratch.scan_max,
                                               local_entry,
                                               element_b,
                                               (int) CSP_COMBINE_ITEMS - (int) common.temp_data,
                                               lid);

        CSP_CONSUME_WORK(common.consumedwork, (uint) CSP_COMBINE_ITEMS - common.temp_data, lid);

        CspIndex row[CSP_COMBINE_ELEMENTS_PER_THREAD];
        CspIndex col[CSP_COMBINE_ELEMENTS_PER_THREAD];
        CSP_VALUE_TYPE val[CSP_COMBINE_ELEMENTS_PER_THREAD];

        for (uint i = 0u; i < CSP_COMBINE_ELEMENTS_PER_THREAD; ++i) {
            if (i < (uint) assigned) {
                const uint aentry    = (uint) local_entry[i];
                const uint fetch_row = (uint) common.a_col_ids[LM_ADDR(aentry)];
                const uint b_index   = offsets_b[fetch_row] + (uint) element_b[i];
                row[i]               = (CspIndex) spla_arow_decode_row(common.arow_row_ids,
                                                                       spla_arow_get_encoded_row(common.arow_row_ids,
                                                                                                 common.arow_references,
                                                                                                 aentry));
                col[i]               = (CspIndex) indices_b[b_index];
                val[i]               = (CSP_VALUE_TYPE) CSP_MUL(common.a_values[LM_ADDR(aentry)], values_b[b_index]);
            } else {
                const int slot = (int) (i * CSP_THREADS + lid) - ((int) CSP_COMBINE_ITEMS - (int) common.temp_data);
                if (slot >= 0) {
                    const uint access = (uint) slot;
                    row[i]            = common.current_row_ids[LM_ADDR(access)];
                    col[i]            = common.current_col_ids[LM_ADDR(access)];
                    val[i]            = common.current_values[LM_ADDR(access)];
                    element_b[i]      = 1;
                } else {
                    element_b[i] = -1;
                }
            }
        }

        CspIndex local_min_col = (CspIndex) -1;
        CspIndex local_max_col = 0;
        CspIndex local_min_row = (CspIndex) -1;
        CspIndex local_max_row = 0;
        for (uint i = 0u; i < CSP_COMBINE_ELEMENTS_PER_THREAD; ++i) {
            if (element_b[i] >= 0) {
                local_min_col = min(local_min_col, col[i]);
                local_max_col = max(local_max_col, col[i]);
                local_min_row = min(local_min_row, row[i]);
                local_max_row = max(local_max_row, row[i]);
            }
        }

        spla_mxm_update_min_value_local(&common.min_col, local_min_col, scratch.minmax.values);
        spla_mxm_update_max_value_local(&common.max_col, local_max_col, scratch.minmax.values);
        spla_mxm_update_min_value_local(&common.min_row, local_min_row, scratch.minmax.values);
        spla_mxm_update_max_value_local(&common.max_row, local_max_row, scratch.minmax.values);

        SacKey keys[CSP_MERGE_ELEMENTS_PER_THREAD];
        CSP_VALUE_TYPE values[CSP_MERGE_ELEMENTS_PER_THREAD];
        SacEntry entries[CSP_MERGE_ELEMENTS_PER_THREAD];
        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
            if (i < CSP_COMBINE_ELEMENTS_PER_THREAD && element_b[i] >= 0) {
                keys[i]   = csp_make_key(row[i], col[i], common.min_row, common.min_col);
                values[i] = val[i];
            } else {
                keys[i]   = (SacKey) -1;
                values[i] = (CSP_VALUE_TYPE) CSP_ADDITIVE_IDENTITY;
            }
        }

        common.temp_data = spla_sac_sort_and_combine_entries(&scratch.sac,
                                                              keys,
                                                              values,
                                                              entries,
                                                              CSP_ROW_BITS + CSP_COL_BITS,
                                                              lid);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0u) {
            common.alloc_data     = common.temp_data;
            common.last_row_count = 0u;
            for (uint write = 0u; write < common.temp_data; ++write) {
                const uint addr = LM_ADDR(write);
                common.current_counts[addr] = 0u;
                common.staged_counts[addr]  = 0u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
            const uint state = entries[i].state;
            if (entries[i].index == (SacKey) -1 || (state & 0x1u) == 0u) {
                continue;
            }
            const uint write = spla_sac_memoffset(state);
            if (write >= CSP_TEMP_ITEMS_PER_BLOCK) {
                continue;
            }
            const SacKey index = entries[i].index;
            const CspIndex local_row = (CspIndex) (index >> CSP_KEY_ROW_SHIFT);
            const CspIndex local_col = (CspIndex) (index & CSP_KEY_MASK(CSP_COL_BITS));
            common.staged_row_ids[LM_ADDR(write)] = common.min_row + local_row;
            common.staged_col_ids[LM_ADDR(write)] = common.min_col + local_col;
            common.staged_values[LM_ADDR(write)]  = entries[i].value;
            common.staged_counts[LM_ADDR(write)]  = state >> CSP_SAC_ROW_COUNT_SHIFT;
            common.current_counts[LM_ADDR(write)] = (state & CSP_SAC_ROW_END_FLAG) != 0u ? 1u : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0u) {
            uint last_count = 0u;
            for (uint write = 0u; write < common.alloc_data; ++write) {
                const uint addr      = LM_ADDR(write);
                const uint row_count = common.staged_counts[addr];
                if (common.current_counts[addr] != 0u) {
                    last_count                 = row_count;
                    common.staged_counts[addr] = row_count;
                } else {
                    common.staged_counts[addr] = 0u;
                }
            }
            common.last_row_count  = last_count;
            common.first_row_count = common.alloc_data > 0u && common.staged_row_ids[LM_ADDR(0)] == first_row
                                             ? common.staged_counts[LM_ADDR(0)]
                                             : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int workavailable = wd_work_available(work_scratch.work_sum);
        const int emit_now      = common.temp_data >= CSP_TEMP_ITEMS_PER_BLOCK || workavailable <= 0 ||
                                  common.last_row_count < common.temp_data;

        if (emit_now != 0) {
            const uint emit_total = workavailable > 0 && common.last_row_count < CSP_TEMP_ITEMS_PER_BLOCK
                                            ? common.temp_data - common.last_row_count
                                            : common.temp_data;
            if (lid == 0u) {
                common.emit_count = emit_total;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            uint emit_start = 0u;
            while (emit_start < common.emit_count) {
                if (lid == 0u) {
                    const uint end = csp_next_split_end(&common, emit_start, common.emit_count);
                    common.emit_end = end;
                    common.emit_shared_last =
                            common.staged_row_ids[LM_ADDR(emit_start)] != common.staged_row_ids[LM_ADDR(end - 1u)] ? 1u : 0u;
                    common.splitting_row = end < common.emit_count
                                                   ? (uint) common.staged_row_ids[LM_ADDR(end)]
                                                   : (uint) -1;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (!csp_emit_chunk_range(&common,
                                          chunks,
                                          chunk_alloc,
                                          chunk_pointer_alloc,
                                          chunks_pointers,
                                          output_row_count,
                                          output_row_list_heads,
                                          output_row_chunk_count,
                                          shared_rows_tracker,
                                          shared_rows_alloc,
                                          run_flags,
                                          completion_status,
                                          chunk_counter,
                                          chunk_pointer_position,
                                          group,
                                          lid,
                                          emit_start,
                                          common.emit_end,
                                          (int) common.emit_shared_last,
                                          common.runflag,
                                          capacity,
                                          chunk_pointer_capacity)) {
                    return;
                }

                if (lid == 0u) {
                    const uint row = (uint) common.staged_row_ids[LM_ADDR(emit_start)];
                    const uint expected = max(expected_row_overlap[row], expected_row_overlap_inv[row]);
                    if (CSP_INPUT_ELEMENTS_PER_THREAD * CSP_THREADS * CSP_MERGE_MAX_PATH_OPTIONS >= expected) {
                        atomic_or(output_row_chunk_count + row, CSP_MAX_CHUNKS_CASE);
                    } else {
                        atomic_or(output_row_chunk_count + row, CSP_GENERALIZED_CASE);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                emit_start = common.emit_end;
            }

            const uint retained = common.temp_data - emit_total;
            for (uint i = 0u; i < CSP_RETAIN_ELEMENTS_PER_THREAD; ++i) {
                const uint slot = i * CSP_THREADS + lid;
                if (slot < retained) {
                    const uint write = emit_total + slot;
                    common.current_row_ids[LM_ADDR(slot)] =
                            spla_arow_restart_row_encode(common.staged_row_ids[LM_ADDR(write)], first_row);
                    common.current_col_ids[LM_ADDR(slot)]  = common.staged_col_ids[LM_ADDR(write)];
                    common.current_values[LM_ADDR(slot)]   = common.staged_values[LM_ADDR(write)];
                    common.current_counts[LM_ADDR(slot)]   = slot + 1u == retained ? common.last_row_count : 0u;
                } else {
                    common.current_row_ids[LM_ADDR(slot)]  = (AROW_ENCODED_ROW_TYPE) -1;
                    common.current_col_ids[LM_ADDR(slot)]  = (CspIndex) -1;
                    common.current_counts[LM_ADDR(slot)]   = 0u;
                }
            }
            common.temp_data = retained;
            if (lid == 0u) {
                common.runflag = retained != 0u
                                         ? 0x80000000u | spla_arow_restart_row_encode(
                                                   common.staged_row_ids[LM_ADDR(common.temp_data - 1u)], first_row)
                                         : common.consumedwork;
            }
        } else {
            for (uint i = 0u; i < CSP_RETAIN_ELEMENTS_PER_THREAD; ++i) {
                const uint slot = i * CSP_THREADS + lid;
                if (slot < common.temp_data) {
                    common.current_row_ids[LM_ADDR(slot)] =
                            spla_arow_restart_row_encode(common.staged_row_ids[LM_ADDR(slot)], first_row);
                    common.current_col_ids[LM_ADDR(slot)]  = common.staged_col_ids[LM_ADDR(slot)];
                    common.current_values[LM_ADDR(slot)]   = common.staged_values[LM_ADDR(slot)];
                    common.current_counts[LM_ADDR(slot)]   = common.staged_counts[LM_ADDR(slot)];
                } else {
                    common.current_row_ids[LM_ADDR(slot)]  = (AROW_ENCODED_ROW_TYPE) -1;
                    common.current_col_ids[LM_ADDR(slot)]  = (CspIndex) -1;
                    common.current_counts[LM_ADDR(slot)]   = 0u;
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        completion_status[group] = 0xFFFFFFFFu;
        chunk_counter[group]     = common.chunk_counter;
    }
}

#endif
