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

#define UPDATE_VALUE_TYPE CspIndex
#define UPDATE_VALUE_COUNT 8u

#include "a_row_storage.cl"
#include "work_distribution.cl"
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
    ulong chunk_start_offset;
} CspCommon;

typedef union {
    SacScratch sac;
    struct {
        CspIndex values[LM_SIZE(CSP_THREADS)];
    } minmax;
} CspScratch;

typedef struct {
    int work_sum[LM_SIZE(CSP_NNZ_PER_BLOCK + 1u)];
    int scan_sum[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    int work_offsets[LM_SIZE(CSP_COMBINE_ITEMS)];
    int scan_max[LM_SIZE(CSP_COMBINE_SCAN_ITEMS)];
} CspWorkScratch;

static inline SacKey csp_make_key(const CspIndex row,
                                  const CspIndex col,
                                  const CspIndex min_row,
                                  const CspIndex min_col) {
    const SacKey key_row = (SacKey) (row - min_row);
    const SacKey key_col = (SacKey) (col - min_col);
    return (key_row << CSP_COL_BITS) | key_col;
}

__kernel void spla_mxm_compute_spgemm_part_kernel(__global const uint*           starting_ids,
                                                  __global uint*                 chunk_counter,
                                                  __global const uint*           nnz,
                                                  __global const uint*           offsets_a,
                                                  __global const CspIndex*       indices_a,
                                                  __global const CSP_LEFT_TYPE*  values_a,
                                                  __global const uint*           offsets_b,
                                                  __global const CspIndex*       indices_b,
                                                  __global const CSP_RIGHT_TYPE* values_b,
                                                  __global uchar*                chunks,
                                                  __global uint*                 chunk_alloc,
                                                  __global uint*                 chunk_pointer_alloc,
                                                  __global uint*                 chunk_pointer_position,
                                                  __global ulong*                chunks_pointers,
                                                  __global uint*                 output_row_count,
                                                  __global uint*                 completion_status,
                                                  __global uint*                 run_flags,
                                                  __global uint*                 chunk_worst_case,
                                                  const uint                     capacity,
                                                  const uint                     chunk_pointer_capacity,
                                                  const uint                     cut_off,
                                                  const int                      requested_rows,
                                                  const uint                     pointer_mask,
                                                  const uint                     status_mask) {
    const uint lid   = (uint) get_local_id(0);
    const uint group = (uint) get_group_id(0);

    __local CspCommon common;
    __local CspScratch scratch;
    __local CspWorkScratch work_scratch;

    (void) requested_rows;
    (void) pointer_mask;
    (void) chunk_worst_case;

    if (lid < 2u) {
        common.block_start_end[lid] = starting_ids[group + lid];
    }
    if (lid == 0u) {
        common.chunk_pointer_position = 0u;
        common.chunk_counter          = chunk_counter[group];
        common.consumedwork           = 0u;
        common.temp_data              = 0u;
        common.last_row_count         = 0u;
        common.first_row_count        = 0u;
        common.alloc_data             = 0u;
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

    if (run_flags[group] != 0u) {
        if (lid == 0u) {
            completion_status[group] = run_flags[group];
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

    int thread_work[CSP_NNZ_PER_THREAD];
    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        if (position < (uint) worknnz) {
            const uint global_position = group_nnz_start + position;
            const CspIndex column      = (CspIndex) indices_a[global_position];
            const uint b_begin         = offsets_b[(uint) column];
            const uint b_end           = offsets_b[(uint) column + 1u];
            const uint b_length        = b_end - b_begin;
            common.a_col_ids[LM_ADDR(position)]    = column;
            common.a_values[LM_ADDR(position)]     = values_a[global_position];
            common.direct_flags[LM_ADDR(position)] = b_length >= cut_off ? 1u : 0u;
            thread_work[i]                         = common.direct_flags[LM_ADDR(position)] != 0u ? 0 : (int) b_length;
        } else {
            common.direct_flags[LM_ADDR(position)] = 0u;
            thread_work[i]                         = 0;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    wd_initialize(work_scratch.work_sum, work_scratch.scan_sum, thread_work, lid);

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
            common.alloc_data     = 0u;
            common.last_row_count = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint local_alloc = 0u;
        for (uint i = 0u; i < common.temp_data; ++i) {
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
            ++local_alloc;
        }
        atomic_add(&common.alloc_data, local_alloc);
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

        if (workavailable == 0) {
            if (lid == 0u) {
                int worstcase_rem = 0;
                common.chunk_start_offset = spla_chunk_complete_alloc(common.alloc_data,
                                                                       chunk_alloc,
                                                                       chunk_pointer_alloc,
                                                                       chunks_pointers,
                                                                       chunk_pointer_capacity,
                                                                       chunk_pointer_position,
                                                                       capacity,
                                                                       &worstcase_rem,
                                                                       run_flags + group,
                                                                       1);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (common.chunk_start_offset == CHUNK_INVALID_OFFSET) {
                if (lid == 0u) {
                    completion_status[group] = run_flags[group];
                    chunk_counter[group]     = common.chunk_counter;
                }
                return;
            }

            __global uchar* header = spla_chunk_header(chunks, (uint) common.chunk_start_offset);
            for (uint i = 0u; i < CSP_RETAIN_ELEMENTS_PER_THREAD; ++i) {
                const uint write = i * CSP_THREADS + lid;
                if (write < common.alloc_data) {
                    const CspIndex row  = common.staged_row_ids[LM_ADDR(write)];
                    const CspIndex col  = common.staged_col_ids[LM_ADDR(write)];
                    const uint    count = common.staged_counts[LM_ADDR(write)];
                    spla_chunk_values(header, common.alloc_data)[write]  = common.staged_values[LM_ADDR(write)];
                    spla_chunk_indices(header, common.alloc_data)[write] = (ChunkIndex) col;
                    atomic_add(output_row_count + (uint) row, count);
                }
            }

            if (lid == 0u) {
                const CspIndex first_output_row = common.alloc_data > 0u ? common.staged_row_ids[LM_ADDR(0)] : first_row;
                const ChunkSortType sort_key =
                        (ChunkSortType) (((ulong) common.min_col << 16u) | (uint) common.min_row);
                spla_chunk_place(chunks,
                                 (uint) common.chunk_start_offset,
                                 common.alloc_data,
                                 (ChunkIndex) first_output_row,
                                 common.first_row_count,
                                 common.last_row_count,
                                 sort_key);
            }


            common.temp_data = 0u;
        } else {
            for (uint i = 0u; i < CSP_RETAIN_ELEMENTS_PER_THREAD; ++i) {
                const uint slot = i * CSP_THREADS + lid;
                if (slot < common.alloc_data) {
                    common.current_row_ids[LM_ADDR(slot)]  = (AROW_ENCODED_ROW_TYPE) common.staged_row_ids[LM_ADDR(slot)];
                    common.current_col_ids[LM_ADDR(slot)]  = common.staged_col_ids[LM_ADDR(slot)];
                    common.current_values[LM_ADDR(slot)]   = common.staged_values[LM_ADDR(slot)];
                    common.current_counts[LM_ADDR(slot)]   = common.staged_counts[LM_ADDR(slot)];
                } else {
                    common.current_row_ids[LM_ADDR(slot)]  = (AROW_ENCODED_ROW_TYPE) -1;
                    common.current_col_ids[LM_ADDR(slot)]  = (CspIndex) -1;
                }
            }
            common.temp_data = common.alloc_data;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        completion_status[group] = 0xFFFFFFFFu;
        chunk_counter[group]     = common.chunk_counter;
    }
}

#endif
