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

#define CSP_NNZ_PER_BLOCK        (CSP_THREADS * CSP_NNZ_PER_THREAD)
#define CSP_TEMP_ITEMS_PER_BLOCK (CSP_THREADS * CSP_RETAIN_ELEMENTS_PER_THREAD)
#define CSP_COMBINE_ITEMS        (CSP_THREADS * CSP_COMBINE_ELEMENTS_PER_THREAD)
#if CSP_TEMP_ITEMS_PER_BLOCK < (CSP_THREADS + 1u)
    #define CSP_CURRENT_ROW_SLOTS (CSP_THREADS + 1u)
#else
    #define CSP_CURRENT_ROW_SLOTS CSP_TEMP_ITEMS_PER_BLOCK
#endif
#define CSP_COMBINE_SCAN_ITEMS        (CSP_THREADS + 1u)
#define CSP_MERGE_ELEMENTS_PER_THREAD CSP_COMBINE_ELEMENTS_PER_THREAD
#define CSP_SAC_ROW_END_FLAG          0x10000u
#define CSP_SAC_ROW_COUNT_SHIFT       17u
#define CSP_MAX_CHUNKS_CASE           0x80000000u
#define CSP_GENERALIZED_CASE          0xC0000000u
#define CSP_CASE_DISTINCTION          0x40000000u
#define CSP_KEY_MASK(bits)            ((((SacKey) 1) << (bits)) - (SacKey) 1)

#if CSP_SORT_TYPE_MODE == 2u
    #define CSP_KEY_BITS 64
#else
    #define CSP_KEY_BITS 32
#endif

#define AROW_INDEX_BITS    CSP_INDEX_BITS
#define AROW_NNZ_PER_BLOCK CSP_NNZ_PER_BLOCK
#define AROW_THREADS       CSP_THREADS

#define WD_THREADS                     CSP_THREADS
#define WD_ELEMENTS_PER_THREAD_IN      CSP_NNZ_PER_THREAD
#define WD_MAX_ELEMENTS_PER_THREAD_OUT CSP_COMBINE_ELEMENTS_PER_THREAD
#define WD_SCAN_SUM_SIZE               CSP_NNZ_PER_BLOCK
#define WD_SCAN_MAX_SIZE               CSP_COMBINE_SCAN_ITEMS
#define WD_BLOCKIN                     0

#define SAC_THREADS             CSP_THREADS
#define SAC_KEY_BITS            CSP_KEY_BITS
#define SAC_ELEMENTS_PER_THREAD CSP_MERGE_ELEMENTS_PER_THREAD
#define SAC_VALUE_TYPE          CSP_VALUE_TYPE
#define SAC_COL_BITS            CSP_COL_BITS
#define SAC_ADD_VALUES(a, b)    CSP_ADD(a, b)
#define SAC_ADDITIVE_IDENTITY   CSP_ADDITIVE_IDENTITY
#define SAC_SAME_ELEMENT(a, b)  ((a) == (b))
#define SAC_DEBUG_PRINT         0

#define CHUNK_INDEX_BITS        CSP_INDEX_BITS
#define CHUNK_VALUE_TYPE        CSP_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE CSP_DIRECT_VALUE_TYPE
#define CHUNK_MULTIPLIER_TYPE   CSP_LEFT_TYPE

#define UPDATE_VALUE_TYPE  CspIndex
#define UPDATE_VALUE_COUNT 8u

#include "a_row_storage.cl"
#include "prefix_sum.cl"
#include "chunk.cl"
#include "mxm_helper_functions.cl"
#include "sort_and_combine_device.cl"
#include "work_distribution.cl"

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
    #ifdef cl_khr_subgroups
        #pragma OPENCL EXTENSION cl_khr_subgroups : enable
    #endif
#endif

typedef union {
    struct {
        AROW_ENCODED_ROW_TYPE row_ids[CSP_CURRENT_ROW_SLOTS];
        CspIndex              col_ids[CSP_TEMP_ITEMS_PER_BLOCK];
        CSP_VALUE_TYPE        values[CSP_TEMP_ITEMS_PER_BLOCK];
    } current;
    struct {
        uint direct_flags[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    } setup;
} CspCombData;

typedef union {
    struct {
        uint direct_scan[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        struct {
            CspIndex              columns[LM_SIZE(CSP_NNZ_PER_BLOCK)];
            CSP_LEFT_TYPE         values[LM_SIZE(CSP_NNZ_PER_BLOCK)];
            AROW_ENCODED_ROW_TYPE rows[LM_SIZE(CSP_NNZ_PER_BLOCK)];
            int                   work[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        } compact;
    } setup;
    struct {
        int scan_sum[LM_SIZE(CSP_NNZ_PER_BLOCK)];
        int work_offsets[LM_SIZE(CSP_COMBINE_ITEMS)];
        int scan_max[LM_SIZE(CSP_COMBINE_SCAN_ITEMS)];
    } work_dist;
    SacScratch sac;
    union {
        uint row_counts[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)];
        uint break_scan[LM_SIZE(CSP_THREADS + 1u)];
    } emit;
} CspTempMem;

typedef struct {
    AROW_INDEX_TYPE       arow_row_ids[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    AROW_REFERENCE_TYPE   arow_references[LM_SIZE(CSP_NNZ_PER_BLOCK)];
    CspIndex              a_col_ids[CSP_NNZ_PER_BLOCK];
    CSP_LEFT_TYPE         a_values[CSP_NNZ_PER_BLOCK];
    CspCombData           comb;
    CspTempMem            temp;
    int                   work_sum[CSP_NNZ_PER_BLOCK + 1u];
    CspIndex              min_col;
    CspIndex              max_col;
    CspIndex              min_row;
    CspIndex              max_row;
    uint                  block_start_end[2];
    uint                  chunk_pointer_position;
    uint                  chunk_counter;
    uint                  consumedwork;
    uint                  runflag;
    uint                  temp_data;
    uint                  last_row_count;
    uint                  alloc_data;
    uint                  emit_num;
    uint                  emit_end;
    uint                  emit_first_count;
    uint                  emit_last_count;
    uint                  split_mode;
    uint                  total_breaks;
    uint                  direct_chunk_rows;
    uint                  direct_alloc_failed;
    uint                  restart_work;
    uint                  pointer_base;
    AROW_ENCODED_ROW_TYPE min_broken_row;
    AROW_ENCODED_ROW_TYPE max_broken_row;
    ulong                 chunk_start_offset;
    uint                  segment;
} CspCommon;

typedef CspCommon CspSMem;

static inline uint csp_key_bit_width(const CspIndex value) {
#if CSP_SORT_TYPE_MODE == 2u
    return 64u - (uint) clz((long) value);
#else
    return 32u - (uint) clz((uint) value);
#endif
}

static inline void csp_update_min(__local CspIndex* value, const CspIndex candidate) {
#ifdef UPDATE_VALUE_TYPE_64
    spla_mxm_atomic_min_local(value, candidate);
#else
    atomic_min(value, candidate);
#endif
}

static inline void csp_update_max(__local CspIndex* value, const CspIndex candidate) {
#ifdef UPDATE_VALUE_TYPE_64
    spla_mxm_atomic_max_local(value, candidate);
#else
    atomic_max(value, candidate);
#endif
}

static inline SacKey csp_make_key(const CspIndex row,
                                  const CspIndex col,
                                  const CspIndex min_row,
                                  const CspIndex min_col,
                                  const uint     col_bits) {
    const SacKey key_row = (SacKey) (row - min_row);
    const SacKey key_col = (SacKey) (col - min_col);
    return (key_row << col_bits) | key_col;
}

static uint csp_find_direct_row_between(__local CspCommon* common, const uint prev_row, const uint next_row) {
    if (next_row <= prev_row) {
        return 0xFFFFFFFFu;
    }

    uint low  = 0u;
    uint high = common->direct_chunk_rows;
    while (low < high) {
        const uint middle = low + ((high - low) >> 1u);
        const uint row    = (uint) spla_arow_get_encoded_row(common->arow_row_ids,
                                                             common->arow_references,
                                                             middle);
        if (row <= prev_row) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if (low < common->direct_chunk_rows) {
        const uint row = (uint) spla_arow_get_encoded_row(common->arow_row_ids,
                                                          common->arow_references,
                                                          low);
        return row <= next_row ? row : 0xFFFFFFFFu;
    }
    return 0xFFFFFFFFu;
}

// Streams [start, start + emitted) directly from register keys/values/states through comb.current in
// CSP_TEMP_ITEMS_PER_BLOCK batches, capturing min/max rows before streaming so strictly interior
// rows publish output_row_count[row] directly without atomic_add.
static inline int csp_emit_chunk_range(__local CspCommon*            common,
                                       __private const SacKey*         keys,
                                       __private const CSP_VALUE_TYPE* values,
                                       __private const uint*           states,
                                       const uint                      key_col_bits,
                                       __global uchar*             chunks,
                                       __global uint*              chunk_alloc,
                                       __global uint*              chunk_pointer_alloc,
                                       __global ulong*             chunks_pointers,
                                       __global uint*              output_row_count,
                                       __global ulong*             output_row_list_heads,
                                       __global uint*              output_row_chunk_count,
                                       __global uint*              shared_rows_tracker,
                                       __global uint*              shared_rows_alloc,
                                       __global uint*              run_flags,
                                       __global uint*              completion_status,
                                       __global uint*              chunk_counter,
                                       __global uint*              chunk_pointer_position,
                                       const uint                  rows,
                                       const uint                  group,
                                       const uint                  lid,
                                       const uint                  start,
                                       const uint                  emitted,
                                       const uint                  remaining,
                                       const uint                  runflag,
                                       const uint                  capacity,
                                       const uint                  pointer_capacity) {
    const uint emitted_end = start + emitted;
    if (lid == 0u) {
        int worstcase_rem          = 0;
        common->emit_first_count   = 0u;
        common->chunk_start_offset = spla_chunk_complete_alloc(emitted,
                                                               chunk_alloc,
                                                               chunk_pointer_alloc,
                                                               chunks_pointers,
                                                               pointer_capacity,
                                                               chunk_pointer_position,
                                                               capacity,
                                                               &worstcase_rem,
                                                               run_flags,
                                                               1,
                                                               common->segment);
        if (common->chunk_start_offset == CHUNK_INVALID_OFFSET) {
            completion_status[group] = runflag;
            chunk_counter[group]     = common->chunk_counter;
        }
    }
    #pragma unroll
    for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
        const uint state = states[i];
        if (keys[i] == (SacKey) -1 || (state & 0x1u) == 0u) {
            continue;
        }
        const uint poffset = spla_sac_memoffset(state);
        if (poffset == start || poffset + 1u == emitted_end) {
            const CspIndex              local_row   = (CspIndex) (keys[i] >> key_col_bits);
            const AROW_ENCODED_ROW_TYPE encoded_row = (AROW_ENCODED_ROW_TYPE) (common->min_row + local_row);
            if (poffset == start) {
                common->min_broken_row = encoded_row;
            }
            if (poffset + 1u == emitted_end) {
                common->max_broken_row  = encoded_row;
                common->emit_last_count = (state & CSP_SAC_ROW_END_FLAG) != 0u
                                                  ? (state >> CSP_SAC_ROW_COUNT_SHIFT)
                                                  : 0u;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common->chunk_start_offset == CHUNK_INVALID_OFFSET) {
        return 0;
    }

    __global uchar*          header      = spla_chunk_header(chunks, (uint) common->chunk_start_offset);
    __global CSP_VALUE_TYPE* val_start   = spla_chunk_values(header, emitted);
    __global ChunkIndex*     index_start = spla_chunk_indices(header, emitted);

    for (uint written = start; written < emitted_end; written += CSP_TEMP_ITEMS_PER_BLOCK) {
        const uint batch_end = min(written + CSP_TEMP_ITEMS_PER_BLOCK, emitted_end);
        #pragma unroll
        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
            const uint state = states[i];
            if (keys[i] == (SacKey) -1 || (state & 0x1u) == 0u) {
                continue;
            }
            const uint poffset = spla_sac_memoffset(state);
            if (poffset >= written && poffset < batch_end) {
                const uint                  pwrite      = poffset - written;
                const SacKey                index       = keys[i];
                const CspIndex              local_row   = (CspIndex) (index >> key_col_bits);
                const CspIndex              local_col   = (CspIndex) (index & CSP_KEY_MASK(key_col_bits));
                const AROW_ENCODED_ROW_TYPE encoded_row = (AROW_ENCODED_ROW_TYPE) (common->min_row + local_row);
                const uint                  row_cnt     = (state & CSP_SAC_ROW_END_FLAG) != 0u
                                                                  ? (state >> CSP_SAC_ROW_COUNT_SHIFT)
                                                                  : 0u;
                common->comb.current.row_ids[pwrite]         = encoded_row;
                common->comb.current.col_ids[pwrite]         = common->min_col + local_col;
                common->comb.current.values[pwrite]          = values[i];
                common->temp.emit.row_counts[LM_ADDR(pwrite)] = row_cnt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = 0u; i < CSP_RETAIN_ELEMENTS_PER_THREAD; ++i) {
            const uint slot     = i * CSP_THREADS + lid;
            const uint writeout = (written - start) + slot;
            if (writeout < emitted) {
                const AROW_ENCODED_ROW_TYPE encoded_row = common->comb.current.row_ids[slot];
                const uint                row         = (uint) spla_arow_decode_row(common->arow_row_ids, encoded_row);
                const uint                rcount      = common->temp.emit.row_counts[LM_ADDR(slot)];
                val_start[writeout]                   = common->comb.current.values[slot];
                index_start[writeout]                 = (ChunkIndex) common->comb.current.col_ids[slot];
                if (rcount != 0u) {
                    if (common->emit_first_count == 0u && encoded_row == common->min_broken_row) {
                        common->emit_first_count = rcount;
                    }
                    if (row < rows) {
                        if (encoded_row != common->min_broken_row && encoded_row != common->max_broken_row) {
                            output_row_count[row] = rcount;
                        } else {
                            atomic_add(output_row_count + row, rcount);
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int shared_last = ((common->split_mode != 0u
                                      ? common->alloc_data > 0u || remaining == emitted
                                      : remaining == emitted) &&
                             common->min_broken_row != common->max_broken_row)
                                    ? 1
                                    : 0;
    const uint headers    = shared_last != 0 ? 2u : 1u;

    if (lid == 0u) {
        const uint          sorting_bits = 32u - (uint) clz((uint) CSP_NNZ_PER_BLOCK);
        const CspIndex      first_row    = spla_arow_decode_row(common->arow_row_ids, common->min_broken_row);
        const ChunkSortType sort_key =
                ((ChunkSortType) group << sorting_bits) | (common->chunk_counter + (headers - 1u));
        spla_chunk_place(chunks,
                         (uint) common->chunk_start_offset,
                         emitted,
                         (ChunkIndex) first_row,
                         common->emit_first_count,
                         common->emit_last_count,
                         sort_key);

        // Single-row chunks must link with first_row = 0 (back/last_count); keep both headers in lid == 0u
        // to avoid a cross-lane barrier after spla_chunk_place.
        for (uint slot = 0u; slot < headers; ++slot) {
            const int                   is_first_row = (slot == 0u && common->min_broken_row != common->max_broken_row) ? 1 : 0;
            const AROW_ENCODED_ROW_TYPE encoded_row  = is_first_row != 0 ? common->min_broken_row : common->max_broken_row;
            const uint                  row          = (uint) spla_arow_decode_row(common->arow_row_ids, encoded_row);
            if (row < rows) {
                spla_chunk_add_potentially_shared_row(row,
                                                      chunks,
                                                      common->chunk_start_offset,
                                                      is_first_row,
                                                      output_row_list_heads,
                                                      shared_rows_tracker,
                                                      shared_rows_alloc,
                                                      0
#if CHUNK_MULTI_SEGMENT
                                                      ,
                                                      common->segment
#endif
                );
                atomic_add(output_row_chunk_count + row, 1u);
            }
        }
        common->chunk_counter += headers;
    }

    return 1;
}

#define SPLA_CSP_SUM_OP(a, b) ((a) + (b))
SPLA_DEFINE_BLOCK_SCAN_REG(spla_csp_direct_scan_reg,
                           spla_block_scan_sum_uint_scalar,
                           uint,
                           SPLA_CSP_SUM_OP,
                           0u,
                           CSP_NNZ_PER_THREAD)
#undef SPLA_CSP_SUM_OP

#ifdef SPLA_REQD_SUBGROUP_SIZE
__attribute__((intel_reqd_sub_group_size(SPLA_REQD_SUBGROUP_SIZE)))
#endif
__kernel void spla_mxm_compute_spgemm_part_kernel(__global const CSP_LEFT_TYPE*  restrict values_a,
                                                  __global const CspIndex*       restrict indices_a,
                                                  __global const uint*           restrict offsets_a,
                                                  __global const CSP_RIGHT_TYPE* restrict values_b,
                                                  __global const CspIndex*       restrict indices_b,
                                                  __global const uint*           restrict offsets_b,
                                                  __global const uint*                  starting_ids,
                                                  __global const uint*                  nnz,
                                                  const uint                            rows,
                                                  __global uchar*                       chunks,
                                                  __global uint*                        chunk_alloc,
                                                  __global uint*                        chunk_worst_case,
                                                  const uint                            capacity,
                                                  __global ulong*                       chunks_pointers,
                                                  __global uint*                        chunk_pointer_alloc,
                                                  const uint                            chunk_pointer_capacity,
                                                  __global uint*                        output_row_count,
                                                  __global ulong*                       output_row_list_heads,
                                                  __global uint*                        output_row_chunk_count,
                                                  __global uint*                        shared_rows_tracker,
                                                  __global uint*                        shared_rows_alloc,
                                                  __global const uint*                  expected_row_overlap,
                                                  __global const uint*                  expected_row_overlap_inv,
                                                  __global uint*                        run_flags,
                                                  __global uint*                        completion_status,
                                                  __global uint*                        chunk_counter,
                                                  __global uint*                        chunk_pointer_position,
                                                  __global const CspIndex*              direct_indices_base,
                                                  __global const CSP_DIRECT_VALUE_TYPE* direct_values_base,
                                                  const uint                            cut_off,
                                                  const uint                            status_mask,
                                                  const uint                            segment) {

    const uint lid   = (uint) get_local_id(0);
    const uint group = (uint) get_group_id(0);

    __local CspCommon common;
    __local volatile uint anti_licm_zero;

    (void) chunk_worst_case;
    (void) direct_indices_base;
    (void) direct_values_base;
    (void) expected_row_overlap;
    (void) expected_row_overlap_inv;
    if (lid < 2u) {
        common.block_start_end[lid] = starting_ids[group + lid];
    }
    // Single-barrier init: initialize scalar state, clear A-row storage, and zero direct_flags together.
    if (lid == 0u) {
        anti_licm_zero = 0u;
        uint global_run_flag = *run_flags;
        if (status_mask != 0u) {
            global_run_flag |= atomic_or(run_flags, status_mask) | status_mask;
        }
        common.segment                = segment;
        common.chunk_pointer_position = 0u;
        common.chunk_counter          = chunk_counter[group];
        common.runflag                = global_run_flag != 0u ? 0xFFFFFFFFu : completion_status[group];
        common.consumedwork           = (common.runflag & 0x80000000u) == 0u ? (common.runflag & ~0x40000000u) : 0u;
        common.restart_work           = common.runflag;
        common.temp_data              = 0u;
        common.last_row_count         = 0u;
        common.alloc_data             = 0u;
        common.emit_num               = 0u;
        common.emit_end               = 0u;
        common.emit_first_count       = 0u;
        common.emit_last_count        = 0u;
        common.split_mode             = 0u;
        common.total_breaks           = 0u;
        common.min_broken_row         = 0u;
        common.max_broken_row         = 0u;
        common.direct_chunk_rows      = 0u;
        common.direct_alloc_failed    = 0u;
        common.min_col                = (CspIndex) -1;
        common.max_col                = 0u;
        common.min_row                = (CspIndex) -1;
        common.max_row                = 0u;
    }
    spla_arow_clear(common.arow_row_ids, common.arow_references, lid);
    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        common.comb.setup.direct_flags[LM_ADDR(lid + i * CSP_THREADS)] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.runflag == 0xFFFFFFFFu) {
        return;
    }

    const uint group_nnz_start = group * CSP_NNZ_PER_BLOCK;
    const int  worknnz         = (int) min(CSP_NNZ_PER_BLOCK, nnz[group] - group_nnz_start);
    const uint first_row       = common.block_start_end[0];
    const uint end_row         = common.block_start_end[1];

    for (uint row = first_row + lid; row <= end_row && row < rows; row += CSP_THREADS) {
        const uint row_end = min(rows, row + 1u);
        const int  ain     = (int) (offsets_a[row] - group_nnz_start);
        const int  bin     = (int) (offsets_a[row_end] - group_nnz_start);
        const int  begin   = max(0, ain);
        const int  end     = min(worknnz, bin);
        if (begin < end) {
            spla_arow_store_reference(common.arow_row_ids, (uint) begin, row);
            for (int offset = begin; offset < end; ++offset) {
                spla_arow_store_row(common.arow_row_ids, common.arow_references, (uint) offset, (uint) begin, row);
                common.comb.setup.direct_flags[LM_ADDR((uint) offset)] = 1u;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        const CspIndex restart_row = (common.runflag & 0x80000000u) != 0u
                                             ? spla_arow_restart_row_decode(common.runflag & ~0x80000000u, (CspIndex) first_row)
                                             : (CspIndex) -1;
        uint           direct_offsets[CSP_NNZ_PER_THREAD];
        uint           direct_slots[CSP_NNZ_PER_THREAD];
        int            thread_work[CSP_NNZ_PER_THREAD];
        uint           local_direct_rows   = 0u;
        uint           local_direct_failed = 0u;

    for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
        const uint position = lid + i * CSP_THREADS;
        direct_offsets[i]   = 0u;
        direct_slots[i]     = 0u;
        if (position < (uint) worknnz) {
            const uint global_position = group_nnz_start + position;
            const uint row_valid       = common.comb.setup.direct_flags[LM_ADDR(position)];
            if (row_valid == 0u) {
                common.a_col_ids[position]                        = (CspIndex) -1;
                common.a_values[position]                         = values_a[global_position];
                common.comb.setup.direct_flags[LM_ADDR(position)] = 0u;
                thread_work[i]                                    = 0;
                continue;
            }
            const CspIndex              column   = (CspIndex) indices_a[global_position];
            const uint                  b_begin  = offsets_b[(uint) column];
            const uint                  b_end    = offsets_b[(uint) column + 1u];
            uint                        b_length = b_end - b_begin;
            const AROW_ENCODED_ROW_TYPE encoded =
                    spla_arow_get_encoded_row(common.arow_row_ids, common.arow_references, position);
            if (restart_row != (CspIndex) -1 && (CspIndex) encoded < restart_row) {
                atomic_add(&common.consumedwork, b_length);
                b_length = 0u;
            }
            const uint direct                                 = b_length >= cut_off ? 1u : 0u;
            common.a_col_ids[position]                        = column;
            common.a_values[position]                         = values_a[global_position];
            common.comb.setup.direct_flags[LM_ADDR(position)] = direct;
            thread_work[i]                                    = direct != 0u ? 0 : (int) b_length;
            local_direct_rows += direct;
            if (direct != 0u && common.runflag == 0u) {
                uint chunk_offset = 0u;
                if (!spla_direct_chunk_alloc(chunk_alloc, capacity, &chunk_offset, 1)) {
                    atomic_or(run_flags, CHUNK_FAIL_POOL);
                    local_direct_failed = 1u;
                }
                direct_offsets[i] = chunk_offset;
                direct_slots[i]   = atomic_add(&common.chunk_pointer_position, 1u);
            }
        } else {
            common.a_col_ids[position]                        = (CspIndex) -1;
            common.comb.setup.direct_flags[LM_ADDR(position)] = 0u;
            thread_work[i]                                    = 0;
        }
    }

// Avoid IGC SIMD16 non-deterministic miscompilation in this setup subgroup block;
// hot-loop subgroup reductions (L860, L948) and sac/prefix_sum remain enabled.
#if 0 && defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
    const uint sg_direct = sub_group_reduce_add(local_direct_rows);
    if (sg_direct != 0u && get_sub_group_local_id() == 0u) {
        atomic_add(&common.direct_chunk_rows, sg_direct);
    }
    if (sub_group_any(local_direct_failed != 0u) && get_sub_group_local_id() == 0u) {
        atomic_or(&common.direct_alloc_failed, 1u);
    }
#else
    if (local_direct_rows != 0u) {
        atomic_add(&common.direct_chunk_rows, local_direct_rows);
    }
    if (local_direct_failed != 0u) {
        atomic_or(&common.direct_alloc_failed, 1u);
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.direct_chunk_rows != 0u) {
        if (common.runflag == 0u && common.chunk_pointer_position != 0u) {
            if (lid == 0u) {
                const uint num_chunks         = common.chunk_pointer_position;
                common.pointer_base           = atomic_add(chunk_pointer_alloc, num_chunks);
                common.chunk_pointer_position = common.pointer_base;
                if (common.pointer_base + num_chunks >= chunk_pointer_capacity) {
                    atomic_or(run_flags, CHUNK_FAIL_POINTERS);
                    if (common.pointer_base < chunk_pointer_capacity) {
                        *chunk_pointer_position = common.pointer_base;
                    }
                    atomic_or(&common.direct_alloc_failed, 1u);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (common.direct_alloc_failed != 0u) {
                return;
            }

            const uint sorting_bits = 32u - (uint) clz((uint) CSP_NNZ_PER_BLOCK);
            for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
                const uint position = lid + i * CSP_THREADS;
                if (common.comb.setup.direct_flags[LM_ADDR(position)] == 0u) {
                    continue;
                }
                const uint                  column         = (uint) common.a_col_ids[position];
                const uint                  b_begin        = offsets_b[column];
                const uint                  b_num          = offsets_b[column + 1u] - b_begin;
                const ulong                 indices_offset = (ulong) b_begin * (ulong) sizeof(CspIndex);
                const ulong                 values_offset  = (ulong) b_begin * (ulong) sizeof(CSP_DIRECT_VALUE_TYPE);
                const AROW_ENCODED_ROW_TYPE encoded        = spla_arow_get_encoded_row(common.arow_row_ids,
                                                                                       common.arow_references,
                                                                                       position);
                const uint                  row            = (uint) spla_arow_decode_row(common.arow_row_ids, encoded);
                if (row < rows) {
                    const ChunkSortType sort_key = ((ChunkSortType) group << sorting_bits) | (lid + i * CSP_THREADS + CSP_NNZ_PER_BLOCK);
                    spla_direct_chunk_place(chunks,
                                            (uint) direct_offsets[i],
                                            b_num,
                                            (ChunkIndex) row,
                                            indices_offset,
                                            values_offset,
                                            (CHUNK_MULTIPLIER_TYPE) common.a_values[position],
                                            sort_key);
                    chunks_pointers[common.pointer_base + direct_slots[i]] =
                            spla_chunk_pack_pointer(common.segment, (uint) direct_offsets[i]);
                    spla_chunk_add_potentially_shared_row(row,
                                                          chunks,
                                                          (ulong) direct_offsets[i],
                                                          1,
                                                          output_row_list_heads,
                                                          shared_rows_tracker,
                                                          shared_rows_alloc,
                                                          1
#if CHUNK_MULTI_SEGMENT
                                                          ,
                                                          common.segment
#endif
                    );
                    atomic_add(output_row_chunk_count + row, 1u);
                    if (CSP_INPUT_ELEMENTS_PER_THREAD * CSP_THREADS * CSP_MERGE_MAX_PATH_OPTIONS >= b_num) {
                        atomic_or(output_row_chunk_count + row, CSP_MAX_CHUNKS_CASE);
                    } else {
                        atomic_or(output_row_chunk_count + row, CSP_GENERALIZED_CASE);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 0u) {
                common.runflag = 0x40000000u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        uint direct_in[CSP_NNZ_PER_THREAD];
        uint direct_out[CSP_NNZ_PER_THREAD];
        _Pragma("unroll")
        for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
            direct_in[i] = common.comb.setup.direct_flags[LM_ADDR(lid * CSP_NNZ_PER_THREAD + i)];
        }
        spla_csp_direct_scan_reg(common.temp.setup.direct_scan, direct_in, direct_out, CSP_THREADS, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        _Pragma("unroll")
        for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
            common.temp.setup.direct_scan[LM_ADDR(lid * CSP_NNZ_PER_THREAD + i)] = direct_out[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
            const uint position   = lid + i * CSP_THREADS;
            const uint is_direct  = common.comb.setup.direct_flags[LM_ADDR(position)];
            const uint direct_pos = common.temp.setup.direct_scan[LM_ADDR(position)];
            const uint target     = is_direct != 0u
                                            ? direct_pos
                                            : common.direct_chunk_rows + (position - direct_pos);
            common.temp.setup.compact.columns[LM_ADDR(target)] = common.a_col_ids[position];
            common.temp.setup.compact.values[LM_ADDR(target)]  = common.a_values[position];
            common.temp.setup.compact.rows[LM_ADDR(target)] =
                    spla_arow_get_encoded_row(common.arow_row_ids, common.arow_references, position);
            common.temp.setup.compact.work[LM_ADDR(target)] = thread_work[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = 0u; i < CSP_NNZ_PER_THREAD; ++i) {
            const uint position        = lid + i * CSP_THREADS;
            common.a_col_ids[position] = common.temp.setup.compact.columns[LM_ADDR(position)];
            common.a_values[position]  = common.temp.setup.compact.values[LM_ADDR(position)];
            spla_arow_store_encoded_row(common.arow_row_ids, common.arow_references, position,
                                        common.temp.setup.compact.rows[LM_ADDR(position)]);
            thread_work[i] = common.temp.setup.compact.work[LM_ADDR(position)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

        wd_initialize(common.work_sum, common.temp.work_dist.scan_sum, thread_work, lid);
    }
    const uint skip_work = (common.restart_work & 0x80000000u) == 0u ? (common.restart_work & ~0x40000000u) : 0u;
    if (skip_work != 0u) {
        wd_remove_work(common.work_sum, (int) skip_work, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    while (wd_work_available(common.work_sum) > 0) {
        const uint lid_wd = lid + anti_licm_zero;
        if (lid == 0u) {
            common.min_col = (CspIndex) -1;
            common.max_col = 0u;
            common.min_row = (CspIndex) -1;
            common.max_row = 0u;
        }
        CspIndex              local_min_col = (CspIndex) -1;
        CspIndex              local_max_col = 0;
        CspIndex              local_min_row = (CspIndex) -1;
        CspIndex              local_max_row = 0;
        CSP_VALUE_TYPE        values[CSP_MERGE_ELEMENTS_PER_THREAD];
        AROW_ENCODED_ROW_TYPE r_arr[CSP_MERGE_ELEMENTS_PER_THREAD];
        CspIndex              c_arr[CSP_MERGE_ELEMENTS_PER_THREAD];
        {
            int       local_entry[CSP_COMBINE_ELEMENTS_PER_THREAD];
            int       element_b[CSP_COMBINE_ELEMENTS_PER_THREAD];
            const int assigned = wd_assign_striped(common.work_sum,
                                                   common.temp.work_dist.work_offsets,
                                                   common.temp.work_dist.scan_max,
                                                   local_entry,
                                                   element_b,
                                                   (int) CSP_COMBINE_ITEMS - (int) common.temp_data,
                                                   lid_wd);

            // Only lid == 0 updates/reads consumedwork inside the loop; wd_assign_striped already ends with a barrier.
            if (lid == 0u) {
                common.consumedwork += (uint) CSP_COMBINE_ITEMS - common.temp_data;
            }

            #pragma unroll
            for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
                if (i < (uint) assigned) {
                    const uint                  aentry    = (uint) local_entry[i];
                    const uint                  fetch_row = (uint) common.a_col_ids[aentry];
                    const uint                  b_index   = offsets_b[fetch_row] + (uint) element_b[i];
                    const AROW_ENCODED_ROW_TYPE r         = spla_arow_get_encoded_row(common.arow_row_ids,
                                                                                      common.arow_references,
                                                                                      aentry);
                    const CspIndex              c         = (CspIndex) indices_b[b_index];
                    r_arr[i]                              = r;
                    c_arr[i]                              = c;
                    values[i]                             = (CSP_VALUE_TYPE) CSP_MUL(common.a_values[aentry], values_b[b_index]);
                    local_min_col                         = min(local_min_col, c);
                    local_max_col                         = max(local_max_col, c);
                    local_min_row                         = min(local_min_row, (CspIndex) r);
                    local_max_row                         = max(local_max_row, (CspIndex) r);
                } else if (i < CSP_COMBINE_ELEMENTS_PER_THREAD) {
                    const int slot = (int) (i * CSP_THREADS + lid_wd) - ((int) CSP_COMBINE_ITEMS - (int) common.temp_data);
                    if (slot >= 0) {
                        const uint                  access = (uint) slot;
                        const AROW_ENCODED_ROW_TYPE r      = common.comb.current.row_ids[access];
                        const CspIndex              c      = common.comb.current.col_ids[access];
                        r_arr[i]                           = r;
                        c_arr[i]                           = c;
                        values[i]                          = common.comb.current.values[access];
                        local_min_col                      = min(local_min_col, c);
                        local_max_col                      = max(local_max_col, c);
                        local_min_row                      = min(local_min_row, (CspIndex) r);
                        local_max_row                      = max(local_max_row, (CspIndex) r);
                    } else {
                        c_arr[i]  = (CspIndex) -1;
                        values[i] = CSP_ADDITIVE_IDENTITY;
                    }
                } else {
                    c_arr[i]  = (CspIndex) -1;
                    values[i] = CSP_ADDITIVE_IDENTITY;
                }
            }
        }
#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
        const CspIndex sg_min_col = sub_group_reduce_min(local_min_col);
        const CspIndex sg_max_col = sub_group_reduce_max(local_max_col);
        const CspIndex sg_min_row = sub_group_reduce_min(local_min_row);
        const CspIndex sg_max_row = sub_group_reduce_max(local_max_row);
        if (get_sub_group_local_id() == 0u) {
            csp_update_min(&common.min_col, sg_min_col);
            csp_update_max(&common.max_col, sg_max_col);
            csp_update_min(&common.min_row, sg_min_row);
            csp_update_max(&common.max_row, sg_max_row);
        }
#else
        csp_update_min(&common.min_col, local_min_col);
        csp_update_max(&common.max_col, local_max_col);
        csp_update_min(&common.min_row, local_min_row);
        csp_update_max(&common.max_row, local_max_row);
#endif
        barrier(CLK_LOCAL_MEM_FENCE);

        const CspIndex col_range    = common.max_col - common.min_col;
        const CspIndex row_range    = common.max_row - common.min_row + (CspIndex) 1;
        const uint     key_col_bits = csp_key_bit_width(col_range);
        const uint     key_row_bits = csp_key_bit_width(row_range);

        SacKey keys[CSP_MERGE_ELEMENTS_PER_THREAD];
        uint   states[CSP_MERGE_ELEMENTS_PER_THREAD];
        #pragma unroll
        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
            if (c_arr[i] != (CspIndex) -1) {
                keys[i] = csp_make_key(r_arr[i], c_arr[i], common.min_row, common.min_col, key_col_bits);
            } else {
                keys[i] = (SacKey) -1;
            }
        }

        const uint lid_sac   = lid + anti_licm_zero;
        const uint temp_data = spla_sac_sort_and_combine_entries_with_col_bits(&common.temp.sac,
                                                                               keys,
                                                                               values,
                                                                               states,
                                                                               key_row_bits + key_col_bits,
                                                                               key_col_bits,
                                                                               lid_sac);

        if (lid == 0u) {
            common.temp_data    = temp_data;
            common.split_mode   = 0u;
            common.total_breaks = 0u;
            if (temp_data == 0u) {
                common.last_row_count = 0u;
            }
        }
        #pragma unroll
        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
            const uint state = states[i];
            if (keys[i] != (SacKey) -1 && (state & 0x1u) != 0u &&
                (state & CSP_SAC_ROW_END_FLAG) != 0u && spla_sac_memoffset(state) + 1u == temp_data) {
                common.last_row_count = state >> CSP_SAC_ROW_COUNT_SHIFT;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int workavailable = wd_work_available(common.work_sum);
        const int emit_now      = common.temp_data >= CSP_TEMP_ITEMS_PER_BLOCK || workavailable <= 0;

        if (emit_now != 0) {
            const uint lid_emit   = lid + anti_licm_zero;
            const uint emit_total = workavailable > 0 && common.last_row_count < CSP_TEMP_ITEMS_PER_BLOCK
                                            ? common.temp_data - common.last_row_count
                                            : common.temp_data;
            if (lid == 0u) {
                common.alloc_data      = emit_total;
                common.emit_last_count = common.last_row_count;
                common.min_broken_row  = (AROW_ENCODED_ROW_TYPE) common.min_row;
                common.max_broken_row  = (AROW_ENCODED_ROW_TYPE) common.max_row;
            }

            if (common.direct_chunk_rows != 0u) {
                int local_split = 0;
                for (uint i = lid; i < common.direct_chunk_rows; i += CSP_THREADS) {
                    const uint row = (uint) spla_arow_get_encoded_row(common.arow_row_ids,
                                                                      common.arow_references,
                                                                      i);
                    if ((uint) common.min_row < row && row < (uint) common.max_row) {
                        local_split = 1;
                        break;
                    }
                }
#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
                if (sub_group_any(local_split) && get_sub_group_local_id() == 0u) {
                    atomic_or(&common.split_mode, 1u);
                }
#else
                if (local_split != 0) {
                    atomic_or(&common.split_mode, 1u);
                }
#endif
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            uint chunk_breaks    = 0u;
            uint local_breaks    = 0u;
            uint my_break_offset = 0u;
            uint total_breaks    = 0u;
            if (common.split_mode != 0u && emit_total != 0u) {
                // Exchange per-thread last row via comb.current.row_ids (sized >= CSP_THREADS + 1) to find breaks in registers.
                const SacKey last_idx = keys[CSP_MERGE_ELEMENTS_PER_THREAD - 1u];
                const uint   last_row = last_idx == (SacKey) -1
                                              ? (uint) common.max_row
                                              : min((uint) (last_idx >> key_col_bits) + (uint) common.min_row,
                                                    (uint) common.max_row);
                common.comb.current.row_ids[lid_emit + 1u] = (AROW_ENCODED_ROW_TYPE) last_row;
                if (lid == 0u) {
                    common.comb.current.row_ids[0u] = (AROW_ENCODED_ROW_TYPE) common.min_row;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                uint prev_row = (uint) common.comb.current.row_ids[lid_emit];
                #pragma unroll
                for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
                    const SacKey idx = keys[i];
                    if (idx == (SacKey) -1) {
                        continue;
                    }
                    const uint state  = states[i];
                    const uint offset = spla_sac_memoffset(state) + ((state & 0x1u) != 0u ? 0u : 1u);
                    if (offset >= emit_total) {
                        continue;
                    }
                    const uint next_r = min((uint) (idx >> key_col_bits) + (uint) common.min_row,
                                            (uint) common.max_row);
                    if (prev_row != next_r) {
                        const uint splitting_row = csp_find_direct_row_between(&common, prev_row, next_r);
                        const int  tail_ok       = next_r != (uint) common.max_row ||
                                            (splitting_row != (uint) common.max_row &&
                                             common.temp_data == emit_total);
                        if (tail_ok != 0 && splitting_row != 0xFFFFFFFFu) {
                            chunk_breaks |= (1u << i);
                        }
                    }
                    prev_row = next_r;
                }
                local_breaks    = (uint) popcount(chunk_breaks);
                my_break_offset = spla_block_scan_sum_uint_scalar(
                        common.temp.emit.break_scan, local_breaks, &total_breaks, CSP_THREADS, lid_emit);
                if (lid == 0u) {
                    common.total_breaks = total_breaks;
                }
            }

            uint       emit_start  = 0u;
            const uint chunk_count = emit_total == 0u
                                             ? 0u
                                             : (common.split_mode != 0u ? total_breaks + 1u : 1u);
            for (uint c = 0u; c < chunk_count; ++c) {
                if (common.split_mode != 0u && c < total_breaks) {
                    if (c >= my_break_offset && c < my_break_offset + local_breaks) {
                        const uint target_bit = c - my_break_offset;
                        uint       seen       = 0u;
                        #pragma unroll
                        for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
                            if ((chunk_breaks & (1u << i)) != 0u) {
                                if (seen == target_bit) {
                                    const uint state = states[i];
                                    common.emit_end  = spla_sac_memoffset(state) + ((state & 0x1u) != 0u ? 0u : 1u);
                                }
                                ++seen;
                            }
                        }
                    }
                    // Keep barrier under uniform split_mode/total_breaks guard for convergent local visibility.
                    barrier(CLK_LOCAL_MEM_FENCE);
                }

                const uint remaining = common.temp_data - emit_start;
                if (lid == 0u) {
                    const uint range_end = (common.split_mode != 0u && c < total_breaks)
                                                   ? common.emit_end
                                                   : emit_total;
                    const uint available = range_end >= emit_start ? range_end - emit_start : 0u;
                    const uint num       = min(available, common.alloc_data);
                    common.emit_end      = range_end;
                    common.emit_num      = num;
                    common.alloc_data -= num;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                const uint num = common.emit_num;
                if (!csp_emit_chunk_range(&common,
                                          keys,
                                          values,
                                          states,
                                          key_col_bits,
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
                                          rows,
                                          group,
                                          lid_emit,
                                          emit_start,
                                          num,
                                          remaining,
                                          common.runflag,
                                          capacity,
                                          chunk_pointer_capacity)) {
                    return;
                }

                if (lid == 0u) {
                    if (remaining == num) {
                        common.runflag = common.consumedwork;
                    } else if (common.split_mode != 0u) {
                        common.runflag = 0x80000000u |
                                         spla_arow_restart_row_encode(
                                                 (AROW_INDEX_TYPE) ((uint) common.max_broken_row + 1u), first_row);
                    } else {
                        common.runflag = 0x80000000u |
                                         spla_arow_restart_row_encode((AROW_INDEX_TYPE) common.max_row, first_row);
                    }
                }
                emit_start = common.emit_end;
                if (c + 1u < chunk_count) {
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint emitted_total = emit_total - common.alloc_data;
            const uint retained      = common.temp_data - emitted_total;
            if (retained != 0u) {
                #pragma unroll
                for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
                    const uint state = states[i];
                    if (keys[i] == (SacKey) -1 || (state & 0x1u) == 0u) {
                        continue;
                    }
                    const uint poffset = spla_sac_memoffset(state);
                    if (poffset >= emitted_total) {
                        const uint     slot      = poffset - emitted_total;
                        const SacKey   index     = keys[i];
                        const CspIndex local_row = (CspIndex) (index >> key_col_bits);
                        const CspIndex local_col = (CspIndex) (index & CSP_KEY_MASK(key_col_bits));
                        common.comb.current.row_ids[slot] = (AROW_ENCODED_ROW_TYPE) (common.min_row + local_row);
                        common.comb.current.col_ids[slot] = common.min_col + local_col;
                        common.comb.current.values[slot]  = values[i];
                    }
                }
            }
            if (lid == 0u) {
                common.temp_data = retained;
                common.runflag   = retained != 0u
                                           ? 0x80000000u | spla_arow_restart_row_encode(
                                                                   (AROW_INDEX_TYPE) common.max_row, first_row)
                                           : common.consumedwork;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < CSP_MERGE_ELEMENTS_PER_THREAD; ++i) {
                const uint state = states[i];
                if (keys[i] == (SacKey) -1 || (state & 0x1u) == 0u) {
                    continue;
                }
                const uint     poffset   = spla_sac_memoffset(state);
                const SacKey   index     = keys[i];
                const CspIndex local_row = (CspIndex) (index >> key_col_bits);
                const CspIndex local_col = (CspIndex) (index & CSP_KEY_MASK(key_col_bits));
                common.comb.current.row_ids[poffset] = (AROW_ENCODED_ROW_TYPE) (common.min_row + local_row);
                common.comb.current.col_ids[poffset] = common.min_col + local_col;
                common.comb.current.values[poffset]  = values[i];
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
