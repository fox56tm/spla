#ifndef SPLA_MXM_MERGE_GENERALIZED_CL
#define SPLA_MXM_MERGE_GENERALIZED_CL

#ifndef MGG_THREADS
#define MGG_THREADS 128u
#endif
#ifndef MGG_INPUT_ELEMENTS_PER_THREAD
#define MGG_INPUT_ELEMENTS_PER_THREAD 2u
#endif
#ifndef MGG_MAX_CHUNKS
#define MGG_MAX_CHUNKS 256u
#endif
#ifndef MGG_PATH_OPTIONS
#define MGG_PATH_OPTIONS 8u
#endif
#ifndef MGG_KEY_BITS
#define MGG_KEY_BITS 32u
#endif
#ifndef MGG_LEFT_TYPE
#define MGG_LEFT_TYPE int
#endif
#ifndef MGG_RIGHT_TYPE
#define MGG_RIGHT_TYPE int
#endif
#ifndef MGG_VALUE_TYPE
#define MGG_VALUE_TYPE int
#endif
#ifndef MGG_ADD
#define MGG_ADD(a, b) ((a) + (b))
#endif
#ifndef MGG_MUL
#define MGG_MUL(a, b) ((a) * (b))
#endif
#ifndef MGG_ADDITIVE_IDENTITY
#define MGG_ADDITIVE_IDENTITY 0
#endif
#ifndef MGG_INDEX_TYPE
#define MGG_INDEX_TYPE uint
#endif
#ifndef WARP_SIZE
#define WARP_SIZE 32u
#endif

#ifndef MGG_ELEMENTS_PER_THREAD
#define MGG_ELEMENTS_PER_THREAD (2u * MGG_INPUT_ELEMENTS_PER_THREAD)
#endif
#ifndef MGG_TILE
#define MGG_TILE (MGG_THREADS * MGG_ELEMENTS_PER_THREAD)
#endif
#ifndef MGG_LENGTH_SAMPLES_PER_THREAD
#define MGG_LENGTH_SAMPLES_PER_THREAD ((MGG_MAX_CHUNKS + MGG_THREADS - 1u) / MGG_THREADS)
#endif

#define MGG_RESTART_OFF 0u
#define MGG_RESTART_WRONG_CASE 1u
#define MGG_RESTART_FIRST_ITERATION 2u
#define MGG_RESTART_ITERATION_FINISH 3u
#define MGG_RESTART_ITERATION_UNKNOWN 4u
#define MGG_GLOBAL_PATH_OFFSET 0u
#define MGG_MIN_COLUMN_OFFSET 1u
#define MGG_MAX_COLUMN_OFFSET 2u
#define MGG_ELEMENTS_HANDLED_OFFSET 3u
#define MGG_HELPER_COUNT 4u
#define MGG_INVALID_OFFSET 0xFFFFFFFFu

#define WD_THREADS MGG_THREADS
#define WD_ELEMENTS_PER_THREAD_IN MGG_LENGTH_SAMPLES_PER_THREAD
#define WD_MAX_ELEMENTS_PER_THREAD_OUT MGG_ELEMENTS_PER_THREAD
#ifndef WD_SCAN_SUM_SIZE
#define WD_SCAN_SUM_SIZE (MGG_THREADS * MGG_LENGTH_SAMPLES_PER_THREAD)
#endif
#ifndef WD_SCAN_MAX_SIZE
#define WD_SCAN_MAX_SIZE MGG_TILE
#endif
#define WD_BLOCKIN 0u
#define WD_BLOCKOUT 0u

#define SAC_THREADS MGG_THREADS
#define SAC_ELEMENTS_PER_THREAD MGG_ELEMENTS_PER_THREAD
#define SAC_KEY_BITS MGG_KEY_BITS
#define SAC_COL_BITS 0u
#define SAC_VALUE_TYPE MGG_VALUE_TYPE
#define SAC_ADDITIVE_IDENTITY MGG_ADDITIVE_IDENTITY
#define SAC_ADD_VALUES(a, b) MGG_ADD(a, b)
#define SAC_SAME_ELEMENT(a, b) ((a) == (b))
#define SAC_SAME_ROW(a, b) 1

#define CHUNK_VALUE_TYPE MGG_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE MGG_RIGHT_TYPE
#define CHUNK_MULTIPLIER_TYPE MGG_LEFT_TYPE
#define CHUNK_INDEX_BITS 32u

#include "common_func.cl"
#include "sort_radix.cl"
#include "prefix_sum.cl"
#include "chunk.cl"
#include "work_distribution.cl"
#include "sort_and_combine_device.cl"

#if (MGG_LENGTH_SAMPLES_PER_THREAD > 4u) && ((MGG_LENGTH_SAMPLES_PER_THREAD & (MGG_LENGTH_SAMPLES_PER_THREAD - 1u)) == 0u)
#define MGG_INDEX_EXCHANGE_ADDR(index) LM_ADDR(index)
#define MGG_INDEX_EXCHANGE_SLOTS LM_SIZE(MGG_THREADS * MGG_LENGTH_SAMPLES_PER_THREAD)
#else
#define MGG_INDEX_EXCHANGE_ADDR(index) (index)
#define MGG_INDEX_EXCHANGE_SLOTS (MGG_THREADS * MGG_LENGTH_SAMPLES_PER_THREAD)
#endif

SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(MggIndexSortScratch,
                                     ChunkSortType,
                                     uint,
                                     MGG_THREADS,
                                     MGG_INDEX_EXCHANGE_SLOTS)
SPLA_DEFINE_BLOCK_RADIX_SORT(spla_mgg_sort_index,
                             MggIndexSortScratch,
                             ChunkSortType,
                             uint,
                             MGG_THREADS,
                             MGG_LENGTH_SAMPLES_PER_THREAD,
                             MGG_INDEX_EXCHANGE_ADDR,
                             MGG_INDEX_EXCHANGE_SLOTS)

typedef struct {
    uint flags[LM_SIZE(MGG_THREADS)];
} MggReduceScratch;

typedef struct {
    int work_sum[MGG_THREADS * MGG_LENGTH_SAMPLES_PER_THREAD + 1u];
    int scan_sum[LM_SIZE(WD_SCAN_SUM_SIZE)];
    int work_offsets[LM_SIZE(MGG_TILE)];
    int scan_max[LM_SIZE(WD_SCAN_MAX_SIZE)];
} MggWorkScratch;

typedef struct {
    MGG_VALUE_TYPE data[LM_SIZE(MGG_THREADS)];
    uint           index[LM_SIZE(MGG_THREADS)];
} MggOutScratch;

typedef union {
    ChunkSortType       sort_keys[MGG_MAX_CHUNKS];
    MggReduceScratch    reduce;
    MggIndexSortScratch index_sort;
    MggWorkScratch      work;
    SacScratch          sac;
    MggOutScratch       out;
} MggScratch;

typedef struct {
    uint           handled;
    uint           run_flag;
    uint           restart;
    uint           row;
    int            num_chunks;
    int            sum_out;
    uint           completed;
    MGG_INDEX_TYPE max_column;
    MGG_INDEX_TYPE current_min_column;
    MGG_INDEX_TYPE current_max_column;
    MGG_INDEX_TYPE global_path;
    MGG_INDEX_TYPE elements_handled;
#if CHUNK_MULTI_SEGMENT
    ulong          index_offset[MGG_MAX_CHUNKS];
    ulong          value_offset[MGG_MAX_CHUNKS];
#else
    uint           index_offset[MGG_MAX_CHUNKS];
    uint           value_offset[MGG_MAX_CHUNKS];
#endif
    uint           index_kind[MGG_MAX_CHUNKS];
    uint           value_kind[MGG_MAX_CHUNKS];
    MGG_LEFT_TYPE  multiplier[MGG_MAX_CHUNKS];
    uint           element_count[MGG_MAX_CHUNKS];
    MGG_INDEX_TYPE elements_consumed[MGG_MAX_CHUNKS];
    uint           current_path_elements[MGG_MAX_CHUNKS];
    uint           indexing[MGG_MAX_CHUNKS];
    MGG_INDEX_TYPE sample_offsets[MGG_THREADS];
    uint           chunk_offset;
    uint           segment;
} MxMMergeGeneralizedCommon;

static inline uint spla_mgg_block_and(volatile __local MggScratch* scratch,
                                      const uint                  value,
                                      const uint                  lid) {
    scratch->reduce.flags[LM_ADDR(lid)] = value != 0u ? 1u : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint offset = MGG_THREADS >> 1u; offset > 0u; offset >>= 1u) {
        if (lid < offset) {
            scratch->reduce.flags[LM_ADDR(lid)] = scratch->reduce.flags[LM_ADDR(lid)] &&
                                                  scratch->reduce.flags[LM_ADDR(lid + offset)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return scratch->reduce.flags[LM_ADDR(0)];
}

static inline MGG_INDEX_TYPE spla_mgg_get_sample(const MGG_INDEX_TYPE lower,
                                                 const MGG_INDEX_TYPE upper,
                                                 const uint            threads,
                                                 const uint            sample_point) {
    const float alpha = (float) (sample_point + 1u) / (float) threads;
    return (MGG_INDEX_TYPE) ((1.0f - alpha) * (float) lower + alpha * (float) upper);
}

static inline uint spla_mgg_binary_search(__global const ChunkIndex* values,
                                          const uint                 count,
                                          const ChunkIndex           target) {
    if (count == 0u) {
        return 0u;
    }
    if ((MGG_INDEX_TYPE) target < (MGG_INDEX_TYPE) values[0]) {
        return 0u;
    }
    if ((MGG_INDEX_TYPE) target > (MGG_INDEX_TYPE) values[count - 1u]) {
        return count;
    }

    uint lower = 0u;
    uint upper = count - 1u;
    while (lower <= upper) {
        const uint middle = (lower + upper) >> 1u;
        if ((MGG_INDEX_TYPE) target < (MGG_INDEX_TYPE) values[middle]) {
            upper = middle - 1u;
        } else if ((MGG_INDEX_TYPE) target > (MGG_INDEX_TYPE) values[middle]) {
            lower = middle + 1u;
        } else {
            uint skip = middle;
            while (skip < count && (MGG_INDEX_TYPE) values[skip] == (MGG_INDEX_TYPE) target) {
                ++skip;
            }
            return skip;
        }
    }
    return lower;
}

static inline __global const ChunkIndex* spla_mgg_index_ptr(__global const uchar*            chunks,
                                                             __global const MGG_INDEX_TYPE* direct_indices_base,
                                                             const uint                     kind,
#if CHUNK_MULTI_SEGMENT
                                                             const ulong                    byte_offset
#else
                                                             const uint                     offset_word
#endif
                                                             CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
#if !CHUNK_MULTI_SEGMENT
    const ulong byte_offset = ((ulong) offset_word) << 2;
#endif
    if (kind == 0u) {
#if CHUNK_MULTI_SEGMENT
        __global const uchar* seg_ptr = spla_chunk_select_const_segment(
                spla_chunk_pointer_segment(byte_offset), chunks CHUNK_MULTI_SEGMENT_ARGS);
        return (__global const ChunkIndex*) (seg_ptr + spla_chunk_pointer_offset(byte_offset));
#else
        return (__global const ChunkIndex*) (chunks + byte_offset);
#endif
    }
    return (__global const ChunkIndex*) (((__global const uchar*) direct_indices_base) + byte_offset);
}


static inline MGG_VALUE_TYPE spla_mgg_read_value(__global const uchar*           chunks,
                                                  __global const MGG_RIGHT_TYPE* direct_values_base,
                                                  const uint                     value_kind,
#if CHUNK_MULTI_SEGMENT
                                                  const ulong                    byte_offset,
#else
                                                  const uint                     offset_word,
#endif
                                                  const uint                     element,
                                                  const MGG_LEFT_TYPE            multiplier
                                                  CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
#if !CHUNK_MULTI_SEGMENT
    const ulong byte_offset = (sizeof(MGG_VALUE_TYPE) >= 4u && sizeof(MGG_RIGHT_TYPE) >= 4u)
                                      ? (((ulong) offset_word) << 2)
                                      : (ulong) offset_word;
#endif
    if (value_kind == 0u) {
        const __global MGG_RIGHT_TYPE* values =
            (__global const MGG_RIGHT_TYPE*) (((__global const uchar*) direct_values_base) + byte_offset);
        return (MGG_VALUE_TYPE) MGG_MUL(multiplier, values[element]);
    }

#if CHUNK_MULTI_SEGMENT
    __global const uchar* seg_ptr = spla_chunk_select_const_segment(
            spla_chunk_pointer_segment(byte_offset), chunks CHUNK_MULTI_SEGMENT_ARGS);
    const __global MGG_VALUE_TYPE* values = (__global const MGG_VALUE_TYPE*) (seg_ptr + spla_chunk_pointer_offset(byte_offset));
#else
    const __global MGG_VALUE_TYPE* values = (__global const MGG_VALUE_TYPE*) (chunks + byte_offset);
#endif
    return values[element];
}

__kernel void spla_mxm_merge_generalized_kernel(__global const uint* restrict         block_offsets,
                                                __global const uint* restrict         shared_rows,
                                                __global const ulong* restrict        output_row_list_heads,
                                                __global uint* restrict               output_row_count,
                                                __global uchar* restrict              chunks,
                                                __global uint* restrict               chunk_alloc,
                                                __global uint* restrict               chunk_pre_alloc,
                                                __global const MGG_INDEX_TYPE* restrict direct_indices_base,
                                                __global const MGG_RIGHT_TYPE* restrict direct_values_base,
                                                const uint                            chunk_size,
                                                __global ulong* restrict              chunks_pointers,
                                                __global uint* restrict               chunk_pointer_alloc,
                                                const uint                            chunk_pointer_capacity,
                                                __global uint* restrict               run_flag,
                                                __global uint* restrict               restart_completion,
                                                __global uint* restrict               shared_rows_handled,
                                                __global MGG_INDEX_TYPE* restrict     restart_sample_offsets,
                                                __global uint* restrict               restart_chunk_elements_consumed_and_path,
                                                const uint                            restart_offset,
                                                __global uint* restrict               chunk_pointer_pos,
                                                const uint                            segment
                                                CHUNK_MULTI_SEGMENT_PARAMS) {
    (void) block_offsets;
    (void) chunk_pre_alloc;

    const uint lid   = (uint) get_local_id(0);
    const uint block = (uint) get_group_id(0);
    const uint path_stride = MGG_MAX_CHUNKS + MGG_HELPER_COUNT;

    __local MxMMergeGeneralizedCommon common;
    __local MggScratch scratch;
    __local volatile uint anti_licm_zero;

    if (lid == 0u) {
        const uint handled = shared_rows_handled[block + restart_offset];
        common.row         = shared_rows[block];
        common.segment     = segment;
        common.run_flag    = *run_flag;
        common.restart     = restart_completion[block + restart_offset];
        common.sum_out     = common.restart > MGG_RESTART_FIRST_ITERATION ? (int) output_row_count[common.row] : 0;
        common.handled     = handled;
        common.num_chunks  = 0;
        common.completed   = 0u;
        common.chunk_offset = MGG_INVALID_OFFSET;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.handled != 0u) {
        return;
    }

    if (lid == 0u) {
        ulong     head         = output_row_list_heads[common.row];
        uint      chunk_slots  = 0u;
        MGG_INDEX_TYPE minimum = (MGG_INDEX_TYPE) ~0;
        MGG_INDEX_TYPE maximum = (MGG_INDEX_TYPE) 0;

        while (head != 0ul) {
            if (chunk_slots >= MGG_MAX_CHUNKS) {
                common.run_flag = 1u;
                atomic_or(run_flag, CHUNK_FAIL_CHUNKS);
                break;
            }

            const uint first = (uint) spla_chunk_row_pointer_is_first(head);
            const uint seg   = spla_chunk_row_pointer_segment(head);
            const uint off   = spla_chunk_row_pointer_offset(head);
#if CHUNK_MULTI_SEGMENT
            __global uchar* seg_ptr = spla_chunk_select_segment(seg, chunks CHUNK_MULTI_SEGMENT_ARGS);
#else
            __global uchar* seg_ptr = chunks;
#endif
            __global uchar* header = seg_ptr + off;
            const uint entries = spla_chunk_num_entries(header);
            uint       count   = 0u;
            uint       base    = 0u;
            ulong      index_rel = 0ul;
            ulong      value_rel = 0ul;
            uint       index_kind = 0u;
            uint       value_kind = 1u;
            MGG_LEFT_TYPE multiplier = MGG_ADDITIVE_IDENTITY;

            scratch.sort_keys[chunk_slots] = spla_chunk_sort_key(header);

            if (first != 0u && spla_chunk_is_direct(header) != 0u) {
                count      = entries;
                index_rel  = spla_direct_indices_offset(header);
                value_rel  = spla_direct_values_offset(header);
                index_kind = 1u;
                value_kind = 0u;
                multiplier = spla_direct_multiplier(header);
                spla_chunk_set_first_consumed(header);
                head = spla_chunk_read_next_front(header);
            } else if (first != 0u) {
                count     = spla_chunk_first_count_cleared(header);
                index_rel = spla_chunk_pack_pointer(
                        seg, off + CHUNK_MEMBER_OFFSET + entries * (uint) sizeof(MGG_VALUE_TYPE));
                value_rel = spla_chunk_pack_pointer(seg, off + CHUNK_MEMBER_OFFSET);
                spla_chunk_set_first_consumed(header);
                head = spla_chunk_read_next_front(header);
            } else {
                count     = spla_chunk_last_count_cleared(header);
                base      = entries - count;
                index_rel = spla_chunk_pack_pointer(
                        seg,
                        off + CHUNK_MEMBER_OFFSET + entries * (uint) sizeof(MGG_VALUE_TYPE) +
                                base * (uint) sizeof(MGG_INDEX_TYPE));
                value_rel = spla_chunk_pack_pointer(seg,
                                                    off + CHUNK_MEMBER_OFFSET + base * (uint) sizeof(MGG_VALUE_TYPE));
                spla_chunk_set_last_consumed(header);
                head = spla_chunk_read_next_back(header);
            }

#if CHUNK_MULTI_SEGMENT
            common.index_offset[chunk_slots] = index_rel;
            common.value_offset[chunk_slots] = value_rel;
#else
            common.index_offset[chunk_slots] = (uint) (index_rel >> 2);
            common.value_offset[chunk_slots] = (sizeof(MGG_VALUE_TYPE) >= 4u && sizeof(MGG_RIGHT_TYPE) >= 4u)
                                                       ? (uint) (value_rel >> 2)
                                                       : (uint) value_rel;
#endif
            if (count > 0u) {
                __global const ChunkIndex* indices = spla_mgg_index_ptr(chunks,
                                                                       direct_indices_base,
                                                                       index_kind,
                                                                       common.index_offset[chunk_slots]
                                                                       CHUNK_MULTI_SEGMENT_ARGS);
                const MGG_INDEX_TYPE chunk_min = (MGG_INDEX_TYPE) indices[0];
                const MGG_INDEX_TYPE chunk_max = (MGG_INDEX_TYPE) indices[count - 1u];
                minimum = min(minimum, chunk_min);
                maximum = max(maximum, chunk_max);
            }
            common.index_kind[chunk_slots]     = index_kind;
            common.value_kind[chunk_slots]     = value_kind;
            common.multiplier[chunk_slots]     = multiplier;
            common.element_count[chunk_slots]  = count;
            ++chunk_slots;
        }

        common.num_chunks        = (int) chunk_slots;
        common.max_column        = maximum;
        common.current_min_column = minimum;
        common.current_max_column = maximum;
        common.completed         = chunk_slots == 0u ? 1u : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.run_flag != 0u) {
        return;
    }

    if (common.num_chunks == 0) {
        if (lid == 0u) {
            shared_rows_handled[block + restart_offset] = 1u;
        }
        return;
    }

    {
        ChunkSortType keys[MGG_LENGTH_SAMPLES_PER_THREAD];
        uint          payload[MGG_LENGTH_SAMPLES_PER_THREAD];
        #pragma unroll
        for (uint i = 0u; i < MGG_LENGTH_SAMPLES_PER_THREAD; ++i) {
            const uint slot = i * MGG_THREADS + lid;
            keys[i]    = slot < (uint) common.num_chunks ? scratch.sort_keys[slot] : (ChunkSortType) ~0;
            payload[i] = slot;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        spla_mgg_sort_index((__local MggIndexSortScratch*) &scratch.index_sort,
                            keys,
                            payload,
                            MGG_KEY_BITS,
                            lid);
        #pragma unroll
        for (uint i = 0u; i < MGG_LENGTH_SAMPLES_PER_THREAD; ++i) {
            const uint slot = lid * MGG_LENGTH_SAMPLES_PER_THREAD + i;
            common.indexing[slot] = payload[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.restart < MGG_RESTART_FIRST_ITERATION) {
        const MGG_INDEX_TYPE sample = spla_mgg_get_sample(common.current_min_column,
                                                          common.current_max_column,
                                                          MGG_THREADS,
                                                          lid);
        MGG_INDEX_TYPE offset = 0u;
        const uint     wid    = lid / WARP_SIZE;
        for (uint round = 0u; round < (uint) common.num_chunks; ++round) {
            const uint source = common.indexing[(wid + round) % (uint) common.num_chunks];
            const __global ChunkIndex* indices = spla_mgg_index_ptr(chunks,
                                                                   direct_indices_base,
                                                                   common.index_kind[source],
                                                                   common.index_offset[source]
                                                                   CHUNK_MULTI_SEGMENT_ARGS);
            offset += spla_mgg_binary_search(indices, common.element_count[source], (ChunkIndex) sample);
        }
        common.sample_offsets[lid] = offset;
        restart_sample_offsets[block * MGG_THREADS + lid] = offset;
        if (lid == 0u) {
            const uint helper = block * path_stride + MGG_MAX_CHUNKS;
            restart_chunk_elements_consumed_and_path[helper + MGG_MIN_COLUMN_OFFSET] =
                (uint) common.current_min_column;
            restart_chunk_elements_consumed_and_path[helper + MGG_MAX_COLUMN_OFFSET] =
                (uint) common.current_max_column;
        }
    } else {
        common.sample_offsets[lid] = restart_sample_offsets[block * MGG_THREADS + lid];
        if (lid == 0u) {
            const uint helper = block * path_stride + MGG_MAX_CHUNKS;
            common.current_min_column = (MGG_INDEX_TYPE) restart_chunk_elements_consumed_and_path[helper + MGG_MIN_COLUMN_OFFSET];
            common.current_max_column = (MGG_INDEX_TYPE) restart_chunk_elements_consumed_and_path[helper + MGG_MAX_COLUMN_OFFSET];
        }
    }

    for (uint wip = lid; wip < MGG_MAX_CHUNKS; wip += MGG_THREADS) {
        common.elements_consumed[wip] =
            (MGG_INDEX_TYPE) restart_chunk_elements_consumed_and_path[block * path_stride + wip];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        anti_licm_zero = 0u;
        const uint helper = block * path_stride + MGG_MAX_CHUNKS;
        common.global_path     = (MGG_INDEX_TYPE) restart_chunk_elements_consumed_and_path[helper + MGG_GLOBAL_PATH_OFFSET];
        common.elements_handled = (MGG_INDEX_TYPE) restart_chunk_elements_consumed_and_path[helper + MGG_ELEMENTS_HANDLED_OFFSET];
        common.restart         = MGG_RESTART_FIRST_ITERATION;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sampling_required = 0u;
    while (true) {
        {
            const uint lid_s = lid + anti_licm_zero;
            if (sampling_required != 0u) {
                if (lid == 0u) {
                    const MGG_INDEX_TYPE previous_min = common.current_min_column;
                    const uint helper = block * path_stride + MGG_MAX_CHUNKS;
                    if (common.global_path > 0u && common.global_path != (MGG_INDEX_TYPE) ~0) {
                        common.current_min_column = spla_mgg_get_sample(common.current_min_column,
                                                                       common.current_max_column,
                                                                       MGG_THREADS,
                                                                       (uint) (common.global_path - 1u));
                    }
                    if (previous_min == common.current_min_column && common.global_path != (MGG_INDEX_TYPE) ~0) {
                        common.current_max_column = (common.current_min_column + common.current_max_column) >> 1u;
                    }
                    common.global_path = 0u;
                    restart_chunk_elements_consumed_and_path[helper + MGG_MIN_COLUMN_OFFSET] = (uint) common.current_min_column;
                    restart_chunk_elements_consumed_and_path[helper + MGG_MAX_COLUMN_OFFSET] = (uint) common.current_max_column;
                    restart_chunk_elements_consumed_and_path[helper + MGG_GLOBAL_PATH_OFFSET] = (uint) common.global_path;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                sampling_required = 0u;

                const MGG_INDEX_TYPE sample = spla_mgg_get_sample(common.current_min_column,
                                                                  common.current_max_column,
                                                                  MGG_THREADS,
                                                                  lid_s);
                MGG_INDEX_TYPE offset = 0u;
                const uint     wid    = lid_s / WARP_SIZE;
                for (uint round = 0u; round < (uint) common.num_chunks; ++round) {
                    const uint source = common.indexing[(wid + round) % (uint) common.num_chunks];
                    const __global ChunkIndex* indices = spla_mgg_index_ptr(chunks,
                                                                           direct_indices_base,
                                                                           common.index_kind[source],
                                                                           common.index_offset[source]
                                                                           CHUNK_MULTI_SEGMENT_ARGS);
                    offset += spla_mgg_binary_search(indices, common.element_count[source], (ChunkIndex) sample);
                }
                common.sample_offsets[lid_s] = offset;
                restart_sample_offsets[block * MGG_THREADS + lid_s] = offset;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            uint path_boundary = 0u;
            uint last_path     = 0u;
            {
                const MGG_INDEX_TYPE handled = common.elements_handled;
                if (common.sample_offsets[MGG_THREADS - 1u] - handled <= (MGG_INDEX_TYPE) MGG_TILE) {
                    if (lid_s == MGG_THREADS - 1u) {
                        last_path = 1u;
                    }
                } else {
                    const MGG_INDEX_TYPE cur = common.sample_offsets[lid_s] - handled;
                    path_boundary = lid_s >= common.global_path && lid_s < MGG_THREADS - 1u &&
                                    cur <= (MGG_INDEX_TYPE) MGG_TILE &&
                                    common.sample_offsets[lid_s + 1u] - handled > (MGG_INDEX_TYPE) MGG_TILE &&
                                    cur != 0u;
                }
            }

            sampling_required = spla_mgg_block_and(&scratch, !(path_boundary != 0u || last_path != 0u), lid_s);
            if (sampling_required != 0u) {
                continue;
            }

            if (path_boundary != 0u || last_path != 0u) {
                common.global_path = lid_s + 1u;
                common.completed   = last_path;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        {
            const uint lid_w = lid + anti_licm_zero;
            MGG_INDEX_TYPE look_for = spla_mgg_get_sample(common.current_min_column,
                                                          common.current_max_column,
                                                          MGG_THREADS,
                                                          (uint) (common.global_path - 1u));
            int chunk_work_elements[MGG_LENGTH_SAMPLES_PER_THREAD];
            _Pragma("unroll")
            for (uint s = 0u; s < MGG_LENGTH_SAMPLES_PER_THREAD; ++s) {
                chunk_work_elements[s] = 0;
                const uint chunk = lid_w + s * MGG_THREADS;
                if (chunk < (uint) common.num_chunks) {
                    const uint source = common.indexing[chunk];
                    const __global ChunkIndex* indices = spla_mgg_index_ptr(chunks,
                                                                           direct_indices_base,
                                                                           common.index_kind[source],
                                                                           common.index_offset[source]
                                                                           CHUNK_MULTI_SEGMENT_ARGS);
                    const uint count = common.element_count[source];
                    const MGG_INDEX_TYPE previous = common.elements_consumed[chunk];
                    const uint current = count > (uint) previous
                                       ? spla_mgg_binary_search(indices + previous, count - (uint) previous, (ChunkIndex) look_for)
                                       : 0u;
                    common.current_path_elements[chunk] = current;
                    common.elements_consumed[chunk] += (MGG_INDEX_TYPE) current;
                    chunk_work_elements[s] = (int) current;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            wd_initialize(scratch.work.work_sum,
                          scratch.work.scan_sum,
                          chunk_work_elements,
                          lid_w);
        }

        SacEntry entries[MGG_ELEMENTS_PER_THREAD];
        uint     num_out;
        {
            const uint lid_w = lid + anti_licm_zero;
            int work_chunk[MGG_ELEMENTS_PER_THREAD];
            int work_element[MGG_ELEMENTS_PER_THREAD];
            wd_assign_striped(scratch.work.work_sum,
                              scratch.work.work_offsets,
                              scratch.work.scan_max,
                              work_chunk,
                              work_element,
                              (int) MGG_TILE,
                              lid_w);

            SacKey         keys[MGG_ELEMENTS_PER_THREAD];
            MGG_VALUE_TYPE values[MGG_ELEMENTS_PER_THREAD];

            #pragma unroll
            for (uint i = 0u; i < MGG_ELEMENTS_PER_THREAD; ++i) {
                if (work_element[i] >= 0) {
                    const uint wc       = (uint) work_chunk[i];
                    const uint source   = common.indexing[wc];
                    const uint start    = (uint) common.elements_consumed[wc] - common.current_path_elements[wc];
                    const uint elem_idx = start + (uint) work_element[i];
                    const __global ChunkIndex* indices = spla_mgg_index_ptr(chunks,
                                                                           direct_indices_base,
                                                                           common.index_kind[source],
                                                                           common.index_offset[source]
                                                                           CHUNK_MULTI_SEGMENT_ARGS);
                    keys[i] = (SacKey) indices[elem_idx];
                    values[i] = spla_mgg_read_value(chunks,
                                                    direct_values_base,
                                                    common.value_kind[source],
                                                    common.value_offset[source],
                                                    elem_idx,
                                                    common.multiplier[source]
                                                    CHUNK_MULTI_SEGMENT_ARGS);
                } else {
                    keys[i]   = (SacKey) ~0;
                    values[i] = MGG_ADDITIVE_IDENTITY;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint lid_sac = lid + anti_licm_zero;
            num_out = spla_sac_sort_and_combine_entries((__local SacScratch*) &scratch.sac,
                                                        keys,
                                                        values,
                                                        entries,
                                                        MGG_KEY_BITS,
                                                        lid_sac);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0u) {
            uint chunk_offset = MGG_INVALID_OFFSET;
            int  ignored      = 0;
            if (!spla_chunk_alloc(num_out, chunk_alloc, chunk_size, &chunk_offset, &ignored, 0)) {
                chunk_offset   = MGG_INVALID_OFFSET;
                common.run_flag = 1u;
                atomic_or(run_flag, CHUNK_FAIL_POOL);
                restart_completion[block + restart_offset] = common.restart;
            } else {
                const uint position = atomic_add(chunk_pointer_alloc, 1u);
                if (position >= chunk_pointer_capacity) {
                    chunk_offset   = MGG_INVALID_OFFSET;
                    common.run_flag = 1u;
                    atomic_or(run_flag, CHUNK_FAIL_POINTERS);
                    if (position == chunk_pointer_capacity) {
                        *chunk_pointer_pos = chunk_pointer_capacity;
                    }
                    restart_completion[block + restart_offset] = common.restart;
                } else {
                    __global uchar* header = spla_chunk_place(chunks,
                                                              chunk_offset,
                                                              num_out,
                                                              (ChunkIndex) common.row,
                                                              CHUNK_STARTING_OFFSET_FLAG | (uint) common.sum_out,
                                                              0u,
                                                              0u);
                    chunks_pointers[position] =
                            spla_chunk_pack_pointer(common.segment, (uint) (header - chunks));
                    common.chunk_offset = chunk_offset;
                    common.sum_out += (int) num_out;
                    output_row_count[common.row] = (uint) common.sum_out;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (common.run_flag != 0u) {
            return;
        }

        const uint lid_out = lid + anti_licm_zero;
        __global uchar*          out_header  = spla_chunk_header(chunks, common.chunk_offset);
        __global MGG_VALUE_TYPE* out_values  = spla_chunk_values(out_header, num_out);
        __global MGG_INDEX_TYPE* out_indices = spla_chunk_indices(out_header, num_out);
        for (uint written = 0u; written < num_out; written += MGG_THREADS) {
            #pragma unroll
            for (uint i = 0u; i < MGG_ELEMENTS_PER_THREAD; ++i) {
                const uint state     = entries[i].state;
                const uint memoffset = spla_sac_memoffset(state);
                if ((state & 1u) != 0u && memoffset >= written && memoffset < written + MGG_THREADS) {
                    const uint slot                  = memoffset - written;
                    scratch.out.data[LM_ADDR(slot)]  = entries[i].value;
                    scratch.out.index[LM_ADDR(slot)] = entries[i].index;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (written + lid_out < num_out) {
                out_values[written + lid_out]  = scratch.out.data[LM_ADDR(lid_out)];
                out_indices[written + lid_out] = (MGG_INDEX_TYPE) scratch.out.index[LM_ADDR(lid_out)];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        for (uint wip = lid_out; wip < MGG_MAX_CHUNKS; wip += MGG_THREADS) {
            restart_chunk_elements_consumed_and_path[block * path_stride + wip] =
                (uint) common.elements_consumed[wip];
        }
        if (lid == 0u) {
            const uint helper = block * path_stride + MGG_MAX_CHUNKS;
            common.elements_handled = common.sample_offsets[common.global_path - 1u];
            restart_chunk_elements_consumed_and_path[helper + MGG_GLOBAL_PATH_OFFSET] = (uint) common.global_path;
            restart_chunk_elements_consumed_and_path[helper + MGG_ELEMENTS_HANDLED_OFFSET] = (uint) common.elements_handled;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (common.completed != 0u) {
            if (common.current_max_column == common.max_column) {
                break;
            }
            if (lid == 0u) {
                common.global_path       = (MGG_INDEX_TYPE) ~0;
                common.current_min_column = common.current_max_column + 1u;
                common.current_max_column = common.max_column;
            }
            sampling_required = 1u;
        }

        common.restart = MGG_RESTART_ITERATION_UNKNOWN;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        shared_rows_handled[block + restart_offset] = 1u;
    }
}

#endif
