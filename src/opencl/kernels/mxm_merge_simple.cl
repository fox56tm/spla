#ifndef SPLA_MXM_MERGE_SIMPLE_CL
#define SPLA_MXM_MERGE_SIMPLE_CL

#ifndef MS_THREADS
#define MS_THREADS 256u
#endif
#ifndef MS_ELEMENTS_PER_THREAD
#define MS_ELEMENTS_PER_THREAD 8u
#endif
#ifndef MS_KEY_BITS
#define MS_KEY_BITS 32u
#endif
#ifndef MS_COL_BITS
#define MS_COL_BITS 24u
#endif
#ifndef MS_VALUE_TYPE
#define MS_VALUE_TYPE int
#endif
#ifndef MS_INDEX_TYPE
#define MS_INDEX_TYPE uint
#endif
#ifndef MS_ADDITIVE_IDENTITY
#define MS_ADDITIVE_IDENTITY 0
#endif
#ifndef WARP_SIZE
#define WARP_SIZE 32u
#endif
#ifndef LM_NUM_MEM_BANKS
#define LM_NUM_MEM_BANKS 32u
#endif

#define WD_THREADS MS_THREADS
#define WD_ELEMENTS_PER_THREAD_IN 2u
#define WD_MAX_ELEMENTS_PER_THREAD_OUT MS_ELEMENTS_PER_THREAD
#define WD_SCAN_SUM_SIZE (MS_THREADS * 2u)
#define WD_SCAN_MAX_SIZE (MS_THREADS * MS_ELEMENTS_PER_THREAD)
#define WD_BLOCKIN 1u
#define WD_BLOCKOUT 0u

#define SAC_THREADS MS_THREADS
#define SAC_ELEMENTS_PER_THREAD MS_ELEMENTS_PER_THREAD
#define SAC_KEY_BITS MS_KEY_BITS
#define SAC_COL_BITS MS_COL_BITS
#define SAC_VALUE_TYPE MS_VALUE_TYPE
#define SAC_ADDITIVE_IDENTITY MS_ADDITIVE_IDENTITY
#define SAC_ADD_VALUES(a, b) MS_ADD(a, b)
#define SAC_SAME_ELEMENT(a, b) ((a) == (b))
#define SAC_SAME_ROW(a, b) (((a) >> SAC_COL_BITS) == ((b) >> SAC_COL_BITS))

#define CHUNK_VALUE_TYPE MS_VALUE_TYPE
#define CHUNK_INDEX_BITS 32u

#include "common_func.cl"
#include "chunk.cl"
#include "work_distribution.cl"
#include "sort_and_combine_device.cl"

typedef struct {
    uint        run_flag;
    uint        chunk_pointer_position;
    uint        start_shared_row;
    uint        num_shared_row;
    MS_INDEX_TYPE min_column_id[LM_SIZE(MS_THREADS)];
    ulong         chunk_offset[LM_SIZE(MS_THREADS * 2u)];
    uint          value_offset[LM_SIZE(MS_THREADS * 2u)];
    uint          index_offset[LM_SIZE(MS_THREADS * 2u)];
    uint          segment;
} MxMMergeSimpleCommon;

typedef struct {
    int counts[LM_SIZE(MS_THREADS * 2u)];
} MxMMergeSimpleLoad;

typedef struct {
    int work_sum[MS_THREADS * 2u + 1u];
    int scan_sum[LM_SIZE(WD_SCAN_SUM_SIZE)];
    int work_offsets[LM_SIZE(MS_THREADS * MS_ELEMENTS_PER_THREAD)];
    int scan_max[LM_SIZE(WD_SCAN_MAX_SIZE)];
} MxMMergeSimpleWork;

typedef struct {
    MS_VALUE_TYPE data[LM_SIZE(MS_THREADS)];
    MS_INDEX_TYPE index[LM_SIZE(MS_THREADS)];
    uint          row[LM_SIZE(MS_THREADS)];
    uint          row_offset[LM_SIZE(MS_THREADS)];
    uint          row_counts[LM_SIZE(MS_THREADS)];
    uint          chunk_offsets[LM_SIZE(MS_THREADS)];
} MxMMergeSimpleOut;

typedef union {
    MxMMergeSimpleLoad load;
    MxMMergeSimpleWork work;
    SacScratch         sac;
    MxMMergeSimpleOut  out;
} MxMMergeSimpleScratch;

__kernel void spla_mxm_merge_simple_kernel(__global const uint*  block_offsets,
                                           __global const uint*  shared_rows,
                                           __global const ulong* output_row_list_heads,
                                           __global uint*        output_row_count,
                                           __global uchar*       chunks,
                                           __global uint*        chunk_alloc,
                                           const uint            chunk_size,
                                           __global ulong*       chunks_pointers,
                                           __global uint*        chunk_pointer_alloc,
                                           const uint            chunk_pointer_capacity,
                                           __global uint*        run_flag,
                                           __global uint*        shared_rows_handled,
                                           const uint            restart_offset,
                                           __global uint*        chunk_pointer_pos,
                                           const uint            sort_bits,
                                           const uint            segment
                                           CHUNK_MULTI_SEGMENT_PARAMS) {
    const uint lid   = (uint) get_local_id(0);
    const uint block = (uint) get_group_id(0);

    __local MxMMergeSimpleCommon common;
    __local MxMMergeSimpleScratch scratch;

    if (lid == 0u) {
        const uint begin          = block_offsets[block];
        const uint handled        = shared_rows_handled[block + restart_offset];
        common.start_shared_row   = begin + handled;
        common.num_shared_row     = block_offsets[block + 1u] - common.start_shared_row;
        common.run_flag           = *run_flag;
        common.segment            = segment;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.num_shared_row == 0u) {
        return;
    }

    for (uint i = 0u; i < 2u; ++i) {
        scratch.load.counts[LM_ADDR(lid * 2u + i)] = 0;
    }

    if (lid < common.num_shared_row) {
        const uint  row    = shared_rows[common.start_shared_row + lid];
        const ulong head   = output_row_list_heads[row];
        const int   first  = spla_chunk_row_pointer_is_first(head);
        const uint  seg0   = spla_chunk_row_pointer_segment(head);
        const uint  off0   = spla_chunk_row_pointer_offset(head);
#if CHUNK_MULTI_SEGMENT
        __global uchar* first_seg = spla_chunk_select_segment(seg0, chunks CHUNK_MULTI_SEGMENT_ARGS);
#else
        __global uchar* first_seg = chunks;
#endif
        __global uchar* first_header = first_seg + off0;
        const ulong next = first ? spla_chunk_read_next_front(first_header)
                                 : spla_chunk_read_next_back(first_header);
        const int   second_first = spla_chunk_row_pointer_is_first(next);
        const uint  seg1         = spla_chunk_row_pointer_segment(next);
        const uint  off1         = spla_chunk_row_pointer_offset(next);
#if CHUNK_MULTI_SEGMENT
        __global uchar* second_seg = spla_chunk_select_segment(seg1, chunks CHUNK_MULTI_SEGMENT_ARGS);
#else
        __global uchar* second_seg = chunks;
#endif
        __global uchar* second_header = second_seg + off1;

        uint access[2] = {0u, 1u};
        if (spla_chunk_sort_key(second_header) < spla_chunk_sort_key(first_header)) {
            access[0] = 1u;
            access[1] = 0u;
        }

        const uint first_num  = spla_chunk_num_entries(first_header);
        const uint second_num = spla_chunk_num_entries(second_header);
        int    count[2]       = {0, 0};
        uint   value_offset[2];
        uint   index_offset[2];
        MS_INDEX_TYPE min_column_id = (MS_INDEX_TYPE) ~0;

        if (first) {
            count[access[0]]     = (int) spla_chunk_first_count_cleared(first_header);
            value_offset[access[0]] = 0u;
            index_offset[access[0]] = first_num * (uint) sizeof(MS_VALUE_TYPE);
            if (count[access[0]] > 0) {
                min_column_id = spla_chunk_const_indices(first_header, first_num)[0];
            }
            spla_chunk_set_first_consumed(first_header);
        } else {
            count[access[0]]     = (int) spla_chunk_last_count_cleared(first_header);
            const uint base      = first_num - (uint) count[access[0]];
            value_offset[access[0]] = base * (uint) sizeof(MS_VALUE_TYPE);
            index_offset[access[0]] = (uint) count[access[0]] * (uint) sizeof(MS_VALUE_TYPE) +
                                      base * (uint) sizeof(MS_INDEX_TYPE);
            if (count[access[0]] > 0) {
                min_column_id = spla_chunk_const_indices(first_header, first_num)[base];
            }
            spla_chunk_set_last_consumed(first_header);
        }

        if (second_first) {
            count[access[1]]     = (int) spla_chunk_first_count_cleared(second_header);
            value_offset[access[1]] = 0u;
            index_offset[access[1]] = second_num * (uint) sizeof(MS_VALUE_TYPE);
            if (count[access[1]] > 0) {
                const MS_INDEX_TYPE other = spla_chunk_const_indices(second_header, second_num)[0];
                min_column_id = min(min_column_id, other);
            }
            spla_chunk_set_first_consumed(second_header);
        } else {
            count[access[1]]     = (int) spla_chunk_last_count_cleared(second_header);
            const uint base      = second_num - (uint) count[access[1]];
            value_offset[access[1]] = base * (uint) sizeof(MS_VALUE_TYPE);
            index_offset[access[1]] = (uint) count[access[1]] * (uint) sizeof(MS_VALUE_TYPE) +
                                      base * (uint) sizeof(MS_INDEX_TYPE);
            if (count[access[1]] > 0) {
                const MS_INDEX_TYPE other = spla_chunk_const_indices(second_header, second_num)[base];
                min_column_id = min(min_column_id, other);
            }
            spla_chunk_set_last_consumed(second_header);
        }

        if (count[0] == 0 && count[1] == 0) {
            min_column_id = (MS_INDEX_TYPE) 0;
        }

        for (uint i = 0u; i < 2u; ++i) {
            scratch.load.counts[LM_ADDR(lid * 2u + i)] = count[i];
        }
        for (uint i = 0u; i < 2u; ++i) {
            const uint slot = lid * 2u + access[i];
            common.chunk_offset[LM_ADDR(slot)] = i == 0u ? spla_chunk_pack_pointer(seg0, off0)
                                                         : spla_chunk_pack_pointer(seg1, off1);
            common.value_offset[LM_ADDR(slot)] = value_offset[access[i]];
            common.index_offset[LM_ADDR(slot)] = index_offset[access[i]];
        }
        common.min_column_id[LM_ADDR(lid)] = min_column_id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int thread_counts[2];
    thread_counts[0] = scratch.load.counts[LM_ADDR(lid * 2u)];
    thread_counts[1] = scratch.load.counts[LM_ADDR(lid * 2u + 1u)];
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong source_offset[MS_ELEMENTS_PER_THREAD];
    uint  source_value_offset[MS_ELEMENTS_PER_THREAD];
    uint  source_index_offset[MS_ELEMENTS_PER_THREAD];
    uint  source_row[MS_ELEMENTS_PER_THREAD];

    wd_initialize(scratch.work.work_sum, scratch.work.scan_sum, thread_counts, lid);
    int work_element[MS_ELEMENTS_PER_THREAD];
    int within_element[MS_ELEMENTS_PER_THREAD];
    const int assigned = wd_assign_striped(scratch.work.work_sum,
                                           scratch.work.work_offsets,
                                           scratch.work.scan_max,
                                           work_element,
                                           within_element,
                                           (int) (MS_THREADS * MS_ELEMENTS_PER_THREAD),
                                           lid);
    (void) assigned;

    for (uint i = 0u; i < MS_ELEMENTS_PER_THREAD; ++i) {
        if (work_element[i] >= 0) {
            const uint slot = (uint) work_element[i];
            source_offset[i]       = common.chunk_offset[LM_ADDR(slot)];
            source_value_offset[i] = common.value_offset[LM_ADDR(slot)];
            source_index_offset[i] = common.index_offset[LM_ADDR(slot)];
            source_row[i]          = slot / 2u;
        } else {
            source_offset[i]       = 0ul;
            source_value_offset[i] = 0u;
            source_index_offset[i] = 0u;
            source_row[i]          = 0u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SacKey keys[MS_ELEMENTS_PER_THREAD];
    MS_VALUE_TYPE values[MS_ELEMENTS_PER_THREAD];
    const SacKey column_mask = ((SacKey) 1 << MS_COL_BITS) - (SacKey) 1;

    for (uint i = 0u; i < MS_ELEMENTS_PER_THREAD; ++i) {
        if (work_element[i] >= 0) {
#if CHUNK_MULTI_SEGMENT
            __global uchar* src_seg = spla_chunk_select_segment(
                    spla_chunk_pointer_segment(source_offset[i]), chunks CHUNK_MULTI_SEGMENT_ARGS);
            __global uchar* header = src_seg + spla_chunk_pointer_offset(source_offset[i]);
#else
            __global uchar* header = chunks + spla_chunk_pointer_offset(source_offset[i]);
#endif
            __global MS_VALUE_TYPE* value_ptr =
                    (__global MS_VALUE_TYPE*) (header + CHUNK_MEMBER_OFFSET + source_value_offset[i]);
            __global const MS_INDEX_TYPE* index_ptr =
                    (__global const MS_INDEX_TYPE*) ((__global uchar*) value_ptr + source_index_offset[i]);
            const MS_INDEX_TYPE column = index_ptr[within_element[i]];
            values[i] = value_ptr[within_element[i]];
            const MS_INDEX_TYPE reduced = column - common.min_column_id[LM_ADDR(source_row[i])];
            keys[i] = ((SacKey) source_row[i] << MS_COL_BITS) | ((SacKey) reduced & column_mask);
        } else {
            values[i] = (MS_VALUE_TYPE) (MS_ADDITIVE_IDENTITY);
            keys[i]   = (SacKey) ~0;
        }
    }

    SacEntry entries[MS_ELEMENTS_PER_THREAD];
    const uint num_out = spla_sac_sort_and_combine_entries((__local SacScratch*) &scratch.sac,
                                                           keys,
                                                           values,
                                                           entries,
                                                           sort_bits,
                                                           lid);

    for (uint i = 0u; i < MS_ELEMENTS_PER_THREAD; ++i) {
        if ((entries[i].state & 0x10000u) != 0u) {
            const uint row = (uint) (entries[i].index >> MS_COL_BITS);
            scratch.out.row_counts[LM_ADDR(row)] = entries[i].state >> 17;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < common.num_shared_row) {
        uint       chunk_offset  = CHUNK_INVALID_OFFSET;
        int        ignored       = 0;
        const uint row_count     = scratch.out.row_counts[LM_ADDR(lid)];
        if (!spla_chunk_alloc(row_count, chunk_alloc, chunk_size, &chunk_offset, &ignored, 0)) {
            atomic_or(run_flag, CHUNK_FAIL_POOL);
            common.run_flag = 1u;
        } else {
            scratch.out.chunk_offsets[LM_ADDR(lid)] = chunk_offset;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (common.run_flag != 0u) {
        return;
    }

    if (lid == 0u) {
        const uint position = atomic_add(chunk_pointer_alloc, common.num_shared_row);
        common.chunk_pointer_position = position;
        if (position + common.num_shared_row > chunk_pointer_capacity) {
            atomic_or(run_flag, CHUNK_FAIL_POINTERS);
            common.run_flag = 1u;
            if (position <= chunk_pointer_capacity) {
                *chunk_pointer_pos = position;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (common.run_flag != 0u) {
        return;
    }

    if (lid < common.num_shared_row) {
        const uint          row         = shared_rows[common.start_shared_row + lid];
        const uint          row_count   = scratch.out.row_counts[LM_ADDR(lid)];
        const uint          chunk_offset = scratch.out.chunk_offsets[LM_ADDR(lid)];
        __global uchar*     header      = spla_chunk_place(chunks, chunk_offset, row_count, (ChunkIndex) row, 0u, 0u, 0u);
        chunks_pointers[common.chunk_pointer_position + lid] =
                spla_chunk_pack_pointer(common.segment, (uint) (header - chunks));
        output_row_count[row] = row_count;
    }

    for (uint written = 0u; written < num_out; written += MS_THREADS) {
        for (uint i = 0u; i < MS_ELEMENTS_PER_THREAD; ++i) {
            const uint state    = entries[i].state;
            const uint memoffset = spla_sac_memoffset(state);
            if ((state & 1u) != 0u && memoffset >= written && memoffset < written + MS_THREADS) {
                const uint dst = memoffset - written;
                const uint row = (uint) (entries[i].index >> MS_COL_BITS);
                scratch.out.data[LM_ADDR(dst)]  = entries[i].value;
                scratch.out.index[LM_ADDR(dst)] = (MS_INDEX_TYPE) (entries[i].index & column_mask) +
                                                  common.min_column_id[LM_ADDR(row)];
                scratch.out.row[LM_ADDR(dst)]        = row;
                scratch.out.row_offset[LM_ADDR(dst)] = (state >> 17) - 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (written + lid < num_out) {
            const uint row      = scratch.out.row[LM_ADDR(lid)];
            const uint offset   = scratch.out.row_offset[LM_ADDR(lid)];
            const uint chunk_offset = scratch.out.chunk_offsets[LM_ADDR(row)];
            if (chunk_offset != CHUNK_INVALID_OFFSET) {
                __global uchar* header = spla_chunk_header(chunks, chunk_offset);
                const uint count = scratch.out.row_counts[LM_ADDR(row)];
                __global MS_VALUE_TYPE* values_out = spla_chunk_values(header, count);
                __global MS_INDEX_TYPE* indices_out = spla_chunk_indices(header, count);
                values_out[offset]  = scratch.out.data[LM_ADDR(lid)];
                indices_out[offset] = scratch.out.index[LM_ADDR(lid)];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        shared_rows_handled[block + restart_offset] += common.num_shared_row;
    }
}

#endif
