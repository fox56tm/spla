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

#ifndef SPLA_CHUNK_CL
#define SPLA_CHUNK_CL

#include "common_def.cl"

#ifdef cl_khr_int64_base_atomics
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif

#ifndef CHUNK_VALUE_TYPE
#define CHUNK_VALUE_TYPE int
#endif
#ifndef CHUNK_DIRECT_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE CHUNK_VALUE_TYPE
#endif
#ifndef CHUNK_MULTIPLIER_TYPE
#define CHUNK_MULTIPLIER_TYPE CHUNK_VALUE_TYPE
#endif
#ifndef CHUNK_INDEX_BITS
#define CHUNK_INDEX_BITS 32
#endif
#ifndef CHUNK_MULTI_SEGMENT
#define CHUNK_MULTI_SEGMENT 0
#endif
#ifndef CHUNK_NUM_SEGMENTS
#define CHUNK_NUM_SEGMENTS 1
#endif

#if CHUNK_INDEX_BITS == 64
typedef ulong __attribute__((aligned(1))) ChunkIndex;
#define CHUNK_INDEX_BYTES 8u
#else
typedef uint __attribute__((aligned(1))) ChunkIndex;
#define CHUNK_INDEX_BYTES 4u
#endif

typedef uint ChunkSortType;

#define CHUNK_MEMBER_OFFSET 24u
#define CHUNK_HEADER_BYTES 32u
#define CHUNK_PREFIX_BYTES 16u
#define CHUNK_DIRECT_INDICES_OFFSET 32u
#define CHUNK_DIRECT_VALUES_OFFSET 40u
#define CHUNK_DIRECT_MULTIPLIER_OFFSET 48u
#define CHUNK_CONSUMED_FLAG 0x80000000u
#define CHUNK_STARTING_OFFSET_FLAG 0x40000000u
#define CHUNK_OFFSET_MASK 0x3FFFFFFFu
#define CHUNK_DIRECT_LAST_COUNT 0xFFFFFFFFu
#define CHUNK_INVALID_OFFSET 0xFFFFFFFFu
#define CHUNK_FAIL_POOL 0x1u
#define CHUNK_FAIL_POINTERS 0x2u
#define CHUNK_FAIL_CHUNKS 0x4u

static inline uint spla_chunk_align16(const uint value) {
    return (value + 15u) & 0xFFFFFFF0u;
}

static inline uint spla_chunk_size(const uint count, const int next_pointers) {
    const uint prefix = next_pointers ? CHUNK_PREFIX_BYTES : 0u;
    const uint entry  = (uint)sizeof(CHUNK_VALUE_TYPE) + CHUNK_INDEX_BYTES;
    return spla_chunk_align16(prefix + count * entry + CHUNK_HEADER_BYTES);
}

static inline uint spla_direct_chunk_size(const int next_pointers) {
    const uint prefix = next_pointers ? CHUNK_PREFIX_BYTES : 0u;
    return spla_chunk_align16(prefix + CHUNK_HEADER_BYTES + 32u);
}

static inline __global uchar* spla_chunk_header(__global uchar* chunks, const uint offset) {
    return chunks + offset;
}

static inline __global const uchar* spla_chunk_const_header(__global const uchar* chunks, const uint offset) {
    return chunks + offset;
}

static inline __global ChunkIndex* spla_chunk_firstrow_field(__global uchar* header) {
    return (__global ChunkIndex*)header;
}

static inline __global const ChunkIndex* spla_chunk_const_firstrow_field(__global const uchar* header) {
    return (__global const ChunkIndex*)header;
}

static inline __global uint* spla_chunk_num_field(__global uchar* header) {
    return (__global uint*)(header + CHUNK_INDEX_BYTES);
}

static inline __global const uint* spla_chunk_const_num_field(__global const uchar* header) {
    return (__global const uint*)(header + CHUNK_INDEX_BYTES);
}

static inline __global uint* spla_chunk_last_count_field(__global uchar* header) {
    return (__global uint*)(header + CHUNK_INDEX_BYTES + 4u);
}

static inline __global const uint* spla_chunk_const_last_count_field(__global const uchar* header) {
    return (__global const uint*)(header + CHUNK_INDEX_BYTES + 4u);
}

static inline __global uint* spla_chunk_first_count_field(__global uchar* header) {
    return (__global uint*)(header + CHUNK_INDEX_BYTES + 8u);
}

static inline __global const uint* spla_chunk_const_first_count_field(__global const uchar* header) {
    return (__global const uint*)(header + CHUNK_INDEX_BYTES + 8u);
}

static inline __global ChunkSortType* spla_chunk_sort_key_field(__global uchar* header) {
    return (__global ChunkSortType*)(header + CHUNK_INDEX_BYTES + 12u);
}

static inline __global const ChunkSortType* spla_chunk_const_sort_key_field(__global const uchar* header) {
    return (__global const ChunkSortType*)(header + CHUNK_INDEX_BYTES + 12u);
}

static inline __global CHUNK_VALUE_TYPE* spla_chunk_values(__global uchar* header, const uint count) {
    (void)count;
    return (__global CHUNK_VALUE_TYPE*)(header + CHUNK_MEMBER_OFFSET);
}

static inline __global const CHUNK_VALUE_TYPE* spla_chunk_const_values(__global const uchar* header, const uint count) {
    (void)count;
    return (__global const CHUNK_VALUE_TYPE*)(header + CHUNK_MEMBER_OFFSET);
}

static inline __global ChunkIndex* spla_chunk_indices(__global uchar* header, const uint count) {
    return (__global ChunkIndex*)(header + CHUNK_MEMBER_OFFSET + count * (uint)sizeof(CHUNK_VALUE_TYPE));
}

static inline __global const ChunkIndex* spla_chunk_const_indices(__global const uchar* header, const uint count) {
    return (__global const ChunkIndex*)(header + CHUNK_MEMBER_OFFSET + count * (uint)sizeof(CHUNK_VALUE_TYPE));
}

static inline __global uchar* spla_chunk_place(__global uchar* chunks,
                                               const uint    offset,
                                               const uint    num,
                                               const ChunkIndex firstrow,
                                               const uint    first_row_count,
                                               const uint    last_row_count,
                                               const ChunkSortType sort_key) {
    __global uchar* header = spla_chunk_header(chunks, offset);
    *spla_chunk_firstrow_field(header)    = firstrow;
    *spla_chunk_num_field(header)         = num;
    *spla_chunk_last_count_field(header)  = last_row_count;
    *spla_chunk_first_count_field(header) = first_row_count;
    *spla_chunk_sort_key_field(header)    = sort_key;
    return header;
}

static inline ChunkIndex spla_chunk_firstrow(__global const uchar* header) {
    return *spla_chunk_const_firstrow_field(header);
}

static inline uint spla_chunk_num_entries(__global const uchar* header) {
    return *spla_chunk_const_num_field(header);
}

static inline uint spla_chunk_last_count(__global const uchar* header) {
    return *spla_chunk_const_last_count_field(header);
}

static inline uint spla_chunk_first_count(__global const uchar* header) {
    return *spla_chunk_const_first_count_field(header);
}

static inline ChunkSortType spla_chunk_sort_key(__global const uchar* header) {
    return *spla_chunk_const_sort_key_field(header);
}

static inline void spla_chunk_set_last_consumed(__global uchar* header) {
    *spla_chunk_last_count_field(header) |= CHUNK_CONSUMED_FLAG;
}

static inline void spla_chunk_set_first_consumed(__global uchar* header) {
    *spla_chunk_first_count_field(header) |= CHUNK_CONSUMED_FLAG;
}

static inline uint spla_chunk_startingoffset(__global const uchar* header) {
    const uint first_count = spla_chunk_first_count(header);
    return (first_count & CHUNK_STARTING_OFFSET_FLAG) != 0u ? first_count & CHUNK_OFFSET_MASK : 0u;
}

static inline int spla_chunk_last_consumed(__global const uchar* header) {
    return (spla_chunk_last_count(header) & CHUNK_CONSUMED_FLAG) != 0u;
}

static inline int spla_chunk_first_consumed(__global const uchar* header) {
    return (spla_chunk_first_count(header) & CHUNK_CONSUMED_FLAG) != 0u;
}

static inline uint spla_chunk_last_count_cleared(__global const uchar* header) {
    return spla_chunk_last_count(header) & ~CHUNK_CONSUMED_FLAG;
}

static inline uint spla_chunk_first_count_cleared(__global const uchar* header) {
    return spla_chunk_first_count(header) & ~(CHUNK_STARTING_OFFSET_FLAG | CHUNK_CONSUMED_FLAG);
}

static inline CHUNK_VALUE_TYPE spla_chunk_multiplier(__global const uchar* header) {
    (void)header;
    return (CHUNK_VALUE_TYPE)1;
}

static inline int spla_chunk_is_direct(__global const uchar* header) {
    return spla_chunk_last_count(header) == CHUNK_DIRECT_LAST_COUNT;
}

static inline void spla_chunk_write_next_front(__global uchar* header, const ulong next_offset) {
    *(__global ulong*)(header - CHUNK_PREFIX_BYTES) = next_offset;
}

static inline void spla_chunk_write_next_back(__global uchar* header, const ulong next_offset) {
    *(__global ulong*)(header - 8u) = next_offset;
}

static inline void spla_chunk_write_next_pointer(__global uchar* header, const ulong next_offset, const int front) {
    if (front != 0) {
        spla_chunk_write_next_front(header, next_offset);
    } else {
        spla_chunk_write_next_back(header, next_offset);
    }
}

static inline ulong spla_chunk_read_next_front(__global const uchar* header) {
    return *(__global const ulong*)(header - CHUNK_PREFIX_BYTES);
}

static inline ulong spla_chunk_read_next_back(__global const uchar* header) {
    return *(__global const ulong*)(header - 8u);
}

static inline int spla_chunk_shared_row_should_add_list(const ulong next, const int force_addlist, const int cas_succeeded) {
    if (next == 0ul) {
        if (force_addlist != 0) {
            return 1;
        }
        return cas_succeeded == 0 ? 1 : 0;
    }
    return (next & 1ul) != 0 ? 1 : 0;
}

static inline ulong spla_chunk_pack_row_pointer(const uint segment, const uint offset, const int first_row) {
#if CHUNK_MULTI_SEGMENT
    return (((ulong) segment) << 32) | (ulong) offset | (first_row != 0 ? 2ul : 0ul);
#else
    (void) segment;
    return (ulong) offset | (first_row != 0 ? 2ul : 0ul);
#endif
}

static inline uint spla_chunk_row_pointer_segment(const ulong ptr) {
#if CHUNK_MULTI_SEGMENT
    return (uint) (ptr >> 32);
#else
    (void) ptr;
    return 0u;
#endif
}

static inline uint spla_chunk_row_pointer_offset(const ulong ptr) {
    return (uint) (ptr & ~3ul);
}

static inline int spla_chunk_row_pointer_is_first(const ulong ptr) {
    return (ptr & 2ul) != 0ul ? 1 : 0;
}

#ifdef cl_khr_int64_base_atomics
static inline void spla_chunk_add_potentially_shared_row(const uint row,
                                                         __global uchar* chunks,
                                                         const ulong chunk_offset,
                                                         const int first_row,
                                                         __global ulong* output_row_list_heads,
                                                         __global uint* shared_rows_tracker,
                                                         __global uint* shared_rows_alloc,
                                                         const int force_addlist
#if CHUNK_MULTI_SEGMENT
                                                         ,
                                                         const uint segment
#endif
) {
#if CHUNK_MULTI_SEGMENT
    const ulong encoded = spla_chunk_pack_row_pointer(segment, (uint) chunk_offset, first_row);
#else
    const ulong encoded = spla_chunk_pack_row_pointer(0u, (uint) chunk_offset, first_row);
#endif
    volatile __global ulong* head = (volatile __global ulong*) (output_row_list_heads + row);

    mem_fence(CLK_GLOBAL_MEM_FENCE);
    const ulong next = atom_xchg(head, encoded);

    int cas_succeeded = 1;
    if (next == 0ul && force_addlist == 0) {
        cas_succeeded = atom_cmpxchg(head, encoded, encoded | 1ul) == encoded ? 1 : 0;
    }

    const int addlist = spla_chunk_shared_row_should_add_list(next, force_addlist, cas_succeeded);
    spla_chunk_write_next_pointer(spla_chunk_header(chunks, (uint) chunk_offset), next & ~1ul, first_row);

    if (addlist != 0) {
        const uint position = atomic_add(shared_rows_alloc, 1u);
        shared_rows_tracker[position] = row;
    }
}
#endif

static inline __global ulong* spla_direct_indices_offset_field(__global uchar* header) {
    return (__global ulong*)(header + CHUNK_DIRECT_INDICES_OFFSET);
}

static inline __global const ulong* spla_direct_const_indices_offset_field(__global const uchar* header) {
    return (__global const ulong*)(header + CHUNK_DIRECT_INDICES_OFFSET);
}

static inline __global ulong* spla_direct_values_offset_field(__global uchar* header) {
    return (__global ulong*)(header + CHUNK_DIRECT_VALUES_OFFSET);
}

static inline __global const ulong* spla_direct_const_values_offset_field(__global const uchar* header) {
    return (__global const ulong*)(header + CHUNK_DIRECT_VALUES_OFFSET);
}

static inline __global CHUNK_MULTIPLIER_TYPE* spla_direct_multiplier_field(__global uchar* header) {
    return (__global CHUNK_MULTIPLIER_TYPE*)(header + CHUNK_DIRECT_MULTIPLIER_OFFSET);
}

static inline __global const CHUNK_MULTIPLIER_TYPE* spla_direct_const_multiplier_field(__global const uchar* header) {
    return (__global const CHUNK_MULTIPLIER_TYPE*)(header + CHUNK_DIRECT_MULTIPLIER_OFFSET);
}

static inline __global uchar* spla_direct_chunk_place(__global uchar* chunks,
                                                      const uint    offset,
                                                      const uint    num,
                                                      const ChunkIndex firstrow,
                                                      const ulong    indices_offset,
                                                      const ulong    values_offset,
                                                       const CHUNK_MULTIPLIER_TYPE multiplier,
                                                       const ChunkSortType       sort_key) {
    __global uchar* header = spla_chunk_place(chunks,
                                              offset,
                                              num,
                                              firstrow,
                                              num,
                                              CHUNK_DIRECT_LAST_COUNT,
                                              sort_key);
    *spla_direct_indices_offset_field(header)  = indices_offset;
    *spla_direct_values_offset_field(header)   = values_offset;
    *spla_direct_multiplier_field(header)      = multiplier;
    return header;
}

static inline ulong spla_direct_indices_offset(__global const uchar* header) {
    return *spla_direct_const_indices_offset_field(header);
}

static inline ulong spla_direct_values_offset(__global const uchar* header) {
    return *spla_direct_const_values_offset_field(header);
}

static inline CHUNK_MULTIPLIER_TYPE spla_direct_multiplier(__global const uchar* header) {
    return *spla_direct_const_multiplier_field(header);
}

static inline __global ChunkIndex* spla_direct_indices(__global uchar* header,
                                                       __global ChunkIndex* indices_base) {
    return (__global ChunkIndex*)((__global uchar*)indices_base + spla_direct_indices_offset(header));
}

static inline __global const ChunkIndex* spla_direct_const_indices(__global const uchar* header,
                                                                   __global const ChunkIndex* indices_base) {
    return (__global const ChunkIndex*)((__global const uchar*)indices_base + spla_direct_indices_offset(header));
}

static inline __global CHUNK_DIRECT_VALUE_TYPE* spla_direct_values(__global uchar* header,
                                                                    __global CHUNK_DIRECT_VALUE_TYPE* values_base) {
    return (__global CHUNK_DIRECT_VALUE_TYPE*)((__global uchar*)values_base + spla_direct_values_offset(header));
}

static inline __global const CHUNK_DIRECT_VALUE_TYPE* spla_direct_const_values(__global const uchar* header,
                                                                               __global const CHUNK_DIRECT_VALUE_TYPE* values_base) {
    return (__global const CHUNK_DIRECT_VALUE_TYPE*)((__global const uchar*)values_base + spla_direct_values_offset(header));
}

static inline bool spla_chunk_alloc(const uint          count,
                                    __global uint*      chunk_alloc,
                                    const uint          pool_bytes,
                                    __private uint*     chunk_offset,
                                    __private int*      worstcase_rem,
                                    const int           next_pointers) {
    const uint size      = spla_chunk_size(count, next_pointers);
    const uint prefix    = next_pointers ? CHUNK_PREFIX_BYTES : 0u;
    const uint base      = atomic_add(chunk_alloc, size);
    *chunk_offset        = base + prefix;
    if (worstcase_rem != 0) {
        *worstcase_rem -= (int)size;
    }
    return *chunk_offset + size <= pool_bytes;
}

static inline ulong spla_chunk_pack_pointer(const uint segment, const uint offset) {
    return (((ulong) segment) << 32) | (ulong) offset;
}

static inline uint spla_chunk_pointer_segment(const ulong ptr) {
    return (uint) (ptr >> 32);
}

static inline uint spla_chunk_pointer_offset(const ulong ptr) {
    return (uint) ptr;
}

static inline uint spla_chunk_complete_alloc(const uint       count,
                                             __global uint*   chunk_alloc,
                                             __global uint*   chunk_pointer_alloc,
                                             __global ulong*  chunk_pointers,
                                             const uint       chunk_pointer_capacity,
                                             __global uint*   chunk_pointer_pos,
                                             const uint       pool_bytes,
                                             __private int*   worstcase_rem,
                                             __global uint*   status,
                                             const int        next_pointers,
                                             const uint       segment) {
    uint offset = CHUNK_INVALID_OFFSET;
    if (!spla_chunk_alloc(count, chunk_alloc, pool_bytes, &offset, worstcase_rem, next_pointers)) {
        atomic_or(status, CHUNK_FAIL_POOL);
        return CHUNK_INVALID_OFFSET;
    }

    const uint position = atomic_add(chunk_pointer_alloc, 1u);
    if (position >= chunk_pointer_capacity) {
        atomic_or(status, CHUNK_FAIL_POINTERS);
        if (position == chunk_pointer_capacity) {
            *chunk_pointer_pos = position;
        }
        return CHUNK_INVALID_OFFSET;
    }

    chunk_pointers[position] = spla_chunk_pack_pointer(segment, offset);
    return offset;
}

static inline bool spla_direct_chunk_alloc(__global uint*  chunk_alloc,
                                           const uint      pool_bytes,
                                           __private uint* chunk_offset,
                                           const int       next_pointers) {
    const uint size   = spla_direct_chunk_size(next_pointers);
    const uint prefix = next_pointers ? CHUNK_PREFIX_BYTES : 0u;
    const uint base   = atomic_add(chunk_alloc, size);
    *chunk_offset     = base + prefix;
    return *chunk_offset + size <= pool_bytes;
}

#if CHUNK_MULTI_SEGMENT
#if CHUNK_NUM_SEGMENTS > 32
#define CHUNK_MULTI_SEGMENT_PARAMS_64 \
    , __global uchar* chunks_32, __global uchar* chunks_33, __global uchar* chunks_34, __global uchar* chunks_35, \
      __global uchar* chunks_36, __global uchar* chunks_37, __global uchar* chunks_38, __global uchar* chunks_39, \
      __global uchar* chunks_40, __global uchar* chunks_41, __global uchar* chunks_42, __global uchar* chunks_43, \
      __global uchar* chunks_44, __global uchar* chunks_45, __global uchar* chunks_46, __global uchar* chunks_47, \
      __global uchar* chunks_48, __global uchar* chunks_49, __global uchar* chunks_50, __global uchar* chunks_51, \
      __global uchar* chunks_52, __global uchar* chunks_53, __global uchar* chunks_54, __global uchar* chunks_55, \
      __global uchar* chunks_56, __global uchar* chunks_57, __global uchar* chunks_58, __global uchar* chunks_59, \
      __global uchar* chunks_60, __global uchar* chunks_61, __global uchar* chunks_62, __global uchar* chunks_63
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_64 \
    , __global const uchar* chunks_32, __global const uchar* chunks_33, __global const uchar* chunks_34, __global const uchar* chunks_35, \
      __global const uchar* chunks_36, __global const uchar* chunks_37, __global const uchar* chunks_38, __global const uchar* chunks_39, \
      __global const uchar* chunks_40, __global const uchar* chunks_41, __global const uchar* chunks_42, __global const uchar* chunks_43, \
      __global const uchar* chunks_44, __global const uchar* chunks_45, __global const uchar* chunks_46, __global const uchar* chunks_47, \
      __global const uchar* chunks_48, __global const uchar* chunks_49, __global const uchar* chunks_50, __global const uchar* chunks_51, \
      __global const uchar* chunks_52, __global const uchar* chunks_53, __global const uchar* chunks_54, __global const uchar* chunks_55, \
      __global const uchar* chunks_56, __global const uchar* chunks_57, __global const uchar* chunks_58, __global const uchar* chunks_59, \
      __global const uchar* chunks_60, __global const uchar* chunks_61, __global const uchar* chunks_62, __global const uchar* chunks_63
#define CHUNK_MULTI_SEGMENT_ARGS_64 \
    , chunks_32, chunks_33, chunks_34, chunks_35, chunks_36, chunks_37, chunks_38, chunks_39, \
      chunks_40, chunks_41, chunks_42, chunks_43, chunks_44, chunks_45, chunks_46, chunks_47, \
      chunks_48, chunks_49, chunks_50, chunks_51, chunks_52, chunks_53, chunks_54, chunks_55, \
      chunks_56, chunks_57, chunks_58, chunks_59, chunks_60, chunks_61, chunks_62, chunks_63
#else
#define CHUNK_MULTI_SEGMENT_PARAMS_64
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_64
#define CHUNK_MULTI_SEGMENT_ARGS_64
#endif

#if CHUNK_NUM_SEGMENTS > 16
#define CHUNK_MULTI_SEGMENT_PARAMS_32 \
    , __global uchar* chunks_16, __global uchar* chunks_17, __global uchar* chunks_18, __global uchar* chunks_19, \
      __global uchar* chunks_20, __global uchar* chunks_21, __global uchar* chunks_22, __global uchar* chunks_23, \
      __global uchar* chunks_24, __global uchar* chunks_25, __global uchar* chunks_26, __global uchar* chunks_27, \
      __global uchar* chunks_28, __global uchar* chunks_29, __global uchar* chunks_30, __global uchar* chunks_31
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_32 \
    , __global const uchar* chunks_16, __global const uchar* chunks_17, __global const uchar* chunks_18, __global const uchar* chunks_19, \
      __global const uchar* chunks_20, __global const uchar* chunks_21, __global const uchar* chunks_22, __global const uchar* chunks_23, \
      __global const uchar* chunks_24, __global const uchar* chunks_25, __global const uchar* chunks_26, __global const uchar* chunks_27, \
      __global const uchar* chunks_28, __global const uchar* chunks_29, __global const uchar* chunks_30, __global const uchar* chunks_31
#define CHUNK_MULTI_SEGMENT_ARGS_32 \
    , chunks_16, chunks_17, chunks_18, chunks_19, chunks_20, chunks_21, chunks_22, chunks_23, \
      chunks_24, chunks_25, chunks_26, chunks_27, chunks_28, chunks_29, chunks_30, chunks_31
#else
#define CHUNK_MULTI_SEGMENT_PARAMS_32
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_32
#define CHUNK_MULTI_SEGMENT_ARGS_32
#endif

#if CHUNK_NUM_SEGMENTS > 8
#define CHUNK_MULTI_SEGMENT_PARAMS_16 \
    , __global uchar* chunks_8, __global uchar* chunks_9, __global uchar* chunks_10, __global uchar* chunks_11, \
      __global uchar* chunks_12, __global uchar* chunks_13, __global uchar* chunks_14, __global uchar* chunks_15
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_16 \
    , __global const uchar* chunks_8, __global const uchar* chunks_9, __global const uchar* chunks_10, __global const uchar* chunks_11, \
      __global const uchar* chunks_12, __global const uchar* chunks_13, __global const uchar* chunks_14, __global const uchar* chunks_15
#define CHUNK_MULTI_SEGMENT_ARGS_16 \
    , chunks_8, chunks_9, chunks_10, chunks_11, chunks_12, chunks_13, chunks_14, chunks_15
#else
#define CHUNK_MULTI_SEGMENT_PARAMS_16
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS_16
#define CHUNK_MULTI_SEGMENT_ARGS_16
#endif

#define CHUNK_MULTI_SEGMENT_PARAMS \
    , __global uchar* chunks_0, __global uchar* chunks_1, __global uchar* chunks_2, __global uchar* chunks_3, \
      __global uchar* chunks_4, __global uchar* chunks_5, __global uchar* chunks_6, __global uchar* chunks_7 \
      CHUNK_MULTI_SEGMENT_PARAMS_16 CHUNK_MULTI_SEGMENT_PARAMS_32 CHUNK_MULTI_SEGMENT_PARAMS_64
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS \
    , __global const uchar* chunks_0, __global const uchar* chunks_1, __global const uchar* chunks_2, __global const uchar* chunks_3, \
      __global const uchar* chunks_4, __global const uchar* chunks_5, __global const uchar* chunks_6, __global const uchar* chunks_7 \
      CHUNK_MULTI_SEGMENT_CONST_PARAMS_16 CHUNK_MULTI_SEGMENT_CONST_PARAMS_32 CHUNK_MULTI_SEGMENT_CONST_PARAMS_64
#define CHUNK_MULTI_SEGMENT_ARGS \
    , chunks_0, chunks_1, chunks_2, chunks_3, chunks_4, chunks_5, chunks_6, chunks_7 \
      CHUNK_MULTI_SEGMENT_ARGS_16 CHUNK_MULTI_SEGMENT_ARGS_32 CHUNK_MULTI_SEGMENT_ARGS_64

static inline __global uchar* spla_chunk_select_segment(const uint segment, __global uchar* fallback CHUNK_MULTI_SEGMENT_PARAMS) {
    switch (segment) {
        case 0u: return chunks_0;
        case 1u: return chunks_1;
        case 2u: return chunks_2;
        case 3u: return chunks_3;
        case 4u: return chunks_4;
        case 5u: return chunks_5;
        case 6u: return chunks_6;
        case 7u: return chunks_7;
#if CHUNK_NUM_SEGMENTS > 8
        case 8u: return chunks_8;
        case 9u: return chunks_9;
        case 10u: return chunks_10;
        case 11u: return chunks_11;
        case 12u: return chunks_12;
        case 13u: return chunks_13;
        case 14u: return chunks_14;
        case 15u: return chunks_15;
#endif
#if CHUNK_NUM_SEGMENTS > 16
        case 16u: return chunks_16;
        case 17u: return chunks_17;
        case 18u: return chunks_18;
        case 19u: return chunks_19;
        case 20u: return chunks_20;
        case 21u: return chunks_21;
        case 22u: return chunks_22;
        case 23u: return chunks_23;
        case 24u: return chunks_24;
        case 25u: return chunks_25;
        case 26u: return chunks_26;
        case 27u: return chunks_27;
        case 28u: return chunks_28;
        case 29u: return chunks_29;
        case 30u: return chunks_30;
        case 31u: return chunks_31;
#endif
#if CHUNK_NUM_SEGMENTS > 32
        case 32u: return chunks_32;
        case 33u: return chunks_33;
        case 34u: return chunks_34;
        case 35u: return chunks_35;
        case 36u: return chunks_36;
        case 37u: return chunks_37;
        case 38u: return chunks_38;
        case 39u: return chunks_39;
        case 40u: return chunks_40;
        case 41u: return chunks_41;
        case 42u: return chunks_42;
        case 43u: return chunks_43;
        case 44u: return chunks_44;
        case 45u: return chunks_45;
        case 46u: return chunks_46;
        case 47u: return chunks_47;
        case 48u: return chunks_48;
        case 49u: return chunks_49;
        case 50u: return chunks_50;
        case 51u: return chunks_51;
        case 52u: return chunks_52;
        case 53u: return chunks_53;
        case 54u: return chunks_54;
        case 55u: return chunks_55;
        case 56u: return chunks_56;
        case 57u: return chunks_57;
        case 58u: return chunks_58;
        case 59u: return chunks_59;
        case 60u: return chunks_60;
        case 61u: return chunks_61;
        case 62u: return chunks_62;
        case 63u: return chunks_63;
#endif
        default: return fallback;
    }
}

static inline __global const uchar* spla_chunk_select_const_segment(const uint segment, __global const uchar* fallback CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
    switch (segment) {
        case 0u: return chunks_0;
        case 1u: return chunks_1;
        case 2u: return chunks_2;
        case 3u: return chunks_3;
        case 4u: return chunks_4;
        case 5u: return chunks_5;
        case 6u: return chunks_6;
        case 7u: return chunks_7;
#if CHUNK_NUM_SEGMENTS > 8
        case 8u: return chunks_8;
        case 9u: return chunks_9;
        case 10u: return chunks_10;
        case 11u: return chunks_11;
        case 12u: return chunks_12;
        case 13u: return chunks_13;
        case 14u: return chunks_14;
        case 15u: return chunks_15;
#endif
#if CHUNK_NUM_SEGMENTS > 16
        case 16u: return chunks_16;
        case 17u: return chunks_17;
        case 18u: return chunks_18;
        case 19u: return chunks_19;
        case 20u: return chunks_20;
        case 21u: return chunks_21;
        case 22u: return chunks_22;
        case 23u: return chunks_23;
        case 24u: return chunks_24;
        case 25u: return chunks_25;
        case 26u: return chunks_26;
        case 27u: return chunks_27;
        case 28u: return chunks_28;
        case 29u: return chunks_29;
        case 30u: return chunks_30;
        case 31u: return chunks_31;
#endif
#if CHUNK_NUM_SEGMENTS > 32
        case 32u: return chunks_32;
        case 33u: return chunks_33;
        case 34u: return chunks_34;
        case 35u: return chunks_35;
        case 36u: return chunks_36;
        case 37u: return chunks_37;
        case 38u: return chunks_38;
        case 39u: return chunks_39;
        case 40u: return chunks_40;
        case 41u: return chunks_41;
        case 42u: return chunks_42;
        case 43u: return chunks_43;
        case 44u: return chunks_44;
        case 45u: return chunks_45;
        case 46u: return chunks_46;
        case 47u: return chunks_47;
        case 48u: return chunks_48;
        case 49u: return chunks_49;
        case 50u: return chunks_50;
        case 51u: return chunks_51;
        case 52u: return chunks_52;
        case 53u: return chunks_53;
        case 54u: return chunks_54;
        case 55u: return chunks_55;
        case 56u: return chunks_56;
        case 57u: return chunks_57;
        case 58u: return chunks_58;
        case 59u: return chunks_59;
        case 60u: return chunks_60;
        case 61u: return chunks_61;
        case 62u: return chunks_62;
        case 63u: return chunks_63;
#endif
        default: return fallback;
    }
}
#else
#define CHUNK_MULTI_SEGMENT_PARAMS
#define CHUNK_MULTI_SEGMENT_CONST_PARAMS
#define CHUNK_MULTI_SEGMENT_ARGS
#endif

#endif
