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

#ifndef SPLA_MXM_CHUNKS_TO_CSR_CL
#define SPLA_MXM_CHUNKS_TO_CSR_CL

#ifndef CTC_VALUE_TYPE
#define CTC_VALUE_TYPE int
#endif
#ifndef CTC_DIRECT_VALUE_TYPE
#define CTC_DIRECT_VALUE_TYPE CTC_VALUE_TYPE
#endif
#ifndef CTC_INDEX_BITS
#define CTC_INDEX_BITS 32
#endif
#ifndef CTC_NUM_SEGMENTS
#define CTC_NUM_SEGMENTS 1
#endif

#define CHUNK_VALUE_TYPE CTC_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE CTC_DIRECT_VALUE_TYPE
#define CHUNK_INDEX_BITS CTC_INDEX_BITS

#include "chunk.cl"

typedef ChunkIndex CtcIndex;

typedef struct {
    uint                               chunksize;
    uint                               writeoffset;
    int                                direct;
    __global const CTC_VALUE_TYPE*     in_values;
    __global const CTC_DIRECT_VALUE_TYPE* in_direct_values;
    __global const CtcIndex*           in_indices;
} MxmChunksToCsrShared;

__kernel void spla_mxm_chunks_to_csr_kernel(__global const ulong*                   chunks_pointers,
                                             __global const uint*                    chunk_pointer_alloc,
                                             __global const CtcIndex*                direct_indices_base,
                                             __global const CTC_DIRECT_VALUE_TYPE*   direct_values_base,
                                             __global CTC_VALUE_TYPE*                value_out,
                                             __global CtcIndex*                      index_out,
                                             __global const uint*                    result_offsets,
                                             const uint                              segment_base,
                                             const uint                              active_segments,
                                             __global const uchar*                   chunks_0
#if CTC_NUM_SEGMENTS > 1
                                             ,
                                             __global const uchar*                   chunks_1,
                                             __global const uchar*                   chunks_2,
                                             __global const uchar*                   chunks_3,
                                             __global const uchar*                   chunks_4,
                                             __global const uchar*                   chunks_5,
                                             __global const uchar*                   chunks_6,
                                             __global const uchar*                   chunks_7
#endif
#if CTC_NUM_SEGMENTS > 8
                                             ,
                                             __global const uchar*                   chunks_8,
                                             __global const uchar*                   chunks_9,
                                             __global const uchar*                   chunks_10,
                                             __global const uchar*                   chunks_11,
                                             __global const uchar*                   chunks_12,
                                             __global const uchar*                   chunks_13,
                                             __global const uchar*                   chunks_14,
                                             __global const uchar*                   chunks_15
#endif
) {
    __local MxmChunksToCsrShared smem;
    const uint                  lid = (uint) get_local_id(0);
    const uint                  bid = (uint) get_group_id(0);
    const uint                  groups = (uint) get_num_groups(0);

    for (uint counter = bid; counter < *chunk_pointer_alloc; counter += groups) {
        if (lid == 0u) {
            const ulong pointer   = chunks_pointers[counter];
            const uint  segment   = spla_chunk_pointer_segment(pointer);
            const uint  local_seg = segment - segment_base;
            if (segment < segment_base || local_seg >= active_segments) {
                smem.chunksize = 0u;
            } else {
                __global const uchar* chunks = chunks_0;
#if CTC_NUM_SEGMENTS > 1
                switch (local_seg) {
                    case 0u: chunks = chunks_0; break;
                    case 1u: chunks = chunks_1; break;
                    case 2u: chunks = chunks_2; break;
                    case 3u: chunks = chunks_3; break;
                    case 4u: chunks = chunks_4; break;
                    case 5u: chunks = chunks_5; break;
                    case 6u: chunks = chunks_6; break;
                    case 7u: chunks = chunks_7; break;
#if CTC_NUM_SEGMENTS > 8
                    case 8u: chunks = chunks_8; break;
                    case 9u: chunks = chunks_9; break;
                    case 10u: chunks = chunks_10; break;
                    case 11u: chunks = chunks_11; break;
                    case 12u: chunks = chunks_12; break;
                    case 13u: chunks = chunks_13; break;
                    case 14u: chunks = chunks_14; break;
                    case 15u: chunks = chunks_15; break;
#endif
                    default: chunks = chunks_0; break;
                }
#endif
                const uint               offset     = spla_chunk_pointer_offset(pointer);
                __global const uchar*    header     = spla_chunk_const_header(chunks, offset);
                uint                     chunksize  = spla_chunk_num_entries(header);
                CtcIndex                 firstrow   = (CtcIndex) spla_chunk_firstrow(header);
                const uint               starting   = spla_chunk_startingoffset(header);
                const int                direct     = spla_chunk_is_direct(header);
                __global const CTC_VALUE_TYPE*       in_values        = spla_chunk_const_values(header, chunksize);
                __global const CTC_DIRECT_VALUE_TYPE* in_direct_values = 0;
                __global const CtcIndex*              in_indices       = spla_chunk_const_indices(header, chunksize);

                if (direct != 0) {
                    in_indices       = spla_direct_const_indices(header, direct_indices_base);
                    in_direct_values = spla_direct_const_values(header, direct_values_base);
                }

                if (starting == 0u) {
                    if (spla_chunk_first_consumed(header) != 0) {
                        const uint firstoffset = spla_chunk_first_count_cleared(header);
                        chunksize -= firstoffset;
                        if (direct != 0) {
                            in_direct_values += firstoffset;
                        } else {
                            in_values += firstoffset;
                        }
                        in_indices += firstoffset;
                        firstrow = (CtcIndex) ((ulong) firstrow + 1ul);
                    }
                    if (spla_chunk_last_consumed(header) != 0 && direct == 0) {
                        chunksize -= spla_chunk_last_count_cleared(header);
                    }
                }

                smem.chunksize       = chunksize;
                smem.writeoffset     = starting + result_offsets[(uint) firstrow];
                smem.direct          = direct;
                smem.in_values       = in_values;
                smem.in_direct_values = in_direct_values;
                smem.in_indices      = in_indices;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = lid; i < smem.chunksize; i += (uint) get_local_size(0)) {
            value_out[smem.writeoffset + i] =
                    smem.direct != 0 ? (CTC_VALUE_TYPE) smem.in_direct_values[i] : smem.in_values[i];
            index_out[smem.writeoffset + i] = smem.in_indices[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}


#endif//SPLA_MXM_CHUNKS_TO_CSR_CL
