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

#include "common_func.cl"

#if AROW_INDEX_BITS == 64
    #define AROW_INDEX_TYPE ulong
#else
    #define AROW_INDEX_TYPE uint
#endif

#if AROW_ENCODING
    #if AROW_REFERENCE_BITS <= 16
        #define AROW_REFERENCE_TYPE ushort
    #else
        #define AROW_REFERENCE_TYPE uint
    #endif
    #define AROW_ENCODED_ROW_TYPE uint
#else
    #define AROW_REFERENCE_TYPE AROW_INDEX_TYPE
    #define AROW_ENCODED_ROW_TYPE AROW_INDEX_TYPE
#endif

void spla_arow_clear(volatile __local AROW_INDEX_TYPE* row_ids,
                     volatile __local AROW_REFERENCE_TYPE* references,
                     const uint local_id) {
    #pragma unroll
    for (uint i = 0; i < AROW_NNZ_PER_BLOCK; i += AROW_THREADS) {
#if AROW_ENCODING
        references[LM_ADDR(i + local_id)] = 0;
#else
        row_ids[LM_ADDR(i + local_id)] = 0;
#endif
    }
}

void spla_arow_store_reference(volatile __local AROW_INDEX_TYPE* row_ids,
                               const uint                        id,
                               const AROW_INDEX_TYPE             row) {
#if AROW_ENCODING
    row_ids[LM_ADDR(id)] = row;
#else
    (void)row_ids;
    (void)id;
    (void)row;
#endif
}

void spla_arow_store_row(volatile __local AROW_INDEX_TYPE*     row_ids,
                         volatile __local AROW_REFERENCE_TYPE* references,
                         const uint                            id,
                         const AROW_ENCODED_ROW_TYPE           ref,
                         const AROW_INDEX_TYPE                 row) {
#if AROW_ENCODING
    references[LM_ADDR(id)] = (AROW_REFERENCE_TYPE)ref;
#else
    row_ids[LM_ADDR(id)] = row;
#endif
}

void spla_arow_store_encoded_row(volatile __local AROW_INDEX_TYPE*     row_ids,
                                 volatile __local AROW_REFERENCE_TYPE* references,
                                 const uint                            id,
                                 const AROW_ENCODED_ROW_TYPE           ref) {
#if AROW_ENCODING
    references[LM_ADDR(id)] = (AROW_REFERENCE_TYPE)ref;
#else
    row_ids[LM_ADDR(id)] = (AROW_INDEX_TYPE)ref;
#endif
}

AROW_ENCODED_ROW_TYPE spla_arow_get_encoded_row(volatile __local AROW_INDEX_TYPE*     row_ids,
                                                volatile __local AROW_REFERENCE_TYPE* references,
                                                const uint                            id) {
#if AROW_ENCODING
    return references[LM_ADDR(id)];
#else
    return row_ids[LM_ADDR(id)];
#endif
}

AROW_INDEX_TYPE spla_arow_decode_row(volatile __local AROW_INDEX_TYPE* row_ids,
                                     const AROW_ENCODED_ROW_TYPE       row) {
#if AROW_ENCODING
    return row_ids[LM_ADDR((uint)row)];
#else
    return (AROW_INDEX_TYPE)row;
#endif
}

AROW_INDEX_TYPE spla_arow_restart_row_decode(const uint            restart_row,
                                              const AROW_INDEX_TYPE first_row) {
#if AROW_ENCODING
    return (AROW_INDEX_TYPE)restart_row;
#else
    return first_row + (AROW_INDEX_TYPE)restart_row;
#endif
}

uint spla_arow_restart_row_encode(const AROW_INDEX_TYPE row, const AROW_INDEX_TYPE first_row) {
#if AROW_ENCODING
    return (uint)row;
#else
    return (uint)(row - first_row);
#endif
}

__kernel void spla_arow_storage_test_kernel(__global AROW_INDEX_TYPE*       g_row_output,
                                            __global AROW_REFERENCE_TYPE*   g_ref_output,
                                            __global AROW_ENCODED_ROW_TYPE* g_encoded_output,
                                            __global AROW_INDEX_TYPE*       g_decoded_output,
                                            __global uint*                  g_restart_encoded_output,
                                            __global AROW_INDEX_TYPE*       g_restart_decoded_output,
                                            __global const AROW_INDEX_TYPE* g_rows_input,
                                            __global const AROW_ENCODED_ROW_TYPE* g_refs_input,
                                            __global const uint*            g_restart_input,
                                            __global const AROW_INDEX_TYPE* g_first_row_input,
                                            const uint                      operation) {
    const uint lid = get_local_id(0);

    __local AROW_INDEX_TYPE s_row_ids[LM_SIZE(AROW_NNZ_PER_BLOCK)];
#if AROW_ENCODING
    __local AROW_REFERENCE_TYPE s_references_storage[LM_SIZE(AROW_NNZ_PER_BLOCK)];
    volatile __local AROW_REFERENCE_TYPE* s_references = s_references_storage;
#else
    volatile __local AROW_REFERENCE_TYPE* s_references = (volatile __local AROW_REFERENCE_TYPE*)&s_row_ids[0];
#endif

    if (operation == 0u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
#if AROW_ENCODING
            g_ref_output[slot] = s_references[LM_ADDR(slot)];
#endif
        }
        return;
    }

    if (operation == 1u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            spla_arow_store_reference(s_row_ids, slot, g_rows_input[slot]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
        }
        return;
    }

    if (operation == 2u || operation == 3u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            spla_arow_store_reference(s_row_ids, slot, g_rows_input[slot]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            if (operation == 2u) {
                spla_arow_store_row(s_row_ids, s_references, slot, g_refs_input[slot], g_rows_input[slot]);
            } else {
                spla_arow_store_encoded_row(s_row_ids, s_references, slot, g_refs_input[slot]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
#if AROW_ENCODING
            g_ref_output[slot] = s_references[LM_ADDR(slot)];
#endif
            const AROW_ENCODED_ROW_TYPE encoded = spla_arow_get_encoded_row(s_row_ids, s_references, slot);
            g_encoded_output[slot]               = encoded;
            g_decoded_output[slot]               = spla_arow_decode_row(s_row_ids, encoded);
        }
        return;
    }

    if (operation == 4u) {
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_restart_encoded_output[slot] = spla_arow_restart_row_encode(g_rows_input[slot], g_first_row_input[slot]);
            g_restart_decoded_output[slot] = spla_arow_restart_row_decode(g_restart_input[slot], g_first_row_input[slot]);
        }
    }
}
