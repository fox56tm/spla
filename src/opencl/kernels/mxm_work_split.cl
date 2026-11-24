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

__kernel void determine_block_starts(const int          num_other,
                                     __global const uint* g_offsets,
                                     __global uint*       g_block_starts,
                                     __global ulong*      g_output_row_list_head,
                                     __global uint*       g_output_row_chunk_count,
                                     __global uint*       g_output_row_offsets,
                                     const int            completion_count,
                                     __global uint*       g_completion_status,
                                     const int            chunk_alloc_budget,
                                     __global uint*       g_chunk_alloc_flags,
                                     const int            shared_rows,
                                     __global uint*       g_shared_rows_handled,
                                     __global uint*       g_restart_completion,
                                     __global uint*       g_chunk_counter,
                                     const int            chunk_element_budget,
                                     __global uint*       g_chunk_element_info) {
    const int id = (int) get_global_id(0);
    if (id > num_other) {
        return;
    }

    const int next = id < num_other ? id + 1 : num_other;
    const int a    = (int) g_offsets[id];
    const int b    = (int) g_offsets[next];

    int block_begin = a > 0 ? (a + NNZ_PER_BLOCK - 1) / NNZ_PER_BLOCK : 0;
    int block_end   = b > 0 ? (b - 1) / NNZ_PER_BLOCK : 0;

    for (; block_begin <= block_end; ++block_begin) {
        g_block_starts[block_begin] = (uint) id;
    }

    if (id == num_other) {
        const int sentinel = b > 0 ? (b + NNZ_PER_BLOCK - 1) / NNZ_PER_BLOCK : 0;
        g_block_starts[sentinel] = (uint) (id - 1);
    } else {
        g_output_row_list_head[id] = 0;
        g_output_row_chunk_count[id] = 0;
    }
    g_output_row_offsets[id] = 0;

    for (int i = id; i < completion_count; i += num_other) {
        g_completion_status[i] = 0;
    }
    for (int i = id; i < chunk_alloc_budget; i += num_other) {
        g_chunk_alloc_flags[i] = 0;
    }
    for (int i = id; i < shared_rows; i += num_other) {
        g_shared_rows_handled[i] = 0;
        g_restart_completion[i] = 0;
        g_chunk_counter[i] = 0;
    }
    for (int i = id; i < chunk_element_budget; i += num_other) {
        g_chunk_element_info[i] = 0;
    }
}
