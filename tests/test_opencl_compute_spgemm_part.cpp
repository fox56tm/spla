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

#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_compute_spgemm_part.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

using uint = spla::uint;

namespace {

    constexpr uint kThreads         = 128u;
    constexpr uint kPoolBytes       = 1024u;
    constexpr uint kPointerCapacity = 16u;
    constexpr uint kOutputRows      = 16u;
    constexpr uint kDone            = 0xFFFFFFFFu;

    struct RunResult {
        std::vector<unsigned char> pool;
        std::vector<uint64_t>      pointers;
        std::vector<uint>          completion;
        std::vector<uint>          run_flags;
        std::vector<uint>          row_counts;
        uint                       chunk_alloc   = 0u;
        uint                       pointer_alloc = 0u;
    };

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    template<typename T>
    cl::Buffer make_input(cl::CommandQueue& queue, const std::vector<T>& values) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          values.size() * sizeof(T),
                          const_cast<T*>(values.data()));
    }

    template<typename T>
    cl::Buffer make_output(cl::CommandQueue& queue, std::size_t count) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, count * sizeof(T));
    }

    template<typename T>
    std::vector<T> read(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
        std::vector<T> result(count);
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, count * sizeof(T), result.data());
        return result;
    }

    RunResult run_kernel(const std::vector<uint>& offsets_a,
                         const std::vector<uint>& indices_a,
                         const std::vector<int>&  values_a,
                         const std::vector<uint>& offsets_b,
                         const std::vector<uint>& indices_b,
                         const std::vector<int>&  values_b,
                         uint                     first_row,
                         uint                     end_row,
                         uint                     row_bits,
                         uint                     col_bits) {
        auto* accelerator = spla::get_acc_cl();
        auto& queue       = accelerator->get_queue_default();

        spla::CLProgramBuilder builder;
        builder.set_name("compute_spgemm_part_test")
                .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                .add_define("CSP_THREADS", static_cast<int>(kThreads))
                .add_define("CSP_MERGE_MAX_PATH_OPTIONS", 1)
                .add_define("CSP_ROW_BITS", static_cast<int>(row_bits))
                .add_define("CSP_COL_BITS", static_cast<int>(col_bits))
                .add_define("CSP_INDEX_BITS", 32)
                .add_define("CSP_SORT_TYPE_MODE", 0)
                .add_define("CSP_ADDITIVE_IDENTITY", 0)
                .add_define("CSP_ADD(a, b)", std::string("((a) + (b))"))
                .add_define("CSP_MUL(a, b)", std::string("((a) * (b))"))
                .set_source(source_mxm_compute_spgemm_part);
        builder.acquire();

        cl::Kernel kernel = builder.make_kernel("spla_mxm_compute_spgemm_part_kernel");

        std::vector<uint>          starting_ids  = {first_row, end_row};
        std::vector<uint>          nnz           = {static_cast<uint>(indices_a.size())};
        std::vector<uint>          chunk_counter = {0u};
        std::vector<uint>          run_flags     = {0u};
        std::vector<uint>          chunk_worst_case(1u, 0u);
        std::vector<unsigned char> pool(kPoolBytes, 0);
        std::vector<uint64_t>      pointers(kPointerCapacity, 0);
        std::vector<uint>          completion(1u, 0u);
        std::vector<uint>          row_counts(kOutputRows, 0u);
        std::vector<uint>          chunk_alloc(1u, 0u);
        std::vector<uint>          pointer_alloc(1u, 0u);
        std::vector<uint>          pointer_position(1u, 0u);

        auto b_starting_ids     = make_input(queue, starting_ids);
        auto b_chunk_counter    = make_input(queue, chunk_counter);
        auto b_nnz              = make_input(queue, nnz);
        auto b_offsets_a        = make_input(queue, offsets_a);
        auto b_indices_a        = make_input(queue, indices_a);
        auto b_values_a         = make_input(queue, values_a);
        auto b_offsets_b        = make_input(queue, offsets_b);
        auto b_indices_b        = make_input(queue, indices_b);
        auto b_values_b         = make_input(queue, values_b);
        auto b_chunks           = make_input(queue, pool);
        auto b_chunk_alloc      = make_input(queue, chunk_alloc);
        auto b_pointer_alloc    = make_input(queue, pointer_alloc);
        auto b_pointer_position = make_input(queue, pointer_position);
        auto b_pointers         = make_input(queue, pointers);
        auto b_row_counts       = make_input(queue, row_counts);
        auto b_completion       = make_input(queue, completion);
        auto b_run_flags        = make_input(queue, run_flags);
        auto b_worst_case       = make_input(queue, chunk_worst_case);

        uint argument = 0u;
        kernel.setArg(argument++, b_starting_ids);
        kernel.setArg(argument++, b_chunk_counter);
        kernel.setArg(argument++, b_nnz);
        kernel.setArg(argument++, b_offsets_a);
        kernel.setArg(argument++, b_indices_a);
        kernel.setArg(argument++, b_values_a);
        kernel.setArg(argument++, b_offsets_b);
        kernel.setArg(argument++, b_indices_b);
        kernel.setArg(argument++, b_values_b);
        kernel.setArg(argument++, b_chunks);
        kernel.setArg(argument++, b_chunk_alloc);
        kernel.setArg(argument++, b_pointer_alloc);
        kernel.setArg(argument++, b_pointer_position);
        kernel.setArg(argument++, b_pointers);
        kernel.setArg(argument++, b_row_counts);
        kernel.setArg(argument++, b_completion);
        kernel.setArg(argument++, b_run_flags);
        kernel.setArg(argument++, b_worst_case);
        kernel.setArg(argument++, kPoolBytes);
        kernel.setArg(argument++, kPointerCapacity);
        kernel.setArg(argument++, 1000u);
        kernel.setArg(argument++, static_cast<int>(kOutputRows));
        kernel.setArg(argument++, 0u);
        kernel.setArg(argument++, 0u);

        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(kThreads), cl::NDRange(kThreads));

        RunResult result;
        result.pool          = read<unsigned char>(queue, b_chunks, pool.size());
        result.pointers      = read<uint64_t>(queue, b_pointers, pointers.size());
        result.completion    = read<uint>(queue, b_completion, completion.size());
        result.run_flags     = read<uint>(queue, b_run_flags, run_flags.size());
        result.row_counts    = read<uint>(queue, b_row_counts, row_counts.size());
        result.chunk_alloc   = read<uint>(queue, b_chunk_alloc, 1u)[0];
        result.pointer_alloc = read<uint>(queue, b_pointer_alloc, 1u)[0];
        return result;
    }

}// namespace

TEST(OpenCLMxmComputeSpgemmPart, PlusTimesSingleBlock) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 3u, 4u, 6u};
    const std::vector<uint> indices_a = {0u, 1u, 2u, 3u, 1u, 3u};
    const std::vector<int>  values_a  = {1, 2, 3, 4, 5, 6};
    const std::vector<uint> offsets_b = {0u, 2u, 4u, 5u, 7u};
    const std::vector<uint> indices_b = {0u, 2u, 1u, 2u, 0u, 1u, 2u};
    const std::vector<int>  values_b  = {10, 20, 30, 40, 50, 60, 70};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 4u, 3u);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 1u);
    ASSERT_EQ(result.chunk_alloc, 112u);

    const std::map<std::pair<uint, uint>, int> expected = {
            {{0u, 0u}, 160},
            {{0u, 1u}, 60},
            {{0u, 2u}, 100},
            {{1u, 1u}, 240},
            {{1u, 2u}, 280},
            {{2u, 1u}, 510},
            {{2u, 2u}, 620},
    };

    const auto* header = result.pool.data() + static_cast<std::size_t>(result.pointers[0]);
    uint        num    = 0u;
    std::memcpy(&num, header + 4u, sizeof(uint));
    ASSERT_EQ(num, expected.size());

    uint firstrow = 0u;
    std::memcpy(&firstrow, header, sizeof(uint));
    const auto*                          values  = reinterpret_cast<const int*>(header + 24u);
    const auto*                          indices = reinterpret_cast<const uint*>(header + 24u + num * sizeof(int));
    std::map<std::pair<uint, uint>, int> actual;
    uint                                 current_row = firstrow;
    uint                                 remaining   = result.row_counts[current_row];
    for (uint i = 0u; i < num; ++i) {
        while (remaining == 0u && current_row + 1u < kOutputRows) {
            ++current_row;
            remaining = result.row_counts[current_row];
        }
        actual[{current_row, indices[i]}] = values[i];
        --remaining;
    }

    EXPECT_EQ(actual, expected);
    EXPECT_EQ(result.row_counts[0], 3u);
    EXPECT_EQ(result.row_counts[1], 2u);
    EXPECT_EQ(result.row_counts[2], 2u);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
