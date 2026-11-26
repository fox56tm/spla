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

#include <opencl/cl_mxm_chunk.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_chunk.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using uint = spla::uint;
using spla::CLProgramBuilder;
using spla::Status;

namespace cl_mxm = spla::cl_mxm;

namespace {

    constexpr std::size_t kPoolBytes    = 512u;
    constexpr std::size_t kUintOutputs  = 26u;
    constexpr std::size_t kUlongOutputs = 8u;
    constexpr std::size_t kValueOutputs = 6u;
    constexpr std::size_t kIndexOutputs = 7u;

    const char kTestKernelSource[] = R"(
__kernel void spla_chunk_layout_test_kernel(__global uchar*                g_pool,
                                            __global const ChunkIndex*     g_b_indices,
                                            __global const CHUNK_VALUE_TYPE* g_b_values,
                                            __global uint*                 g_out_u,
                                            __global ulong*                g_out_l,
                                            __global CHUNK_VALUE_TYPE*     g_out_v,
                                            __global ChunkIndex*           g_out_i,
                                            const uint                     chunk_offset) {
    __global uchar* chunk = spla_chunk_place(g_pool,
                                             chunk_offset,
                                             3u,
                                             (ChunkIndex)11u,
                                             4u,
                                             5u,
                                             7u);
    __global CHUNK_VALUE_TYPE* values = spla_chunk_values(chunk, 3u);
    __global ChunkIndex*       indices = spla_chunk_indices(chunk, 3u);
    values[0]  = (CHUNK_VALUE_TYPE)10;
    values[1]  = (CHUNK_VALUE_TYPE)20;
    values[2]  = (CHUNK_VALUE_TYPE)30;
    indices[0] = (ChunkIndex)100u;
    indices[1] = (ChunkIndex)101u;
    indices[2] = (ChunkIndex)102u;

    g_out_u[0]  = spla_chunk_num_entries(chunk);
    g_out_u[1]  = spla_chunk_last_count(chunk);
    g_out_u[2]  = spla_chunk_first_count(chunk);
    g_out_u[3]  = spla_chunk_sort_key(chunk);
    g_out_l[0]  = (ulong)spla_chunk_firstrow(chunk);
    g_out_v[0]  = spla_chunk_const_values(chunk, 3u)[0];
    g_out_v[1]  = spla_chunk_const_values(chunk, 3u)[1];
    g_out_v[2]  = spla_chunk_const_values(chunk, 3u)[2];
    g_out_i[0]  = spla_chunk_const_indices(chunk, 3u)[0];
    g_out_i[1]  = spla_chunk_const_indices(chunk, 3u)[1];
    g_out_i[2]  = spla_chunk_const_indices(chunk, 3u)[2];
    g_out_v[5]  = spla_chunk_multiplier(chunk);
    g_out_u[9]  = (uint)spla_chunk_multiplier(chunk);
    g_out_u[10] = spla_chunk_is_direct(chunk) ? 1u : 0u;

    spla_chunk_write_next_front(chunk, 0x1234ul);
    spla_chunk_write_next_back(chunk, 0x5678ul);
    g_out_l[2] = spla_chunk_read_next_front(chunk);
    g_out_l[3] = spla_chunk_read_next_back(chunk);
    spla_chunk_write_next_pointer(chunk, 0x9abcUL, 0);
    g_out_l[4] = spla_chunk_read_next_back(chunk);
    g_out_u[23] = (uint)spla_chunk_read_next_front(chunk);
    g_out_u[24] = (uint)spla_chunk_read_next_back(chunk);
    g_out_u[25] = (uint)spla_chunk_read_next_back(chunk);

    __global uchar* flags = spla_chunk_place(g_pool,
                                             128u,
                                             2u,
                                             (ChunkIndex)22u,
                                             CHUNK_STARTING_OFFSET_FLAG | 9u,
                                             6u,
                                             8u);
    spla_chunk_set_first_consumed(flags);
    spla_chunk_set_last_consumed(flags);
    g_out_u[4] = spla_chunk_startingoffset(flags);
    g_out_u[5] = spla_chunk_first_consumed(flags) ? 1u : 0u;
    g_out_u[6] = spla_chunk_last_consumed(flags) ? 1u : 0u;
    g_out_u[7] = spla_chunk_first_count_cleared(flags);
    g_out_u[8] = spla_chunk_last_count_cleared(flags);

    __global uchar* direct = spla_direct_chunk_place(g_pool,
                                                     256u,
                                                     2u,
                                                     (ChunkIndex)33u,
                                                       2ul * CHUNK_INDEX_BYTES,
                                                       2ul * (ulong)sizeof(CHUNK_VALUE_TYPE),
                                                      (CHUNK_VALUE_TYPE)77,
                                                      99u);
    g_out_u[11] = spla_chunk_size(3u, 1);
    g_out_u[12] = spla_chunk_size(3u, 0);
    g_out_u[13] = spla_direct_chunk_size(1);
    g_out_u[14] = spla_direct_chunk_size(0);
    g_out_u[15] = spla_chunk_is_direct(direct) ? 1u : 0u;
    g_out_u[16] = spla_chunk_num_entries(direct);
    g_out_u[17] = spla_chunk_first_count(direct);
    g_out_u[18] = spla_chunk_last_count(direct);
    g_out_u[19] = spla_chunk_sort_key(direct);
    g_out_u[20] = (uint)spla_direct_multiplier(direct);
    g_out_u[21] = (uint)spla_direct_indices_offset(direct);
    g_out_u[22] = (uint)spla_direct_values_offset(direct);
    g_out_l[1]  = (ulong)spla_chunk_firstrow(direct);
    g_out_l[5]  = spla_direct_indices_offset(direct);
    g_out_l[6]  = spla_direct_values_offset(direct);
    g_out_l[7]  = (ulong)spla_direct_multiplier(direct);
    g_out_i[6]  = spla_chunk_firstrow(direct);
    g_out_v[3]  = spla_direct_const_values(direct, g_b_values)[0];
    g_out_v[4]  = spla_direct_const_values(direct, g_b_values)[1];
    g_out_i[3]  = spla_direct_const_indices(direct, g_b_indices)[0];
    g_out_i[4]  = spla_direct_const_indices(direct, g_b_indices)[1];
    g_out_i[5]  = spla_chunk_firstrow(chunk);
}
)";

    const char kFloatMultiplierKernelSource[] = R"(
__kernel void spla_chunk_float_multiplier_kernel(__global uchar* g_pool,
                                                 __global float*  g_out) {
    __global uchar* direct = spla_direct_chunk_place(g_pool,
                                                     0u,
                                                     1u,
                                                     (ChunkIndex)5u,
                                                     0ul,
                                                     0ul,
                                                     (CHUNK_VALUE_TYPE)2.5f,
                                                     7u);
    g_out[0] = spla_direct_multiplier(direct);
    g_out[1] = spla_chunk_multiplier(direct);
}
)";

    const char kAllocKernelsSource[] = R"(
__kernel void spla_chunk_alloc_test_kernel(__global uint* g_chunk_alloc,
                                           __global uint* g_offsets,
                                           __global uint* g_ok,
                                           __global int*  g_remaining) {
    const uint lid = get_global_id(0);
    uint       offset = 0u;
    int        remaining = 1000;
    const bool ok = spla_chunk_alloc(2u, g_chunk_alloc, 512u, &offset, &remaining, 1);
    g_offsets[lid]   = offset;
    g_ok[lid]        = ok ? 1u : 0u;
    g_remaining[lid] = remaining;
}

__kernel void spla_chunk_complete_test_kernel(__global uint*   g_chunk_alloc,
                                              __global uint*   g_pointer_alloc,
                                              __global ulong*  g_pointers,
                                              const uint       capacity,
                                              __global uint*   g_pointer_pos,
                                              __global uint*   g_status,
                                              __global uint*   g_results,
                                              __global int*    g_remaining,
                                              const uint       pool_bytes) {
    const uint lid = get_global_id(0);
    int        remaining = 1000;
    const uint result = spla_chunk_complete_alloc(1u,
                                                  g_chunk_alloc,
                                                  g_pointer_alloc,
                                                  g_pointers,
                                                  capacity,
                                                  g_pointer_pos,
                                                  pool_bytes,
                                                  &remaining,
                                                  g_status,
                                                  1);
    g_results[lid]   = result;
    g_remaining[lid] = remaining;
}

__kernel void spla_direct_alloc_test_kernel(__global uint* g_chunk_alloc,
                                            __global uint* g_results,
                                            const uint     pool_bytes,
                                            const int      next_pointers) {
    uint       offset = 0u;
    const bool ok = spla_direct_chunk_alloc(g_chunk_alloc, pool_bytes, &offset, next_pointers);
    g_results[0] = ok ? 1u : 0u;
    g_results[1] = offset;
    g_results[2] = g_chunk_alloc[0];
}
)";

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    template<typename T>
    cl::Buffer make_buffer(cl::CommandQueue& queue, std::size_t count) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, count * sizeof(T));
    }

    template<typename T>
    cl::Buffer make_input_buffer(cl::CommandQueue& queue, const std::vector<T>& values) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          values.size() * sizeof(T),
                          const_cast<T*>(values.data()));
    }

    template<typename T>
    cl::Buffer make_zero_buffer(cl::CommandQueue& queue, std::size_t count) {
        const std::vector<T> zeros(count, T{});
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          count * sizeof(T),
                          const_cast<T*>(zeros.data()));
    }

    template<typename T>
    std::vector<T> read_buffer(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
        std::vector<T> result(count);
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, count * sizeof(T), result.data());
        return result;
    }

    template<typename T>
    void write_bytes(std::vector<unsigned char>& bytes, std::size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }

    struct LayoutResult {
        std::vector<uint>          uints;
        std::vector<std::uint64_t> ulongs;
        std::vector<std::int32_t>  values;
        std::vector<std::uint64_t> indices;
        std::vector<unsigned char> pool;
    };

    template<typename Index>
    LayoutResult run_layout_case(uint index_bits) {
        auto*      accelerator = spla::get_acc_cl();
        auto&      queue       = accelerator->get_queue_default();
        cl::Buffer pool        = make_zero_buffer<unsigned char>(queue, kPoolBytes);
        cl::Buffer b_indices   = make_buffer<Index>(queue, 8u);
        cl::Buffer b_values    = make_buffer<std::int32_t>(queue, 8u);
        cl::Buffer out_u       = make_buffer<uint>(queue, kUintOutputs);
        cl::Buffer out_l       = make_buffer<std::uint64_t>(queue, kUlongOutputs);
        cl::Buffer out_v       = make_buffer<std::int32_t>(queue, kValueOutputs);
        cl::Buffer out_i       = make_buffer<Index>(queue, kIndexOutputs);

        const std::vector<Index>        b_index_values{1000u, 1001u, 200u, 201u, 202u, 1005u, 1006u, 1007u};
        const std::vector<std::int32_t> b_value_values{1000, 1001, 20, 30, 40, 1005, 1006, 1007};
        queue.enqueueWriteBuffer(b_indices, CL_TRUE, 0, b_index_values.size() * sizeof(Index), b_index_values.data());
        queue.enqueueWriteBuffer(b_values, CL_TRUE, 0, b_value_values.size() * sizeof(std::int32_t), b_value_values.data());

        std::string            source = std::string(source_chunk) + kTestKernelSource;
        spla::CLProgramBuilder builder;
        builder.set_name("chunk_layout_test")
                .add_define("CHUNK_VALUE_TYPE", "int")
                .add_define("CHUNK_INDEX_BITS", static_cast<int>(index_bits))
                .set_source(source.c_str())
                .acquire();

        auto kernel = builder.make_kernel("spla_chunk_layout_test_kernel");
        kernel.setArg(0, pool);
        kernel.setArg(1, b_indices);
        kernel.setArg(2, b_values);
        kernel.setArg(3, out_u);
        kernel.setArg(4, out_l);
        kernel.setArg(5, out_v);
        kernel.setArg(6, out_i);
        kernel.setArg(7, 16u);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1u), cl::NDRange(1u));

        LayoutResult result;
        result.uints  = read_buffer<uint>(queue, out_u, kUintOutputs);
        result.ulongs = read_buffer<std::uint64_t>(queue, out_l, kUlongOutputs);
        result.values = read_buffer<std::int32_t>(queue, out_v, kValueOutputs);
        auto indices  = read_buffer<Index>(queue, out_i, kIndexOutputs);
        result.indices.assign(indices.begin(), indices.end());
        result.pool = read_buffer<unsigned char>(queue, pool, kPoolBytes);
        return result;
    }

    template<typename Index>
    void expect_layout(const LayoutResult& result, uint index_bits) {
        const uint index_bytes = index_bits == 64u ? 8u : 4u;

        EXPECT_EQ(result.uints[0], 3u);
        EXPECT_EQ(result.uints[1], 5u);
        EXPECT_EQ(result.uints[2], 4u);
        EXPECT_EQ(result.uints[3], 7u);
        EXPECT_EQ(result.ulongs[0], 11u);
        EXPECT_EQ(result.values[0], 10);
        EXPECT_EQ(result.values[1], 20);
        EXPECT_EQ(result.values[2], 30);
        EXPECT_EQ(result.indices[0], 100u);
        EXPECT_EQ(result.indices[1], 101u);
        EXPECT_EQ(result.indices[2], 102u);
        EXPECT_EQ(result.values[5], 1);
        EXPECT_EQ(result.uints[9], 1u);
        EXPECT_EQ(result.uints[10], 0u);

        EXPECT_EQ(result.ulongs[2], 0x1234u);
        EXPECT_EQ(result.ulongs[3], 0x5678u);
        EXPECT_EQ(result.ulongs[4], 0x9abcu);
        EXPECT_EQ(result.uints[23], 0x1234u);
        EXPECT_EQ(result.uints[24], 0x9abcu);
        EXPECT_EQ(result.uints[25], 0x9abcu);

        EXPECT_EQ(result.uints[4], 9u);
        EXPECT_EQ(result.uints[5], 1u);
        EXPECT_EQ(result.uints[6], 1u);
        EXPECT_EQ(result.uints[7], 9u);
        EXPECT_EQ(result.uints[8], 6u);

        const uint chunk_size_next = index_bits == 64u ? 96u : 80u;
        EXPECT_EQ(result.uints[11], chunk_size_next);
        EXPECT_EQ(result.uints[12], index_bits == 64u ? 80u : 64u);
        EXPECT_EQ(result.uints[13], 80u);
        EXPECT_EQ(result.uints[14], 64u);

        EXPECT_EQ(result.uints[15], 1u);
        EXPECT_EQ(result.uints[16], 2u);
        EXPECT_EQ(result.uints[17], 2u);
        EXPECT_EQ(result.uints[18], 0xffffffffu);
        EXPECT_EQ(result.uints[19], 99u);
        EXPECT_EQ(result.uints[20], 77u);
        EXPECT_EQ(result.uints[21], 2u * index_bytes);
        EXPECT_EQ(result.uints[22], 2u * sizeof(std::int32_t));
        EXPECT_EQ(result.ulongs[1], 33u);
        EXPECT_EQ(result.ulongs[5], static_cast<std::uint64_t>(2u * index_bytes));
        EXPECT_EQ(result.ulongs[6], static_cast<std::uint64_t>(2u * sizeof(std::int32_t)));
        EXPECT_EQ(result.ulongs[7], 77u);
        EXPECT_EQ(result.indices[6], 33u);
        EXPECT_EQ(result.values[3], 20);
        EXPECT_EQ(result.values[4], 30);
        EXPECT_EQ(result.indices[3], 200u);
        EXPECT_EQ(result.indices[4], 201u);
        EXPECT_EQ(result.indices[5], 11u);

        std::vector<unsigned char> expected(kPoolBytes, 0u);
        write_bytes(expected, 0, static_cast<std::uint64_t>(0x1234u));
        write_bytes(expected, 8, static_cast<std::uint64_t>(0x9abcu));
        if (index_bits == 64u) {
            write_bytes(expected, 16, static_cast<Index>(11u));
            write_bytes(expected, 24, 3u);
            write_bytes(expected, 28, 5u);
            write_bytes(expected, 32, 4u);
            write_bytes(expected, 36, 7u);
            write_bytes(expected, 128, static_cast<Index>(22u));
            write_bytes(expected, 136, 2u);
            write_bytes(expected, 140, 0x80000006u);
            write_bytes(expected, 144, 0xc0000009u);
            write_bytes(expected, 148, 8u);
            write_bytes(expected, 256, static_cast<Index>(33u));
            write_bytes(expected, 264, 2u);
            write_bytes(expected, 268, 0xffffffffu);
            write_bytes(expected, 272, 2u);
            write_bytes(expected, 276, 99u);
        } else {
            write_bytes(expected, 16, static_cast<Index>(11u));
            write_bytes(expected, 20, 3u);
            write_bytes(expected, 24, 5u);
            write_bytes(expected, 28, 4u);
            write_bytes(expected, 32, 7u);
            write_bytes(expected, 128, static_cast<Index>(22u));
            write_bytes(expected, 132, 2u);
            write_bytes(expected, 136, 0x80000006u);
            write_bytes(expected, 140, 0xc0000009u);
            write_bytes(expected, 144, 8u);
            write_bytes(expected, 256, static_cast<Index>(33u));
            write_bytes(expected, 260, 2u);
            write_bytes(expected, 264, 0xffffffffu);
            write_bytes(expected, 268, 2u);
            write_bytes(expected, 272, 99u);
        }
        write_bytes(expected, 40, static_cast<std::int32_t>(10));
        write_bytes(expected, 44, static_cast<std::int32_t>(20));
        write_bytes(expected, 48, static_cast<std::int32_t>(30));
        write_bytes(expected, 52, static_cast<Index>(100u));
        write_bytes(expected, 52 + index_bytes, static_cast<Index>(101u));
        write_bytes(expected, 52 + 2u * index_bytes, static_cast<Index>(102u));
        write_bytes(expected, 256 + 32u, static_cast<std::uint64_t>(2u * index_bytes));
        write_bytes(expected, 256 + 40u, static_cast<std::uint64_t>(2u * sizeof(std::int32_t)));
        write_bytes(expected, 256 + 48u, static_cast<std::int32_t>(77));

        EXPECT_EQ(result.pool, expected);
    }

    cl_mxm::ChunkConfig make_chunk_config(const uint index_bits = 32u) {
        cl_mxm::ChunkConfig config;
        config.value_type = spla::INT;
        config.index_bits = index_bits;
        return config;
    }

    cl::Kernel make_alloc_kernel(const cl_mxm::ChunkConfig& config, const char* name) {
        const std::string source = std::string(source_chunk) + kAllocKernelsSource;
        CLProgramBuilder  builder;
        cl_mxm::setup_chunk_builder(builder, config)
                .set_name("chunk_alloc_test")
                .set_source(source.c_str())
                .acquire();
        return builder.make_kernel(name);
    }

    struct AllocCaseResult {
        std::vector<uint> offsets;
        std::vector<uint> ok;
        std::vector<int>  remaining;
        uint              chunk_alloc;
    };

    AllocCaseResult run_chunk_alloc_case() {
        auto&                   queue  = spla::get_acc_cl()->get_queue_default();
        const auto              config = make_chunk_config();
        const std::vector<uint> initial_alloc(1u, 0u);
        auto                    chunk_alloc = make_input_buffer<uint>(queue, initial_alloc);
        auto                    offsets     = make_buffer<uint>(queue, 2u);
        auto                    ok          = make_buffer<uint>(queue, 2u);
        auto                    remaining   = make_buffer<int>(queue, 2u);

        auto kernel = make_alloc_kernel(config, "spla_chunk_alloc_test_kernel");
        kernel.setArg(0, chunk_alloc);
        kernel.setArg(1, offsets);
        kernel.setArg(2, ok);
        kernel.setArg(3, remaining);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(2u), cl::NDRange(1u));

        AllocCaseResult result;
        result.offsets     = read_buffer<uint>(queue, offsets, 2u);
        result.ok          = read_buffer<uint>(queue, ok, 2u);
        result.remaining   = read_buffer<int>(queue, remaining, 2u);
        result.chunk_alloc = read_buffer<uint>(queue, chunk_alloc, 1u)[0];
        return result;
    }

    struct CompleteCaseResult {
        std::vector<uint>          results;
        std::vector<std::uint64_t> pointers;
        uint                       pointer_alloc;
        uint                       pointer_pos;
        uint                       status;
        std::vector<int>           remaining;
        uint                       chunk_alloc;
    };

    CompleteCaseResult run_complete_case(const uint capacity, const uint pool_bytes, const uint work_items) {
        auto&                            queue  = spla::get_acc_cl()->get_queue_default();
        const auto                       config = make_chunk_config();
        const std::vector<uint>          zero_u(1u, 0u);
        const std::vector<std::uint64_t> zero_pointers(2u, 0u);
        auto                             chunk_alloc   = make_input_buffer<uint>(queue, zero_u);
        auto                             pointer_alloc = make_input_buffer<uint>(queue, zero_u);
        auto                             pointers      = make_input_buffer<std::uint64_t>(queue, zero_pointers);
        auto                             pointer_pos   = make_input_buffer<uint>(queue, zero_u);
        auto                             status        = make_input_buffer<uint>(queue, zero_u);
        auto                             results       = make_buffer<uint>(queue, work_items);
        auto                             remaining     = make_buffer<int>(queue, work_items);

        auto kernel = make_alloc_kernel(config, "spla_chunk_complete_test_kernel");
        kernel.setArg(0, chunk_alloc);
        kernel.setArg(1, pointer_alloc);
        kernel.setArg(2, pointers);
        kernel.setArg(3, capacity);
        kernel.setArg(4, pointer_pos);
        kernel.setArg(5, status);
        kernel.setArg(6, results);
        kernel.setArg(7, remaining);
        kernel.setArg(8, pool_bytes);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(work_items), cl::NDRange(1u));

        CompleteCaseResult result;
        result.results       = read_buffer<uint>(queue, results, work_items);
        result.pointers      = read_buffer<std::uint64_t>(queue, pointers, 2u);
        result.pointer_alloc = read_buffer<uint>(queue, pointer_alloc, 1u)[0];
        result.pointer_pos   = read_buffer<uint>(queue, pointer_pos, 1u)[0];
        result.status        = read_buffer<uint>(queue, status, 1u)[0];
        result.remaining     = read_buffer<int>(queue, remaining, work_items);
        result.chunk_alloc   = read_buffer<uint>(queue, chunk_alloc, 1u)[0];
        return result;
    }

    struct DirectAllocCaseResult {
        uint ok;
        uint offset;
        uint chunk_alloc;
    };

    DirectAllocCaseResult run_direct_alloc_case(const uint pool_bytes, const int next_pointers) {
        auto&                   queue  = spla::get_acc_cl()->get_queue_default();
        const auto              config = make_chunk_config();
        const std::vector<uint> initial_alloc(1u, 0u);
        const std::vector<uint> initial_results(3u, 0u);
        auto                    chunk_alloc = make_input_buffer<uint>(queue, initial_alloc);
        auto                    results     = make_input_buffer<uint>(queue, initial_results);

        auto kernel = make_alloc_kernel(config, "spla_direct_alloc_test_kernel");
        kernel.setArg(0, chunk_alloc);
        kernel.setArg(1, results);
        kernel.setArg(2, pool_bytes);
        kernel.setArg(3, next_pointers);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1u), cl::NDRange(1u));

        const auto values = read_buffer<uint>(queue, results, 3u);
        return DirectAllocCaseResult{values[0], values[1], read_buffer<uint>(queue, chunk_alloc, 1u)[0]};
    }

}// namespace

TEST(chunk, generated_source_has_no_kernel) {
    EXPECT_EQ(std::string(source_chunk).find("__kernel"), std::string::npos);
}

TEST(chunk, layout_32bit) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_layout_case<std::uint32_t>(32u);
    expect_layout<std::uint32_t>(result, 32u);
}

TEST(chunk, layout_64bit) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_layout_case<std::uint64_t>(64u);
    expect_layout<std::uint64_t>(result, 64u);
}

TEST(chunk, direct_multiplier_float_value_type) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto&      queue = spla::get_acc_cl()->get_queue_default();
    cl::Buffer pool  = make_zero_buffer<unsigned char>(queue, 64u);
    cl::Buffer out   = make_buffer<float>(queue, 2u);

    cl_mxm::ChunkConfig config;
    config.value_type = spla::FLOAT;
    config.index_bits = 32u;
    ASSERT_EQ(cl_mxm::validate_chunk_config(config), Status::Ok);

    const std::string source = std::string(source_chunk) + kFloatMultiplierKernelSource;
    CLProgramBuilder  builder;
    cl_mxm::setup_chunk_builder(builder, config)
            .set_name("chunk_float_multiplier_test")
            .set_source(source.c_str())
            .acquire();

    auto kernel = builder.make_kernel("spla_chunk_float_multiplier_kernel");
    kernel.setArg(0, pool);
    kernel.setArg(1, out);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1u), cl::NDRange(1u));

    const auto values = read_buffer<float>(queue, out, 2u);
    const auto bytes  = read_buffer<unsigned char>(queue, pool, 64u);
    float      stored = 0.0f;
    std::memcpy(&stored, bytes.data() + 48u, sizeof(float));
    EXPECT_FLOAT_EQ(values[0], 2.5f);
    EXPECT_FLOAT_EQ(values[1], 1.0f);
    EXPECT_FLOAT_EQ(stored, 2.5f);
}

TEST(chunk, alloc_atomic_success) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_chunk_alloc_case();
    const auto size   = static_cast<uint>(cl_mxm::chunk_size_bytes(make_chunk_config(), 2u, true));

    EXPECT_EQ(result.ok, std::vector<uint>(2u, 1u));
    auto offsets = result.offsets;
    std::sort(offsets.begin(), offsets.end());
    EXPECT_EQ(offsets, (std::vector<uint>{16u, 16u + size}));
    EXPECT_EQ(result.remaining, std::vector<int>(2u, 1000 - static_cast<int>(size)));
    EXPECT_EQ(result.chunk_alloc, 2u * size);
}

TEST(chunk, complete_alloc_success) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_complete_case(2u, 512u, 1u);
    const auto size   = static_cast<uint>(cl_mxm::chunk_size_bytes(make_chunk_config(), 1u, true));

    EXPECT_EQ(result.results, (std::vector<uint>{16u}));
    EXPECT_EQ(result.pointers[0], 16u);
    EXPECT_EQ(result.pointers[1], 0u);
    EXPECT_EQ(result.pointer_alloc, 1u);
    EXPECT_EQ(result.pointer_pos, 0u);
    EXPECT_EQ(result.status, 0u);
    EXPECT_EQ(result.remaining, (std::vector<int>{1000 - static_cast<int>(size)}));
    EXPECT_EQ(result.chunk_alloc, size);
}

TEST(chunk, complete_alloc_pointer_overflow) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_complete_case(1u, 512u, 2u);

    auto results = result.results;
    std::sort(results.begin(), results.end());
    EXPECT_EQ(results, (std::vector<uint>{16u, 0xffffffffu}));
    EXPECT_EQ(result.pointers[0], 16u);
    EXPECT_EQ(result.pointer_alloc, 2u);
    EXPECT_EQ(result.pointer_pos, 1u);
    EXPECT_EQ(result.status, 0x2u);
}

TEST(chunk, complete_alloc_pool_overflow) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_complete_case(2u, 32u, 1u);
    const auto size   = static_cast<uint>(cl_mxm::chunk_size_bytes(make_chunk_config(), 1u, true));

    EXPECT_EQ(result.results, (std::vector<uint>{0xffffffffu}));
    EXPECT_EQ(result.pointers, (std::vector<std::uint64_t>{0u, 0u}));
    EXPECT_EQ(result.pointer_alloc, 0u);
    EXPECT_EQ(result.pointer_pos, 0u);
    EXPECT_EQ(result.status, 0x1u);
    EXPECT_EQ(result.remaining, (std::vector<int>{1000 - static_cast<int>(size)}));
    EXPECT_EQ(result.chunk_alloc, size);
}

TEST(chunk, direct_alloc_success) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto with_prefix = run_direct_alloc_case(512u, 1);
    EXPECT_EQ(with_prefix.ok, 1u);
    EXPECT_EQ(with_prefix.offset, 16u);
    EXPECT_EQ(with_prefix.chunk_alloc, 80u);

    const auto without_prefix = run_direct_alloc_case(512u, 0);
    EXPECT_EQ(without_prefix.ok, 1u);
    EXPECT_EQ(without_prefix.offset, 0u);
    EXPECT_EQ(without_prefix.chunk_alloc, 64u);
}

TEST(chunk, direct_alloc_pool_overflow) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_direct_alloc_case(64u, 1);
    EXPECT_EQ(result.ok, 0u);
    EXPECT_EQ(result.offset, 16u);
    EXPECT_EQ(result.chunk_alloc, 80u);
}

TEST(chunk, host_wrapper_validation) {
    cl_mxm::ChunkConfig config;
    EXPECT_EQ(cl_mxm::validate_chunk_config(config), Status::InvalidArgument);

    config = make_chunk_config();
    EXPECT_EQ(cl_mxm::validate_chunk_config(config), Status::Ok);
    EXPECT_TRUE(cl_mxm::chunk_size_fits_uint(config, 0u));
    EXPECT_FALSE(cl_mxm::chunk_size_fits_uint(config, std::numeric_limits<uint>::max()));

    config.index_bits = 16u;
    EXPECT_EQ(cl_mxm::validate_chunk_config(config), Status::InvalidArgument);
}

TEST(chunk, host_wrapper_layout_and_builder) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto config = make_chunk_config(32u);
    ASSERT_EQ(cl_mxm::validate_chunk_config(config), Status::Ok);

    const auto layout = cl_mxm::make_chunk_layout(config);
    EXPECT_EQ(layout.header_bytes, 32u);
    EXPECT_EQ(layout.member_offset, 24u);
    EXPECT_EQ(layout.index_bytes, 4u);
    EXPECT_EQ(layout.value_bytes, 4u);
    EXPECT_EQ(layout.direct_indices_offset, 32u);
    EXPECT_EQ(layout.direct_values_offset, 40u);
    EXPECT_EQ(layout.direct_multiplier_byte, 48u);
    EXPECT_EQ(cl_mxm::chunk_size_bytes(config, 3u, true), 80u);
    EXPECT_EQ(cl_mxm::chunk_size_bytes(config, 3u, false), 64u);
    EXPECT_EQ(cl_mxm::direct_chunk_size_bytes(config, true), 80u);
    EXPECT_EQ(cl_mxm::direct_chunk_size_bytes(config, false), 64u);

    const auto config64 = make_chunk_config(64u);
    EXPECT_EQ(cl_mxm::make_chunk_layout(config64).index_bytes, 8u);
    EXPECT_EQ(cl_mxm::chunk_size_bytes(config64, 3u, true), 96u);
    EXPECT_EQ(cl_mxm::chunk_size_bytes(config64, 3u, false), 80u);

    CLProgramBuilder builder;
    cl_mxm::setup_chunk_builder(builder, config)
            .set_name("chunk_host_wrapper_test")
            .acquire();
    const auto& program = builder.get_program();
    ASSERT_TRUE(program);
    ASSERT_EQ(program->get_defines_count(), 2u);
    EXPECT_EQ(program->get_define(0).first, "CHUNK_VALUE_TYPE");
    EXPECT_EQ(program->get_define(0).second, "int");
    EXPECT_EQ(program->get_define(1).first, "CHUNK_INDEX_BITS");
    EXPECT_EQ(program->get_define(1).second, "32");
    EXPECT_NE(program->get_source().find(source_chunk), std::string::npos);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
