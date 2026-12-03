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
                                              const uint       pool_bytes,
                                              const uint       segment) {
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
                                                  1,
                                                  segment);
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

    constexpr std::size_t   kSharedPoolBytes = 8192u;
    constexpr uint          kSharedRow       = 7u;
    constexpr uint          kConcurrentRows  = 64u;
    constexpr std::uint64_t kFrontSentinel   = 0xDEADBEEFCAFEBABEull;
    constexpr std::uint64_t kBackSentinel    = 0x0123456789ABCDEFull;

    const char kSharedRowDecisionKernelSource[] = R"(
__kernel void spla_chunk_shared_row_decision_kernel(__global const ulong* g_next,
                                                    __global const uint*  g_force,
                                                    __global const uint*  g_cas,
                                                    __global uint*        g_out) {
    const int id = (int) get_global_id(0);
    g_out[id] = (uint) spla_chunk_shared_row_should_add_list(g_next[id], (int) g_force[id], (int) g_cas[id]);
}
)";

    const char kSharedRowKernelSource[] = R"(
__kernel void spla_chunk_shared_row_kernel(__global uchar* g_pool,
                                           __global ulong* g_heads,
                                           __global uint*  g_tracker,
                                           __global uint*  g_alloc,
                                           __global ulong* g_out_head,
                                           __global ulong* g_out_front,
                                           __global ulong* g_out_back,
                                           __global uint*  g_out_tracker,
                                           __global uint*  g_out_alloc,
                                           const uint      row,
                                           const ulong     new_offset,
                                           const int       first_row,
                                           const int       force) {
    __global uchar* header = spla_chunk_header(g_pool, (uint) new_offset);
    spla_chunk_write_next_front(header, 0xDEADBEEFCAFEBABEul);
    spla_chunk_write_next_back(header, 0x0123456789ABCDEFull);

    spla_chunk_add_potentially_shared_row(row, g_pool, new_offset, first_row, g_heads, g_tracker, g_alloc, force);

    g_out_head[0]    = g_heads[row];
    g_out_front[0]   = spla_chunk_read_next_front(header);
    g_out_back[0]    = spla_chunk_read_next_back(header);
    g_out_tracker[0] = g_tracker[0];
    g_out_alloc[0]   = g_alloc[0];
}
)";

    const char kSharedRowConcurrentKernelSource[] = R"(
__kernel void spla_chunk_shared_row_concurrent_kernel(__global uchar* g_pool,
                                                      __global ulong* g_heads,
                                                      __global uint*  g_tracker,
                                                      __global uint*  g_alloc,
                                                      const uint      row,
                                                      const uint      count) {
    const int id = (int) get_global_id(0);
    if (id >= (int) count) {
        return;
    }
    const ulong offset = 64ul + (ulong) id * 64ul;
    spla_chunk_place(g_pool, (uint) offset, 0u, (ChunkIndex) row, 0u, 0u, (ChunkSortType) id);
    spla_chunk_add_potentially_shared_row(row, g_pool, offset, (id & 1) == 0 ? 1 : 0, g_heads, g_tracker, g_alloc, 0);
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

    CompleteCaseResult run_complete_case(const uint capacity, const uint pool_bytes, const uint work_items, const uint segment = 0u) {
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
        kernel.setArg(9, segment);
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

    bool has_int64_base_atomics() {
        auto* accelerator = spla::get_acc_cl();
        if (accelerator == nullptr) {
            return false;
        }
        const std::string extensions = accelerator->get_device().getInfo<CL_DEVICE_EXTENSIONS>();
        return extensions.find("cl_khr_int64_base_atomics") != std::string::npos;
    }

    std::uint64_t read_u64(const std::vector<unsigned char>& bytes, const std::size_t offset) {
        std::uint64_t value = 0;
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        return value;
    }

    cl::Kernel make_shared_row_kernel(const char* source, const char* name) {
        const auto        config         = make_chunk_config(32u);
        const std::string program_source = std::string(source_chunk) + source;
        CLProgramBuilder  builder;
        cl_mxm::setup_chunk_builder(builder, config)
                .set_name(name)
                .set_source(program_source.c_str())
                .acquire();
        return builder.make_kernel(name);
    }

    std::vector<uint> run_shared_row_decision(const std::vector<std::uint64_t>& next,
                                              const std::vector<uint>&          force,
                                              const std::vector<uint>&          cas) {
        auto& queue        = spla::get_acc_cl()->get_queue_default();
        auto  next_buffer  = make_input_buffer<std::uint64_t>(queue, next);
        auto  force_buffer = make_input_buffer<uint>(queue, force);
        auto  cas_buffer   = make_input_buffer<uint>(queue, cas);
        auto  out          = make_buffer<uint>(queue, next.size());

        auto kernel = make_shared_row_kernel(kSharedRowDecisionKernelSource, "spla_chunk_shared_row_decision_kernel");
        kernel.setArg(0, next_buffer);
        kernel.setArg(1, force_buffer);
        kernel.setArg(2, cas_buffer);
        kernel.setArg(3, out);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(next.size()), cl::NDRange(1u));
        return read_buffer<uint>(queue, out, next.size());
    }

    struct SharedRowCaseResult {
        std::uint64_t head;
        std::uint64_t front;
        std::uint64_t back;
        uint          tracker;
        uint          alloc;
    };

    SharedRowCaseResult run_shared_row_case(const std::uint64_t initial_head,
                                            const std::uint64_t new_offset,
                                            const uint          row,
                                            const int           first_row,
                                            const int           force) {
        auto& queue       = spla::get_acc_cl()->get_queue_default();
        auto  pool        = make_zero_buffer<unsigned char>(queue, kSharedPoolBytes);
        auto  heads       = make_input_buffer<std::uint64_t>(queue, std::vector<std::uint64_t>(32u, initial_head));
        auto  tracker     = make_zero_buffer<uint>(queue, 32u);
        auto  alloc       = make_zero_buffer<uint>(queue, 1u);
        auto  out_head    = make_buffer<std::uint64_t>(queue, 1u);
        auto  out_front   = make_buffer<std::uint64_t>(queue, 1u);
        auto  out_back    = make_buffer<std::uint64_t>(queue, 1u);
        auto  out_tracker = make_buffer<uint>(queue, 1u);
        auto  out_alloc   = make_buffer<uint>(queue, 1u);

        auto kernel = make_shared_row_kernel(kSharedRowKernelSource, "spla_chunk_shared_row_kernel");
        kernel.setArg(0, pool);
        kernel.setArg(1, heads);
        kernel.setArg(2, tracker);
        kernel.setArg(3, alloc);
        kernel.setArg(4, out_head);
        kernel.setArg(5, out_front);
        kernel.setArg(6, out_back);
        kernel.setArg(7, out_tracker);
        kernel.setArg(8, out_alloc);
        kernel.setArg(9, row);
        kernel.setArg(10, new_offset);
        kernel.setArg(11, first_row);
        kernel.setArg(12, force);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1u), cl::NDRange(1u));

        return SharedRowCaseResult{read_buffer<std::uint64_t>(queue, out_head, 1u)[0],
                                   read_buffer<std::uint64_t>(queue, out_front, 1u)[0],
                                   read_buffer<std::uint64_t>(queue, out_back, 1u)[0],
                                   read_buffer<uint>(queue, out_tracker, 1u)[0],
                                   read_buffer<uint>(queue, out_alloc, 1u)[0]};
    }

    struct SharedRowConcurrentResult {
        std::uint64_t              head;
        uint                       alloc;
        std::vector<uint>          tracker;
        std::vector<unsigned char> pool;
    };

    SharedRowConcurrentResult run_shared_row_concurrent() {
        auto& queue   = spla::get_acc_cl()->get_queue_default();
        auto  pool    = make_zero_buffer<unsigned char>(queue, kSharedPoolBytes);
        auto  heads   = make_zero_buffer<std::uint64_t>(queue, 32u);
        auto  tracker = make_zero_buffer<uint>(queue, kConcurrentRows);
        auto  alloc   = make_zero_buffer<uint>(queue, 1u);

        auto kernel = make_shared_row_kernel(kSharedRowConcurrentKernelSource,
                                             "spla_chunk_shared_row_concurrent_kernel");
        kernel.setArg(0, pool);
        kernel.setArg(1, heads);
        kernel.setArg(2, tracker);
        kernel.setArg(3, alloc);
        kernel.setArg(4, kSharedRow);
        kernel.setArg(5, kConcurrentRows);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(kConcurrentRows), cl::NDRange(1u));

        return SharedRowConcurrentResult{read_buffer<std::uint64_t>(queue, heads, 32u)[kSharedRow],
                                         read_buffer<uint>(queue, alloc, 1u)[0],
                                         read_buffer<uint>(queue, tracker, kConcurrentRows),
                                         read_buffer<unsigned char>(queue, pool, kSharedPoolBytes)};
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

TEST(chunk, complete_alloc_packs_segment_and_offset) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const auto result = run_complete_case(2u, 512u, 1u, 5u);

    EXPECT_EQ(result.results, (std::vector<uint>{16u}));
    const std::uint64_t expected_ptr = (5ull << 32) | 16ull;
    EXPECT_EQ(result.pointers[0], expected_ptr);
    EXPECT_EQ(result.pointers[1], 0u);
    EXPECT_EQ(result.pointer_alloc, 1u);
    EXPECT_EQ(result.pointer_pos, 0u);
    EXPECT_EQ(result.status, 0u);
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

TEST(chunk, shared_row_atomics_status) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    EXPECT_EQ(cl_mxm::shared_row_atomics_status(), has_int64_base_atomics() ? Status::Ok : Status::NotImplemented);
}

TEST(chunk, shared_row_decision_branches) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }
    const std::vector<std::uint64_t> next{0ul, 0ul, 0ul, 0x10ul, 0x11ul, 0x11ul};
    const std::vector<uint>          force{0u, 0u, 1u, 0u, 0u, 1u};
    const std::vector<uint>          cas{1u, 0u, 0u, 0u, 0u, 0u};
    const std::vector<uint>          expected{0u, 1u, 1u, 0u, 1u, 1u};
    EXPECT_EQ(run_shared_row_decision(next, force, cas), expected);
}

TEST(chunk, shared_row_publishes_and_links) {
    if (!ensure_opencl() || !has_int64_base_atomics()) {
        GTEST_SKIP() << "OpenCL 64-bit base atomics are not available";
    }

    const auto empty = run_shared_row_case(0ul, 0x40ul, kSharedRow, 0, 0);
    EXPECT_EQ(empty.head, 0x41ul);
    EXPECT_EQ(empty.front, kFrontSentinel);
    EXPECT_EQ(empty.back, 0ul);
    EXPECT_EQ(empty.tracker, 0u);
    EXPECT_EQ(empty.alloc, 0u);

    const auto forced = run_shared_row_case(0ul, 0x80ul, kSharedRow + 2u, 1, 1);
    EXPECT_EQ(forced.head, 0x82ul);
    EXPECT_EQ(forced.front, 0ul);
    EXPECT_EQ(forced.back, kBackSentinel);
    EXPECT_EQ(forced.tracker, kSharedRow + 2u);
    EXPECT_EQ(forced.alloc, 1u);

    const auto pending = run_shared_row_case(0x1001ul, 0xC0ul, kSharedRow + 4u, 0, 0);
    EXPECT_EQ(pending.head, 0xC0ul);
    EXPECT_EQ(pending.front, kFrontSentinel);
    EXPECT_EQ(pending.back, 0x1000ul);
    EXPECT_EQ(pending.tracker, kSharedRow + 4u);
    EXPECT_EQ(pending.alloc, 1u);

    const auto first = run_shared_row_case(0x2002ul, 0x100ul, kSharedRow + 6u, 1, 0);
    EXPECT_EQ(first.head, 0x102ul);
    EXPECT_EQ(first.front, 0x2002ul);
    EXPECT_EQ(first.back, kBackSentinel);
    EXPECT_EQ(first.tracker, 0u);
    EXPECT_EQ(first.alloc, 0u);
}

TEST(chunk, shared_row_concurrent_list) {
    if (!ensure_opencl() || !has_int64_base_atomics()) {
        GTEST_SKIP() << "OpenCL 64-bit base atomics are not available";
    }

    const auto result = run_shared_row_concurrent();
    ASSERT_GE(result.alloc, 1u);
    ASSERT_LE(result.alloc, kConcurrentRows);
    for (uint i = 0u; i < result.alloc; ++i) {
        EXPECT_EQ(result.tracker[i], kSharedRow);
    }

    std::vector<std::uint64_t> offsets;
    std::uint64_t              encoded = result.head;
    for (uint step = 0u; encoded != 0ul && step < kConcurrentRows + 2u; ++step) {
        const std::uint64_t offset = encoded & ~3ul;
        offsets.push_back(offset);
        encoded = (encoded & 2ul) != 0ul ? read_u64(result.pool, static_cast<std::size_t>(offset) - 16u)
                                         : read_u64(result.pool, static_cast<std::size_t>(offset) - 8u);
    }
    EXPECT_EQ(encoded, 0ul);

    std::vector<std::uint64_t> expected;
    for (uint i = 0u; i < kConcurrentRows; ++i) {
        expected.push_back(64ul + static_cast<std::uint64_t>(i) * 64ul);
    }
    std::sort(offsets.begin(), offsets.end());
    EXPECT_EQ(offsets, expected);
}

TEST(chunk, shared_row_multi_segment_pack_and_link) {
    if (!ensure_opencl() || !has_int64_base_atomics()) {
        GTEST_SKIP() << "OpenCL 64-bit base atomics are not available";
    }

    auto*       acc = spla::get_acc_cl();
    std::string src = source_chunk;
    src += R"(
__kernel void test_row_ptr_multi_seg(__global uchar* chunks,
                                     __global ulong* heads,
                                     __global uint*  tracker,
                                     __global uint*  alloc,
                                     __global uint*  out) {
    const uint row = 0u;
    const uint seg1 = 1u;
    const uint off1 = 0x40u;
    const ulong prev_ptr = spla_chunk_pack_row_pointer(seg1, off1, 1) | 1ul;
    heads[row] = prev_ptr;

    spla_chunk_add_potentially_shared_row(row, chunks, 0x80ul, 0, heads, tracker, alloc, 0, 2u);

    const ulong head = heads[row];
    const ulong next = spla_chunk_read_next_back(spla_chunk_header(chunks, 0x80u));
    out[0] = spla_chunk_row_pointer_segment(head);
    out[1] = spla_chunk_row_pointer_offset(head);
    out[2] = (uint)spla_chunk_row_pointer_is_first(head);
    out[3] = spla_chunk_row_pointer_segment(next);
    out[4] = spla_chunk_row_pointer_offset(next);
    out[5] = (uint)spla_chunk_row_pointer_is_first(next);
}
)";

    spla::CLProgramBuilder builder;
    builder.set_name("test_chunk_multi_seg")
            .add_type("CHUNK_VALUE_TYPE", spla::get_ttype<int>().as<spla::Type>())
            .add_define("CHUNK_INDEX_BITS", 32)
            .add_define("CHUNK_MULTI_SEGMENT", 1)
            .set_source(src.c_str())
            .acquire();

    cl::Buffer buf_chunks(acc->get_context(), CL_MEM_READ_WRITE, 256u);
    cl::Buffer buf_heads(acc->get_context(), CL_MEM_READ_WRITE, sizeof(std::uint64_t));
    cl::Buffer buf_tracker(acc->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer buf_alloc(acc->get_context(), CL_MEM_READ_WRITE, sizeof(uint));
    cl::Buffer buf_out(acc->get_context(), CL_MEM_READ_WRITE, 6u * sizeof(uint));

    cl::CommandQueue queue = acc->get_queue_default();
    const uint       zero  = 0u;
    queue.enqueueFillBuffer(buf_chunks, static_cast<unsigned char>(0), 0u, 256u);
    queue.enqueueFillBuffer(buf_alloc, zero, 0u, sizeof(uint));

    auto kernel = builder.make_kernel("test_row_ptr_multi_seg");
    kernel.setArg(0, buf_chunks);
    kernel.setArg(1, buf_heads);
    kernel.setArg(2, buf_tracker);
    kernel.setArg(3, buf_alloc);
    kernel.setArg(4, buf_out);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1), cl::NDRange(1));

    std::vector<uint> out(6u, 0u);
    uint              alloc_val   = 0u;
    uint              tracker_val = 99u;
    queue.enqueueReadBuffer(buf_out, CL_TRUE, 0u, 6u * sizeof(uint), out.data());
    queue.enqueueReadBuffer(buf_alloc, CL_TRUE, 0u, sizeof(uint), &alloc_val);
    queue.enqueueReadBuffer(buf_tracker, CL_TRUE, 0u, sizeof(uint), &tracker_val);

    EXPECT_EQ(out[0], 2u);
    EXPECT_EQ(out[1], 0x80u);
    EXPECT_EQ(out[2], 0u);
    EXPECT_EQ(out[3], 1u);
    EXPECT_EQ(out[4], 0x40u);
    EXPECT_EQ(out[5], 1u);
    EXPECT_EQ(alloc_val, 1u);
    EXPECT_EQ(tracker_val, 0u);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
