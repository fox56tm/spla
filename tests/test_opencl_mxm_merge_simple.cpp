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
#include <opencl/generated/auto_mxm_merge_simple.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

using uint = spla::uint;

namespace {

    constexpr uint kThreads           = 4u;
    constexpr uint kInputElements     = 4u;
    constexpr uint kElementsPerThread = 2u * kInputElements;
    constexpr uint kChunkHeaderBytes  = 32u;
    constexpr uint kChunkPrefixBytes  = 16u;
    constexpr uint kChunkMemberOffset = 24u;
    constexpr uint kIndexBytes        = 4u;
    constexpr uint kValueBytes        = 4u;
    constexpr uint kChunkFailPool     = 0x1u;
    constexpr uint kChunkFailPointers = 0x2u;

    struct MergeConfig {
        uint key_bits  = 32u;
        uint col_bits  = 30u;
        uint sort_bits = 32u;
    };

    struct ChunkSpec {
        uint                      first_count = 0u;
        uint                      sort_key    = 0u;
        bool                      front       = true;
        std::vector<uint>         indices;
        std::vector<std::int32_t> values;

        uint num() const { return static_cast<uint>(indices.size()); }
        uint last_count() const { return num() - first_count; }
    };

    struct RowSpec {
        uint      row = 0u;
        ChunkSpec first;
        ChunkSpec second;
    };

    struct ExpectedRow {
        uint                      row = 0u;
        std::vector<uint>         indices;
        std::vector<std::int32_t> values;
    };

    struct RunCase {
        std::vector<uint>    block_offsets;
        std::vector<RowSpec> rows;
        std::vector<uint>    handled;
        MergeConfig          config;
        uint                 pointer_capacity = 0u;
        uint                 pool_extra       = 4096u;
    };

    struct RunResult {
        uint                       flag          = 0u;
        uint                       pointer_alloc = 0u;
        uint                       pointer_pos   = 0u;
        std::vector<uint>          handled;
        std::vector<uint>          row_counts;
        std::vector<std::uint64_t> pointers;
        std::vector<unsigned char> pool;
        std::vector<uint>          chunk_alloc;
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
    cl::Buffer make_buffer(cl::CommandQueue& queue, std::size_t count) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, count * sizeof(T));
    }

    template<typename T>
    cl::Buffer make_initial_buffer(cl::CommandQueue& queue, const std::vector<T>& values, std::size_t slots = 0u) {
        const std::size_t count = std::max<std::size_t>(values.size(), slots);
        std::vector<T>    data(count, T{});
        if (!values.empty()) {
            std::copy(values.begin(), values.end(), data.begin());
        }
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          count * sizeof(T),
                          data.data());
    }

    template<typename T>
    std::vector<T> read_buffer(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
        std::vector<T> result(count, T{});
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0u, count * sizeof(T), result.data());
        return result;
    }

    uint chunk_bytes(uint entries) {
        return (kChunkPrefixBytes + kChunkHeaderBytes + entries * (kValueBytes + kIndexBytes) + 15u) &
               ~15u;
    }

    void write_u32(std::vector<unsigned char>& pool, std::size_t offset, uint value) {
        std::memcpy(pool.data() + offset, &value, sizeof(uint));
    }

    void write_u64(std::vector<unsigned char>& pool, std::size_t offset, std::uint64_t value) {
        std::memcpy(pool.data() + offset, &value, sizeof(std::uint64_t));
    }

    void write_i32(std::vector<unsigned char>& pool, std::size_t offset, std::int32_t value) {
        std::memcpy(pool.data() + offset, &value, sizeof(std::int32_t));
    }

    uint read_u32(const std::vector<unsigned char>& pool, std::size_t offset) {
        uint value = 0u;
        std::memcpy(&value, pool.data() + offset, sizeof(uint));
        return value;
    }

    std::int32_t read_i32(const std::vector<unsigned char>& pool, std::size_t offset) {
        std::int32_t value = 0;
        std::memcpy(&value, pool.data() + offset, sizeof(std::int32_t));
        return value;
    }

    void place_chunk(std::vector<unsigned char>& pool, uint offset, const RowSpec& row, const ChunkSpec& chunk) {
        write_u32(pool, offset, row.row);
        write_u32(pool, offset + 4u, chunk.num());
        write_u32(pool, offset + 8u, chunk.front ? 0u : chunk.last_count());
        write_u32(pool, offset + 12u, chunk.front ? chunk.first_count : 0u);
        write_u32(pool, offset + 16u, chunk.sort_key);
        for (uint i = 0u; i < chunk.num(); ++i) {
            write_i32(pool, offset + kChunkMemberOffset + i * kValueBytes, chunk.values[i]);
            write_u32(pool,
                      offset + kChunkMemberOffset + chunk.num() * kValueBytes + i * kIndexBytes,
                      chunk.indices[i]);
        }
    }

    std::vector<ExpectedRow> expected_rows(const RunCase& test) {
        std::vector<ExpectedRow> result;
        for (const RowSpec& row : test.rows) {
            struct Entry {
                uint         column;
                std::int32_t value;
            };
            std::vector<Entry> entries;
            for (const ChunkSpec* chunk : {&row.first, &row.second}) {
                const uint begin = chunk->front ? 0u : chunk->first_count;
                const uint end   = chunk->front ? chunk->first_count : chunk->num();
                for (uint i = begin; i < end; ++i) {
                    entries.push_back({chunk->indices[i], chunk->values[i]});
                }
            }
            if (entries.empty()) {
                result.push_back({row.row, {}, {}});
                continue;
            }

            const uint min_column = std::min_element(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
                                        return a.column < b.column;
                                    })->column;
            std::stable_sort(entries.begin(), entries.end(), [min_column](const Entry& a, const Entry& b) {
                return (static_cast<std::uint64_t>(a.column) - min_column) <
                       (static_cast<std::uint64_t>(b.column) - min_column);
            });

            ExpectedRow expected;
            expected.row = row.row;
            for (const Entry& entry : entries) {
                if (!expected.indices.empty() && expected.indices.back() == entry.column) {
                    expected.values.back() += entry.value;
                } else {
                    expected.indices.push_back(entry.column);
                    expected.values.push_back(entry.value);
                }
            }
            result.push_back(expected);
        }
        return result;
    }

    std::vector<std::size_t> processed_indices(const RunCase& test) {
        std::vector<std::size_t> indices;
        for (std::size_t block = 0u; block + 1u < test.block_offsets.size(); ++block) {
            const uint handled = block < test.handled.size() ? test.handled[block] : 0u;
            for (uint i = test.block_offsets[block] + handled; i < test.block_offsets[block + 1u]; ++i) {
                indices.push_back(i);
            }
        }
        return indices;
    }

    RunResult run_case(const RunCase& test) {
        auto*      accelerator = spla::get_acc_cl();
        auto&      queue       = accelerator->get_queue_default();
        auto&      context     = accelerator->get_context();
        const auto blocks      = test.block_offsets.size() - 1u;

        uint row_slots = 1u;
        for (const RowSpec& row : test.rows) {
            row_slots = std::max(row_slots, row.row + 1u);
        }

        uint source_end = kChunkPrefixBytes;
        for (const RowSpec& row : test.rows) {
            source_end += chunk_bytes(row.first.num());
            source_end += chunk_bytes(row.second.num());
        }
        const uint                 pointer_capacity = test.pointer_capacity != 0u ? test.pointer_capacity
                                                                                  : static_cast<uint>(processed_indices(test).size());
        const uint                 pool_bytes       = source_end + test.pool_extra;
        std::vector<unsigned char> pool(pool_bytes, 0u);

        uint                       offset = kChunkPrefixBytes;
        std::vector<std::uint64_t> heads(row_slots, 0u);
        for (std::size_t i = 0u; i < test.rows.size(); ++i) {
            const RowSpec& row          = test.rows[i];
            const uint     first_offset = offset;
            offset += chunk_bytes(row.first.num());
            const uint second_offset = offset;
            offset += chunk_bytes(row.second.num());

            place_chunk(pool, first_offset, row, row.first);
            place_chunk(pool, second_offset, row, row.second);

            const std::uint64_t next = static_cast<std::uint64_t>(second_offset) | (row.second.front ? 2ul : 0ul);
            write_u64(pool,
                      first_offset - (row.first.front ? kChunkPrefixBytes : 8u),
                      next);
            heads[row.row] = first_offset | (row.first.front ? 2u : 0u);
        }

        std::vector<uint> shared_row_ids(test.rows.size());
        for (std::size_t i = 0u; i < test.rows.size(); ++i) {
            shared_row_ids[i] = test.rows[i].row;
        }

        auto g_block_offsets = make_initial_buffer<uint>(queue, test.block_offsets);
        auto g_shared_rows   = make_initial_buffer<uint>(queue, shared_row_ids);
        auto g_heads         = make_initial_buffer<std::uint64_t>(queue, heads);
        auto g_pool          = cl::Buffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, pool.size(), pool.data());
        auto g_chunk_alloc   = make_initial_buffer<uint>(queue, std::vector<uint>{source_end});
        auto g_pointers      = make_buffer<std::uint64_t>(queue, pointer_capacity);
        auto g_pointer_alloc = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        auto g_flag          = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        auto g_handled       = make_initial_buffer<uint>(queue, test.handled, blocks);
        auto g_pointer_pos   = make_initial_buffer<uint>(queue, std::vector<uint>{0u});

        auto g_row_counts = make_initial_buffer<uint>(queue, {}, row_slots);

        std::string            source(source_mxm_merge_simple);
        spla::CLProgramBuilder builder;
        builder.set_name("mxm_merge_simple_test")
                .add_define("MS_THREADS", static_cast<int>(kThreads))
                .add_define("MS_ELEMENTS_PER_THREAD", static_cast<int>(kElementsPerThread))
                .add_define("MS_KEY_BITS", static_cast<int>(test.config.key_bits))
                .add_define("MS_COL_BITS", static_cast<int>(test.config.col_bits))
                .add_define("MS_VALUE_TYPE", "int")
                .add_define("MS_INDEX_TYPE", "uint")
                .add_define("MS_ADDITIVE_IDENTITY", "0")
                .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                .add_op("MS_ADD", spla::PLUS_INT)
                .set_source(source.c_str())
                .acquire();

        auto kernel = builder.make_kernel("spla_mxm_merge_simple_kernel");
        kernel.setArg(0, g_block_offsets);
        kernel.setArg(1, g_shared_rows);
        kernel.setArg(2, g_heads);
        kernel.setArg(3, g_row_counts);
        kernel.setArg(4, g_pool);
        kernel.setArg(5, g_chunk_alloc);
        kernel.setArg(6, pool_bytes);
        kernel.setArg(7, g_pointers);
        kernel.setArg(8, g_pointer_alloc);
        kernel.setArg(9, pointer_capacity);
        kernel.setArg(10, g_flag);
        kernel.setArg(11, g_handled);
        kernel.setArg(12, 0u);
        kernel.setArg(13, g_pointer_pos);
        kernel.setArg(14, test.config.sort_bits);

        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(kThreads * blocks),
                                   cl::NDRange(kThreads));

        RunResult result;
        result.flag          = read_buffer<uint>(queue, g_flag, 1u)[0];
        result.pointer_alloc = read_buffer<uint>(queue, g_pointer_alloc, 1u)[0];
        result.pointer_pos   = read_buffer<uint>(queue, g_pointer_pos, 1u)[0];
        result.handled       = read_buffer<uint>(queue, g_handled, blocks);
        result.row_counts    = read_buffer<uint>(queue, g_row_counts, row_slots);
        result.pointers      = read_buffer<std::uint64_t>(queue, g_pointers, pointer_capacity);
        result.pool          = read_buffer<unsigned char>(queue, g_pool, pool_bytes);
        result.chunk_alloc   = read_buffer<uint>(queue, g_chunk_alloc, 1u);
        return result;
    }

    void expect_output(const RunResult& result, const RunCase& test) {
        ASSERT_EQ(result.flag, 0u);
        const auto indices  = processed_indices(test);
        const auto expected = expected_rows(test);
        ASSERT_EQ(result.pointer_alloc, indices.size());

        for (std::size_t i = 0u; i < indices.size(); ++i) {
            const ExpectedRow& row    = expected[indices[i]];
            uint               offset = 0xffffffffu;
            bool               found  = false;
            for (std::size_t p = 0u; p < result.pointers.size(); ++p) {
                const uint candidate = static_cast<uint>(result.pointers[p]);
                if (candidate + kChunkHeaderBytes > result.pool.size()) {
                    continue;
                }
                if (read_u32(result.pool, candidate) == row.row) {
                    offset = candidate;
                    found  = true;
                    break;
                }
            }
            ASSERT_TRUE(found);
            EXPECT_EQ(read_u32(result.pool, offset + 4u), row.indices.size());
            EXPECT_EQ(result.row_counts[row.row], row.indices.size());
            for (std::size_t j = 0u; j < row.indices.size(); ++j) {
                const std::size_t value_offset = offset + kChunkMemberOffset + j * kValueBytes;
                const std::size_t index_offset = offset + kChunkMemberOffset + row.indices.size() * kValueBytes +
                                                 j * kIndexBytes;
                EXPECT_EQ(read_i32(result.pool, value_offset), row.values[j]);
                EXPECT_EQ(read_u32(result.pool, index_offset), row.indices[j]);
            }
        }
    }

    ChunkSpec make_chunk(std::vector<uint> indices, std::vector<std::int32_t> values, uint first_count, uint sort_key, bool front) {
        ChunkSpec chunk;
        chunk.indices     = std::move(indices);
        chunk.values      = std::move(values);
        chunk.first_count = first_count;
        chunk.sort_key    = sort_key;
        chunk.front       = front;
        return chunk;
    }

}// namespace

TEST(mxm_merge_simple, combines_rows_across_blocks) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 2u, 3u};
    test.handled       = {0u, 0u};
    test.rows          = {
            {0u,
                      make_chunk({100u, 101u, 104u}, {1, 2, 3}, 2u, 10u, true),
                      make_chunk({101u, 105u}, {10, 20}, 1u, 1u, false)},
            {1u,
                      make_chunk({50u, 55u}, {7, 8}, 1u, 20u, false),
                      make_chunk({55u, 60u}, {9, 11}, 2u, 21u, true)},
            {2u,
                      make_chunk({1u, 2u}, {4, 5}, 1u, 30u, true),
                      make_chunk({2u, 3u}, {6, 7}, 1u, 31u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
    EXPECT_EQ(result.handled, std::vector<uint>({2u, 1u}));
}

TEST(mxm_merge_simple, combines_rows_with_64bit_sort) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 2u};
    test.handled       = {0u};
    test.config        = {64u, 32u, 35u};
    test.rows          = {
            {3u,
                      make_chunk({0xfffffff0u, 0xfffffff5u}, {2, 4}, 1u, 1u, true),
                      make_chunk({0xfffffff5u, 0xfffffffeu}, {6, 8}, 1u, 2u, false)},
            {5u,
                      make_chunk({100u, 200u}, {3, 5}, 1u, 3u, false),
                      make_chunk({200u, 300u}, {7, 9}, 1u, 4u, true)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, reports_chunk_pool_failure) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.rows          = {
            {4u,
                      make_chunk({10u, 20u}, {1, 2}, 2u, 1u, true),
                      make_chunk({20u, 30u}, {3, 4}, 1u, 2u, false)},
    };
    test.pool_extra = 8u;

    const RunResult result = run_case(test);
    EXPECT_EQ(result.flag & kChunkFailPool, kChunkFailPool);
    EXPECT_EQ(result.pointer_alloc, 0u);
    EXPECT_EQ(result.handled, std::vector<uint>({0u}));
}

TEST(mxm_merge_simple, reports_chunk_pointer_failure) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets    = {0u, 3u};
    test.handled          = {0u};
    test.pointer_capacity = 1u;
    test.rows             = {
            {1u,
                         make_chunk({10u}, {1}, 1u, 1u, true),
                         make_chunk({11u}, {2}, 1u, 2u, false)},
            {2u,
                         make_chunk({20u}, {3}, 1u, 3u, true),
                         make_chunk({21u}, {4}, 1u, 4u, false)},
            {3u,
                         make_chunk({30u}, {5}, 1u, 5u, true),
                         make_chunk({31u}, {6}, 1u, 6u, false)},
    };

    const RunResult result = run_case(test);
    EXPECT_EQ(result.flag & kChunkFailPointers, kChunkFailPointers);
    EXPECT_EQ(result.pointer_alloc, 3u);
    EXPECT_EQ(result.pointer_pos, 0u);
    EXPECT_EQ(result.handled, std::vector<uint>({0u}));
}

TEST(mxm_merge_simple, tracks_restart_progress) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 3u};
    test.handled       = {1u};
    test.rows          = {
            {0u,
                      make_chunk({1u}, {1}, 1u, 1u, true),
                      make_chunk({2u}, {2}, 1u, 2u, false)},
            {1u,
                      make_chunk({3u, 4u}, {3, 4}, 1u, 3u, true),
                      make_chunk({4u, 5u}, {5, 6}, 1u, 4u, false)},
            {2u,
                      make_chunk({7u}, {7}, 1u, 5u, false),
                      make_chunk({8u}, {8}, 1u, 6u, true)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
    EXPECT_EQ(result.handled, std::vector<uint>({3u}));
}

SPLA_GTEST_MAIN_WITH_FINALIZE
