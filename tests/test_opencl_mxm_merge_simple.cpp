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

#include <opencl/cl_mxm_merge_simple.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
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
        uint key_bits                  = 32u;
        uint threads                   = kThreads;
        uint input_elements_per_thread = kInputElements;
    };

    enum class AddMode {
        Sum,
        SumFloat,
        Min,
        Concat
    };

    struct ChunkSpec {
        uint               first_count = 0u;
        uint               sort_key    = 0u;
        bool               front       = true;
        std::vector<uint>  indices;
        std::vector<float> values;

        uint num() const { return static_cast<uint>(indices.size()); }
        uint last_count() const { return num() - first_count; }
    };

    struct RowSpec {
        uint      row = 0u;
        ChunkSpec first;
        ChunkSpec second;
    };

    struct ExpectedRow {
        uint               row = 0u;
        std::vector<uint>  indices;
        std::vector<float> values;
    };

    struct RunCase {
        std::vector<uint>    block_offsets;
        std::vector<RowSpec> rows;
        std::vector<uint>    handled;
        MergeConfig          config;
        AddMode              add_mode            = AddMode::Sum;
        uint                 restart_offset      = 0u;
        uint                 initial_run_flag    = 0u;
        uint                 pointer_alloc_value = 0u;
        uint                 pointer_pos_value   = 0u;
        uint                 pointer_capacity    = 0u;
        uint                 pool_extra          = 4096u;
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

    struct RunSemiring {
        spla::ref_ptr<spla::Type>     value_type;
        spla::ref_ptr<spla::OpBinary> add_op;
        std::string                   additive_identity;
    };

    bool uses_float_values(AddMode mode) {
        return mode == AddMode::SumFloat;
    }

    RunSemiring make_semiring(AddMode mode) {
        if (mode == AddMode::SumFloat) {
            return {spla::FLOAT, spla::PLUS_FLOAT, "0"};
        }
        if (mode == AddMode::Min) {
            return {spla::INT,
                    spla::OpBinary::make_int("merge_simple_min_int",
                                             "(int a, int b) { return a < b ? a : b; }",
                                             [](int a, int b) { return std::min(a, b); }),
                    "2147483647"};
        }
        if (mode == AddMode::Concat) {
            return {spla::INT,
                    spla::OpBinary::make_int("merge_simple_concat_int",
                                             "(int a, int b) { return 10 * a + b; }",
                                             [](int a, int b) { return 10 * a + b; }),
                    "0"};
        }
        return {spla::INT, spla::PLUS_INT, "0"};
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

    void write_value(std::vector<unsigned char>& pool, std::size_t offset, float value, AddMode mode) {
        if (uses_float_values(mode)) {
            std::memcpy(pool.data() + offset, &value, sizeof(float));
            return;
        }
        const auto integer = static_cast<std::int32_t>(value);
        std::memcpy(pool.data() + offset, &integer, sizeof(std::int32_t));
    }

    uint read_u32(const std::vector<unsigned char>& pool, std::size_t offset) {
        uint value = 0u;
        std::memcpy(&value, pool.data() + offset, sizeof(uint));
        return value;
    }

    float read_value(const std::vector<unsigned char>& pool, std::size_t offset, AddMode mode) {
        if (uses_float_values(mode)) {
            float value = 0.0f;
            std::memcpy(&value, pool.data() + offset, sizeof(float));
            return value;
        }
        std::int32_t value = 0;
        std::memcpy(&value, pool.data() + offset, sizeof(std::int32_t));
        return static_cast<float>(value);
    }

    void place_chunk(std::vector<unsigned char>& pool, uint offset, const RowSpec& row, const ChunkSpec& chunk, AddMode mode) {
        write_u32(pool, offset, row.row);
        write_u32(pool, offset + 4u, chunk.num());
        write_u32(pool, offset + 8u, chunk.front ? 0u : chunk.last_count());
        write_u32(pool, offset + 12u, chunk.front ? chunk.first_count : 0u);
        write_u32(pool, offset + 16u, chunk.sort_key);
        for (uint i = 0u; i < chunk.num(); ++i) {
            write_value(pool, offset + kChunkMemberOffset + i * kValueBytes, chunk.values[i], mode);
            write_u32(pool,
                      offset + kChunkMemberOffset + chunk.num() * kValueBytes + i * kIndexBytes,
                      chunk.indices[i]);
        }
    }

    std::vector<ExpectedRow> expected_rows(const RunCase& test) {
        std::vector<ExpectedRow> result;
        for (const RowSpec& row : test.rows) {
            struct Entry {
                uint  column;
                float value;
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
            const auto add = [mode = test.add_mode](float a, float b) {
                if (mode == AddMode::Min) {
                    return std::min(a, b);
                }
                if (mode == AddMode::Concat) {
                    return 10.0f * a + b;
                }
                return a + b;
            };

            ExpectedRow expected;
            expected.row = row.row;
            for (const Entry& entry : entries) {
                if (!expected.indices.empty() && expected.indices.back() == entry.column) {
                    expected.values.back() = add(expected.values.back(), entry.value);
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
            const std::size_t slot    = test.restart_offset + block;
            const uint        handled = slot < test.handled.size() ? test.handled[slot] : 0u;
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

            place_chunk(pool, first_offset, row, row.first, test.add_mode);
            place_chunk(pool, second_offset, row, row.second, test.add_mode);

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
        auto g_pointer_alloc = make_initial_buffer<uint>(queue, std::vector<uint>{test.pointer_alloc_value});
        auto g_flag          = make_initial_buffer<uint>(queue, std::vector<uint>{test.initial_run_flag});
        auto g_handled       = make_initial_buffer<uint>(queue, test.handled, blocks + test.restart_offset);
        auto g_pointer_pos   = make_initial_buffer<uint>(queue, std::vector<uint>{test.pointer_pos_value});

        auto g_row_counts = make_initial_buffer<uint>(queue, {}, row_slots);

        const RunSemiring semiring = make_semiring(test.add_mode);

        spla::cl_mxm::MergeSimpleConfig config;
        config.threads                   = test.config.threads;
        config.input_elements_per_thread = test.config.input_elements_per_thread;
        config.key_bits                  = test.config.key_bits;
        config.value_type                = semiring.value_type;
        config.add_op                    = semiring.add_op;
        config.additive_identity         = semiring.additive_identity;

        spla::cl_mxm::MergeSimpleBuffers buffers;
        buffers.block_offsets          = g_block_offsets;
        buffers.shared_rows            = g_shared_rows;
        buffers.output_row_list_heads  = g_heads;
        buffers.output_row_count       = g_row_counts;
        buffers.chunks                 = g_pool;
        buffers.chunk_alloc            = g_chunk_alloc;
        buffers.chunks_pointers        = g_pointers;
        buffers.chunk_pointer_alloc    = g_pointer_alloc;
        buffers.run_flag               = g_flag;
        buffers.shared_rows_handled    = g_handled;
        buffers.chunk_pointer_pos      = g_pointer_pos;
        buffers.block_count            = static_cast<uint>(blocks);
        buffers.shared_row_count       = static_cast<uint>(test.rows.size());
        buffers.row_slots              = row_slots;
        buffers.chunk_size             = pool_bytes;
        buffers.chunk_pointer_capacity = pointer_capacity;
        buffers.restart_offset         = test.restart_offset;

        EXPECT_EQ(spla::cl_mxm::merge_simple(queue, config, buffers), spla::Status::Ok);

        RunResult result;
        result.flag          = read_buffer<uint>(queue, g_flag, 1u)[0];
        result.pointer_alloc = read_buffer<uint>(queue, g_pointer_alloc, 1u)[0];
        result.pointer_pos   = read_buffer<uint>(queue, g_pointer_pos, 1u)[0];
        result.handled       = read_buffer<uint>(queue, g_handled, blocks + test.restart_offset);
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
                EXPECT_FLOAT_EQ(read_value(result.pool, value_offset, test.add_mode), row.values[j]);
                EXPECT_EQ(read_u32(result.pool, index_offset), row.indices[j]);
            }
        }
    }

    ChunkSpec make_chunk(std::vector<uint> indices, std::vector<float> values, uint first_count, uint sort_key, bool front) {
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
    test.block_offsets   = {0u, 2u};
    test.handled         = {0u};
    test.config.key_bits = 64u;
    test.rows            = {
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

TEST(mxm_merge_simple, derives_config_from_generic_types) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto*                           accelerator = spla::get_acc_cl();
    spla::cl_mxm::MergeSimpleLimits limits{accelerator->get_max_wgs(),
                                           accelerator->get_max_local_mem(),
                                           accelerator->get_num_of_mem_banks(),
                                           accelerator->get_wave_size()};

    spla::cl_mxm::MergeSimpleConfig config;
    config.threads                   = kThreads;
    config.input_elements_per_thread = kInputElements;
    config.key_bits                  = 32u;
    config.value_type                = spla::INT;
    config.add_op                    = spla::PLUS_INT;
    config.additive_identity         = "0";

    EXPECT_EQ(spla::cl_mxm::merge_simple_elements_per_thread(config), kElementsPerThread);
    EXPECT_EQ(spla::cl_mxm::merge_simple_col_bits(config), 30u);
    EXPECT_EQ(spla::cl_mxm::merge_simple_sort_bits(config), 32u);
    EXPECT_GT(spla::cl_mxm::merge_simple_local_memory_bytes(config, limits), 0u);
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::Ok);

    config.key_bits = 64u;
    EXPECT_EQ(spla::cl_mxm::merge_simple_col_bits(config), 32u);
    EXPECT_EQ(spla::cl_mxm::merge_simple_sort_bits(config), 35u);
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::Ok);
}

TEST(mxm_merge_simple, rejects_invalid_configs) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto*                           accelerator = spla::get_acc_cl();
    spla::cl_mxm::MergeSimpleLimits limits{accelerator->get_max_wgs(),
                                           accelerator->get_max_local_mem(),
                                           accelerator->get_num_of_mem_banks(),
                                           accelerator->get_wave_size()};

    auto valid = []() {
        spla::cl_mxm::MergeSimpleConfig config;
        config.threads                   = kThreads;
        config.input_elements_per_thread = kInputElements;
        config.key_bits                  = 32u;
        config.value_type                = spla::INT;
        config.add_op                    = spla::PLUS_INT;
        config.additive_identity         = "0";
        return config;
    };

    auto config                      = valid();
    config.input_elements_per_thread = 5u;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    config          = valid();
    config.key_bits = 16u;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    config         = valid();
    config.threads = 3u;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    config            = valid();
    config.value_type = spla::FLOAT;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    config        = valid();
    config.add_op = spla::ref_ptr<spla::OpBinary>();
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    config                   = valid();
    config.additive_identity = "";
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(config, limits), spla::Status::InvalidArgument);

    spla::cl_mxm::MergeSimpleLimits small = limits;
    small.max_local_mem                   = 1u;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(valid(), small), spla::Status::InvalidArgument);
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_config(valid(), spla::cl_mxm::MergeSimpleLimits{}),
              spla::Status::NoAcceleration);
}

TEST(mxm_merge_simple, rejects_invalid_buffers) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto& queue  = spla::get_acc_cl()->get_queue_default();
    auto  config = []() {
        spla::cl_mxm::MergeSimpleConfig result;
        result.threads                   = kThreads;
        result.input_elements_per_thread = kInputElements;
        result.key_bits                  = 32u;
        result.value_type                = spla::INT;
        result.add_op                    = spla::PLUS_INT;
        result.additive_identity         = "0";
        return result;
    }();

    spla::cl_mxm::MergeSimpleBuffers buffers;
    buffers.block_offsets          = make_initial_buffer<uint>(queue, {0u, 1u, 2u});
    buffers.shared_rows            = make_initial_buffer<uint>(queue, {0u});
    buffers.output_row_list_heads  = make_buffer<std::uint64_t>(queue, 1u);
    buffers.output_row_count       = make_initial_buffer<uint>(queue, {0u});
    buffers.chunks                 = make_buffer<unsigned char>(queue, 16u);
    buffers.chunk_alloc            = make_initial_buffer<uint>(queue, {16u});
    buffers.chunks_pointers        = make_buffer<std::uint64_t>(queue, 1u);
    buffers.chunk_pointer_alloc    = make_initial_buffer<uint>(queue, {0u});
    buffers.run_flag               = make_initial_buffer<uint>(queue, {0u});
    buffers.shared_rows_handled    = make_initial_buffer<uint>(queue, {0u});
    buffers.chunk_pointer_pos      = make_initial_buffer<uint>(queue, {0u});
    buffers.block_count            = 1u;
    buffers.shared_row_count       = 1u;
    buffers.row_slots              = 1u;
    buffers.chunk_size             = 16u;
    buffers.chunk_pointer_capacity = 1u;

    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_buffers(config, buffers), spla::Status::Ok);

    auto bad_pool       = buffers;
    bad_pool.chunk_size = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_buffers(config, bad_pool), spla::Status::InvalidArgument);

    auto bad_rows        = buffers;
    bad_rows.shared_rows = cl::Buffer();
    EXPECT_EQ(spla::cl_mxm::validate_merge_simple_buffers(config, bad_rows), spla::Status::InvalidArgument);
}

TEST(mxm_merge_simple, supports_custom_int_min_semiring) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.add_mode      = AddMode::Min;
    test.rows          = {
            {0u,
                      make_chunk({10u, 20u}, {5.0f, 1.0f}, 1u, 1u, true),
                      make_chunk({20u, 30u}, {4.0f, 2.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, supports_float_plus_semiring) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.add_mode      = AddMode::SumFloat;
    test.rows          = {
            {0u,
                      make_chunk({10u, 20u}, {1.5f, 2.5f}, 1u, 1u, true),
                      make_chunk({20u, 30u}, {0.5f, 4.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, reports_combined_failure_bits) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets    = {0u, 1u};
    test.handled          = {0u};
    test.initial_run_flag = kChunkFailPointers;
    test.pool_extra       = 8u;
    test.rows             = {
            {0u,
                         make_chunk({10u, 20u}, {1.0f, 2.0f}, 2u, 1u, true),
                         make_chunk({20u, 30u}, {3.0f, 4.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    EXPECT_EQ(result.flag, kChunkFailPool | kChunkFailPointers);
    EXPECT_EQ(result.handled, std::vector<uint>({0u}));
}

TEST(mxm_merge_simple, reports_pointer_failure_past_capacity) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets       = {0u, 3u};
    test.handled             = {0u};
    test.pointer_capacity    = 1u;
    test.pointer_alloc_value = 5u;
    test.pointer_pos_value   = 0xdeadbeefu;
    test.rows                = {
            {1u,
                            make_chunk({10u}, {1.0f}, 1u, 1u, true),
                            make_chunk({11u}, {2.0f}, 1u, 2u, false)},
            {2u,
                            make_chunk({20u}, {3.0f}, 1u, 3u, true),
                            make_chunk({21u}, {4.0f}, 1u, 4u, false)},
            {3u,
                            make_chunk({30u}, {5.0f}, 1u, 5u, true),
                            make_chunk({31u}, {6.0f}, 1u, 6u, false)},
    };

    const RunResult result = run_case(test);
    EXPECT_EQ(result.flag & kChunkFailPointers, kChunkFailPointers);
    EXPECT_EQ(result.pointer_alloc, 8u);
    EXPECT_EQ(result.pointer_pos, 0xdeadbeefu);
    EXPECT_EQ(result.handled, std::vector<uint>({0u}));
}

TEST(mxm_merge_simple, skips_handled_rows_with_restart_offset) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets  = {0u, 3u};
    test.handled        = {99u, 99u, 1u};
    test.restart_offset = 2u;
    test.rows           = {
            {0u,
                       make_chunk({1u}, {1.0f}, 1u, 1u, true),
                       make_chunk({2u}, {2.0f}, 1u, 2u, false)},
            {1u,
                       make_chunk({3u, 4u}, {3.0f, 4.0f}, 1u, 3u, true),
                       make_chunk({4u, 5u}, {5.0f, 6.0f}, 1u, 4u, false)},
            {2u,
                       make_chunk({7u}, {7.0f}, 1u, 5u, false),
                       make_chunk({8u}, {8.0f}, 1u, 6u, true)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
    EXPECT_EQ(result.handled, (std::vector<uint>{99u, 99u, 3u}));
}

TEST(mxm_merge_simple, handles_short_column_boundary) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.rows          = {
            {0u,
                      make_chunk({0x3ffffffeu}, {7.0f}, 1u, 1u, true),
                      make_chunk({0x3fffffffu}, {8.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, handles_long_column_boundary) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets   = {0u, 1u};
    test.handled         = {0u};
    test.config.key_bits = 64u;
    test.rows            = {
            {1u,
                        make_chunk({0xfffffffeu}, {7.0f}, 1u, 1u, true),
                        make_chunk({0xffffffffu}, {8.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, uses_non_commutative_add_in_scan_order) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.add_mode      = AddMode::Concat;
    test.rows          = {
            {0u,
                      make_chunk({10u, 20u}, {1.0f, 2.0f}, 1u, 1u, true),
                      make_chunk({20u, 30u}, {3.0f, 4.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
}

TEST(mxm_merge_simple, preserves_additive_identity_results) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    RunCase test;
    test.block_offsets = {0u, 1u};
    test.handled       = {0u};
    test.rows          = {
            {0u,
                      make_chunk({10u, 20u}, {0.0f, 0.0f}, 2u, 1u, true),
                      make_chunk({20u, 30u}, {0.0f, 0.0f}, 1u, 2u, false)},
    };

    const RunResult result = run_case(test);
    expect_output(result, test);
    EXPECT_EQ(result.row_counts[0u], 3u);
}

TEST(mxm_merge_simple, preserves_counts_across_subgroups_on_work_union_overlap) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    constexpr uint kStressThreads = 256u;
    constexpr uint kRowsPerBlock  = 255u;
    constexpr uint kBlocks        = 8u;

    RunCase test;
    test.config.threads                   = kStressThreads;
    test.config.input_elements_per_thread = 4u;
    test.block_offsets.push_back(0u);
    test.handled.assign(kBlocks, 0u);
    test.pool_extra = 524288u;

    for (uint block = 0u; block < kBlocks; ++block) {
        for (uint lane = 0u; lane < kRowsPerBlock; ++lane) {
            const uint row_id = block * kRowsPerBlock + lane;
            const uint col0   = 10u + (lane & 31u);
            const uint col1   = col0 + 1u;
            const uint col2   = col0 + 2u;
            test.rows.push_back({row_id,
                                 make_chunk({col0, col1}, {1.0f, 2.0f}, 2u, 1u, true),
                                 make_chunk({col1, col2}, {3.0f, 4.0f}, 0u, 2u, false)});
        }
        test.block_offsets.push_back(static_cast<uint>(test.rows.size()));
    }

    for (uint iter = 0u; iter < 20u; ++iter) {
        const RunResult result = run_case(test);
        expect_output(result, test);
        EXPECT_EQ(result.handled, std::vector<uint>(kBlocks, kRowsPerBlock));
    }
}

TEST(mxm_merge_simple, merges_chunks_across_multiple_segments) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto*            acc   = spla::get_acc_cl();
    cl::CommandQueue queue = acc->get_queue_default();

    const uint                 seg_bytes = 512u;
    std::vector<unsigned char> host_seg0(seg_bytes, 0);
    std::vector<unsigned char> host_seg1(seg_bytes, 0);
    std::vector<unsigned char> host_seg2(seg_bytes, 0);

    const RowSpec row{3u,
                      make_chunk({1u, 3u}, {10.0f, 20.0f}, 2u, 1u, true),
                      make_chunk({3u, 5u}, {30.0f, 40.0f}, 0u, 2u, false)};

    const uint off0 = 16u;
    const uint off1 = 16u;
    place_chunk(host_seg0, off0, row, row.first, AddMode::Sum);
    place_chunk(host_seg1, off1, row, row.second, AddMode::Sum);

    // Link chunk in seg1 (back) -> chunk in seg0 (front)
    const std::uint64_t ptr_to_seg0 = (0ull << 32) | static_cast<std::uint64_t>(off0) | 2ull;
    write_u64(host_seg1, off1 - 8u, ptr_to_seg0);
    const std::uint64_t head_to_seg1 = (1ull << 32) | static_cast<std::uint64_t>(off1);

    auto seg0 = make_initial_buffer(queue, host_seg0);
    auto seg1 = make_initial_buffer(queue, host_seg1);
    auto seg2 = make_initial_buffer(queue, host_seg2);

    auto block_offsets         = make_initial_buffer<uint>(queue, {0u, 1u});
    auto shared_rows           = make_initial_buffer<uint>(queue, {3u});
    auto output_row_list_heads = make_initial_buffer<std::uint64_t>(queue, {0ul, 0ul, 0ul, head_to_seg1});
    auto output_row_count      = make_initial_buffer<uint>(queue, std::vector<uint>(4u, 0u));
    auto chunk_alloc           = make_initial_buffer<uint>(queue, {0u});
    auto chunks_pointers       = make_initial_buffer<std::uint64_t>(queue, {0ul, 0ul});
    auto chunk_pointer_alloc   = make_initial_buffer<uint>(queue, {0u});
    auto run_flag              = make_initial_buffer<uint>(queue, {0u});
    auto shared_rows_handled   = make_initial_buffer<uint>(queue, {0u});
    auto chunk_pointer_pos     = make_initial_buffer<uint>(queue, {0u});

    spla::cl_mxm::MergeSimpleConfig config;
    config.threads                   = kThreads;
    config.input_elements_per_thread = kInputElements;
    config.key_bits                  = 32u;
    config.value_type                = spla::INT.as<spla::Type>();
    config.add_op                    = spla::PLUS_INT.as<spla::OpBinary>();
    config.additive_identity         = "0";

    spla::cl_mxm::MergeSimpleBuffers buffers;
    buffers.block_offsets          = block_offsets;
    buffers.shared_rows            = shared_rows;
    buffers.output_row_list_heads  = output_row_list_heads;
    buffers.output_row_count       = output_row_count;
    buffers.chunks                 = seg2;
    buffers.chunk_segments         = {seg0, seg1, seg2};
    buffers.chunk_alloc            = chunk_alloc;
    buffers.chunks_pointers        = chunks_pointers;
    buffers.chunk_pointer_alloc    = chunk_pointer_alloc;
    buffers.run_flag               = run_flag;
    buffers.shared_rows_handled    = shared_rows_handled;
    buffers.chunk_pointer_pos      = chunk_pointer_pos;
    buffers.block_count            = 1u;
    buffers.shared_row_count       = 1u;
    buffers.row_slots              = 4u;
    buffers.chunk_size             = seg_bytes;
    buffers.chunk_pointer_capacity = 2u;
    buffers.restart_offset         = 0u;
    buffers.segment                = 2u;

    ASSERT_EQ(spla::cl_mxm::merge_simple(queue, config, buffers), spla::Status::Ok);
    queue.finish();

    const auto flags     = read_buffer<uint>(queue, run_flag, 1u);
    const auto counts    = read_buffer<uint>(queue, output_row_count, 4u);
    const auto ptr_alloc = read_buffer<uint>(queue, chunk_pointer_alloc, 1u);
    const auto ptrs      = read_buffer<std::uint64_t>(queue, chunks_pointers, 1u);
    const auto out_seg2  = read_buffer<unsigned char>(queue, seg2, seg_bytes);

    EXPECT_EQ(flags[0], 0u);
    EXPECT_EQ(counts[3], 3u);
    EXPECT_EQ(ptr_alloc[0], 1u);
    EXPECT_EQ(spla::cl_mxm::spla_chunk_pointer_segment(ptrs[0]), 2u);

    const uint out_off = spla::cl_mxm::spla_chunk_pointer_offset(ptrs[0]);
    EXPECT_EQ(read_u32(out_seg2, out_off + 4u), 3u);
    std::vector<uint>  cols;
    std::vector<float> vals;
    for (uint i = 0u; i < 3u; ++i) {
        vals.push_back(read_value(out_seg2, out_off + kChunkMemberOffset + i * kValueBytes, AddMode::Sum));
        cols.push_back(read_u32(out_seg2, out_off + kChunkMemberOffset + 3u * kValueBytes + i * kIndexBytes));
    }
    EXPECT_EQ(cols, (std::vector<uint>{1u, 3u, 5u}));
    EXPECT_EQ(vals, (std::vector<float>{10.0f, 50.0f, 40.0f}));
}

SPLA_GTEST_MAIN_WITH_FINALIZE
