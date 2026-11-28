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

#include <opencl/cl_mxm_compute_spgemm_part.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>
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
        std::vector<uint>          row_chunk_counts;
        std::vector<uint64_t>      row_heads;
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
    spla::cl_mxm::ComputeSpgemmPartConfig make_config() {
        spla::cl_mxm::ComputeSpgemmPartConfig config;
        config.threads                = kThreads;
        config.merge_max_path_options = 1u;
        config.pointer_mask           = 0u;
        config.status_mask            = 0u;
        if constexpr (std::is_same<T, float>::value) {
            config.left_type         = spla::FLOAT;
            config.right_type        = spla::FLOAT;
            config.value_type        = spla::FLOAT;
            config.add_op            = spla::PLUS_FLOAT;
            config.mul_op            = spla::MULT_FLOAT;
            config.additive_identity = "0.0f";
        } else {
            config.left_type         = spla::INT;
            config.right_type        = spla::INT;
            config.value_type        = spla::INT;
            config.add_op            = spla::PLUS_INT;
            config.mul_op            = spla::MULT_INT;
            config.additive_identity = "0";
        }
        return config;
    }

    template<typename A0, typename A1, typename R>
    spla::ref_ptr<spla::OpBinary> make_binary_op(const std::string&       name,
                                                 const std::string&       source,
                                                 std::function<R(A0, A1)> function) {
        auto op      = spla::make_ref<spla::TOpBinary<A0, A1, R>>();
        op->name     = name;
        op->source   = source;
        op->function = std::move(function);
        op->key      = name;
        return op.template as<spla::OpBinary>();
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

    struct ChunkInfo {
        uint                              firstrow    = 0u;
        uint                              num         = 0u;
        uint                              first_count = 0u;
        uint                              last_count  = 0u;
        std::vector<std::pair<uint, int>> entries;
    };

    template<typename T>
    T read_at(const std::vector<unsigned char>& pool, std::size_t offset) {
        T value{};
        std::memcpy(&value, pool.data() + offset, sizeof(T));
        return value;
    }

    ChunkInfo decode_chunk(const std::vector<unsigned char>& pool, uint64_t pointer) {
        ChunkInfo         info;
        const std::size_t base = static_cast<std::size_t>(pointer);
        info.firstrow          = read_at<uint>(pool, base);
        info.num               = read_at<uint>(pool, base + 4u);
        info.last_count        = read_at<uint>(pool, base + 8u);
        info.first_count       = read_at<uint>(pool, base + 12u);
        const auto* values     = reinterpret_cast<const int*>(pool.data() + base + 24u);
        const auto* indices    = reinterpret_cast<const uint*>(pool.data() + base + 24u + info.num * sizeof(int));
        for (uint i = 0u; i < info.num; ++i) {
            info.entries.emplace_back(indices[i], values[i]);
        }
        return info;
    }

    std::map<std::pair<uint, uint>, int> decode_entries(const RunResult& result, const ChunkInfo& chunk) {
        std::map<std::pair<uint, uint>, int> actual;
        uint                                 current_row = chunk.firstrow;
        uint                                 remaining   = current_row < result.row_counts.size()
                                                                   ? result.row_counts[current_row]
                                                                   : 0u;
        for (const auto& entry : chunk.entries) {
            while (remaining == 0u && current_row + 1u < result.row_counts.size()) {
                ++current_row;
                remaining = result.row_counts[current_row];
            }
            actual[{current_row, entry.first}] = entry.second;
            if (remaining != 0u) {
                --remaining;
            }
        }
        return actual;
    }

    uint64_t find_pointer(const RunResult& result, uint firstrow, bool direct) {
        for (uint64_t pointer : result.pointers) {
            if (pointer == 0u) {
                continue;
            }
            const ChunkInfo info = decode_chunk(result.pool, pointer);
            if (info.firstrow == firstrow && ((info.last_count == 0xFFFFFFFFu) == direct)) {
                return pointer;
            }
        }
        return 0u;
    }

    ChunkInfo find_chunk(const RunResult& result, uint firstrow, bool direct) {
        const uint64_t pointer = find_pointer(result, firstrow, direct);
        return pointer == 0u ? ChunkInfo{} : decode_chunk(result.pool, pointer);
    }

    uint row_for_offset(const std::vector<uint>& offsets, uint offset) {
        for (uint row = 0u; row + 1u < offsets.size(); ++row) {
            if (offset >= offsets[row] && offset < offsets[row + 1u]) {
                return row;
            }
        }
        return static_cast<uint>(offsets.size() - 2u);
    }

    template<typename T>
    spla::cl_mxm::ComputeSpgemmPartBuffers make_buffers(cl::CommandQueue&                            queue,
                                                        const spla::cl_mxm::ComputeSpgemmPartConfig& config,
                                                        const std::vector<uint>&                     offsets_a,
                                                        const std::vector<uint>&                     indices_a,
                                                        const std::vector<T>&                        values_a,
                                                        const std::vector<uint>&                     offsets_b,
                                                        const std::vector<uint>&                     indices_b,
                                                        const std::vector<T>&                        values_b,
                                                        uint                                         first_row,
                                                        uint                                         end_row,
                                                        uint                                         cut_off,
                                                        uint                                         initial_completion,
                                                        uint                                         initial_run_flags,
                                                        uint                                         pool_bytes       = kPoolBytes,
                                                        uint                                         pointer_capacity = kPointerCapacity,
                                                        uint                                         row_slots        = kOutputRows) {
        const auto        block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, indices_a.size());
        std::vector<uint> starting_ids(block_count + 2u, end_row);
        starting_ids[0] = first_row;
        starting_ids[1] = end_row;
        std::vector<uint>          nnz(block_count, static_cast<uint>(indices_a.size()));
        std::vector<uint>          chunk_counter(block_count, 0u);
        std::vector<uint>          run_flags(block_count, initial_run_flags);
        std::vector<uint>          chunk_worst_case(block_count, 0u);
        std::vector<unsigned char> pool(pool_bytes, 0);
        std::vector<uint64_t>      pointers(pointer_capacity, 0);
        std::vector<uint>          completion(block_count, initial_completion);
        std::vector<uint>          row_counts(row_slots, 0u);
        std::vector<uint>          chunk_alloc(block_count, 0u);
        std::vector<uint>          pointer_alloc(block_count, 0u);
        std::vector<uint>          pointer_position(block_count, 0u);
        std::vector<uint64_t>      row_heads(row_slots, 0u);
        std::vector<uint>          row_chunk_counts(row_slots, 0u);
        std::vector<uint>          shared_rows_tracker(row_slots, 0u);
        std::vector<uint>          shared_rows_alloc(block_count, 0u);
        std::vector<uint>          expected_overlap(row_slots, 0u);
        std::vector<uint>          expected_overlap_inv(row_slots, 0u);

        spla::cl_mxm::ComputeSpgemmPartBuffers buffers;
        buffers.values_a                 = make_input(queue, values_a);
        buffers.indices_a                = make_input(queue, indices_a);
        buffers.offsets_a                = make_input(queue, offsets_a);
        buffers.values_b                 = make_input(queue, values_b);
        buffers.indices_b                = make_input(queue, indices_b);
        buffers.offsets_b                = make_input(queue, offsets_b);
        buffers.starting_ids             = make_input(queue, starting_ids);
        buffers.nnz                      = make_input(queue, nnz);
        buffers.chunks                   = make_input(queue, pool);
        buffers.chunk_alloc              = make_input(queue, chunk_alloc);
        buffers.chunk_worst_case         = make_input(queue, chunk_worst_case);
        buffers.chunks_pointers          = make_input(queue, pointers);
        buffers.chunk_pointer_alloc      = make_input(queue, pointer_alloc);
        buffers.output_row_count         = make_input(queue, row_counts);
        buffers.output_row_list_heads    = make_input(queue, row_heads);
        buffers.output_row_chunk_count   = make_input(queue, row_chunk_counts);
        buffers.shared_rows_tracker      = make_input(queue, shared_rows_tracker);
        buffers.shared_rows_alloc        = make_input(queue, shared_rows_alloc);
        buffers.expected_row_overlap     = make_input(queue, expected_overlap);
        buffers.expected_row_overlap_inv = make_input(queue, expected_overlap_inv);
        buffers.run_flags                = make_input(queue, run_flags);
        buffers.completion_status        = make_input(queue, completion);
        buffers.chunk_counter            = make_input(queue, chunk_counter);
        buffers.chunk_pointer_position   = make_input(queue, pointer_position);
        buffers.direct_indices_base      = buffers.indices_b;
        buffers.direct_values_base       = buffers.values_b;
        buffers.nnz_count                = static_cast<uint>(indices_a.size());
        buffers.nnz_b_count              = static_cast<uint>(indices_b.size());
        buffers.rows                     = static_cast<uint>(offsets_a.size() - 1u);
        buffers.cols                     = static_cast<uint>(offsets_b.size() - 1u);
        buffers.row_slots                = row_slots;
        buffers.shared_row_capacity      = row_slots;
        buffers.chunk_size               = pool_bytes;
        buffers.chunk_pointer_capacity   = pointer_capacity;
        buffers.direct_indices_count     = buffers.nnz_b_count;
        buffers.direct_values_count      = buffers.nnz_b_count;
        buffers.cut_off                  = cut_off;
        return buffers;
    }

    template<typename T>
    RunResult run_kernel(const std::vector<uint>&                     offsets_a,
                         const std::vector<uint>&                     indices_a,
                         const std::vector<T>&                        values_a,
                         const std::vector<uint>&                     offsets_b,
                         const std::vector<uint>&                     indices_b,
                         const std::vector<T>&                        values_b,
                         uint                                         first_row,
                         uint                                         end_row,
                         uint                                         cut_off            = 1000u,
                         uint                                         initial_completion = 0u,
                         uint                                         initial_run_flags  = 0u,
                         const spla::cl_mxm::ComputeSpgemmPartConfig& config             = make_config<T>()) {
        auto* accelerator = spla::get_acc_cl();
        auto& queue       = accelerator->get_queue_default();

        auto buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                    first_row, end_row, cut_off, initial_completion, initial_run_flags);

        if (spla::cl_mxm::compute_spgemm_part(queue, config, buffers) != spla::Status::Ok) {
            throw std::runtime_error("compute_spgemm_part failed");
        }

        RunResult result;
        result.pool             = read<unsigned char>(queue, buffers.chunks, kPoolBytes);
        result.pointers         = read<uint64_t>(queue, buffers.chunks_pointers, kPointerCapacity);
        result.completion       = read<uint>(queue, buffers.completion_status, 1u);
        result.run_flags        = read<uint>(queue, buffers.run_flags, 1u);
        result.row_counts       = read<uint>(queue, buffers.output_row_count, kOutputRows);
        result.row_chunk_counts = read<uint>(queue, buffers.output_row_chunk_count, kOutputRows);
        result.row_heads        = read<uint64_t>(queue, buffers.output_row_list_heads, kOutputRows);
        result.chunk_alloc      = read<uint>(queue, buffers.chunk_alloc, 1u)[0];
        result.pointer_alloc    = read<uint>(queue, buffers.chunk_pointer_alloc, 1u)[0];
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
                                        0u, 2u);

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

TEST(OpenCLMxmComputeSpgemmPart, DirectChunk) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 2u, 3u};
    const std::vector<uint> indices_a = {0u, 1u, 1u};
    const std::vector<int>  values_a  = {1, 2, 3};
    const std::vector<uint> offsets_b = {0u, 3u, 4u, 6u};
    const std::vector<uint> indices_b = {0u, 1u, 2u, 1u, 0u, 2u};
    const std::vector<int>  values_b  = {10, 20, 30, 40, 50, 60};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 3u);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 2u);

    uint64_t direct_pointer = 0u;
    for (uint64_t pointer : result.pointers) {
        if (pointer != 0u && read_at<uint>(result.pool, static_cast<std::size_t>(pointer) + 8u) == 0xFFFFFFFFu) {
            direct_pointer = pointer;
            break;
        }
    }
    ASSERT_NE(direct_pointer, 0u);
    EXPECT_EQ(read_at<uint>(result.pool, static_cast<std::size_t>(direct_pointer)), 0u);
    EXPECT_EQ(read_at<uint>(result.pool, static_cast<std::size_t>(direct_pointer) + 4u), 3u);
    EXPECT_EQ(read_at<int>(result.pool, static_cast<std::size_t>(direct_pointer) + 48u), 1);
    EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(direct_pointer) + 32u), 0u);
    EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(direct_pointer) + 40u), 0u);
    EXPECT_NE(result.row_heads[0], 0u);

    const ChunkInfo                            ordinary = find_chunk(result, 0u, false);
    const std::map<std::pair<uint, uint>, int> expected = {
            {{0u, 1u}, 80},
            {{1u, 1u}, 120},
    };
    EXPECT_EQ(decode_entries(result, ordinary), expected);
    EXPECT_EQ(result.row_counts[0], 1u);
    EXPECT_EQ(result.row_counts[1], 1u);
}

TEST(OpenCLMxmComputeSpgemmPart, SplitAroundDirectChunk) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 1u, 2u, 3u};
    const std::vector<uint> indices_a = {0u, 1u, 2u};
    const std::vector<int>  values_a  = {1, 2, 3};
    const std::vector<uint> offsets_b = {0u, 2u, 5u, 7u};
    const std::vector<uint> indices_b = {0u, 1u, 0u, 1u, 2u, 1u, 2u};
    const std::vector<int>  values_b  = {10, 20, 30, 40, 50, 60, 70};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 3u);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 3u);

    const ChunkInfo first  = find_chunk(result, 0u, false);
    const ChunkInfo second = find_chunk(result, 2u, false);
    const ChunkInfo direct = find_chunk(result, 1u, true);

    ASSERT_EQ(first.num, 2u);
    ASSERT_EQ(second.num, 2u);
    ASSERT_EQ(direct.num, 3u);
    EXPECT_EQ(read_at<int>(result.pool, static_cast<std::size_t>(find_pointer(result, 1u, true)) + 48u), 2);

    const std::map<std::pair<uint, uint>, int> expected = {
            {{0u, 0u}, 10},
            {{0u, 1u}, 20},
            {{2u, 1u}, 180},
            {{2u, 2u}, 210},
    };
    std::map<std::pair<uint, uint>, int> actual         = decode_entries(result, first);
    const auto                           second_entries = decode_entries(result, second);
    actual.insert(second_entries.begin(), second_entries.end());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(result.row_counts[0], 2u);
    EXPECT_EQ(result.row_counts[2], 2u);
}

TEST(OpenCLMxmComputeSpgemmPart, RestartFromRow) {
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
                                        0u, 2u, 1000u, 0x80000001u, 0u);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 1u);

    const ChunkInfo chunk = find_chunk(result, 1u, false);
    ASSERT_EQ(chunk.num, 4u);
    const std::map<std::pair<uint, uint>, int> expected = {
            {{1u, 1u}, 240},
            {{1u, 2u}, 280},
            {{2u, 1u}, 510},
            {{2u, 2u}, 620},
    };
    EXPECT_EQ(decode_entries(result, chunk), expected);
    EXPECT_EQ(result.row_counts[0], 0u);
    EXPECT_EQ(result.row_counts[1], 2u);
    EXPECT_EQ(result.row_counts[2], 2u);
}

TEST(OpenCLMxmComputeSpgemmPart, FloatSemiringWrapper) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint>  offsets_a = {0u, 1u, 2u};
    const std::vector<uint>  indices_a = {0u, 1u};
    const std::vector<float> values_a  = {1.5f, 2.5f};
    const std::vector<uint>  offsets_b = {0u, 2u, 4u};
    const std::vector<uint>  indices_b = {0u, 1u, 0u, 1u};
    const std::vector<float> values_b  = {10.0f, 20.0f, 30.0f, 40.0f};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 1u, 1000u, 0u, 0u, make_config<float>());

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);
    ASSERT_NE(result.pointers[0], 0u);

    const auto                             base = static_cast<std::size_t>(result.pointers[0]);
    const uint                             num  = read_at<uint>(result.pool, base + 4u);
    const auto*                            vals = reinterpret_cast<const float*>(result.pool.data() + base + 24u);
    const auto*                            cols = reinterpret_cast<const uint*>(result.pool.data() + base + 24u + num * sizeof(float));
    std::map<std::pair<uint, uint>, float> actual;
    uint                                   row       = read_at<uint>(result.pool, base);
    uint                                   remaining = row < result.row_counts.size() ? result.row_counts[row] : 0u;
    for (uint i = 0u; i < num; ++i) {
        while (remaining == 0u && row + 1u < result.row_counts.size()) {
            ++row;
            remaining = result.row_counts[row];
        }
        actual[{row, cols[i]}] = vals[i];
        if (remaining != 0u) {
            --remaining;
        }
    }

    const std::map<std::pair<uint, uint>, float> expected = {
            {{0u, 0u}, 15.0f},
            {{0u, 1u}, 30.0f},
            {{1u, 0u}, 75.0f},
            {{1u, 1u}, 100.0f},
    };
    EXPECT_EQ(actual, expected);
}

TEST(OpenCLMxmComputeSpgemmPart, MultipleBlocks) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    auto& queue = accelerator->get_queue_default();

    auto config           = make_config<int>();
    config.threads        = accelerator->get_wave_size();
    config.nnz_per_thread = 2u;
    ASSERT_EQ(config.threads & (config.threads - 1u), 0u);
    ASSERT_LE(config.threads, accelerator->get_max_wgs());

    const auto              nnz_per_block = config.threads * config.nnz_per_thread;
    const auto              total_nnz     = 3u * nnz_per_block;
    const std::vector<uint> offsets_a     = {0u, nnz_per_block, nnz_per_block + nnz_per_block / 2u,
                                             nnz_per_block + nnz_per_block / 2u + nnz_per_block, total_nnz};
    std::vector<uint>       indices_a(total_nnz);
    std::vector<int>        values_a(total_nnz, 1);
    for (std::size_t i = 0; i < indices_a.size(); ++i) {
        indices_a[i] = static_cast<uint>(i % 4u);
    }
    const std::vector<uint> offsets_b = {0u, 1u, 2u, 3u, 4u};
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u};
    const std::vector<int>  values_b  = {1, 2, 3, 4};

    const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, total_nnz);
    ASSERT_EQ(block_count, 3u);
    auto              buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                             0u, 3u, 2u, 0u, 0u, 65536u, 2048u, 16u);
    std::vector<uint> starting_ids(block_count + 2u, 3u);
    for (uint block = 0u; block < block_count; ++block) {
        starting_ids[block] = row_for_offset(offsets_a, block * nnz_per_block);
    }
    buffers.starting_ids = make_input(queue, starting_ids);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, buffers), spla::Status::Ok);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const auto completion    = read<uint>(queue, buffers.completion_status, block_count);
    const auto run_flags     = read<uint>(queue, buffers.run_flags, block_count);
    const auto chunk_alloc   = read<uint>(queue, buffers.chunk_alloc, 1u);
    const auto pointer_alloc = read<uint>(queue, buffers.chunk_pointer_alloc, 1u);
    for (uint block = 0u; block < block_count; ++block) {
        EXPECT_EQ(completion[block], kDone);
        EXPECT_EQ(run_flags[block], 0u);
    }
    EXPECT_GT(chunk_alloc[0], 0u);
    EXPECT_GT(pointer_alloc[0], 0u);
}

TEST(OpenCLMxmComputeSpgemmPart, WrapperConfigAndValidation) {
    ASSERT_TRUE(ensure_opencl());

    auto config = make_config<int>();
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_block_count(config, 6u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_block_count(config, 600u), 3u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 16u, 16u, 256u), 0u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 8u, 256u), 1u);
    config.sort_type_mode = 2;
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 16u, 16u, 256u), 2u);

    config           = make_config<float>();
    config.left_type = spla::INT;
    config.mul_op    = make_binary_op<int, float, float>(
            "mul_int_float", "((float) (a) * (b))", [](int a, float b) { return static_cast<float>(a) * b; });
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::Ok);

    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(make_config<float>()), spla::Status::Ok);

    config        = make_config<int>();
    config.add_op = spla::ref_ptr<spla::OpBinary>();
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config           = make_config<int>();
    config.left_type = spla::ref_ptr<spla::Type>();
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config = make_config<int>();
    config.additive_identity.clear();
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config            = make_config<int>();
    config.index_bits = 16u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                = make_config<int>();
    config.sort_type_mode = 3;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config         = make_config<int>();
    config.threads = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config         = make_config<int>();
    config.threads = 100u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config         = make_config<int>();
    config.threads = spla::cl_mxm::current_compute_spgemm_part_limits().wave_size / 2u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config         = make_config<int>();
    config.threads = spla::cl_mxm::current_compute_spgemm_part_limits().max_wgs * 2u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                = make_config<int>();
    config.nnz_per_thread = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                           = make_config<int>();
    config.input_elements_per_thread = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                            = make_config<int>();
    config.retain_elements_per_thread = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                        = make_config<int>();
    config.merge_max_path_options = 3u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config               = make_config<int>();
    config.blocks_per_mp = 0u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                           = make_config<int>();
    config.input_elements_per_thread = 64u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::InvalidArgument);
    config                = make_config<int>();
    config.sort_type_mode = 1;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config, spla::cl_mxm::current_compute_spgemm_part_limits(),
                                                                16u, 0x10000u),
              spla::Status::InvalidArgument);

    config                        = make_config<int>();
    config.merge_max_path_options = 8u;
    auto       limits             = spla::cl_mxm::current_compute_spgemm_part_limits();
    const auto local_bytes        = spla::cl_mxm::compute_spgemm_part_local_memory_bytes(config, limits, 16u, 4u);
    ASSERT_GT(local_bytes, 1u);
    limits.max_local_mem = local_bytes - 1u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config, limits, 16u, 4u),
              spla::Status::InvalidArgument);
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, spla::cl_mxm::ComputeSpgemmPartBuffers{}),
              spla::Status::InvalidArgument);

    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    auto&                   queue     = accelerator->get_queue_default();
    const std::vector<uint> offsets_a = {0u, 1u};
    const std::vector<uint> indices_a = {0u};
    const std::vector<int>  values_a  = {1};
    const std::vector<uint> offsets_b = {0u, 1u};
    const std::vector<uint> indices_b = {0u};
    const std::vector<int>  values_b  = {2};
    config                            = make_config<int>();
    auto buffers                      = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                                     0u, 1u, 100u, 0u, 0u);
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, buffers), spla::Status::Ok);

    auto                     broken = buffers;
    std::vector<cl::Buffer*> fields = {
            &broken.values_a,
            &broken.indices_a,
            &broken.offsets_a,
            &broken.values_b,
            &broken.indices_b,
            &broken.offsets_b,
            &broken.starting_ids,
            &broken.nnz,
            &broken.chunks,
            &broken.chunk_alloc,
            &broken.chunk_worst_case,
            &broken.chunks_pointers,
            &broken.chunk_pointer_alloc,
            &broken.output_row_count,
            &broken.output_row_list_heads,
            &broken.output_row_chunk_count,
            &broken.shared_rows_tracker,
            &broken.shared_rows_alloc,
            &broken.expected_row_overlap,
            &broken.expected_row_overlap_inv,
            &broken.run_flags,
            &broken.completion_status,
            &broken.chunk_counter,
            &broken.chunk_pointer_position,
            &broken.direct_indices_base,
            &broken.direct_values_base,
    };
    for (std::size_t i = 0; i < fields.size(); ++i) {
        broken     = buffers;
        *fields[i] = cl::Buffer();
        EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, broken), spla::Status::InvalidArgument)
                << "field " << i;
    }

    broken                        = buffers;
    broken.nnz_count              = 2u;
    broken.direct_indices_count   = 2u;
    broken.direct_values_count    = 2u;
    broken.row_slots              = kOutputRows + 1u;
    broken.shared_row_capacity    = kOutputRows + 1u;
    broken.chunk_size             = kPoolBytes + 1u;
    broken.chunk_pointer_capacity = kPointerCapacity + 1u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, broken), spla::Status::InvalidArgument);

    config                                  = make_config<int>();
    config.threads                          = accelerator->get_wave_size();
    const auto              block_nnz       = config.threads * config.nnz_per_thread;
    const auto              group_nnz       = 2u * block_nnz + 1u;
    const std::vector<uint> group_offsets_a = {0u, block_nnz, group_nnz};
    std::vector<uint>       group_indices_a(group_nnz, 0u);
    std::vector<int>        group_values_a(group_nnz, 1);
    auto                    group_buffers = make_buffers(queue, config, group_offsets_a, group_indices_a, group_values_a,
                                                         offsets_b, indices_b, values_b, 0u, 1u, 100u, 0u, 0u);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_buffers), spla::Status::Ok);
    auto group_broken = group_buffers;
    group_broken.nnz  = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
    group_broken           = group_buffers;
    group_broken.run_flags = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
    group_broken                   = group_buffers;
    group_broken.completion_status = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
    group_broken               = group_buffers;
    group_broken.chunk_counter = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
