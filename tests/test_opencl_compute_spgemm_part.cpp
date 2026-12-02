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
#include <iterator>
#include <map>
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
        std::vector<uint>          chunk_counters;
        std::vector<uint>          shared_rows_tracker;
        std::vector<uint>          row_counts;
        std::vector<uint>          row_chunk_counts;
        std::vector<uint64_t>      row_heads;
        uint                       chunk_alloc            = 0u;
        uint                       pointer_alloc          = 0u;
        uint                       chunk_pointer_position = 0u;
    };

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    spla::ref_ptr<spla::Type>     make_ulong_type();
    spla::ref_ptr<spla::OpBinary> make_ulong_op(const std::string& name, const std::string& source);

    template<typename T>
    spla::cl_mxm::ComputeSpgemmPartConfig make_config() {
        spla::cl_mxm::ComputeSpgemmPartConfig config;
        config.threads                = kThreads;
        config.merge_max_path_options = 1u;
        config.status_mask            = 0u;
        if constexpr (std::is_same<T, float>::value) {
            config.left_type         = spla::FLOAT;
            config.right_type        = spla::FLOAT;
            config.value_type        = spla::FLOAT;
            config.add_op            = spla::PLUS_FLOAT;
            config.mul_op            = spla::MULT_FLOAT;
            config.additive_identity = "0.0f";
        } else if constexpr (std::is_same<T, std::uint64_t>::value) {
            config.left_type         = make_ulong_type();
            config.right_type        = make_ulong_type();
            config.value_type        = make_ulong_type();
            config.add_op            = make_ulong_op("plus_ulong_csp", "(ulong a, ulong b) { return (ulong) (a + b); }");
            config.mul_op            = make_ulong_op("mul_ulong_csp", "(ulong a, ulong b) { return (ulong) (a * b); }");
            config.additive_identity = "0UL";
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

    class ULongBinaryOp final : public spla::OpBinary {
    public:
        ULongBinaryOp(spla::ref_ptr<spla::Type> result,
                      spla::ref_ptr<spla::Type> arg0,
                      spla::ref_ptr<spla::Type> arg1,
                      std::string               op_name,
                      std::string               op_source,
                      std::string               op_key)
            : m_result(std::move(result)),
              m_arg0(std::move(arg0)),
              m_arg1(std::move(arg1)),
              m_name(std::move(op_name)),
              m_source(std::move(op_source)),
              m_key(std::move(op_key)) {}

        ~ULongBinaryOp() override = default;

        void set_label(std::string label) override {
            m_label = std::move(label);
        }
        const std::string& get_label() const override {
            return m_label;
        }
        spla::ref_ptr<spla::Type> get_type_res() override {
            return m_result;
        }
        spla::ref_ptr<spla::Type> get_type_arg_0() override {
            return m_arg0;
        }
        spla::ref_ptr<spla::Type> get_type_arg_1() override {
            return m_arg1;
        }
        std::string get_name() override {
            return m_name;
        }
        std::string get_source_cl() override {
            return m_source;
        }
        std::string get_key() override {
            return m_key;
        }

    private:
        spla::ref_ptr<spla::Type> m_result;
        spla::ref_ptr<spla::Type> m_arg0;
        spla::ref_ptr<spla::Type> m_arg1;
        std::string               m_name;
        std::string               m_source;
        std::string               m_key;
        std::string               m_label;
    };

    spla::ref_ptr<spla::Type> make_ulong_type() {
        static const auto type = spla::TType<std::uint64_t>::make_type(
                "ULONG", "ulong", "ulong", "64-bit unsigned integer", 100);
        return type;
    }

    spla::ref_ptr<spla::OpBinary> make_ulong_op(const std::string& name, const std::string& source) {
        const auto type = make_ulong_type();
        return spla::make_ref<ULongBinaryOp>(type, type, type, name, source, name).template as<spla::OpBinary>();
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
    std::vector<T> read(cl::CommandQueue& queue, const cl::Buffer& buffer, std::size_t count) {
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

    std::map<std::pair<uint, uint>, int> decode_entries_by_header(const RunResult& result, const ChunkInfo& chunk) {
        const uint                           first_count = chunk.first_count & 0x3FFFFFFFu;
        const uint                           last_count  = chunk.last_count & 0x7FFFFFFFu;
        std::map<std::pair<uint, uint>, int> actual;
        if (first_count == chunk.num) {
            for (const auto& entry : chunk.entries) {
                actual[{chunk.firstrow, entry.first}] = entry.second;
            }
            return actual;
        }
        if (static_cast<std::uint64_t>(first_count) + last_count == chunk.num) {
            for (uint i = 0u; i < chunk.entries.size(); ++i) {
                const uint row                        = i < first_count ? chunk.firstrow : chunk.firstrow + 1u;
                actual[{row, chunk.entries[i].first}] = chunk.entries[i].second;
            }
            return actual;
        }
        return decode_entries(result, chunk);
    }

    template<typename Index, typename Value>
    struct TypedChunkInfo {
        Index                                firstrow    = 0u;
        uint                                 num         = 0u;
        uint                                 first_count = 0u;
        uint                                 last_count  = 0u;
        std::vector<std::pair<Index, Value>> entries;
    };

    template<typename Index, typename Value>
    TypedChunkInfo<Index, Value> decode_typed_chunk(const std::vector<unsigned char>& pool, uint64_t pointer) {
        TypedChunkInfo<Index, Value> info;
        const std::size_t            base = static_cast<std::size_t>(pointer);
        info.firstrow                     = read_at<Index>(pool, base);
        info.num                          = read_at<uint>(pool, base + sizeof(Index));
        info.last_count                   = read_at<uint>(pool, base + sizeof(Index) + 4u);
        info.first_count                  = read_at<uint>(pool, base + sizeof(Index) + 8u);
        const auto* values                = reinterpret_cast<const Value*>(pool.data() + base + 24u);
        const auto* indices               = reinterpret_cast<const Index*>(pool.data() + base + 24u +
                                                                           info.num * sizeof(Value));
        for (uint i = 0u; i < info.num; ++i) {
            info.entries.emplace_back(indices[i], values[i]);
        }
        return info;
    }

    uint row_for_offset(const std::vector<uint>& offsets, uint offset) {
        for (uint row = 0u; row + 1u < offsets.size(); ++row) {
            if (offset >= offsets[row] && offset < offsets[row + 1u]) {
                return row;
            }
        }
        return static_cast<uint>(offsets.size() - 2u);
    }

    template<typename T, typename Index = uint>
    spla::cl_mxm::ComputeSpgemmPartBuffers make_buffers(cl::CommandQueue&                            queue,
                                                        const spla::cl_mxm::ComputeSpgemmPartConfig& config,
                                                        const std::vector<uint>&                     offsets_a,
                                                        const std::vector<Index>&                    indices_a,
                                                        const std::vector<T>&                        values_a,
                                                        const std::vector<uint>&                     offsets_b,
                                                        const std::vector<Index>&                    indices_b,
                                                        const std::vector<T>&                        values_b,
                                                        uint                                         first_row,
                                                        uint                                         end_row,
                                                        uint                                         cut_off,
                                                        uint                                         initial_completion,
                                                        uint                                         initial_run_flags,
                                                        uint                                         pool_bytes       = kPoolBytes,
                                                        uint                                         pointer_capacity = kPointerCapacity,
                                                        uint                                         row_slots        = kOutputRows,
                                                        uint                                         rows_override    = 0u) {

        const auto        block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, indices_a.size());
        std::vector<uint> starting_ids(block_count + 2u, end_row);
        starting_ids[0] = first_row;
        starting_ids[1] = end_row;
        std::vector<uint>          nnz(block_count, static_cast<uint>(indices_a.size()));
        std::vector<uint>          chunk_counter(block_count, 0u);
        std::vector<uint>          run_flags(1u, initial_run_flags);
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
        buffers.direct_indices_base      = make_input(queue, indices_b);
        buffers.direct_values_base       = make_input(queue, values_b);
        buffers.nnz_count                = static_cast<uint>(indices_a.size());
        buffers.nnz_b_count              = static_cast<uint>(indices_b.size());
        buffers.rows                     = rows_override != 0u ? rows_override : static_cast<uint>(offsets_a.size() - 1u);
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

    RunResult read_result(cl::CommandQueue&                             queue,
                          const spla::cl_mxm::ComputeSpgemmPartConfig&  config,
                          const spla::cl_mxm::ComputeSpgemmPartBuffers& buffers,
                          uint                                          pool_bytes,
                          uint                                          pointer_capacity,
                          uint                                          row_slots) {
        const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, buffers.nnz_count);
        RunResult  result;
        result.pool                   = read<unsigned char>(queue, buffers.chunks, pool_bytes);
        result.pointers               = read<uint64_t>(queue, buffers.chunks_pointers, pointer_capacity);
        result.completion             = read<uint>(queue, buffers.completion_status, block_count);
        result.run_flags              = read<uint>(queue, buffers.run_flags, 1u);
        result.chunk_counters         = read<uint>(queue, buffers.chunk_counter, block_count);
        result.shared_rows_tracker    = read<uint>(queue, buffers.shared_rows_tracker, row_slots);
        result.row_counts             = read<uint>(queue, buffers.output_row_count, row_slots);
        result.row_chunk_counts       = read<uint>(queue, buffers.output_row_chunk_count, row_slots);
        result.row_heads              = read<uint64_t>(queue, buffers.output_row_list_heads, row_slots);
        result.chunk_alloc            = read<uint>(queue, buffers.chunk_alloc, 1u)[0];
        result.pointer_alloc          = read<uint>(queue, buffers.chunk_pointer_alloc, 1u)[0];
        result.chunk_pointer_position = read<uint>(queue, buffers.chunk_pointer_position, 1u)[0];
        return result;
    }

    template<typename T, typename Index = uint>
    RunResult run_kernel(const std::vector<uint>&                     offsets_a,
                         const std::vector<Index>&                    indices_a,
                         const std::vector<T>&                        values_a,
                         const std::vector<uint>&                     offsets_b,
                         const std::vector<Index>&                    indices_b,
                         const std::vector<T>&                        values_b,
                         uint                                         first_row,
                         uint                                         end_row,
                         uint                                         cut_off            = 1000u,
                         uint                                         initial_completion = 0u,
                         uint                                         initial_run_flags  = 0u,
                         const spla::cl_mxm::ComputeSpgemmPartConfig& config             = make_config<T>()) {
        auto* accelerator = spla::get_acc_cl();
        auto& queue       = accelerator->get_queue_default();

        auto buffers = make_buffers<T, Index>(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b,
                                              values_b, first_row, end_row, cut_off, initial_completion,
                                              initial_run_flags);

        if (spla::cl_mxm::compute_spgemm_part(queue, config, buffers) != spla::Status::Ok) {
            ADD_FAILURE() << "compute_spgemm_part failed";
            return {};
        }
        return read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);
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

TEST(OpenCLMxmComputeSpgemmPart, DirectChunkPoolOomSetsRunFlagOnly) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 1u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {1, 2};
    const std::vector<uint> offsets_b = {0u, 2u, 4u};
    const std::vector<uint> indices_b = {0u, 1u, 0u, 1u};
    const std::vector<int>  values_b  = {10, 20, 30, 40};

    auto& queue   = accelerator->get_queue_default();
    auto  config  = make_config<int>();
    auto  buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                 0u, 2u, 2u, 0u, 0u, 16u);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, 16u, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.run_flags[0], 1u);
    ASSERT_EQ(result.completion[0], 0u);
    EXPECT_EQ(result.chunk_alloc, 160u);
    EXPECT_EQ(result.pointer_alloc, 2u);
    EXPECT_EQ(result.chunk_counters[0], 0u);
    EXPECT_EQ(result.pointers, (std::vector<uint64_t>(kPointerCapacity, 0u)));
    EXPECT_EQ(result.row_counts, (std::vector<uint>(kOutputRows, 0u)));
    EXPECT_EQ(result.row_chunk_counts, (std::vector<uint>(kOutputRows, 0u)));
}

TEST(OpenCLMxmComputeSpgemmPart, OrdinaryCaseBitsIgnoreExpectedOverlap) {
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

    auto&             queue   = accelerator->get_queue_default();
    auto              config  = make_config<int>();
    auto              buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                             0u, 2u, 1000u, 0u, 0u);
    std::vector<uint> expected_overlap(kOutputRows, 1u);
    std::vector<uint> expected_overlap_inv(kOutputRows, 0x7FFFFFFFu);
    expected_overlap[1]              = 0x7FFFFFFFu;
    expected_overlap_inv[1]          = 0u;
    buffers.expected_row_overlap     = make_input(queue, expected_overlap);
    buffers.expected_row_overlap_inv = make_input(queue, expected_overlap_inv);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 1u);

    std::vector<uint> expected_chunk_counts(kOutputRows, 0u);
    expected_chunk_counts[0] = 1u;
    expected_chunk_counts[2] = 1u;
    EXPECT_EQ(result.row_chunk_counts, expected_chunk_counts);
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
    EXPECT_EQ(first.firstrow, 0u);
    EXPECT_EQ(first.first_count, 2u);
    EXPECT_EQ(first.last_count, 2u);
    EXPECT_EQ(second.firstrow, 2u);
    EXPECT_EQ(second.first_count, 2u);
    EXPECT_EQ(second.last_count, 2u);
    EXPECT_EQ(direct.firstrow, 1u);
    EXPECT_EQ(direct.last_count, 0xFFFFFFFFu);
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

    std::vector<uint> expected_chunk_counts(kOutputRows, 0u);
    expected_chunk_counts[0] = 1u;
    expected_chunk_counts[1] = 0x80000001u;
    expected_chunk_counts[2] = 1u;
    EXPECT_EQ(result.row_chunk_counts, expected_chunk_counts);
}

TEST(OpenCLMxmComputeSpgemmPart, SplitPoolOomUsesMaxBrokenRowRestart) {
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

    auto&          queue      = accelerator->get_queue_default();
    auto           config     = make_config<int>();
    constexpr uint pool_bytes = 160u;
    auto           buffers    = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                             0u, 2u, 3u, 0u, 0u, pool_bytes, kPointerCapacity, kOutputRows);

    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.run_flags[0], 1u);
    ASSERT_EQ(result.completion[0], 0x80000001u);
    ASSERT_EQ(result.pointer_alloc, 2u);
    ASSERT_EQ(result.chunk_alloc, 208u);

    const ChunkInfo first = find_chunk(result, 0u, false);
    ASSERT_EQ(first.num, 2u);
    const std::map<std::pair<uint, uint>, int> expected = {
            {{0u, 0u}, 10},
            {{0u, 1u}, 20},
    };
    EXPECT_EQ(decode_entries_by_header(result, first), expected);
    EXPECT_EQ(result.row_counts[0], 2u);
    EXPECT_EQ(result.row_counts[2], 0u);

    const RunResult resumed = run_kernel(offsets_a, indices_a, values_a,
                                         offsets_b, indices_b, values_b,
                                         0u, 2u, 3u, result.completion[0], 0u);
    ASSERT_EQ(resumed.completion[0], kDone);
    ASSERT_EQ(resumed.run_flags[0], 0u);
    EXPECT_EQ(resumed.pointer_alloc, 1u);

    EXPECT_EQ(find_pointer(resumed, 0u, false), 0u);
    EXPECT_EQ(find_pointer(resumed, 1u, true), 0u);
    ASSERT_NE(find_pointer(resumed, 2u, false), 0u);
    EXPECT_EQ(find_chunk(resumed, 2u, false).num, 2u);
    EXPECT_EQ(resumed.row_counts[0], 0u);
    EXPECT_EQ(resumed.row_counts[2], 2u);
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

    auto config                       = make_config<int>();
    config.threads                    = accelerator->get_wave_size();
    config.nnz_per_thread             = 2u;
    config.retain_elements_per_thread = 2u;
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

    const RunResult result = read_result(queue, config, buffers, 65536u, 2048u, 16u);
    for (uint block = 0u; block < block_count; ++block) {
        EXPECT_EQ(result.completion[block], kDone);
    }
    EXPECT_EQ(result.run_flags, (std::vector<uint>{0u}));
    EXPECT_GT(result.chunk_alloc, 0u);
    EXPECT_GT(result.pointer_alloc, 0u);

    std::map<std::pair<uint, uint>, int> expected;
    for (std::size_t i = 0u; i < indices_a.size(); ++i) {
        const uint row = row_for_offset(offsets_a, static_cast<uint>(i));
        expected[{row, indices_a[i]}] += values_b[indices_a[i]];
    }
    std::map<std::pair<uint, uint>, int> actual;
    for (uint64_t pointer : result.pointers) {
        if (pointer == 0u) {
            continue;
        }
        const auto entries = decode_entries_by_header(result, decode_chunk(result.pool, pointer));
        for (const auto& entry : entries) {
            actual[entry.first] += entry.second;
        }
    }
    EXPECT_EQ(actual, expected);
}

TEST(OpenCLMxmComputeSpgemmPart, AdditiveIdentityResultEmitted) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {2, -1};
    std::vector<uint>       offsets_b(9u, 4u);
    offsets_b[0]                      = 0u;
    offsets_b[1]                      = 2u;
    offsets_b[2]                      = 4u;
    const std::vector<uint> indices_b = {0u, 7u, 0u, 8u};
    const std::vector<int>  values_b  = {5, 10, 10, 9};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 1u);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);
    const ChunkInfo chunk = find_chunk(result, 0u, false);
    ASSERT_EQ(chunk.num, 3u);

    const std::map<std::pair<uint, uint>, int> expected = {
            {{0u, 0u}, 0},
            {{0u, 7u}, 20},
            {{0u, 8u}, -9},
    };
    EXPECT_EQ(decode_entries(result, chunk), expected);
    EXPECT_EQ(result.row_counts[0], 3u);
    EXPECT_EQ(result.row_chunk_counts[0] & 0x3FFFFFFFu, 1u);
}

TEST(OpenCLMxmComputeSpgemmPart, InterleavedRowsAcrossBlocks) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), accelerator->get_wave_size());

    auto config           = make_config<int>();
    config.threads        = accelerator->get_wave_size();
    config.nnz_per_thread = 1u;
    ASSERT_EQ(config.threads & (config.threads - 1u), 0u);

    const auto              block_nnz = config.threads * config.nnz_per_thread;
    const std::vector<uint> offsets_a = {0u, 8u, 16u, 24u};
    std::vector<uint>       indices_a(24u);
    std::vector<int>        values_a(24u, 1);
    for (uint i = 0u; i < 24u; ++i) {
        indices_a[i] = i % 4u;
    }
    const std::vector<uint> offsets_b = {0u, 1u, 2u, 3u, 4u};
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u};
    const std::vector<int>  values_b  = {1, 2, 3, 4};

    auto&      queue       = accelerator->get_queue_default();
    const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, 24u);
    ASSERT_EQ(block_count, 3u);
    ASSERT_EQ(block_nnz, 8u);
    auto              buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                             0u, 2u, 1000u, 0u, 0u, 65536u, 16u, 16u);
    std::vector<uint> starting_ids(block_count + 2u, 2u);
    for (uint block = 0u; block < block_count; ++block) {
        starting_ids[block]      = row_for_offset(offsets_a, block * block_nnz);
        starting_ids[block + 1u] = row_for_offset(offsets_a, (block + 1u) * block_nnz);
    }
    buffers.starting_ids = make_input(queue, starting_ids);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, 65536u, 16u, 16u);
    for (uint block = 0u; block < block_count; ++block) {
        EXPECT_EQ(result.completion[block], kDone);
    }
    EXPECT_EQ(result.run_flags, (std::vector<uint>{0u}));
    ASSERT_EQ(result.pointer_alloc, block_count);

    std::map<std::pair<uint, uint>, int> expected;
    for (uint i = 0u; i < 24u; ++i) {
        const uint row = row_for_offset(offsets_a, i);
        expected[{row, indices_a[i]}] += values_b[indices_a[i]];
    }
    std::map<std::pair<uint, uint>, int> actual;
    for (uint64_t pointer : result.pointers) {
        if (pointer == 0u) {
            continue;
        }
        const auto decoded = decode_chunk(result.pool, pointer);
        const auto entries = decode_entries_by_header(result, decoded);
        for (const auto& entry : entries) {
            actual[entry.first] += entry.second;
        }
    }
    EXPECT_EQ(actual, expected);
    for (uint row = 0u; row < 3u; ++row) {
        EXPECT_GT(result.row_counts[row], 0u);
        EXPECT_NE(result.row_heads[row], 0u);
    }
    std::vector<uint> tracker     = result.shared_rows_tracker;
    const auto        tracker_end = std::remove(tracker.begin(), tracker.end(), 0u);
    tracker.erase(tracker_end, tracker.end());
    std::sort(tracker.begin(), tracker.end());
    EXPECT_TRUE(tracker.empty());
}

TEST(OpenCLMxmComputeSpgemmPart, HeavyWeightDirectThresholdAndCaseBits) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 1u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {2, 3};
    std::vector<uint>       indices_b(11u);
    std::vector<int>        values_b(11u, 1);
    for (uint i = 0u; i < 5u; ++i) {
        indices_b[i] = 10u + i;
    }
    for (uint i = 0u; i < 6u; ++i) {
        indices_b[5u + i] = 20u + i;
    }
    std::vector<uint> offsets_b(27u, 11u);
    offsets_b[0] = 0u;
    offsets_b[1] = 5u;
    offsets_b[2] = 11u;

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 6u, 0u, 0u, make_config<int>());

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 2u);
    const uint64_t direct_pointer = find_pointer(result, 1u, true);
    ASSERT_NE(direct_pointer, 0u);
    const auto base = static_cast<std::size_t>(direct_pointer);
    EXPECT_EQ(read_at<uint>(result.pool, base + 4u), 6u);
    EXPECT_EQ(read_at<uint>(result.pool, base + 8u), 0xFFFFFFFFu);
    EXPECT_EQ(read_at<int>(result.pool, base + 48u), 3);
    EXPECT_EQ(read_at<uint64_t>(result.pool, base + 32u), 5u * sizeof(uint));
    EXPECT_EQ(read_at<uint64_t>(result.pool, base + 40u), 5u * sizeof(int));
    EXPECT_EQ(result.row_chunk_counts[1] & 0x80000000u, 0x80000000u);
    EXPECT_EQ(result.row_chunk_counts[1] & 0x3FFFFFFFu, 1u);
    EXPECT_EQ(result.row_counts[1], 0u);

    const ChunkInfo ordinary = find_chunk(result, 0u, false);
    ASSERT_EQ(ordinary.num, 5u);
    std::map<std::pair<uint, uint>, int> expected;
    for (uint i = 0u; i < 5u; ++i) {
        expected[{0u, 10u + i}] = 2;
    }
    EXPECT_EQ(decode_entries(result, ordinary), expected);
    EXPECT_EQ(result.row_counts[0], 5u);
}

TEST(OpenCLMxmComputeSpgemmPart, DirectChunkPublishesPositiveSharedRowTracker) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 0u, 1u};
    const std::vector<uint> indices_a = {0u};
    const std::vector<int>  values_a  = {1};
    const std::vector<uint> offsets_b = {0u, 1u};
    const std::vector<uint> indices_b = {0u};
    const std::vector<int>  values_b  = {1};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 1u, 1u, 0u, 0u, make_config<int>());

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);
    ASSERT_NE(result.row_heads[1], 0u);
    ASSERT_FALSE(result.shared_rows_tracker.empty());
    EXPECT_EQ(result.shared_rows_tracker[0], 1u);
}

TEST(OpenCLMxmComputeSpgemmPart, DirectChunkCaseBitsForMaxAndGeneralized) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 0u, 1u};
    const std::vector<uint> indices_a = {0u};
    const std::vector<int>  values_a  = {1};
    const uint              cut_off   = 256u;
    auto&                   queue     = accelerator->get_queue_default();
    const auto              config    = make_config<int>();

    for (const uint b_length : {cut_off, cut_off + 1u}) {
        std::vector<uint> offsets_b(b_length + 1u, b_length);
        offsets_b[0] = 0u;
        std::vector<uint> indices_b(b_length);
        std::vector<int>  values_b(b_length, 1);
        for (uint i = 0u; i < b_length; ++i) {
            indices_b[i] = i;
        }

        constexpr uint pool_bytes = 4096u;
        auto           buffers    = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b,
                                                 values_b, 0u, 1u, cut_off, 0u, 0u, pool_bytes);
        ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

        const RunResult result = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, kOutputRows);
        ASSERT_EQ(result.completion[0], kDone) << "b_length " << b_length;
        ASSERT_EQ(result.pointer_alloc, 1u) << "b_length " << b_length;
        ASSERT_FALSE(result.shared_rows_tracker.empty());
        EXPECT_EQ(result.shared_rows_tracker[0], 1u) << "b_length " << b_length;

        if (b_length == cut_off) {
            EXPECT_EQ(result.row_chunk_counts[1], 0x80000001u);
        } else {
            EXPECT_EQ(result.row_chunk_counts[1], 0xC0000001u);
        }
    }
}

TEST(OpenCLMxmComputeSpgemmPart, RetainedTailCrossesCombineIteration) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const auto wave_size = accelerator->get_wave_size();

    auto config                       = make_config<int>();
    config.threads                    = wave_size;
    config.nnz_per_thread             = 1u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;
    config.merge_max_path_options     = 1u;
    ASSERT_LE(config.threads, accelerator->get_max_wgs());

    const std::vector<uint> offsets_a = {0u, 2u, 4u, 6u};
    const std::vector<uint> indices_a = {0u, 0u, 0u, 0u, 0u, 0u};
    const std::vector<int>  values_a  = {1, 1, 1, 1, 1, 1};
    std::vector<uint>       offsets_b(9u, 4u);
    offsets_b[0]                      = 0u;
    offsets_b[1]                      = 4u;
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u};
    const std::vector<int>  values_b  = {1, 1, 1, 1};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 1000u, 0u, 0u, config);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 2u);
    const ChunkInfo first  = find_chunk(result, 0u, false);
    const ChunkInfo second = find_chunk(result, 1u, false);
    ASSERT_EQ(first.num, 4u);
    ASSERT_EQ(first.first_count, 4u);
    ASSERT_EQ(first.last_count, 4u);
    ASSERT_EQ(second.num, 8u);
    ASSERT_EQ(second.first_count, 4u);
    ASSERT_EQ(second.last_count, 4u);

    std::map<std::pair<uint, uint>, int> expected_first;
    std::map<std::pair<uint, uint>, int> expected_second;
    for (uint col = 0u; col < 4u; ++col) {
        expected_first[{0u, col}]  = 2;
        expected_second[{1u, col}] = 2;
        expected_second[{2u, col}] = 2;
    }
    EXPECT_EQ(decode_entries_by_header(result, first), expected_first);
    EXPECT_EQ(decode_entries_by_header(result, second), expected_second);
    EXPECT_EQ(result.row_counts[0], 4u);
    EXPECT_EQ(result.row_counts[1], 4u);
    EXPECT_EQ(result.row_counts[2], 4u);
}

TEST(OpenCLMxmComputeSpgemmPart, RetainedTailOomPublishesRestartDescriptor) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const auto wave_size = accelerator->get_wave_size();

    auto config                       = make_config<int>();
    config.threads                    = wave_size;
    config.nnz_per_thread             = 1u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;
    config.merge_max_path_options     = 1u;
    ASSERT_LE(config.threads, accelerator->get_max_wgs());

    const std::vector<uint> offsets_a = {0u, 2u, 4u, 6u};
    const std::vector<uint> indices_a = {0u, 0u, 0u, 0u, 0u, 0u};
    const std::vector<int>  values_a  = {1, 1, 1, 1, 1, 1};
    std::vector<uint>       offsets_b(9u, 4u);
    offsets_b[0]                      = 0u;
    offsets_b[1]                      = 4u;
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u};
    const std::vector<int>  values_b  = {1, 1, 1, 1};

    auto&          queue      = accelerator->get_queue_default();
    constexpr uint pool_bytes = 112u;
    auto           buffers    = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b,
                                             values_b, 0u, 2u, 1000u, 0u, 0u, pool_bytes);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.run_flags[0], 1u);
    ASSERT_EQ(result.completion[0], 0x80000001u);
    EXPECT_EQ(result.completion[0] & 0x80000000u, 0x80000000u);
    EXPECT_EQ(result.completion[0] & 0x7FFFFFFFu, 1u);
    ASSERT_EQ(result.pointer_alloc, 1u);
    ASSERT_EQ(result.chunk_alloc, 192u);

    const ChunkInfo first = find_chunk(result, 0u, false);
    ASSERT_EQ(first.num, 4u);
    EXPECT_EQ(result.row_counts[0], 4u);
    EXPECT_EQ(result.row_counts[1], 0u);
}

TEST(OpenCLMxmComputeSpgemmPart, BothOomBitsTogether) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const auto wave_size = accelerator->get_wave_size();

    auto config                       = make_config<int>();
    config.threads                    = wave_size;
    config.nnz_per_thread             = 1u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;
    config.merge_max_path_options     = 1u;

    const auto        block_nnz = config.threads * config.nnz_per_thread;
    std::vector<uint> offsets_a(3u * block_nnz + 1u);
    std::vector<uint> indices_a(3u * block_nnz, 0u);
    std::vector<int>  values_a(3u * block_nnz, 1);
    for (uint i = 0u; i < offsets_a.size(); ++i) {
        offsets_a[i] = i;
    }
    std::vector<uint> offsets_b(33u, 32u);
    offsets_b[0] = 0u;
    offsets_b[1] = 32u;
    std::vector<uint> indices_b(32u);
    std::vector<int>  values_b(32u, 1);
    for (uint i = 0u; i < 32u; ++i) {
        indices_b[i] = i;
    }

    auto&      queue       = accelerator->get_queue_default();
    const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, indices_a.size());
    ASSERT_EQ(block_count, 3u);
    auto buffers    = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                   0u, 23u, 1000u, 0u, 0u, 400u, 1u, 32u);
    buffers.cut_off = 1000u;
    std::vector<uint> starting_ids(block_count + 2u);
    for (uint block = 0u; block < block_count; ++block) {
        starting_ids[block]      = row_for_offset(offsets_a, block * block_nnz);
        starting_ids[block + 1u] = row_for_offset(offsets_a, (block + 1u) * block_nnz);
    }
    buffers.starting_ids = make_input(queue, starting_ids);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, 400u, 1u, 32u);
    EXPECT_EQ(std::count(result.completion.begin(), result.completion.end(), 16u), 1);
    const uint shared_flags = result.run_flags[0];
    EXPECT_EQ(shared_flags, 3u);
    EXPECT_EQ(result.chunk_alloc, 704u);
    EXPECT_EQ(result.pointer_alloc, 2u);
    EXPECT_EQ(result.chunk_pointer_position, 1u);
}

TEST(OpenCLMxmComputeSpgemmPart, RestartAfterPartialPointerPublication) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const auto config = make_config<int>();

    const std::vector<uint> offsets_a = {0u, 1u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {1, 2};
    const std::vector<uint> offsets_b = {0u, 6u, 12u};
    std::vector<uint>       indices_b;
    for (uint i = 0u; i < 6u; ++i) {
        indices_b.push_back(i);
    }
    for (uint i = 0u; i < 6u; ++i) {
        indices_b.push_back(i);
    }
    const std::vector<int> values_b(12u, 1);

    auto& queue   = accelerator->get_queue_default();
    auto  buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                 0u, 1u, 3u, 0u, 0u, 65536u, 1u, 16u);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult failed = read_result(queue, config, buffers, 65536u, 1u, 16u);
    ASSERT_EQ(failed.run_flags[0], 2u);
    ASSERT_EQ(failed.completion[0], 0u);
    EXPECT_EQ(failed.pointer_alloc, 2u);
    EXPECT_EQ(failed.chunk_pointer_position, 0u);
    EXPECT_EQ(failed.chunk_counters[0], 0u);
    EXPECT_EQ(failed.chunk_alloc, 160u);
    EXPECT_EQ(failed.pointers[0], 0u);

    std::vector<uint64_t> grown_pointers(3u, 0u);
    buffers.chunks_pointers        = make_input(queue, grown_pointers);
    buffers.chunk_pointer_capacity = 3u;
    buffers.chunk_pointer_alloc    = make_input(queue, std::vector<uint>{0u});
    buffers.chunk_pointer_position = make_input(queue, std::vector<uint>{0u});
    buffers.completion_status      = make_input(queue, std::vector<uint>{0u});
    buffers.run_flags              = make_input(queue, std::vector<uint>{0u});
    buffers.chunk_counter          = make_input(queue, std::vector<uint>{0u});
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult retried = read_result(queue, config, buffers, 65536u, 3u, 16u);
    ASSERT_EQ(retried.completion[0], kDone);
    EXPECT_EQ(retried.pointer_alloc, 2u);
    EXPECT_EQ(retried.chunk_alloc, 320u);
    ASSERT_NE(retried.pointers[0], 0u);
    ASSERT_NE(retried.pointers[1], 0u);

    const uint64_t row0_pointer = find_pointer(retried, 0u, true);
    const uint64_t row1_pointer = find_pointer(retried, 1u, true);
    ASSERT_NE(row0_pointer, 0u);
    ASSERT_NE(row1_pointer, 0u);
    EXPECT_EQ(read_at<uint64_t>(retried.pool, static_cast<std::size_t>(row0_pointer) + 32u), 0u);
    EXPECT_EQ(read_at<uint64_t>(retried.pool, static_cast<std::size_t>(row0_pointer) + 40u), 0u);
    EXPECT_EQ(read_at<uint64_t>(retried.pool, static_cast<std::size_t>(row1_pointer) + 32u), 6u * sizeof(uint));
    EXPECT_EQ(read_at<uint64_t>(retried.pool, static_cast<std::size_t>(row1_pointer) + 40u), 6u * sizeof(int));
    EXPECT_EQ(retried.row_chunk_counts[0] & 0x80000000u, 0x80000000u);
    EXPECT_EQ(retried.row_chunk_counts[0] & 0x3FFFFFFFu, 1u);
    EXPECT_EQ(retried.row_chunk_counts[1] & 0x80000000u, 0x80000000u);
    EXPECT_EQ(retried.row_chunk_counts[1] & 0x3FFFFFFFu, 1u);
}

TEST(OpenCLMxmComputeSpgemmPart, ExplicitSortTypeModes) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const auto wave_size = accelerator->get_wave_size();

    auto config                      = make_config<int>();
    config.threads                   = wave_size;
    config.nnz_per_thread            = 1u;
    config.input_elements_per_thread = 1u;
    config.merge_max_path_options    = 1u;

    auto& queue    = accelerator->get_queue_default();
    auto  run_mode = [&](uint mode, uint rows, uint cols, uint a_row, uint b_row, uint b_col) {
        auto local_config           = config;
        local_config.sort_type_mode = static_cast<int>(mode);
        std::vector<uint> offsets_a(static_cast<std::size_t>(rows) + 1u, 0u);
        std::vector<uint> indices_a = {0u};
        offsets_a[a_row + 1u]       = 1u;
        std::vector<int>  values_a  = {1};
        std::vector<uint> offsets_b(static_cast<std::size_t>(cols) + 1u, 0u);
        std::vector<uint> indices_b = {b_col};
        offsets_b[b_row + 1u]       = 1u;
        std::vector<int> values_b   = {2};
        auto             buffers    = make_buffers(queue, local_config, offsets_a, indices_a, values_a,
                                                    offsets_b, indices_b, values_b, a_row, a_row,
                                                    1000u, 0u, 0u, 65536u, 16u, rows);
        EXPECT_EQ(spla::cl_mxm::compute_spgemm_part(queue, local_config, buffers), spla::Status::Ok);
        return read_result(queue, local_config, buffers, 65536u, 16u, rows);
    };

    for (uint mode = 0u; mode < 3u; ++mode) {
        const uint      rows   = mode == 0u ? 16u : (mode == 1u ? 0x10000u : 0x20000u);
        const uint      cols   = mode == 0u ? 16u : (mode == 1u ? 16u : 0x20000u);
        const uint      a_row  = mode == 1u ? rows - 1u : 0u;
        const RunResult result = run_mode(mode, rows, cols, a_row, 0u, mode == 0u ? 7u : 0u);
        ASSERT_EQ(result.completion[0], kDone) << "mode " << mode;
        ASSERT_EQ(result.pointer_alloc, 1u) << "mode " << mode;
        const ChunkInfo chunk = find_chunk(result, a_row, false);
        ASSERT_EQ(chunk.num, 1u) << "mode " << mode;
        const std::map<std::pair<uint, uint>, int> expected = {{{a_row, mode == 0u ? 7u : 0u}, 2}};
        EXPECT_EQ(decode_entries(result, chunk), expected) << "mode " << mode;
    }
}

TEST(OpenCLMxmComputeSpgemmPart, SixtyFourBitIndices) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config       = make_config<int>();
    config.index_bits = 64u;

    const std::vector<uint>     offsets_a = {0u, 2u, 3u};
    const std::vector<uint64_t> indices_a = {0ull, 1ull, 1ull};
    const std::vector<int>      values_a  = {1, 2, 3};
    const std::vector<uint>     offsets_b = {0u, 3u, 4u, 6u};
    const std::vector<uint64_t> indices_b = {0ull, 1ull, 2ull, 1ull, 0ull, 2ull};
    const std::vector<int>      values_b  = {10, 20, 30, 40, 50, 60};

    for (uint mode : {0u, 1u}) {
        config.sort_type_mode  = mode;
        const RunResult result = run_kernel<int, uint64_t>(offsets_a, indices_a, values_a,
                                                           offsets_b, indices_b, values_b,
                                                           0u, 2u, 3u, 0u, 0u, config);
        ASSERT_EQ(result.completion[0], kDone) << "mode " << mode;
        ASSERT_EQ(result.pointer_alloc, 2u) << "mode " << mode;

        uint64_t direct_pointer = 0u;
        for (uint64_t pointer : result.pointers) {
            if (pointer != 0u && read_at<uint>(result.pool, static_cast<std::size_t>(pointer) + 12u) == 0xFFFFFFFFu) {
                direct_pointer = pointer;
                break;
            }
        }
        ASSERT_NE(direct_pointer, 0u) << "mode " << mode;
        EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(direct_pointer)), 0u) << "mode " << mode;
        EXPECT_EQ(read_at<uint>(result.pool, static_cast<std::size_t>(direct_pointer) + 8u), 3u) << "mode " << mode;
        EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(direct_pointer) + 32u), 0u) << "mode " << mode;
        EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(direct_pointer) + 40u), 0u) << "mode " << mode;
        EXPECT_EQ(read_at<int>(result.pool, static_cast<std::size_t>(direct_pointer) + 48u), 1) << "mode " << mode;
        EXPECT_EQ(result.row_counts[0], 1u) << "mode " << mode;
        EXPECT_EQ(result.row_counts[1], 1u) << "mode " << mode;
    }
}

TEST(OpenCLMxmComputeSpgemmPart, DirectChunkMixedValueWidth) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config       = make_config<int>();
    config.right_type = make_ulong_type();
    config.mul_op     = spla::make_ref<ULongBinaryOp>(
                            spla::INT, spla::INT, make_ulong_type(), "mul_int_ulong_csp_direct",
                            "(int a, ulong b) { return (int) ((int) (a) * (int) (b)); }", "mul_int_ulong_csp_direct")
                            .as<spla::OpBinary>();

    const std::vector<uint>          offsets_a     = {0u, 1u, 2u};
    const std::vector<uint>          indices_a     = {0u, 1u};
    const std::vector<int>           values_a      = {2, 3};
    const std::vector<std::uint64_t> values_a_pool = {2ull, 3ull};
    const std::vector<uint>          offsets_b     = {0u, 2u, 4u};
    const std::vector<uint>          indices_b     = {0u, 1u, 2u, 3u};
    const std::vector<std::uint64_t> values_b      = {10ull, 20ull, 30ull, 40ull};

    auto& queue      = accelerator->get_queue_default();
    auto  buffers    = make_buffers<std::uint64_t>(queue, config, offsets_a, indices_a, values_a_pool,
                                                   offsets_b, indices_b, values_b, 0u, 2u, 1u, 0u, 0u);
    buffers.values_a = make_input(queue, values_a);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config), spla::Status::Ok);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, buffers), spla::Status::Ok);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 2u);
    const uint64_t pointer = find_pointer(result, 1u, true);
    ASSERT_NE(pointer, 0u);
    EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(pointer) + 32u),
              2u * sizeof(uint));
    EXPECT_EQ(read_at<uint64_t>(result.pool, static_cast<std::size_t>(pointer) + 40u),
              2u * sizeof(std::uint64_t));
    EXPECT_EQ(read_at<int>(result.pool, static_cast<std::size_t>(pointer) + 48u), 3);
}

TEST(OpenCLMxmComputeSpgemmPart, SixtyFourBitValues) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint>     offsets_a = {0u, 1u};
    const std::vector<uint>     indices_a = {0u};
    const std::vector<uint64_t> values_a  = {4294967297ull};
    const std::vector<uint>     offsets_b = {0u, 1u};
    const std::vector<uint>     indices_b = {0u};
    const std::vector<uint64_t> values_b  = {3ull};

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 1u);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);

    const uint64_t pointer = result.pointers[0];
    ASSERT_NE(pointer, 0u);
    const auto chunk = decode_typed_chunk<uint, uint64_t>(result.pool, pointer);
    ASSERT_EQ(chunk.num, 1u);
    ASSERT_EQ(chunk.entries.size(), 1u);
    EXPECT_EQ(chunk.entries[0].first, 0u);
    EXPECT_EQ(chunk.entries[0].second, 4294967297ull * 3ull);
}

TEST(OpenCLMxmComputeSpgemmPart, LargeCombineBatchBeyondRetainWindow) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto       config       = make_config<int>();
    const uint output_count = config.threads * config.nnz_per_thread;
    ASSERT_GT(output_count, config.threads * config.retain_elements_per_thread);

    std::vector<uint> offsets_a = {0u, output_count};
    std::vector<uint> indices_a(output_count);
    std::vector<int>  values_a(output_count, 1);
    std::vector<uint> offsets_b(output_count + 1u);
    std::vector<uint> indices_b(output_count);
    std::vector<int>  values_b(output_count, 1);
    for (uint i = 0u; i < output_count; ++i) {
        indices_a[i] = i;
        offsets_b[i] = i;
        indices_b[i] = i;
    }
    offsets_b[output_count] = output_count;

    auto& queue   = accelerator->get_queue_default();
    auto  buffers = make_buffers(queue, config, offsets_a, indices_a, values_a,
                                 offsets_b, indices_b, values_b, 0u, 1u, 0u, 0u, 0u, 8192u);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, 8192u, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);
    const ChunkInfo chunk = find_chunk(result, 0u, false);
    ASSERT_EQ(chunk.num, output_count);
    EXPECT_EQ(result.row_counts[0], output_count);

    std::map<std::pair<uint, uint>, int> expected;
    for (uint i = 0u; i < output_count; ++i) {
        expected[{0u, i}] = 1;
    }
    EXPECT_EQ(decode_entries(result, chunk), expected);
}

TEST(OpenCLMxmComputeSpgemmPart, EncodedRowsWithDirectSplit) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config                       = make_config<int>();
    config.sort_type_mode             = 1;
    config.threads                    = kThreads;
    config.nnz_per_thread             = 1u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;

    constexpr uint rows         = 200001u;
    constexpr uint first_direct = 100000u;
    constexpr uint last_direct  = 110000u;
    constexpr uint last_row     = 200000u;

    std::vector<uint> offsets_a(rows + 1u, 0u);
    std::fill(offsets_a.begin() + first_direct + 1u, offsets_a.begin() + last_direct + 1u, 1u);
    std::fill(offsets_a.begin() + last_direct + 1u, offsets_a.begin() + last_row + 1u, 2u);
    offsets_a[last_row + 1u]          = 3u;
    const std::vector<uint> indices_a = {0u, 1u, 2u};
    const std::vector<int>  values_a  = {1, 1, 1};
    const std::vector<uint> offsets_b = {0u, 2u, 4u, 5u};
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u, 4u};
    const std::vector<int>  values_b  = {1, 1, 1, 1, 1};

    auto& queue   = accelerator->get_queue_default();
    auto  buffers = make_buffers(queue, config, offsets_a, indices_a, values_a,
                                 offsets_b, indices_b, values_b, first_direct, last_row, 2u, 0u, 0u,
                                 8192u, kPointerCapacity, rows);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(
                      config, spla::cl_mxm::current_compute_spgemm_part_limits(), rows, 3u),
              spla::Status::Ok);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, 8192u, kPointerCapacity, rows);
    ASSERT_EQ(result.completion[0], kDone);
    EXPECT_EQ(result.pointer_alloc, 3u);
    EXPECT_NE(find_pointer(result, first_direct, true), 0u);
    EXPECT_NE(find_pointer(result, last_direct, true), 0u);

    const ChunkInfo chunk = find_chunk(result, last_row, false);
    ASSERT_EQ(chunk.num, 1u);
    EXPECT_EQ(result.row_counts[last_row], 1u);
    const std::map<std::pair<uint, uint>, int> expected = {{{last_row, 4u}, 1}};
    EXPECT_EQ(decode_entries(result, chunk), expected);
}

TEST(OpenCLMxmComputeSpgemmPart, EncodedRowsRetainedTailOomUsesEncodedRestartDescriptor) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const auto wave_size = accelerator->get_wave_size();

    auto config                       = make_config<int>();
    config.sort_type_mode             = 1;
    config.threads                    = wave_size;
    config.nnz_per_thread             = 1u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;
    config.merge_max_path_options     = 1u;
    ASSERT_LE(config.threads, accelerator->get_max_wgs());

    constexpr uint rows         = 3u;
    constexpr uint first_row    = 0u;
    constexpr uint retained_row = 1u;
    constexpr uint last_row     = 2u;

    const std::vector<uint> offsets_a = {0u, 2u, 4u, 6u};
    const std::vector<uint> indices_a = {0u, 0u, 0u, 0u, 0u, 0u};
    const std::vector<int>  values_a  = {1, 1, 1, 1, 1, 1};
    std::vector<uint>       offsets_b(9u, 4u);
    offsets_b[0]                      = 0u;
    offsets_b[1]                      = 4u;
    const std::vector<uint> indices_b = {0u, 1u, 2u, 3u};
    const std::vector<int>  values_b  = {1, 1, 1, 1};

    auto&          queue      = accelerator->get_queue_default();
    constexpr uint pool_bytes = 112u;
    auto           buffers    = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b,
                                             values_b, first_row, rows, 1000u, 0u, 0u, pool_bytes, kPointerCapacity,
                                             kOutputRows);
    ASSERT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(
                      config, spla::cl_mxm::current_compute_spgemm_part_limits(), rows, 4u),
              spla::Status::Ok);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult result = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, rows);
    ASSERT_EQ(result.run_flags[0], 1u);
    ASSERT_EQ(result.completion[0], 0x80000002u);
    EXPECT_EQ(result.completion[0] & 0x80000000u, 0x80000000u);
    EXPECT_EQ(result.completion[0] & 0x7FFFFFFFu, 2u);
    ASSERT_EQ(result.pointer_alloc, 1u);
    ASSERT_EQ(result.chunk_alloc, 192u);
    const ChunkInfo first = find_chunk(result, first_row, false);
    ASSERT_EQ(first.num, 4u);
    EXPECT_EQ(result.row_counts[first_row], 4u);
    EXPECT_EQ(result.row_counts[retained_row], 0u);

    auto resumed_buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                        first_row, rows, 1000u, result.completion[0], 0u, kPoolBytes, kPointerCapacity,
                                        kOutputRows);

    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, resumed_buffers), spla::Status::Ok);

    const RunResult resumed = read_result(queue, config, resumed_buffers, kPoolBytes, kPointerCapacity, rows);
    ASSERT_EQ(resumed.completion[0], kDone);
    ASSERT_EQ(resumed.run_flags[0], 0u);
    ASSERT_EQ(resumed.pointer_alloc, 1u);
    EXPECT_EQ(find_pointer(resumed, first_row, false), 0u);
    ASSERT_NE(find_pointer(resumed, retained_row, false), 0u);
    const ChunkInfo resumed_chunk = find_chunk(resumed, retained_row, false);
    EXPECT_EQ(resumed_chunk.num, 8u);
    EXPECT_EQ(resumed.row_counts[first_row], 0u);
    EXPECT_EQ(resumed.row_counts[retained_row], 4u);
    EXPECT_EQ(resumed.row_counts[last_row], 4u);
}


TEST(OpenCLMxmComputeSpgemmPart, RowsBeyondDeclaredRowsAreIgnored) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 2u, 4u, 6u};
    const std::vector<uint> indices_a = {0u, 1u, 0u, 1u, 0u, 1u};
    const std::vector<int>  values_a  = {1, 2, 3, 4, 5, 6};
    const std::vector<uint> offsets_b = {0u, 1u, 2u};
    const std::vector<uint> indices_b = {0u, 1u};
    const std::vector<int>  values_b  = {10, 20};
    auto&                   queue     = accelerator->get_queue_default();

    for (const uint cut_off : {1000u, 1u}) {
        auto config  = make_config<int>();
        auto buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                    0u, 2u, cut_off, 0u, 0u, kPoolBytes, kPointerCapacity, kOutputRows, 2u);
        ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

        const RunResult result = read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);
        ASSERT_EQ(result.completion[0], kDone);
        EXPECT_EQ(result.pointer_alloc, cut_off == 1u ? 4u : 1u);
        EXPECT_EQ(result.row_counts[0], cut_off == 1u ? 0u : 2u);
        EXPECT_EQ(result.row_counts[1], cut_off == 1u ? 0u : 2u);
        EXPECT_EQ(result.row_counts[2], 0u);
        EXPECT_EQ(result.row_chunk_counts[0] & 0x3FFFFFFFu, cut_off == 1u ? 2u : 1u);
        EXPECT_EQ(result.row_chunk_counts[1] & 0x3FFFFFFFu, cut_off == 1u ? 2u : 1u);
        EXPECT_EQ(result.row_chunk_counts[2], 0u);
        EXPECT_EQ(result.row_heads[2], 0u);

        if (cut_off == 1u) {
            continue;
        }
        const std::map<std::pair<uint, uint>, int> expected = {{{0u, 0u}, 10},
                                                               {{0u, 1u}, 40},
                                                               {{1u, 0u}, 30},
                                                               {{1u, 1u}, 80}};
        EXPECT_EQ(decode_entries_by_header(result, decode_chunk(result.pool, result.pointers[0])), expected);
    }
}

TEST(OpenCLMxmComputeSpgemmPart, DynamicKeyBitsPreserveWideColumnRange) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const std::vector<uint> offsets_a = {0u, 1u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {1, 2};
    std::vector<uint>       offsets_b = {0u, 32u, 64u};
    offsets_b.resize(33u, 0u);
    std::vector<uint> indices_b;
    std::vector<int>  values_b;
    for (uint b_row = 0u; b_row < 2u; ++b_row) {
        for (uint col = 0u; col < 32u; ++col) {
            indices_b.push_back(col);
            values_b.push_back(static_cast<int>(col + 1u));
        }
    }

    auto& queue   = accelerator->get_queue_default();
    auto  config  = make_config<int>();
    auto  buffers = make_buffers(queue, config, offsets_a, indices_a, values_a, offsets_b, indices_b, values_b,
                                 0u, 2u, 1000u, 0u, 0u);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);
    const RunResult result = read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    EXPECT_EQ(result.row_counts[0], 32u);
    EXPECT_EQ(result.row_counts[1], 32u);

    std::map<std::pair<uint, uint>, int> actual;
    for (uint64_t pointer : result.pointers) {
        if (pointer == 0u) {
            continue;
        }
        const ChunkInfo chunk = decode_chunk(result.pool, pointer);
        if (chunk.last_count == 0xFFFFFFFFu) {
            continue;
        }
        for (const auto& item : decode_entries_by_header(result, chunk)) {
            actual[item.first] = item.second;
        }
    }

    std::map<std::pair<uint, uint>, int> expected;
    for (uint col = 0u; col < 32u; ++col) {
        expected[{0u, col}] = static_cast<int>(col + 1u);
        expected[{1u, col}] = 2 * static_cast<int>(col + 1u);
    }
    EXPECT_EQ(actual, expected);
}

TEST(OpenCLMxmComputeSpgemmPart, StatusMaskStopsBeforeAnyWork) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config        = make_config<int>();
    config.status_mask = 1u;

    const auto              nnz_per_block = config.threads * config.nnz_per_thread;
    const auto              total_nnz     = 2u * nnz_per_block;
    const std::vector<uint> offsets_a     = {0u, nnz_per_block, total_nnz};
    const std::vector<uint> indices_a(total_nnz, 0u);
    const std::vector<int>  values_a(total_nnz, 1);
    const std::vector<uint> offsets_b = {0u, 1u};
    const std::vector<uint> indices_b = {0u};
    const std::vector<int>  values_b  = {7};

    const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, indices_a.size());
    ASSERT_EQ(block_count, 2u);

    const RunResult result = run_kernel(offsets_a, indices_a, values_a,
                                        offsets_b, indices_b, values_b,
                                        0u, 2u, 1000u, 0u, 0u, config);

    EXPECT_EQ(result.completion, (std::vector<uint>(block_count, 0u)));
    EXPECT_EQ(result.run_flags, (std::vector<uint>{1u}));
    EXPECT_EQ(result.chunk_alloc, 0u);
    EXPECT_EQ(result.pointer_alloc, 0u);
    EXPECT_EQ(result.pointers, (std::vector<uint64_t>(kPointerCapacity, 0u)));
    EXPECT_EQ(result.row_counts, (std::vector<uint>(kOutputRows, 0u)));
    EXPECT_EQ(result.row_chunk_counts, (std::vector<uint>(kOutputRows, 0u)));
    EXPECT_EQ(result.row_heads, (std::vector<uint64_t>(kOutputRows, 0u)));
}

TEST(OpenCLMxmComputeSpgemmPart, WrapperConfigAndValidation) {
    ASSERT_TRUE(ensure_opencl());

    auto config = make_config<int>();
    EXPECT_EQ(config.status_mask, 0u);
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
              spla::Status::Ok);
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config, spla::cl_mxm::current_compute_spgemm_part_limits(),
                                                                16u, 0x800000u),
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
    auto shared_broken                = group_buffers;
    shared_broken.shared_row_capacity = 1u;
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, shared_broken),
              spla::Status::InvalidArgument);
    auto group_broken = group_buffers;
    group_broken.nnz  = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
    group_broken                   = group_buffers;
    group_broken.completion_status = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
    group_broken               = group_buffers;
    group_broken.chunk_counter = make_input(queue, std::vector<uint>{0u});
    EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, group_broken), spla::Status::InvalidArgument);
}

TEST(OpenCLMxmComputeSpgemmPart, SortModeFits32BitKey) {
    const auto config = make_config<int>();
    EXPECT_EQ(spla::cl_mxm::csp_col_bits(227320u), 18u);
    EXPECT_EQ(spla::cl_mxm::csp_row_bits(config, 1u, 227320u, 256u), 9u);
    EXPECT_EQ(spla::cl_mxm::csp_arow_reference_bits(256u), 16u);
    EXPECT_EQ(spla::cl_mxm::csp_arow_reference_bits(65536u), 16u);
    EXPECT_EQ(spla::cl_mxm::csp_arow_reference_bits(65537u), 17u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 16u, 16u, 256u), 0u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 8u, 256u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 8u, 227320u, 256u), 0u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 227320u, 256u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 227320u, 227320u, 256u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 0x10000u, 256u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 0x7fffffu, 256u), 1u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, 0x10000u, 0x800000u, 256u), 2u);

    spla::cl_mxm::SortAndCombineConfig sort_config;
    ASSERT_EQ(spla::cl_mxm::csp_sort_config(config, 227320u, 227320u, sort_config), spla::Status::Ok);
    EXPECT_EQ(sort_config.key_bits, 32u);
    EXPECT_EQ(sort_config.sort_bits, 9u + 18u);

    ASSERT_EQ(spla::cl_mxm::csp_sort_config(config, 0x10000u, 0x800000u, sort_config), spla::Status::Ok);
    EXPECT_EQ(sort_config.key_bits, 64u);
    EXPECT_EQ(sort_config.sort_bits, spla::cl_mxm::csp_row_bits(config, 2u, 0x10000u, 256u) + 24u);
}

TEST(OpenCLMxmComputeSpgemmPart, SacTileMatchesCombineElements) {
    const auto config = make_config<int>();
    EXPECT_EQ(config.input_elements_per_thread + config.retain_elements_per_thread, 3u);

    spla::cl_mxm::SortAndCombineConfig sort_config;
    ASSERT_EQ(spla::cl_mxm::csp_sort_config(config, 16u, 16u, sort_config), spla::Status::Ok);
    EXPECT_EQ(sort_config.elements_per_thread, 3u);
    EXPECT_EQ(spla::cl_mxm::sac_tile_slots(sort_config), 384u);
    EXPECT_EQ(spla::cl_mxm::sac_exchange_slots(sort_config, 32u), spla::cl_mxm::sac_tile_slots(sort_config));
}

TEST(OpenCLMxmComputeSpgemmPart, LmAddrBitShiftEquivalence) {
    for (uint32_t addr = 0u; addr < 100000u; ++addr) {
        const uint32_t expected = addr + (addr / 32u);
        const uint32_t shifted  = addr + (addr >> 5u);
        EXPECT_EQ(shifted, expected) << "Mismatch at address " << addr;
    }
    const std::vector<uint32_t> test_cases = {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 1023u, 1024u, 65535u, 65536u, 1000000u};
    for (uint32_t addr : test_cases) {
        EXPECT_EQ(addr + (addr >> 5u), addr + (addr / 32u));
    }
}

TEST(OpenCLMxmComputeSpgemmPart, StreamlinedHotLoopMultipleRowsAndChunks) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);

    auto config = make_config<int>();

    const uint              rows      = 4u;
    const std::vector<uint> offsets_a = {0u, 2u, 4u, 6u, 8u};
    const std::vector<uint> indices_a = {0u, 1u, 1u, 2u, 0u, 2u, 1u, 2u};
    const std::vector<int>  values_a  = {1, 2, 3, 4, 5, 6, 7, 8};

    const std::vector<uint> offsets_b = {0u, 2u, 4u, 6u};
    const std::vector<uint> indices_b = {0u, 1u, 1u, 2u, 0u, 2u};
    const std::vector<int>  values_b  = {10, 20, 30, 40, 50, 60};

    const RunResult result = run_kernel<int>(offsets_a, indices_a, values_a,
                                             offsets_b, indices_b, values_b,
                                             0u, rows - 1u, rows, 0u, 0u, config);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.pointer_alloc, 1u);

    const ChunkInfo chunk = find_chunk(result, 0u, false);
    ASSERT_GT(chunk.num, 0u);
    const auto decoded = decode_entries(result, chunk);
    EXPECT_FALSE(decoded.empty());

    for (uint r = 0u; r < rows; ++r) {
        EXPECT_GT(result.row_counts[r], 0u) << "Row " << r << " should have non-zero row count";
    }

    for (const auto& entry : decoded) {
        EXPECT_LT(entry.first.first, rows);
        EXPECT_NE(entry.second, 0);
    }
}

TEST(OpenCLMxmComputeSpgemmPart, SMemFootprintEnablesDoubleOccupancy) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);

    const auto limits     = spla::cl_mxm::current_compute_spgemm_part_limits();
    const auto config_int = make_config<int>();

    const auto local_bytes_int =
            spla::cl_mxm::compute_spgemm_part_local_memory_bytes(config_int, limits, 16u, 4u);
    // Footprint for standard 32-bit types must be <= 16 KB (reduced after eliminating CspTempMem::emit staging)
    EXPECT_LE(local_bytes_int, 16384u);
    // Fits at least 3 workgroups on standard 48 KB local memory hardware
    EXPECT_LE(3u * local_bytes_int, 49152u);

    // Verify float semiring
    const auto config_float = make_config<float>();
    const auto local_bytes_float =
            spla::cl_mxm::compute_spgemm_part_local_memory_bytes(config_float, limits, 16u, 4u);
    EXPECT_LE(local_bytes_float, 16384u);
    EXPECT_LE(3u * local_bytes_float, 49152u);

    // Verify 64-bit value semiring
    const auto config_ulong = make_config<std::uint64_t>();
    const auto local_bytes_ulong =
            spla::cl_mxm::compute_spgemm_part_local_memory_bytes(config_ulong, limits, 16u, 4u);
    EXPECT_LE(local_bytes_ulong, 20480u);
}

TEST(OpenCLMxmComputeSpgemmPart, UnionSMemRetainedTailAcrossIterations) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config = make_config<int>();

    const uint rows = 4u;
    const uint cols = 16u;

    std::vector<uint> offsets_a(rows + 1u);
    std::vector<uint> indices_a;
    std::vector<int>  values_a;

    for (uint r = 0u; r < rows; ++r) {
        offsets_a[r] = static_cast<uint>(indices_a.size());
        for (uint c = 0u; c < 8u; ++c) {
            indices_a.push_back((r + c) % 8u);
            values_a.push_back(1);
        }
    }
    offsets_a[rows] = static_cast<uint>(indices_a.size());

    std::vector<uint> offsets_b(9u);
    std::vector<uint> indices_b;
    std::vector<int>  values_b;
    for (uint r = 0u; r < 8u; ++r) {
        offsets_b[r] = static_cast<uint>(indices_b.size());
        for (uint c = 0u; c < 8u; ++c) {
            indices_b.push_back((r * 2u + c) % cols);
            values_b.push_back(2);
        }
    }
    offsets_b[8] = static_cast<uint>(indices_b.size());

    const RunResult result = run_kernel<int>(offsets_a, indices_a, values_a,
                                             offsets_b, indices_b, values_b,
                                             0u, rows - 1u, 1000u, 0u, 0u, config);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_GT(result.pointer_alloc, 0u);

    std::map<std::pair<uint, uint>, int> ref;
    for (uint r = 0u; r < rows; ++r) {
        for (uint a_idx = offsets_a[r]; a_idx < offsets_a[r + 1u]; ++a_idx) {
            const uint k = indices_a[a_idx];
            const int  v = values_a[a_idx];
            for (uint b_idx = offsets_b[k]; b_idx < offsets_b[k + 1u]; ++b_idx) {
                const uint col = indices_b[b_idx];
                const int  vb  = values_b[b_idx];
                ref[{r, col}] += v * vb;
            }
        }
    }

    std::map<std::pair<uint, uint>, int> actual;
    for (uint64_t pointer : result.pointers) {
        if (pointer == 0u) {
            continue;
        }
        const ChunkInfo chunk = decode_chunk(result.pool, pointer);
        if (chunk.num > 0u) {
            const auto decoded = decode_entries(result, chunk);
            for (const auto& entry : decoded) {
                actual[entry.first] += entry.second;
            }
        }
    }

    EXPECT_EQ(actual, ref);
}

TEST(OpenCLMxmComputeSpgemmPart, RetainPathAndUnionSyncStress) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config = make_config<int>();

    const uint rows   = kOutputRows;
    const uint b_rows = 32u;
    const uint cols   = b_rows;

    std::vector<uint> offsets_a(rows + 1u);
    std::vector<uint> indices_a;
    std::vector<int>  values_a;
    for (uint r = 0u; r < rows; ++r) {
        offsets_a[r] = static_cast<uint>(indices_a.size());
        for (uint c = 0u; c < 16u; ++c) {
            indices_a.push_back((r * 3u + c) % b_rows);
            values_a.push_back(static_cast<int>((r + c) % 5u) + 1);
        }
    }
    offsets_a[rows] = static_cast<uint>(indices_a.size());

    std::vector<uint> offsets_b(b_rows + 1u);
    std::vector<uint> indices_b;
    std::vector<int>  values_b;
    for (uint r = 0u; r < b_rows; ++r) {
        offsets_b[r]       = static_cast<uint>(indices_b.size());
        const uint row_len = 16u + (r % 5u) * 4u;
        for (uint c = 0u; c < row_len; ++c) {
            indices_b.push_back((r * 7u + c) % cols);
            values_b.push_back(static_cast<int>((r + c) % 3u) + 1);
        }
    }
    offsets_b[b_rows] = static_cast<uint>(indices_b.size());

    std::map<std::pair<uint, uint>, int> ref_nondirect;
    const uint                           cut_off = 1000u;
    for (uint r = 0u; r < rows; ++r) {
        for (uint a_idx = offsets_a[r]; a_idx < offsets_a[r + 1u]; ++a_idx) {
            const uint k = indices_a[a_idx];
            const int  v = values_a[a_idx];
            for (uint b_idx = offsets_b[k]; b_idx < offsets_b[k + 1u]; ++b_idx) {
                const uint col = indices_b[b_idx];
                const int  vb  = values_b[b_idx];
                ref_nondirect[{r, col}] += v * vb;
            }
        }
    }

    const uint pool_bytes             = 65536u;
    const uint pointer_capacity       = 256u;
    uint       baseline_chunk_alloc   = 0u;
    uint       baseline_pointer_alloc = 0u;
    auto&      queue                  = accelerator->get_queue_default();
    for (int iter = 0; iter < 10; ++iter) {
        auto buffers = make_buffers<int>(queue, config, offsets_a, indices_a, values_a,
                                         offsets_b, indices_b, values_b,
                                         0u, rows - 1u, cut_off, 0u, 0u,
                                         pool_bytes, pointer_capacity, rows);
        ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok) << "iter=" << iter;
        const RunResult result = read_result(queue, config, buffers, pool_bytes, pointer_capacity, rows);

        ASSERT_EQ(result.completion[0], kDone) << "iter=" << iter;
        ASSERT_EQ(result.run_flags[0], 0u) << "iter=" << iter;
        if (iter == 0) {
            baseline_chunk_alloc   = result.chunk_alloc;
            baseline_pointer_alloc = result.pointer_alloc;
        } else {
            EXPECT_EQ(result.chunk_alloc, baseline_chunk_alloc) << "iter=" << iter;
            EXPECT_EQ(result.pointer_alloc, baseline_pointer_alloc) << "iter=" << iter;
        }

        std::map<std::pair<uint, uint>, int> actual_nondirect;
        for (uint64_t pointer : result.pointers) {
            if (pointer == 0u) {
                continue;
            }
            const ChunkInfo chunk = decode_chunk(result.pool, pointer);
            if (chunk.num > 0u) {
                const auto decoded = decode_entries(result, chunk);
                for (const auto& entry : decoded) {
                    actual_nondirect[entry.first] += entry.second;
                }
            }
        }

        EXPECT_EQ(actual_nondirect, ref_nondirect) << "iter=" << iter;
    }
}

TEST(OpenCLMxmComputeSpgemmPart, Mode1LargeColumnsWithFullBlockRowRange) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    const auto config = make_config<int>();
    const uint rows   = 0x10000u;
    const uint cols   = 227320u;
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part_sort_type_mode(config, rows, cols, 256u), 1u);

    std::vector<uint> offsets_a(rows + 1u, 256u);
    std::vector<uint> indices_a(256u);
    std::vector<int>  values_a(256u);
    for (uint r = 0u; r < 256u; ++r) {
        offsets_a[r] = r;
        indices_a[r] = r % 2u;
        values_a[r]  = static_cast<int>(r + 1u);
    }

    std::vector<uint> offsets_b(cols + 1u, 4u);
    offsets_b[0]                      = 0u;
    offsets_b[1]                      = 2u;
    const std::vector<uint> indices_b = {0u, cols - 1u, 17u, cols - 1u};
    const std::vector<int>  values_b  = {2, 3, 5, 7};

    std::map<std::pair<uint, uint>, int> ref;
    for (uint r = 0u; r < 256u; ++r) {
        const uint k = indices_a[r];
        const int  v = values_a[r];
        for (uint b_idx = offsets_b[k]; b_idx < offsets_b[k + 1u]; ++b_idx) {
            ref[{r, indices_b[b_idx]}] += v * values_b[b_idx];
        }
    }

    const uint pool_bytes       = 65536u;
    const uint pointer_capacity = 256u;
    auto&      queue            = accelerator->get_queue_default();
    auto       buffers          = make_buffers<int>(queue, config, offsets_a, indices_a, values_a,
                                                    offsets_b, indices_b, values_b,
                                                    0u, rows - 1u, 1000u, 0u, 0u,
                                                    pool_bytes, pointer_capacity, rows);
    buffers.cols                = cols;

    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);
    const RunResult result = read_result(queue, config, buffers, pool_bytes, pointer_capacity, rows);

    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);

    std::map<std::pair<uint, uint>, int> actual;
    for (uint64_t pointer : result.pointers) {
        if (pointer == 0u) {
            continue;
        }
        const ChunkInfo chunk = decode_chunk(result.pool, pointer);
        if (chunk.num > 0u) {
            const auto decoded = decode_entries(result, chunk);
            for (const auto& entry : decoded) {
                actual[entry.first] += entry.second;
            }
        }
    }

    EXPECT_EQ(actual, ref);
}

TEST(OpenCLMxmComputeSpgemmPart, SubgroupAndFallbackEquivalenceWithDirectSplit) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    EXPECT_NE(std::string(source_mxm_compute_spgemm_part).find("#ifdef cl_khr_subgroups"), std::string::npos);

    const auto limits = spla::cl_mxm::current_compute_spgemm_part_limits();
    auto       config = make_config<int>();

    const std::vector<uint> offsets_a = {0u, 1u, 2u, 3u, 4u};
    const std::vector<uint> indices_a = {0u, 1u, 2u, 1u};
    const std::vector<int>  values_a  = {1, 2, 3, 4};
    const std::vector<uint> offsets_b = {0u, 2u, 5u, 7u};
    const std::vector<uint> indices_b = {0u, 1u, 0u, 1u, 2u, 1u, 2u};
    const std::vector<int>  values_b  = {10, 20, 30, 40, 50, 60, 70};

    const RunResult default_result = run_kernel(offsets_a, indices_a, values_a,
                                                offsets_b, indices_b, values_b,
                                                0u, 3u, 3u, 0u, 0u, config);
    ASSERT_EQ(default_result.completion[0], kDone);
    ASSERT_EQ(default_result.run_flags[0], 0u);

    auto&      queue              = accelerator->get_queue_default();
    const auto run_with_subgroups = [&](int has_subgroups, int has_shuffle_relative) {
        auto buffers = make_buffers<int>(queue, config, offsets_a, indices_a, values_a,
                                         offsets_b, indices_b, values_b, 0u, 3u, 3u, 0u, 0u);
        EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_config(config, limits, buffers.rows, buffers.cols),
                  spla::Status::Ok);
        EXPECT_EQ(spla::cl_mxm::validate_compute_spgemm_part_buffers(config, buffers), spla::Status::Ok);

        spla::CLProgramBuilder builder;
        builder.add_define("SPLA_HAS_SUBGROUPS", has_subgroups);
        builder.add_define("SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE", has_shuffle_relative);
        spla::cl_mxm::setup_compute_spgemm_part_builder(builder, config, limits, buffers.rows, buffers.cols).acquire();
        auto kernel = builder.make_kernel("spla_mxm_compute_spgemm_part_kernel");
        kernel.setArg(0, buffers.values_a);
        kernel.setArg(1, buffers.indices_a);
        kernel.setArg(2, buffers.offsets_a);
        kernel.setArg(3, buffers.values_b);
        kernel.setArg(4, buffers.indices_b);
        kernel.setArg(5, buffers.offsets_b);
        kernel.setArg(6, buffers.starting_ids);
        kernel.setArg(7, buffers.nnz);
        kernel.setArg(8, buffers.rows);
        kernel.setArg(9, buffers.chunks);
        kernel.setArg(10, buffers.chunk_alloc);
        kernel.setArg(11, buffers.chunk_worst_case);
        kernel.setArg(12, buffers.chunk_size);
        kernel.setArg(13, buffers.chunks_pointers);
        kernel.setArg(14, buffers.chunk_pointer_alloc);
        kernel.setArg(15, buffers.chunk_pointer_capacity);
        kernel.setArg(16, buffers.output_row_count);
        kernel.setArg(17, buffers.output_row_list_heads);
        kernel.setArg(18, buffers.output_row_chunk_count);
        kernel.setArg(19, buffers.shared_rows_tracker);
        kernel.setArg(20, buffers.shared_rows_alloc);
        kernel.setArg(21, buffers.expected_row_overlap);
        kernel.setArg(22, buffers.expected_row_overlap_inv);
        kernel.setArg(23, buffers.run_flags);
        kernel.setArg(24, buffers.completion_status);
        kernel.setArg(25, buffers.chunk_counter);
        kernel.setArg(26, buffers.chunk_pointer_position);
        kernel.setArg(27, buffers.direct_indices_base);
        kernel.setArg(28, buffers.direct_values_base);
        kernel.setArg(29, spla::cl_mxm::csp_cut_off(config, buffers.cut_off));
        kernel.setArg(30, config.status_mask);
        kernel.setArg(31, buffers.segment);

        const auto block_count = spla::cl_mxm::compute_spgemm_part_block_count(config, buffers.nnz_count);
        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(static_cast<std::size_t>(block_count) * config.threads),
                                   cl::NDRange(config.threads));

        const RunResult actual = read_result(queue, config, buffers, kPoolBytes, kPointerCapacity, kOutputRows);
        EXPECT_EQ(actual.completion, default_result.completion);
        EXPECT_EQ(actual.run_flags, default_result.run_flags);
        EXPECT_EQ(actual.pointer_alloc, default_result.pointer_alloc);
        EXPECT_EQ(actual.chunk_alloc, default_result.chunk_alloc);
        EXPECT_EQ(actual.row_counts, default_result.row_counts);
        EXPECT_EQ(actual.row_chunk_counts, default_result.row_chunk_counts);
        EXPECT_EQ(actual.pool, default_result.pool);
    };

    run_with_subgroups(0, 0);
    if (accelerator->has_subgroups()) {
        run_with_subgroups(1, 0);
        if (accelerator->has_subgroup_shuffle_relative()) {
            run_with_subgroups(1, 1);
        }
    }
}

TEST(OpenCLMxmComputeSpgemmPart, MultiBatchStreamingFirstCountAndSplitBoundary) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    ASSERT_GE(accelerator->get_max_wgs(), kThreads);

    auto config                       = make_config<int>();
    config.threads                    = accelerator->get_wave_size();
    config.nnz_per_thread             = 4u;
    config.input_elements_per_thread  = 4u;
    config.retain_elements_per_thread = 1u;

    const uint batch_items = config.threads * config.retain_elements_per_thread;
    const uint row0_len    = batch_items + 7u;
    const uint row1_len    = 5u;
    const uint total_cols  = row0_len + row1_len;

    const std::vector<uint> offsets_a = {0u, 1u, 2u};
    const std::vector<uint> indices_a = {0u, 1u};
    const std::vector<int>  values_a  = {2, 3};

    const std::vector<uint> offsets_b = {0u, row0_len, total_cols};
    std::vector<uint>       indices_b(total_cols);
    std::vector<int>        values_b(total_cols);
    for (uint c = 0u; c < total_cols; ++c) {
        indices_b[c] = c;
        values_b[c]  = static_cast<int>(c + 1u);
    }

    auto&      queue      = accelerator->get_queue_default();
    const uint pool_bytes = 16384u;
    auto       buffers    = make_buffers<int>(queue, config, offsets_a, indices_a, values_a,
                                              offsets_b, indices_b, values_b, 0u, 1u, total_cols + 1u, 0u, 0u,
                                              pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);

    const RunResult multi_batch = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(multi_batch.completion[0], kDone);
    ASSERT_EQ(multi_batch.run_flags[0], 0u);
    ASSERT_EQ(multi_batch.pointer_alloc, 1u);
    const ChunkInfo mb_chunk = find_chunk(multi_batch, 0u, false);
    EXPECT_GT(mb_chunk.num, batch_items);
    EXPECT_EQ(mb_chunk.num, total_cols);
    EXPECT_EQ(mb_chunk.first_count & 0x3FFFFFFFu, row0_len);
    EXPECT_EQ(mb_chunk.last_count & 0x7FFFFFFFu, row1_len);
    EXPECT_EQ(multi_batch.row_counts[0], row0_len);
    EXPECT_EQ(multi_batch.row_counts[1], row1_len);

    // Split + multi-batch streaming + retained/tail filtering case:
    const uint              seg_a_len  = batch_items / 2u + 5u;
    const uint              seg_b_len  = batch_items / 2u + 6u;
    const uint              direct_len = seg_a_len + seg_b_len + 10u;
    const uint              r2_len     = 4u;
    const uint              r3_len     = 3u;
    const std::vector<uint> oa2        = {0u, 2u, 3u, 4u, 5u};
    const std::vector<uint> ia2        = {0u, 1u, 2u, 3u, 4u};
    const std::vector<int>  va2        = {1, 1, 2, 3, 4};
    std::vector<uint>       ob2        = {
            0u,
            seg_a_len,
            seg_a_len + seg_b_len,
            seg_a_len + seg_b_len + direct_len,
            seg_a_len + seg_b_len + direct_len + r2_len,
            seg_a_len + seg_b_len + direct_len + r2_len + r3_len,
    };
    const uint cols2 = std::max(ob2.back(), 10u + r3_len);
    ob2.resize(cols2 + 1u, ob2.back());
    std::vector<uint> ib2;
    std::vector<int>  vb2;
    for (uint i = 0u; i < seg_a_len; ++i) {
        ib2.push_back(i);
        vb2.push_back(1);
    }
    for (uint i = 0u; i < seg_b_len; ++i) {
        ib2.push_back(seg_a_len + i);
        vb2.push_back(1);
    }
    for (uint i = 0u; i < direct_len; ++i) {
        ib2.push_back(i);
        vb2.push_back(2);
    }
    for (uint i = 0u; i < r2_len; ++i) {
        ib2.push_back(i);
        vb2.push_back(3);
    }
    for (uint i = 0u; i < r3_len; ++i) {
        ib2.push_back(10u + i);
        vb2.push_back(4);
    }

    auto buffers2 = make_buffers<int>(queue, config, oa2, ia2, va2, ob2, ib2, vb2,
                                      0u, 3u, direct_len, 0u, 0u, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers2), spla::Status::Ok);

    const RunResult res2 = read_result(queue, config, buffers2, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(res2.completion[0], kDone);
    ASSERT_EQ(res2.run_flags[0], 0u);
    ASSERT_EQ(res2.pointer_alloc, 3u);

    const ChunkInfo row0_chunk  = find_chunk(res2, 0u, false);
    const ChunkInfo row1_direct = find_chunk(res2, 1u, true);
    const ChunkInfo row2_chunk  = find_chunk(res2, 2u, false);

    EXPECT_GT(row0_chunk.num, batch_items);
    EXPECT_EQ(row0_chunk.num, seg_a_len + seg_b_len);
    EXPECT_EQ(row0_chunk.first_count & 0x3FFFFFFFu, seg_a_len + seg_b_len);
    EXPECT_EQ(row0_chunk.last_count & 0x7FFFFFFFu, seg_a_len + seg_b_len);
    EXPECT_EQ(row1_direct.num, direct_len);
    EXPECT_EQ(row2_chunk.num, r2_len + r3_len);
    EXPECT_EQ(row2_chunk.first_count & 0x3FFFFFFFu, r2_len);
    EXPECT_EQ(row2_chunk.last_count & 0x7FFFFFFFu, r3_len);
    EXPECT_EQ(res2.row_counts[0], seg_a_len + seg_b_len);
    EXPECT_EQ(res2.row_counts[2], r2_len);
    EXPECT_EQ(res2.row_counts[3], r3_len);
}

TEST(OpenCLMxmComputeSpgemmPart, RestrictAndNonVolatileLocalKernelSignatures) {
    const std::string csp_src(source_mxm_compute_spgemm_part);
    EXPECT_NE(csp_src.find("restrict values_a"), std::string::npos);
    EXPECT_NE(csp_src.find("restrict indices_a"), std::string::npos);
    EXPECT_NE(csp_src.find("restrict offsets_a"), std::string::npos);
    EXPECT_NE(csp_src.find("restrict values_b"), std::string::npos);
    EXPECT_NE(csp_src.find("restrict indices_b"), std::string::npos);
    EXPECT_NE(csp_src.find("restrict offsets_b"), std::string::npos);
    EXPECT_EQ(csp_src.find("volatile __local CspCommon"), std::string::npos);
}

TEST(OpenCLMxmComputeSpgemmPart, ScanMaxAndUnpaddedLinearSmemSizing) {
    const std::string csp_src(source_mxm_compute_spgemm_part);
    EXPECT_NE(csp_src.find("#define CSP_COMBINE_SCAN_ITEMS        (CSP_THREADS + 1u)"), std::string::npos);
    EXPECT_NE(csp_src.find("CspIndex              a_col_ids[CSP_NNZ_PER_BLOCK];"), std::string::npos);
    EXPECT_NE(csp_src.find("CSP_LEFT_TYPE         a_values[CSP_NNZ_PER_BLOCK];"), std::string::npos);
    EXPECT_NE(csp_src.find("int                   work_sum[CSP_NNZ_PER_BLOCK + 1u];"), std::string::npos);

    spla::cl_mxm::ComputeSpgemmPartLimits limits;
    limits.max_wgs       = 256u;
    limits.max_local_mem = 65536u;
    limits.mem_banks     = 32u;
    limits.wave_size     = 32u;
    limits.max_cu        = 8u;
    const auto config    = make_config<int>();
    const auto bytes     = spla::cl_mxm::compute_spgemm_part_local_memory_bytes(config, limits, 16u, 4u);
    EXPECT_EQ(bytes, 15040u);
}

TEST(OpenCLMxmComputeSpgemmPart, AccumulatesSmallMultiRowChunksUpToTempItemsPerBlock) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const uint wave_size = accelerator->get_wave_size();
    ASSERT_GE(wave_size, 8u);
    ASSERT_LE(wave_size, accelerator->get_max_wgs());

    auto config                       = make_config<int>();
    config.threads                    = wave_size;
    config.nnz_per_thread             = 4u;
    config.input_elements_per_thread  = 1u;
    config.retain_elements_per_thread = 1u;
    config.merge_max_path_options     = 1u;

    const uint        first_rows = wave_size / 2u;
    const uint        rows       = first_rows + 2u;
    std::vector<uint> offsets_a(rows + 1u, 0u);
    std::vector<uint> indices_a;
    std::vector<int>  values_a;
    for (uint r = 0u; r < first_rows; ++r) {
        offsets_a[r] = static_cast<uint>(indices_a.size());
        for (uint k = 0u; k < 4u; ++k) {
            indices_a.push_back(r);
            values_a.push_back(1);
        }
    }
    offsets_a[first_rows] = static_cast<uint>(indices_a.size());
    indices_a.push_back(first_rows);
    values_a.push_back(2);
    offsets_a[first_rows + 1u] = static_cast<uint>(indices_a.size());
    indices_a.push_back(first_rows + 1u);
    values_a.push_back(3);
    offsets_a[rows] = static_cast<uint>(indices_a.size());

    std::vector<uint> offsets_b(rows + 1u, 0u);
    std::vector<uint> indices_b(rows, 0u);
    std::vector<int>  values_b(rows, 0);
    for (uint r = 0u; r < rows; ++r) {
        offsets_b[r] = r;
        indices_b[r] = r;
        values_b[r]  = 1;
    }
    offsets_b[rows] = rows;

    const RunResult result = run_kernel<int>(offsets_a, indices_a, values_a,
                                             offsets_b, indices_b, values_b,
                                             0u, rows - 1u, rows, 0u, 0u, config);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    // Iteration 1 deduplicates to wave_size / 2 < CSP_TEMP_ITEMS_PER_BLOCK, so both iterations flush in 1 chunk.
    ASSERT_EQ(result.pointer_alloc, 1u);
    const ChunkInfo chunk = find_chunk(result, 0u, false);
    EXPECT_EQ(chunk.num, rows);
    for (uint r = 0u; r < rows; ++r) {
        EXPECT_EQ(result.row_counts[r], 1u);
    }
}

TEST(OpenCLMxmComputeSpgemmPart, InteriorRowsWriteDirectRowCountsAcrossMultiBatchChunk) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    const uint wave_size = accelerator->get_wave_size();
    ASSERT_LE(wave_size, accelerator->get_max_wgs());

    auto config                       = make_config<int>();
    config.threads                    = wave_size;
    config.nnz_per_thread             = 4u;
    config.input_elements_per_thread  = 4u;
    config.retain_elements_per_thread = 1u;

    const uint batch_items = config.threads * config.retain_elements_per_thread;
    // 5 rows spanning > 2 batches: row 0 (min), rows 1..3 (strictly interior), row 4 (max)
    const std::vector<uint> row_lens  = {3u, batch_items + 2u, batch_items / 2u + 1u, 4u, 2u};
    const uint              rows      = static_cast<uint>(row_lens.size());
    const std::vector<uint> offsets_a = {0u, 1u, 2u, 3u, 4u, 5u};
    const std::vector<uint> indices_a = {0u, 1u, 2u, 3u, 4u};
    const std::vector<int>  values_a  = {1, 2, 3, 4, 5};
    std::vector<uint>       offsets_b(rows + 1u, 0u);
    std::vector<uint>       indices_b;
    std::vector<int>        values_b;
    uint                    max_col = 0u;
    for (uint r = 0u; r < rows; ++r) {
        offsets_b[r] = static_cast<uint>(indices_b.size());
        for (uint c = 0u; c < row_lens[r]; ++c) {
            indices_b.push_back(c);
            values_b.push_back(static_cast<int>(c + 1u));
            max_col = std::max(max_col, c);
        }
    }
    offsets_b[rows] = static_cast<uint>(indices_b.size());
    offsets_b.resize(max_col + 2u, offsets_b[rows]);

    auto&          queue      = accelerator->get_queue_default();
    constexpr uint pool_bytes = 16384u;
    auto           buffers    = make_buffers<int>(queue, config, offsets_a, indices_a, values_a,
                                                  offsets_b, indices_b, values_b, 0u, rows - 1u,
                                                  1000u, 0u, 0u, pool_bytes, kPointerCapacity, kOutputRows);

    // Pre-seed boundary rows (0, 4) and interior rows (1..3): boundary rows must atomic_add,
    // while strictly interior rows must overwrite directly with rcount.
    std::vector<uint> seed_counts(kOutputRows, 0u);
    seed_counts[0] = 100u;
    seed_counts[1] = 999u;
    seed_counts[2] = 999u;
    seed_counts[3] = 999u;
    seed_counts[4] = 200u;
    queue.enqueueWriteBuffer(buffers.output_row_count, CL_TRUE, 0,
                             seed_counts.size() * sizeof(uint), seed_counts.data());

    ASSERT_EQ(spla::cl_mxm::compute_spgemm_part(queue, config, buffers), spla::Status::Ok);
    const RunResult result = read_result(queue, config, buffers, pool_bytes, kPointerCapacity, kOutputRows);
    ASSERT_EQ(result.completion[0], kDone);
    ASSERT_EQ(result.run_flags[0], 0u);
    ASSERT_EQ(result.pointer_alloc, 1u);

    EXPECT_EQ(result.row_counts[0], 100u + row_lens[0]);
    EXPECT_EQ(result.row_counts[1], row_lens[1]);
    EXPECT_EQ(result.row_counts[2], row_lens[2]);
    EXPECT_EQ(result.row_counts[3], row_lens[3]);
    EXPECT_EQ(result.row_counts[4], 200u + row_lens[4]);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
