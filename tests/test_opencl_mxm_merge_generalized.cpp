#include "test_common.hpp"

#include <spla.hpp>

#include <core/top.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_merge_generalized.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using uint = spla::uint;

namespace {

    constexpr uint kThreads            = 8u;
    constexpr uint kInputElements      = 2u;
    constexpr uint kMaxChunks          = 8u;
    constexpr uint kPathOptions        = 4u;
    constexpr uint kHeaderBytes        = 32u;
    constexpr uint kMemberOffset       = 24u;
    constexpr uint kIndexBytes         = 4u;
    constexpr uint kValueBytes         = 4u;
    constexpr uint kPrefixBytes        = 16u;
    constexpr uint kConsumedFlag       = 0x80000000u;
    constexpr uint kStartingOffsetFlag = 0x40000000u;
    constexpr uint kOffsetMask         = 0x3FFFFFFFu;

    enum class ChunkKind {
        Ordinary,
        Direct
    };

    struct SourceChunk {
        ChunkKind         kind        = ChunkKind::Ordinary;
        bool              front       = true;
        uint              sort_key    = 0u;
        uint              first_count = 0u;
        int               multiplier  = 1;
        std::vector<uint> indices;
        std::vector<int>  values;
        uint              offset              = 0u;
        uint              direct_index_offset = 0u;
        uint              direct_value_offset = 0u;
    };

    struct SourceRow {
        uint                     id = 0u;
        std::vector<SourceChunk> chunks;
    };

    struct RunResult {
        uint                       flag          = 0u;
        uint                       chunk_alloc   = 0u;
        uint                       pointer_alloc = 0u;
        uint                       handled       = 0u;
        uint                       row_count     = 0u;
        std::vector<std::uint64_t> pointers;
        std::vector<unsigned char> pool;
        std::vector<SourceChunk>   chunks;
        std::vector<uint>          sample_offsets;
        std::vector<uint>          restart_path;
    };

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    uint align16(uint value) {
        return (value + 15u) & ~15u;
    }

    uint chunk_bytes(const SourceChunk& chunk) {
        if (chunk.kind == ChunkKind::Direct) {
            return align16(kHeaderBytes + 32u);
        }
        return align16(kHeaderBytes + static_cast<uint>(chunk.indices.size()) * (kValueBytes + kIndexBytes));
    }

    void write_u32(std::vector<unsigned char>& target, std::size_t offset, uint value) {
        std::memcpy(target.data() + offset, &value, sizeof(value));
    }

    void write_u64(std::vector<unsigned char>& target, std::size_t offset, std::uint64_t value) {
        std::memcpy(target.data() + offset, &value, sizeof(value));
    }

    void write_i32(std::vector<unsigned char>& target, std::size_t offset, int value) {
        std::memcpy(target.data() + offset, &value, sizeof(value));
    }

    uint read_u32(const std::vector<unsigned char>& source, std::size_t offset) {
        uint value = 0u;
        std::memcpy(&value, source.data() + offset, sizeof(value));
        return value;
    }

    int read_i32(const std::vector<unsigned char>& source, std::size_t offset) {
        int value = 0;
        std::memcpy(&value, source.data() + offset, sizeof(value));
        return value;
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

    std::vector<std::pair<uint, int>> expected_entries(const SourceRow& row) {
        std::vector<SourceChunk> chunks = row.chunks;
        std::stable_sort(chunks.begin(), chunks.end(), [](const SourceChunk& a, const SourceChunk& b) {
            return a.sort_key < b.sort_key;
        });

        std::vector<std::pair<uint, int>> entries;
        for (const SourceChunk& chunk : chunks) {
            const uint begin = chunk.kind == ChunkKind::Direct || chunk.front ? 0u : chunk.first_count;
            const uint end   = chunk.kind == ChunkKind::Direct || !chunk.front
                                       ? static_cast<uint>(chunk.indices.size())
                                       : chunk.first_count;
            for (uint i = end; i > begin; --i) {
                const int value = chunk.kind == ChunkKind::Direct ? chunk.multiplier * chunk.values[i - 1u]
                                                                  : chunk.values[i - 1u];
                entries.emplace_back(chunk.indices[i - 1u], value);
            }
        }
        std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        std::vector<std::pair<uint, int>> combined;
        for (const auto& entry : entries) {
            if (!combined.empty() && combined.back().first == entry.first) {
                combined.back().second += entry.second;
            } else {
                combined.push_back(entry);
            }
        }
        return combined;
    }

    RunResult run_kernel(const SourceRow& row, uint case_id) {
        auto& queue   = spla::get_acc_cl()->get_queue_default();
        auto& context = spla::get_acc_cl()->get_context();

        std::vector<SourceChunk> chunks = row.chunks;
        std::vector<uint>        direct_indices;
        std::vector<int>         direct_values;
        uint                     source_end = kPrefixBytes;

        for (SourceChunk& chunk : chunks) {
            if (chunk.kind == ChunkKind::Direct) {
                chunk.direct_index_offset = static_cast<uint>(direct_indices.size()) * kIndexBytes;
                chunk.direct_value_offset = static_cast<uint>(direct_values.size()) * kValueBytes;
                direct_indices.insert(direct_indices.end(), chunk.indices.begin(), chunk.indices.end());
                direct_values.insert(direct_values.end(), chunk.values.begin(), chunk.values.end());
            }
            chunk.offset = source_end;
            source_end += chunk_bytes(chunk);
        }

        const uint output_chunks = 16u;
        const uint output_bytes  = output_chunks *
                                  align16(kHeaderBytes + 64u * (kValueBytes + kIndexBytes));
        const uint pool_bytes = source_end + output_bytes;

        std::vector<unsigned char> pool(pool_bytes, 0u);
        for (std::size_t i = 0u; i < chunks.size(); ++i) {
            const SourceChunk& chunk = chunks[i];
            const uint         num   = static_cast<uint>(chunk.indices.size());
            write_u32(pool, chunk.offset, row.id);
            write_u32(pool, chunk.offset + 4u, num);
            write_u32(pool,
                      chunk.offset + 8u,
                      chunk.kind == ChunkKind::Direct ? 0xFFFFFFFFu
                                                      : (chunk.front ? 0u : num - chunk.first_count));
            write_u32(pool,
                      chunk.offset + 12u,
                      chunk.kind == ChunkKind::Direct ? num : (chunk.front ? chunk.first_count : 0u));
            write_u32(pool, chunk.offset + 16u, chunk.sort_key);
            if (chunk.kind == ChunkKind::Direct) {
                write_u64(pool, chunk.offset + 32u, chunk.direct_index_offset);
                write_u64(pool, chunk.offset + 40u, chunk.direct_value_offset);
                write_i32(pool, chunk.offset + 48u, chunk.multiplier);
            } else {
                for (uint j = 0u; j < num; ++j) {
                    write_i32(pool, chunk.offset + kMemberOffset + j * kValueBytes, chunk.values[j]);
                    write_u32(pool,
                              chunk.offset + kMemberOffset + num * kValueBytes + j * kIndexBytes,
                              chunk.indices[j]);
                }
            }
            if (i + 1u < chunks.size()) {
                const SourceChunk&  next    = chunks[i + 1u];
                const std::uint64_t encoded = static_cast<std::uint64_t>(next.offset) | (next.front ? 2ul : 0ul);
                write_u64(pool, chunk.offset - (chunk.front ? kPrefixBytes : 8u), encoded);
            }
        }

        const std::uint64_t        head         = chunks.empty()
                                                          ? 0ul
                                                          : static_cast<std::uint64_t>(chunks.front().offset) |
                                                     (chunks.front().front ? 2ul : 0ul);
        const uint                 status_slots = 1u;
        const uint                 path_stride  = kMaxChunks + 4u;
        const uint                 row_slots    = row.id + 1u;
        std::vector<uint>          block_offsets{0u, 1u};
        std::vector<uint>          shared_rows{row.id};
        std::vector<std::uint64_t> head_values(row_slots, 0ul);
        head_values[row.id] = head;
        std::vector<uint> completion(status_slots, 0u);
        std::vector<uint> handled(status_slots, 0u);
        std::vector<uint> sample_offsets(kThreads, 0u);
        std::vector<uint> restart_path(path_stride, 0u);
        std::vector<uint> pointers(output_chunks, 0u);
        std::vector<uint> row_counts(row_slots, 0u);

        cl::Buffer block_offsets_buf = make_initial_buffer<uint>(queue, block_offsets);
        cl::Buffer shared_rows_buf   = make_initial_buffer<uint>(queue, shared_rows);
        cl::Buffer heads_buf         = make_initial_buffer<std::uint64_t>(queue, head_values);
        cl::Buffer row_counts_buf    = make_initial_buffer<uint>(queue, row_counts);
        cl::Buffer chunks_buf(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, pool.size(), pool.data());
        cl::Buffer chunk_alloc_buf     = make_initial_buffer<uint>(queue, std::vector<uint>{source_end});
        cl::Buffer chunk_pre_alloc_buf = make_buffer<uint>(queue, 1u);
        cl::Buffer pointers_buf        = make_buffer<std::uint64_t>(queue, output_chunks);
        cl::Buffer pointer_alloc_buf   = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        cl::Buffer run_flag_buf        = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        cl::Buffer completion_buf      = make_initial_buffer<uint>(queue, completion);
        cl::Buffer handled_buf         = make_initial_buffer<uint>(queue, handled);
        cl::Buffer direct_indices_buf  = make_initial_buffer<uint>(queue, direct_indices, 1u);
        cl::Buffer direct_values_buf   = make_initial_buffer<int>(queue, direct_values, 1u);
        cl::Buffer samples_buf         = make_initial_buffer<uint>(queue, sample_offsets);
        cl::Buffer restart_path_buf    = make_initial_buffer<uint>(queue, restart_path);
        cl::Buffer pointer_pos_buf     = make_initial_buffer<uint>(queue, std::vector<uint>{0u});

        const std::string      source       = std::string(source_mxm_merge_generalized);
        const std::string      program_name = "mgg_direct_" + std::to_string(case_id);
        spla::CLProgramBuilder builder;
        builder.set_name(program_name.c_str())
                .add_define("MGG_THREADS", static_cast<int>(kThreads))
                .add_define("MGG_INPUT_ELEMENTS_PER_THREAD", static_cast<int>(kInputElements))
                .add_define("MGG_MAX_CHUNKS", static_cast<int>(kMaxChunks))
                .add_define("MGG_PATH_OPTIONS", static_cast<int>(kPathOptions))
                .add_define("MGG_KEY_BITS", 32)
                .add_define("LM_NUM_MEM_BANKS",
                            static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()))
                .set_source(source.c_str())
                .acquire();

        auto kernel = builder.make_kernel("spla_mxm_merge_generalized_kernel");
        kernel.setArg(0, block_offsets_buf);
        kernel.setArg(1, shared_rows_buf);
        kernel.setArg(2, heads_buf);
        kernel.setArg(3, row_counts_buf);
        kernel.setArg(4, chunks_buf);
        kernel.setArg(5, chunk_alloc_buf);
        kernel.setArg(6, chunk_pre_alloc_buf);
        kernel.setArg(7, direct_indices_buf);
        kernel.setArg(8, direct_values_buf);
        kernel.setArg(9, pool_bytes);
        kernel.setArg(10, pointers_buf);
        kernel.setArg(11, pointer_alloc_buf);
        kernel.setArg(12, output_chunks);
        kernel.setArg(13, run_flag_buf);
        kernel.setArg(14, completion_buf);
        kernel.setArg(15, handled_buf);
        kernel.setArg(16, samples_buf);
        kernel.setArg(17, restart_path_buf);
        kernel.setArg(18, 0u);
        kernel.setArg(19, pointer_pos_buf);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(kThreads), cl::NDRange(kThreads));

        RunResult result;
        result.flag           = read_buffer<uint>(queue, run_flag_buf, 1u)[0];
        result.chunk_alloc    = read_buffer<uint>(queue, chunk_alloc_buf, 1u)[0];
        result.pointer_alloc  = read_buffer<uint>(queue, pointer_alloc_buf, 1u)[0];
        result.handled        = read_buffer<uint>(queue, handled_buf, status_slots)[0];
        result.row_count      = read_buffer<uint>(queue, row_counts_buf, row_slots)[row.id];
        result.pointers       = read_buffer<std::uint64_t>(queue, pointers_buf, output_chunks);
        result.pool           = read_buffer<unsigned char>(queue, chunks_buf, pool_bytes);
        result.chunks         = chunks;
        result.sample_offsets = read_buffer<uint>(queue, samples_buf, kThreads);
        result.restart_path   = read_buffer<uint>(queue, restart_path_buf, path_stride);
        return result;
    }

    std::vector<std::pair<uint, int>> actual_entries(const RunResult& result) {
        struct OutputChunk {
            uint                              start;
            std::vector<std::pair<uint, int>> entries;
        };
        std::vector<OutputChunk> chunks;
        for (uint p = 0u; p < result.pointer_alloc && p < result.pointers.size(); ++p) {
            const uint offset = static_cast<uint>(result.pointers[p]);
            if (offset + kHeaderBytes > result.pool.size()) {
                continue;
            }
            const uint  count = read_u32(result.pool, offset + 4u);
            const uint  start = read_u32(result.pool, offset + 12u) & kOffsetMask;
            OutputChunk chunk;
            chunk.start = start;
            for (uint i = 0u; i < count; ++i) {
                const int  value = read_i32(result.pool, offset + kMemberOffset + i * kValueBytes);
                const uint index = read_u32(result.pool,
                                            offset + kMemberOffset + count * kValueBytes + i * kIndexBytes);
                chunk.entries.emplace_back(index, value);
            }
            chunks.push_back(std::move(chunk));
        }
        std::stable_sort(chunks.begin(), chunks.end(), [](const OutputChunk& a, const OutputChunk& b) {
            return a.start < b.start;
        });

        std::vector<std::pair<uint, int>> entries;
        for (const OutputChunk& chunk : chunks) {
            entries.insert(entries.end(), chunk.entries.begin(), chunk.entries.end());
        }
        return entries;
    }

    void expect_output(const SourceRow& row, const RunResult& result, uint case_id) {
        const auto expected = expected_entries(row);
        const auto actual   = actual_entries(result);
        ASSERT_EQ(result.flag, 0u) << "case " << case_id;
        ASSERT_EQ(result.handled, 1u) << "case " << case_id;
        ASSERT_EQ(result.row_count, expected.size()) << "case " << case_id;
        ASSERT_EQ(actual, expected) << "case " << case_id;
        for (const SourceChunk& chunk : result.chunks) {
            const uint field = chunk.kind == ChunkKind::Direct || chunk.front ? 12u : 8u;
            ASSERT_NE(read_u32(result.pool, chunk.offset + field) & kConsumedFlag, 0u) << "case " << case_id;
        }
    }

    SourceChunk ordinary(bool front, uint sort_key, uint first_count,
                         const std::vector<uint>& indices, const std::vector<int>& values) {
        SourceChunk chunk;
        chunk.front       = front;
        chunk.sort_key    = sort_key;
        chunk.first_count = first_count;
        chunk.indices     = indices;
        chunk.values      = values;
        return chunk;
    }

    SourceChunk direct(int multiplier, const std::vector<uint>& indices, const std::vector<int>& values) {
        SourceChunk chunk;
        chunk.kind       = ChunkKind::Direct;
        chunk.front      = true;
        chunk.sort_key   = 0u;
        chunk.multiplier = multiplier;
        chunk.indices    = indices;
        chunk.values     = values;
        return chunk;
    }

    TEST(OpenClMxmMergeGeneralizedKernel, SingleChunkWithDuplicateColumns) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 7u;
        row.chunks.push_back(ordinary(true, 5u, 4u, {3u, 4u, 9u, 9u}, {1, 2, 3, 4}));
        expect_output(row, run_kernel(row, 1u), 1u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, TwoChunksUseSortKeysAndDirectMultiplier) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 3u;
        row.chunks.push_back(direct(3, {2u, 6u}, {4, 2}));
        row.chunks.push_back(ordinary(true, 9u, 2u, {2u, 8u}, {5, 6}));
        expect_output(row, run_kernel(row, 2u), 2u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, LargeRowNeedsSeveralPasses) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 11u;
        std::vector<uint> indices(80u);
        std::vector<int>  values(80u);
        for (uint i = 0u; i < 80u; ++i) {
            indices[i] = 1000u + i;
            values[i]  = static_cast<int>(i + 1u);
        }
        row.chunks.push_back(ordinary(true, 1u, static_cast<uint>(indices.size()), indices, values));
        const RunResult result = run_kernel(row, 3u);
        expect_output(row, result, 3u);
        EXPECT_GT(result.restart_path[kMaxChunks], 0u);
        EXPECT_NE(result.restart_path[kMaxChunks + 3u], 0u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, ZeroCountChunkIsSkipped) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 13u;
        row.chunks.push_back(ordinary(true, 0u, 0u, {}, {}));
        row.chunks.push_back(ordinary(false, 1u, 0u, {4u, 1u, 7u}, {1, 2, 3}));
        expect_output(row, run_kernel(row, 4u), 4u);
    }

}// namespace

SPLA_GTEST_MAIN_WITH_FINALIZE
