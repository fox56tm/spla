#include "test_common.hpp"

#include <spla.hpp>

#include <core/top.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_merge_generalized.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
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
    constexpr uint kPrefixBytes        = 16u;
    constexpr uint kConsumedFlag       = 0x80000000u;
    constexpr uint kStartingOffsetFlag = 0x40000000u;
    constexpr uint kOffsetMask         = 0x3FFFFFFFu;

    enum class ValueKind {
        Int,
        UInt,
        Float
    };

    enum class SemiringKind {
        IntIntInt,
        IntIntFloat,
        FloatFloatFloat,
        UIntUIntUInt,
        ScaleAddInt
    };

    enum class ChunkKind {
        Ordinary,
        Direct
    };

    struct SemiringSpec {
        SemiringKind                          kind        = SemiringKind::IntIntInt;
        ValueKind                             left        = ValueKind::Int;
        ValueKind                             right       = ValueKind::Int;
        ValueKind                             value       = ValueKind::Int;
        uint                                  left_bytes  = 4u;
        uint                                  right_bytes = 4u;
        uint                                  value_bytes = 4u;
        std::string                           identity    = "0";
        std::function<double(double, double)> multiply;
        std::function<double(double, double)> add;
        spla::ref_ptr<spla::Type>             left_type;
        spla::ref_ptr<spla::Type>             right_type;
        spla::ref_ptr<spla::Type>             value_type;
        spla::ref_ptr<spla::OpBinary>         add_op;
        spla::ref_ptr<spla::OpBinary>         multiply_op;

        SemiringSpec() {
            multiply = [](double a, double b) { return a * b; };
            add      = [](double a, double b) { return a + b; };
        }
    };

    struct SourceChunk {
        ChunkKind           kind        = ChunkKind::Ordinary;
        bool                front       = true;
        uint                sort_key    = 0u;
        uint                first_count = 0u;
        double              multiplier  = 1.0;
        std::vector<uint>   indices;
        std::vector<double> values;
        uint                offset              = 0u;
        uint                direct_index_offset = 0u;
        uint                direct_value_offset = 0u;
    };

    struct SourceRow {
        uint                     id = 0u;
        std::vector<SourceChunk> chunks;
    };

    struct RunResult {
        spla::Status               status        = spla::Status::Error;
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

    spla::ref_ptr<spla::Type> type_for(ValueKind kind) {
        switch (kind) {
            case ValueKind::Int:
                return spla::INT;
            case ValueKind::UInt:
                return spla::UINT;
            case ValueKind::Float:
                return spla::FLOAT;
        }
        return spla::ref_ptr<spla::Type>();
    }

    uint bytes_for(ValueKind kind) {
        switch (kind) {
            case ValueKind::Int:
                return sizeof(std::int32_t);
            case ValueKind::UInt:
                return sizeof(std::uint32_t);
            case ValueKind::Float:
                return sizeof(float);
        }
        return 0u;
    }

    SemiringSpec make_semiring(SemiringKind kind) {
        SemiringSpec spec;
        spec.kind = kind;
        switch (kind) {
            case SemiringKind::IntIntInt:
                spec.add_op      = spla::PLUS_INT;
                spec.multiply_op = spla::MULT_INT;
                break;
            case SemiringKind::IntIntFloat:
                spec.value       = ValueKind::Float;
                spec.identity    = "0.0f";
                spec.add_op      = spla::PLUS_FLOAT;
                spec.multiply_op = make_binary_op<int, int, float>("mgg_mult_int_int_to_float",
                                                                   "(int a, int b) { return (float) (a * b); }",
                                                                   [](int a, int b) { return static_cast<float>(a * b); });
                break;
            case SemiringKind::FloatFloatFloat:
                spec.left        = ValueKind::Float;
                spec.right       = ValueKind::Float;
                spec.value       = ValueKind::Float;
                spec.identity    = "0.0f";
                spec.add_op      = spla::PLUS_FLOAT;
                spec.multiply_op = spla::MULT_FLOAT;
                break;
            case SemiringKind::UIntUIntUInt:
                spec.left        = ValueKind::UInt;
                spec.right       = ValueKind::UInt;
                spec.value       = ValueKind::UInt;
                spec.add_op      = spla::PLUS_UINT;
                spec.multiply_op = spla::MULT_UINT;
                break;
            case SemiringKind::ScaleAddInt:
                spec.add_op      = make_binary_op<int, int, int>("mgg_scale_add_int",
                                                                 "(int a, int b) { return a * 3 + b; }",
                                                                 [](int a, int b) { return a * 3 + b; });
                spec.multiply_op = spla::MULT_INT;
                spec.add         = [](double a, double b) { return a * 3.0 + b; };
                break;
        }
        spec.left_bytes  = bytes_for(spec.left);
        spec.right_bytes = bytes_for(spec.right);
        spec.value_bytes = bytes_for(spec.value);
        spec.left_type   = type_for(spec.left);
        spec.right_type  = type_for(spec.right);
        spec.value_type  = type_for(spec.value);
        return spec;
    }

    spla::cl_mxm::MergeGeneralizedConfig make_config(const SemiringSpec& semiring) {
        spla::cl_mxm::MergeGeneralizedConfig config;
        config.threads                   = kThreads;
        config.input_elements_per_thread = kInputElements;
        config.max_chunks                = kMaxChunks;
        config.path_options              = kPathOptions;
        config.left_type                 = semiring.left_type;
        config.right_type                = semiring.right_type;
        config.value_type                = semiring.value_type;
        config.add_op                    = semiring.add_op;
        config.multiply_op               = semiring.multiply_op;
        config.additive_identity         = semiring.identity;
        return config;
    }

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

    uint chunk_bytes(const SourceChunk& chunk, const SemiringSpec& semiring) {
        if (chunk.kind == ChunkKind::Direct) {
            return align16(kHeaderBytes + 32u);
        }
        return align16(kHeaderBytes + static_cast<uint>(chunk.indices.size()) *
                                              (semiring.value_bytes + kIndexBytes));
    }

    void write_u32(std::vector<unsigned char>& target, std::size_t offset, uint value) {
        std::memcpy(target.data() + offset, &value, sizeof(value));
    }

    void write_u64(std::vector<unsigned char>& target, std::size_t offset, std::uint64_t value) {
        std::memcpy(target.data() + offset, &value, sizeof(value));
    }

    void write_typed(std::vector<unsigned char>& target, std::size_t offset, double value, ValueKind kind) {
        switch (kind) {
            case ValueKind::Int: {
                const auto typed = static_cast<std::int32_t>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
            case ValueKind::UInt: {
                const auto typed = static_cast<std::uint32_t>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
            case ValueKind::Float: {
                const auto typed = static_cast<float>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
        }
    }

    void append_typed(std::vector<unsigned char>& target, double value, ValueKind kind) {
        const auto offset = target.size();
        target.resize(offset + bytes_for(kind));
        write_typed(target, offset, value, kind);
    }

    uint read_u32(const std::vector<unsigned char>& source, std::size_t offset) {
        uint value = 0u;
        std::memcpy(&value, source.data() + offset, sizeof(value));
        return value;
    }

    double read_typed(const std::vector<unsigned char>& source, std::size_t offset, ValueKind kind) {
        switch (kind) {
            case ValueKind::Int: {
                std::int32_t value = 0;
                std::memcpy(&value, source.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
            case ValueKind::UInt: {
                std::uint32_t value = 0u;
                std::memcpy(&value, source.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
            case ValueKind::Float: {
                float value = 0.0f;
                std::memcpy(&value, source.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
        }
        return 0.0;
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

    std::vector<std::pair<uint, double>> expected_entries(const SourceRow&    row,
                                                          const SemiringSpec& semiring) {
        std::vector<SourceChunk> chunks = row.chunks;
        std::stable_sort(chunks.begin(), chunks.end(), [](const SourceChunk& a, const SourceChunk& b) {
            return a.sort_key < b.sort_key;
        });

        std::vector<std::pair<uint, double>> entries;
        for (const SourceChunk& chunk : chunks) {
            const uint begin = chunk.kind == ChunkKind::Direct || chunk.front ? 0u : chunk.first_count;
            const uint end   = chunk.kind == ChunkKind::Direct || !chunk.front
                                       ? static_cast<uint>(chunk.indices.size())
                                       : chunk.first_count;
            for (uint i = end; i > begin; --i) {
                const double value = chunk.kind == ChunkKind::Direct
                                             ? semiring.multiply(chunk.multiplier, chunk.values[i - 1u])
                                             : chunk.values[i - 1u];
                entries.emplace_back(chunk.indices[i - 1u], value);
            }
        }
        std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        std::vector<std::pair<uint, double>> combined;
        for (const auto& entry : entries) {
            if (!combined.empty() && combined.back().first == entry.first) {
                combined.back().second = semiring.add(combined.back().second, entry.second);
            } else {
                combined.push_back(entry);
            }
        }
        return combined;
    }

    spla::cl_mxm::MergeGeneralizedBuffers make_valid_buffers(cl::CommandQueue&                           queue,
                                                             const spla::cl_mxm::MergeGeneralizedConfig& config) {
        spla::cl_mxm::MergeGeneralizedBuffers buffers;
        buffers.block_offsets                            = make_buffer<uint>(queue, 2u);
        buffers.shared_rows                              = make_buffer<uint>(queue, 1u);
        buffers.output_row_list_heads                    = make_buffer<unsigned char>(queue, 8u);
        buffers.output_row_count                         = make_buffer<uint>(queue, 1u);
        buffers.chunks                                   = make_buffer<unsigned char>(queue, 1024u);
        buffers.chunk_alloc                              = make_buffer<uint>(queue, 1u);
        buffers.chunk_pre_alloc                          = make_buffer<uint>(queue, 1u);
        buffers.direct_indices_base                      = make_buffer<uint>(queue, 1u);
        buffers.direct_values_base                       = make_buffer<unsigned char>(queue, 4u);
        buffers.chunks_pointers                          = make_buffer<unsigned char>(queue, 8u);
        buffers.chunk_pointer_alloc                      = make_buffer<uint>(queue, 1u);
        buffers.run_flag                                 = make_buffer<uint>(queue, 1u);
        buffers.restart_completion                       = make_buffer<uint>(queue, 1u);
        buffers.shared_rows_handled                      = make_buffer<uint>(queue, 1u);
        buffers.restart_sample_offsets                   = make_buffer<uint>(queue, config.threads);
        buffers.restart_chunk_elements_consumed_and_path = make_buffer<uint>(queue, config.max_chunks + 4u);
        buffers.chunk_pointer_pos                        = make_buffer<uint>(queue, 1u);
        buffers.block_count                              = 1u;
        buffers.row_slots                                = 1u;
        buffers.chunk_size                               = 1024u;
        buffers.chunk_pointer_capacity                   = 1u;
        buffers.restart_offset                           = 0u;
        buffers.direct_indices_count                     = 1u;
        buffers.direct_values_count                      = 1u;
        buffers.restart_sample_offsets_count             = config.threads;
        buffers.restart_path_count                       = config.max_chunks + 4u;
        return buffers;
    }

    RunResult run_kernel(const SourceRow&    row,
                         uint                case_id,
                         const SemiringSpec& semiring = make_semiring(SemiringKind::IntIntInt)) {
        static_cast<void>(case_id);
        auto& queue   = spla::get_acc_cl()->get_queue_default();
        auto& context = spla::get_acc_cl()->get_context();

        std::vector<SourceChunk>   chunks = row.chunks;
        std::vector<uint>          direct_indices;
        std::vector<unsigned char> direct_values;
        uint                       source_end = kPrefixBytes;

        for (SourceChunk& chunk : chunks) {
            if (chunk.kind == ChunkKind::Direct) {
                chunk.direct_index_offset = static_cast<uint>(direct_indices.size()) * kIndexBytes;
                chunk.direct_value_offset = static_cast<uint>(direct_values.size());
                direct_indices.insert(direct_indices.end(), chunk.indices.begin(), chunk.indices.end());
                for (const double value : chunk.values) {
                    append_typed(direct_values, value, semiring.right);
                }
            }
            chunk.offset = source_end;
            source_end += chunk_bytes(chunk, semiring);
        }
        if (direct_indices.empty()) {
            direct_indices.push_back(0u);
        }
        if (direct_values.empty()) {
            append_typed(direct_values, 0.0, semiring.right);
        }

        const uint output_chunks = 16u;
        const uint output_bytes  = output_chunks *
                                  align16(kHeaderBytes + 64u * (semiring.value_bytes + kIndexBytes));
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
                write_typed(pool, chunk.offset + 48u, chunk.multiplier, semiring.left);
            } else {
                for (uint j = 0u; j < num; ++j) {
                    write_typed(pool, chunk.offset + kMemberOffset + j * semiring.value_bytes,
                                chunk.values[j], semiring.value);
                    write_u32(pool,
                              chunk.offset + kMemberOffset + num * semiring.value_bytes + j * kIndexBytes,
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
        std::vector<uint> row_counts(row_slots, 0u);

        spla::cl_mxm::MergeGeneralizedBuffers buffers;
        buffers.block_offsets                            = make_initial_buffer<uint>(queue, block_offsets);
        buffers.shared_rows                              = make_initial_buffer<uint>(queue, shared_rows);
        buffers.output_row_list_heads                    = make_initial_buffer<std::uint64_t>(queue, head_values);
        buffers.output_row_count                         = make_initial_buffer<uint>(queue, row_counts);
        buffers.chunks                                   = cl::Buffer(context,
                                                                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                                                      pool.size(),
                                                                      pool.data());
        buffers.chunk_alloc                              = make_initial_buffer<uint>(queue, std::vector<uint>{source_end});
        buffers.chunk_pre_alloc                          = make_buffer<uint>(queue, 1u);
        buffers.direct_indices_base                      = make_initial_buffer<uint>(queue, direct_indices);
        buffers.direct_values_base                       = cl::Buffer(context,
                                                                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                                                      direct_values.size(),
                                                                      direct_values.data());
        buffers.chunks_pointers                          = make_buffer<std::uint64_t>(queue, output_chunks);
        buffers.chunk_pointer_alloc                      = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        buffers.run_flag                                 = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        buffers.restart_completion                       = make_initial_buffer<uint>(queue, completion);
        buffers.shared_rows_handled                      = make_initial_buffer<uint>(queue, handled);
        buffers.restart_sample_offsets                   = make_initial_buffer<uint>(queue, sample_offsets);
        buffers.restart_chunk_elements_consumed_and_path = make_initial_buffer<uint>(queue, restart_path);
        buffers.chunk_pointer_pos                        = make_initial_buffer<uint>(queue, std::vector<uint>{0u});
        buffers.block_count                              = 1u;
        buffers.row_slots                                = row_slots;
        buffers.chunk_size                               = pool_bytes;
        buffers.chunk_pointer_capacity                   = output_chunks;
        buffers.restart_offset                           = 0u;
        buffers.direct_indices_count                     = static_cast<uint>(direct_indices.size());
        buffers.direct_values_count                      = static_cast<uint>(direct_values.size() / semiring.right_bytes);
        buffers.restart_sample_offsets_count             = kThreads;
        buffers.restart_path_count                       = path_stride;

        RunResult result;
        result.status         = spla::cl_mxm::merge_generalized(queue, make_config(semiring), buffers);
        result.flag           = read_buffer<uint>(queue, buffers.run_flag, 1u)[0];
        result.chunk_alloc    = read_buffer<uint>(queue, buffers.chunk_alloc, 1u)[0];
        result.pointer_alloc  = read_buffer<uint>(queue, buffers.chunk_pointer_alloc, 1u)[0];
        result.handled        = read_buffer<uint>(queue, buffers.shared_rows_handled, status_slots)[0];
        result.row_count      = read_buffer<uint>(queue, buffers.output_row_count, row_slots)[row.id];
        result.pointers       = read_buffer<std::uint64_t>(queue, buffers.chunks_pointers, output_chunks);
        result.pool           = read_buffer<unsigned char>(queue, buffers.chunks, pool_bytes);
        result.chunks         = chunks;
        result.sample_offsets = read_buffer<uint>(queue, buffers.restart_sample_offsets, kThreads);
        result.restart_path   = read_buffer<uint>(queue, buffers.restart_chunk_elements_consumed_and_path,
                                                  path_stride);
        return result;
    }

    std::vector<std::pair<uint, double>> actual_entries(const RunResult&    result,
                                                        const SemiringSpec& semiring) {
        struct OutputChunk {
            uint                                 start;
            std::vector<std::pair<uint, double>> entries;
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
                const double value = read_typed(result.pool,
                                                offset + kMemberOffset + i * semiring.value_bytes,
                                                semiring.value);
                const uint   index = read_u32(result.pool,
                                              offset + kMemberOffset + count * semiring.value_bytes +
                                                      i * kIndexBytes);
                chunk.entries.emplace_back(index, value);
            }
            chunks.push_back(std::move(chunk));
        }
        std::stable_sort(chunks.begin(), chunks.end(), [](const OutputChunk& a, const OutputChunk& b) {
            return a.start < b.start;
        });

        std::vector<std::pair<uint, double>> entries;
        for (const OutputChunk& chunk : chunks) {
            entries.insert(entries.end(), chunk.entries.begin(), chunk.entries.end());
        }
        return entries;
    }

    void expect_output(const SourceRow&    row,
                       const RunResult&    result,
                       uint                case_id,
                       const SemiringSpec& semiring = make_semiring(SemiringKind::IntIntInt)) {
        const auto expected = expected_entries(row, semiring);
        const auto actual   = actual_entries(result, semiring);
        ASSERT_EQ(result.status, spla::Status::Ok) << "case " << case_id;
        ASSERT_EQ(result.flag, 0u) << "case " << case_id;
        ASSERT_EQ(result.handled, 1u) << "case " << case_id;
        ASSERT_EQ(result.row_count, expected.size()) << "case " << case_id;
        ASSERT_EQ(actual.size(), expected.size()) << "case " << case_id;
        for (std::size_t i = 0u; i < expected.size(); ++i) {
            EXPECT_EQ(actual[i].first, expected[i].first) << "case " << case_id;
            EXPECT_DOUBLE_EQ(actual[i].second, expected[i].second) << "case " << case_id;
        }
        for (const SourceChunk& chunk : result.chunks) {
            const uint field = chunk.kind == ChunkKind::Direct || chunk.front ? 12u : 8u;
            ASSERT_NE(read_u32(result.pool, chunk.offset + field) & kConsumedFlag, 0u) << "case " << case_id;
        }
    }

    SourceChunk ordinary(bool front, uint sort_key, uint first_count,
                         const std::vector<uint>& indices, const std::vector<double>& values) {
        SourceChunk chunk;
        chunk.front       = front;
        chunk.sort_key    = sort_key;
        chunk.first_count = first_count;
        chunk.indices     = indices;
        chunk.values      = values;
        return chunk;
    }

    SourceChunk direct(double multiplier, const std::vector<uint>& indices, const std::vector<double>& values) {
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
        row.chunks.push_back(ordinary(true, 5u, 4u, {3u, 4u, 9u, 9u}, {1.0, 2.0, 3.0, 4.0}));
        expect_output(row, run_kernel(row, 1u), 1u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, TwoChunksUseSortKeysAndDirectMultiplier) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 3u;
        row.chunks.push_back(direct(3.0, {2u, 6u}, {4.0, 2.0}));
        row.chunks.push_back(ordinary(true, 9u, 2u, {2u, 8u}, {5.0, 6.0}));
        expect_output(row, run_kernel(row, 2u), 2u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, LargeRowNeedsSeveralPasses) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 11u;
        std::vector<uint>   indices(80u);
        std::vector<double> values(80u);
        for (uint i = 0u; i < 80u; ++i) {
            indices[i] = 1000u + i;
            values[i]  = static_cast<double>(i + 1u);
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
        row.chunks.push_back(ordinary(false, 1u, 0u, {4u, 1u, 7u}, {1.0, 2.0, 3.0}));
        expect_output(row, run_kernel(row, 4u), 4u);
    }

    TEST(OpenClMxmMergeGeneralizedWrapper, DerivesConfigAndLocalMemory) {
        ASSERT_TRUE(ensure_opencl());
        const auto                                 config = make_config(make_semiring(SemiringKind::IntIntInt));
        const spla::cl_mxm::MergeGeneralizedLimits limits{256u, 64u * 1024u, 32u, 32u};
        EXPECT_EQ(spla::cl_mxm::mgg_elements_per_thread(config), 4u);
        EXPECT_EQ(spla::cl_mxm::mgg_length_samples_per_thread(config), 1u);
        EXPECT_EQ(spla::cl_mxm::mgg_wd_scan_sum_size(config), 8u);
        EXPECT_EQ(spla::cl_mxm::mgg_wd_scan_max_size(config), 32u);
        EXPECT_GT(spla::cl_mxm::merge_generalized_local_memory_bytes(config, limits), 0u);
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(config, limits), spla::Status::Ok);
    }

    TEST(OpenClMxmMergeGeneralizedWrapper, ValidatesConfiguration) {
        ASSERT_TRUE(ensure_opencl());
        const auto                                 config = make_config(make_semiring(SemiringKind::IntIntInt));
        const spla::cl_mxm::MergeGeneralizedLimits limits{256u, 64u * 1024u, 32u, 32u};

        auto null_left      = config;
        null_left.left_type = spla::ref_ptr<spla::Type>();
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(null_left, limits),
                  spla::Status::InvalidArgument);

        auto null_add   = config;
        null_add.add_op = spla::ref_ptr<spla::OpBinary>();
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(null_add, limits),
                  spla::Status::InvalidArgument);

        auto bad_add   = config;
        bad_add.add_op = spla::PLUS_FLOAT;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_add, limits),
                  spla::Status::InvalidArgument);

        auto bad_multiply        = config;
        bad_multiply.multiply_op = spla::MULT_FLOAT;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_multiply, limits),
                  spla::Status::InvalidArgument);

        auto bad_threads    = config;
        bad_threads.threads = 3u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_threads, limits),
                  spla::Status::InvalidArgument);

        auto bad_input                      = config;
        bad_input.input_elements_per_thread = 5u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_input, limits),
                  spla::Status::InvalidArgument);

        auto bad_chunks       = config;
        bad_chunks.max_chunks = 0u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_chunks, limits),
                  spla::Status::InvalidArgument);

        auto bad_options         = config;
        bad_options.path_options = 0u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(bad_options, limits),
                  spla::Status::InvalidArgument);

        auto too_many_chunks                      = config;
        too_many_chunks.input_elements_per_thread = 1u;
        too_many_chunks.max_chunks                = 17u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(too_many_chunks, limits),
                  spla::Status::InvalidArgument);

        auto tile_overflow                      = config;
        tile_overflow.threads                   = 8192u;
        tile_overflow.input_elements_per_thread = 4u;
        const spla::cl_mxm::MergeGeneralizedLimits wide_limits{16384u, 64u * 1024u, 32u, 32u};
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(tile_overflow, wide_limits),
                  spla::Status::InvalidArgument);

        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(
                          config, spla::cl_mxm::MergeGeneralizedLimits{256u, 1u, 32u, 32u}),
                  spla::Status::InvalidArgument);
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_config(
                          config, spla::cl_mxm::MergeGeneralizedLimits{}),
                  spla::Status::NoAcceleration);
    }

    TEST(OpenClMxmMergeGeneralizedWrapper, ValidatesBuffers) {
        ASSERT_TRUE(ensure_opencl());
        auto&                                       queue  = spla::get_acc_cl()->get_queue_default();
        const auto                                  config = make_config(make_semiring(SemiringKind::IntIntInt));
        const spla::cl_mxm::MergeGeneralizedBuffers empty;
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_buffers(config, empty),
                  spla::Status::InvalidArgument);
        EXPECT_EQ(spla::cl_mxm::merge_generalized(queue, config, empty), spla::Status::InvalidArgument);

        const auto valid = make_valid_buffers(queue, config);
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_buffers(config, valid), spla::Status::Ok);

        auto short_samples                   = valid;
        short_samples.restart_sample_offsets = make_buffer<uint>(queue, config.threads - 1u);
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_buffers(config, short_samples),
                  spla::Status::InvalidArgument);

        auto short_path = valid;
        short_path.restart_chunk_elements_consumed_and_path =
                make_buffer<uint>(queue, config.max_chunks + 3u);
        EXPECT_EQ(spla::cl_mxm::validate_merge_generalized_buffers(config, short_path),
                  spla::Status::InvalidArgument);
    }

    TEST(OpenClMxmMergeGeneralizedWrapper, RunsGenericSemirings) {
        ASSERT_TRUE(ensure_opencl());
        const SemiringKind kinds[] = {SemiringKind::IntIntInt,
                                      SemiringKind::IntIntFloat,
                                      SemiringKind::FloatFloatFloat,
                                      SemiringKind::UIntUIntUInt,
                                      SemiringKind::ScaleAddInt};
        for (uint i = 0u; i < 5u; ++i) {
            const SemiringSpec semiring = make_semiring(kinds[i]);
            SourceRow          row;
            row.id = 5u + i;
            row.chunks.push_back(direct(2.0, {2u, 6u}, {3.0, 1.0}));
            row.chunks.push_back(ordinary(true, 9u, 2u, {2u, 8u}, {4.0, 5.0}));
            expect_output(row, run_kernel(row, 10u + i, semiring), 10u + i, semiring);
        }
    }

}// namespace

SPLA_GTEST_MAIN_WITH_FINALIZE
