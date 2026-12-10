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
    constexpr uint kFailPool           = 0x1u;
    constexpr uint kFailPointers       = 0x2u;
    constexpr uint kRestartOff         = 0u;
    constexpr uint kRestartWrongCase   = 1u;
    constexpr uint kRestartFirst       = 2u;
    constexpr uint kRestartFinish      = 3u;
    constexpr uint kRestartUnknown     = 4u;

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

    struct RunOverrides {
        uint              input_elements_per_thread = kInputElements;
        uint              max_chunks                = kMaxChunks;
        bool              has_chunk_alloc           = false;
        uint              chunk_alloc               = 0u;
        bool              exhaust_pool              = false;
        uint              pointer_alloc             = 0u;
        bool              has_pointer_cap           = false;
        uint              pointer_capacity          = 0u;
        uint              run_flag                  = 0u;
        uint              handled                   = 0u;
        uint              row_count                 = 0u;
        uint              restart                   = 0u;
        uint              restart_offset            = 0u;
        uint              pointer_pos               = 0u;
        std::vector<uint> handled_flags;
        std::vector<uint> row_counts;
        std::vector<uint> restarts;
        std::vector<uint> sample_offsets;
        std::vector<uint> restart_path;
    };

    struct RunResult {
        spla::Status                          status        = spla::Status::Error;
        uint                                  flag          = 0u;
        uint                                  chunk_alloc   = 0u;
        uint                                  pointer_alloc = 0u;
        uint                                  pointer_pos   = 0u;
        uint                                  handled       = 0u;
        uint                                  row_count     = 0u;
        std::vector<uint>                     handled_flags;
        std::vector<uint>                     completion_flags;
        std::vector<uint>                     row_counts;
        std::vector<std::uint64_t>            pointers;
        std::vector<unsigned char>            pool;
        std::vector<SourceChunk>              chunks;
        std::vector<std::vector<SourceChunk>> row_chunks;
        std::vector<uint>                     sample_offsets;
        std::vector<uint>                     restart_path;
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

    std::vector<uint> seed_values(const std::vector<uint>& provided, std::size_t count, uint fallback) {
        std::vector<uint> result(count, fallback);
        if (!provided.empty()) {
            std::copy_n(provided.begin(), std::min(provided.size(), count), result.begin());
        }
        return result;
    }

    RunResult run_rows(const std::vector<SourceRow>& rows,
                       uint                          case_id,
                       const SemiringSpec&           semiring,
                       const RunOverrides&           overrides = RunOverrides{}) {
        static_cast<void>(case_id);
        auto& queue   = spla::get_acc_cl()->get_queue_default();
        auto& context = spla::get_acc_cl()->get_context();

        std::vector<std::vector<SourceChunk>> row_chunks;
        std::vector<uint>                     direct_indices;
        std::vector<unsigned char>            direct_values;
        uint                                  source_end = kPrefixBytes;
        uint                                  row_slots  = 0u;

        for (const SourceRow& row : rows) {
            row_slots                       = std::max(row_slots, row.id + 1u);
            std::vector<SourceChunk> chunks = row.chunks;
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
            row_chunks.push_back(std::move(chunks));
        }
        if (direct_indices.empty()) {
            direct_indices.push_back(0u);
        }
        if (direct_values.empty()) {
            append_typed(direct_values, 0.0, semiring.right);
        }

        const uint output_chunks = overrides.has_pointer_cap ? overrides.pointer_capacity : 16u;
        const uint output_bytes  = output_chunks *
                                  align16(kHeaderBytes + 64u * (semiring.value_bytes + kIndexBytes));
        const uint pool_bytes = source_end + output_bytes;

        std::vector<unsigned char> pool(pool_bytes, 0u);
        std::vector<std::uint64_t> head_values(row_slots, 0ul);
        for (std::size_t r = 0u; r < rows.size(); ++r) {
            const SourceRow&                row    = rows[r];
            const std::vector<SourceChunk>& chunks = row_chunks[r];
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
            head_values[row.id] = chunks.empty()
                                          ? 0ul
                                          : static_cast<std::uint64_t>(chunks.front().offset) |
                                                    (chunks.front().front ? 2ul : 0ul);
        }

        const uint        block_count   = static_cast<uint>(rows.size());
        const uint        status_slots  = block_count + overrides.restart_offset;
        const uint        path_stride   = overrides.max_chunks + 4u;
        const uint        sample_count  = block_count * kThreads;
        const uint        restart_count = block_count * path_stride;
        std::vector<uint> block_offsets(block_count + 1u);
        std::iota(block_offsets.begin(), block_offsets.end(), 0u);
        std::vector<uint> shared_rows;
        for (const SourceRow& row : rows) {
            shared_rows.push_back(row.id);
        }
        std::vector<uint> completion     = seed_values(overrides.restarts, status_slots, overrides.restart);
        std::vector<uint> handled        = seed_values(overrides.handled_flags, status_slots, overrides.handled);
        std::vector<uint> row_counts     = seed_values(overrides.row_counts, row_slots, overrides.row_count);
        std::vector<uint> sample_offsets = seed_values(overrides.sample_offsets, sample_count, 0u);
        std::vector<uint> restart_path   = seed_values(overrides.restart_path, restart_count, 0u);

        spla::cl_mxm::MergeGeneralizedBuffers buffers;
        buffers.block_offsets                            = make_initial_buffer<uint>(queue, block_offsets);
        buffers.shared_rows                              = make_initial_buffer<uint>(queue, shared_rows);
        buffers.output_row_list_heads                    = make_initial_buffer<std::uint64_t>(queue, head_values);
        buffers.output_row_count                         = make_initial_buffer<uint>(queue, row_counts);
        buffers.chunks                                   = cl::Buffer(context,
                                                                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                                                      pool.size(),
                                                                      pool.data());
        const uint initial_chunk_alloc                   = overrides.exhaust_pool
                                                                   ? pool_bytes
                                                                   : (overrides.has_chunk_alloc ? overrides.chunk_alloc : source_end);
        buffers.chunk_alloc                              = make_initial_buffer<uint>(queue, std::vector<uint>{initial_chunk_alloc});
        buffers.chunk_pre_alloc                          = make_buffer<uint>(queue, 1u);
        buffers.direct_indices_base                      = make_initial_buffer<uint>(queue, direct_indices);
        buffers.direct_values_base                       = cl::Buffer(context,
                                                                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                                                      direct_values.size(),
                                                                      direct_values.data());
        buffers.chunks_pointers                          = make_buffer<std::uint64_t>(queue, output_chunks);
        buffers.chunk_pointer_alloc                      = make_initial_buffer<uint>(queue, std::vector<uint>{overrides.pointer_alloc});
        buffers.run_flag                                 = make_initial_buffer<uint>(queue, std::vector<uint>{overrides.run_flag});
        buffers.restart_completion                       = make_initial_buffer<uint>(queue, completion);
        buffers.shared_rows_handled                      = make_initial_buffer<uint>(queue, handled);
        buffers.restart_sample_offsets                   = make_initial_buffer<uint>(queue, sample_offsets);
        buffers.restart_chunk_elements_consumed_and_path = make_initial_buffer<uint>(queue, restart_path);
        buffers.chunk_pointer_pos                        = make_initial_buffer<uint>(queue, std::vector<uint>{overrides.pointer_pos});
        buffers.block_count                              = block_count;
        buffers.row_slots                                = row_slots;
        buffers.chunk_size                               = pool_bytes;
        buffers.chunk_pointer_capacity                   = output_chunks;
        buffers.restart_offset                           = overrides.restart_offset;
        buffers.direct_indices_count                     = static_cast<uint>(direct_indices.size());
        buffers.direct_values_count                      = static_cast<uint>(direct_values.size() / semiring.right_bytes);
        buffers.restart_sample_offsets_count             = sample_count;
        buffers.restart_path_count                       = restart_count;

        auto config                      = make_config(semiring);
        config.input_elements_per_thread = overrides.input_elements_per_thread;
        config.max_chunks                = overrides.max_chunks;

        RunResult result;
        result.status           = spla::cl_mxm::merge_generalized(queue, config, buffers);
        result.flag             = read_buffer<uint>(queue, buffers.run_flag, 1u)[0];
        result.chunk_alloc      = read_buffer<uint>(queue, buffers.chunk_alloc, 1u)[0];
        result.pointer_alloc    = read_buffer<uint>(queue, buffers.chunk_pointer_alloc, 1u)[0];
        result.pointer_pos      = read_buffer<uint>(queue, buffers.chunk_pointer_pos, 1u)[0];
        result.handled_flags    = read_buffer<uint>(queue, buffers.shared_rows_handled, status_slots);
        result.completion_flags = read_buffer<uint>(queue, buffers.restart_completion, status_slots);
        result.row_counts       = read_buffer<uint>(queue, buffers.output_row_count, row_slots);
        result.pointers         = read_buffer<std::uint64_t>(queue, buffers.chunks_pointers, output_chunks);
        result.pool             = read_buffer<unsigned char>(queue, buffers.chunks, pool_bytes);
        result.row_chunks       = row_chunks;
        result.chunks           = row_chunks.front();
        result.sample_offsets   = read_buffer<uint>(queue, buffers.restart_sample_offsets, sample_count);
        result.restart_path     = read_buffer<uint>(queue, buffers.restart_chunk_elements_consumed_and_path,
                                                    restart_count);
        result.handled          = result.handled_flags[0];
        result.row_count        = result.row_counts[rows.front().id];
        return result;
    }

    RunResult run_kernel(const SourceRow&    row,
                         uint                case_id,
                         const SemiringSpec& semiring  = make_semiring(SemiringKind::IntIntInt),
                         const RunOverrides& overrides = RunOverrides{}) {
        return run_rows(std::vector<SourceRow>{row}, case_id, semiring, overrides);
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

    uint source_count(const SourceChunk& chunk) {
        if (chunk.kind == ChunkKind::Direct) {
            return static_cast<uint>(chunk.indices.size());
        }
        if (chunk.front) {
            return chunk.first_count;
        }
        return static_cast<uint>(chunk.indices.size()) - chunk.first_count;
    }

    RunOverrides exhausted_state(const SourceRow& row, uint restart = kRestartFirst, uint row_count = 0u) {
        std::vector<SourceChunk> chunks = row.chunks;
        std::stable_sort(chunks.begin(), chunks.end(), [](const SourceChunk& a, const SourceChunk& b) {
            return a.sort_key < b.sort_key;
        });

        RunOverrides overrides;
        overrides.restart   = restart;
        overrides.row_count = row_count;
        uint total          = 0u;
        uint minimum        = ~0u;
        uint maximum        = 0u;
        for (uint rank = 0u; rank < static_cast<uint>(chunks.size()); ++rank) {
            const uint count = source_count(chunks[rank]);
            overrides.restart_path.push_back(count);
            total += count;
            for (const uint index : chunks[rank].indices) {
                minimum = std::min(minimum, index);
                maximum = std::max(maximum, index);
            }
        }
        overrides.restart_path.resize(kMaxChunks + 4u, 0u);
        overrides.sample_offsets.assign(kThreads, total);
        overrides.restart_path[kMaxChunks]      = kThreads;
        overrides.restart_path[kMaxChunks + 1u] = minimum == ~0u ? 0u : minimum;
        overrides.restart_path[kMaxChunks + 2u] = maximum;
        overrides.restart_path[kMaxChunks + 3u] = total;
        return overrides;
    }

    struct OutputChunkInfo {
        uint offset;
        uint count;
        uint start;
    };

    std::vector<OutputChunkInfo> output_chunk_info(const RunResult& result) {
        std::vector<OutputChunkInfo> chunks;
        for (uint p = 0u; p < result.pointer_alloc && p < result.pointers.size(); ++p) {
            const uint offset = static_cast<uint>(result.pointers[p]);
            if (offset + kHeaderBytes > result.pool.size()) {
                continue;
            }
            chunks.push_back(OutputChunkInfo{offset,
                                             read_u32(result.pool, offset + 4u),
                                             read_u32(result.pool, offset + 12u) & kOffsetMask});
        }
        return chunks;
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

    TEST(OpenClMxmMergeGeneralizedKernel, ScanMaxUsesWorkDistributionExtent) {
        ASSERT_TRUE(ensure_opencl());
        const auto semiring              = make_semiring(SemiringKind::IntIntInt);
        auto       config                = make_config(semiring);
        config.input_elements_per_thread = 3u;
        EXPECT_EQ(spla::cl_mxm::mgg_elements_per_thread(config), 6u);
        EXPECT_EQ(kThreads * 2u * config.input_elements_per_thread, 48u);
        EXPECT_EQ(spla::cl_mxm::mgg_wd_scan_max_size(config), 64u);

        const std::string kernel_source(source_mxm_merge_generalized);
        EXPECT_NE(kernel_source.find("int scan_max[LM_SIZE(WD_SCAN_MAX_SIZE)];"), std::string::npos);
        EXPECT_EQ(kernel_source.find("int scan_max[LM_SIZE(MGG_TILE)];"), std::string::npos);

        SourceRow row;
        row.id = 17u;
        row.chunks.push_back(ordinary(true, 0u, 4u, {3u, 4u, 5u, 6u}, {1.0, 2.0, 3.0, 4.0}));

        RunOverrides overrides;
        overrides.input_elements_per_thread = 3u;
        expect_output(row, run_kernel(row, 37u, semiring, overrides), 37u);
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
        EXPECT_LT(spla::cl_mxm::mgg_common_local_bytes(config, false),
                  spla::cl_mxm::mgg_common_local_bytes(config, true));
        EXPECT_LT(spla::cl_mxm::merge_generalized_local_memory_bytes(config, limits, false),
                  spla::cl_mxm::merge_generalized_local_memory_bytes(config, limits, true));
        auto full_chunks_config                      = config;
        full_chunks_config.threads                   = 128u;
        full_chunks_config.input_elements_per_thread = 2u;
        full_chunks_config.max_chunks                = 256u;
        EXPECT_LT(spla::cl_mxm::mgg_common_local_bytes(full_chunks_config, false), 11264u);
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

    TEST(OpenClMxmMergeGeneralizedKernel, ReportsPoolFailureAndPreservesRestartState) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 20u;
        row.chunks.push_back(ordinary(true, 0u, 3u, {1u, 2u, 3u}, {1.0, 2.0, 3.0}));
        RunOverrides overrides;
        overrides.exhaust_pool = true;
        overrides.restart      = kRestartFirst;
        const RunResult result = run_kernel(row, 20u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPool);
        EXPECT_EQ(result.handled, 0u);
        EXPECT_EQ(result.row_count, 0u);
        EXPECT_EQ(result.pointer_alloc, 0u);
        EXPECT_EQ(result.completion_flags[0], kRestartFirst);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, ReportsPointerFailureAndSetsPointerPosition) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 21u;
        row.chunks.push_back(ordinary(true, 0u, 3u, {1u, 2u, 3u}, {1.0, 2.0, 3.0}));
        RunOverrides overrides;
        overrides.pointer_alloc    = 1u;
        overrides.has_pointer_cap  = true;
        overrides.pointer_capacity = 1u;
        const RunResult result     = run_kernel(row, 21u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPointers);
        EXPECT_EQ(result.pointer_alloc, 2u);
        EXPECT_EQ(result.pointer_pos, 1u);
        EXPECT_EQ(result.handled, 0u);
        EXPECT_EQ(result.row_count, 0u);
        EXPECT_EQ(result.completion_flags[0], kRestartFirst);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, PointerFailureKeepsAdvancedPointerPosition) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 22u;
        row.chunks.push_back(ordinary(true, 0u, 2u, {1u, 2u}, {1.0, 2.0}));
        RunOverrides overrides;
        overrides.pointer_alloc    = 2u;
        overrides.has_pointer_cap  = true;
        overrides.pointer_capacity = 1u;
        overrides.pointer_pos      = 7u;
        const RunResult result     = run_kernel(row, 22u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPointers);
        EXPECT_EQ(result.pointer_alloc, 3u);
        EXPECT_EQ(result.pointer_pos, 7u);
        EXPECT_EQ(result.handled, 0u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, CombinedFailureBitsArePreserved) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 23u;
        row.chunks.push_back(ordinary(true, 0u, 2u, {1u, 2u}, {1.0, 2.0}));
        RunOverrides overrides;
        overrides.run_flag     = kFailPool | kFailPointers;
        overrides.restart      = kRestartUnknown;
        const RunResult result = run_kernel(row, 23u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPool | kFailPointers);
        EXPECT_EQ(result.handled, 0u);
        EXPECT_EQ(result.row_count, 0u);
        EXPECT_EQ(result.pointer_alloc, 0u);
        EXPECT_EQ(result.completion_flags[0], kRestartUnknown);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, RestartMetadataRoundTripsForAllStates) {
        ASSERT_TRUE(ensure_opencl());
        const uint states[] = {kRestartOff, kRestartWrongCase, kRestartFirst, kRestartFinish, kRestartUnknown};
        for (uint i = 0u; i < 5u; ++i) {
            SourceRow row;
            row.id = 24u + i;
            row.chunks.push_back(ordinary(true, 0u, 2u, {10u, 20u}, {1.0, 2.0}));
            RunOverrides overrides;
            overrides.restart      = states[i];
            const RunResult result = run_kernel(row, 24u + i, make_semiring(SemiringKind::IntIntInt), overrides);
            EXPECT_EQ(result.status, spla::Status::Ok) << "restart " << states[i];
            EXPECT_EQ(result.flag, 0u) << "restart " << states[i];
            EXPECT_EQ(result.handled, 1u) << "restart " << states[i];
            EXPECT_EQ(result.completion_flags[0], states[i]) << "restart " << states[i];
        }
    }

    TEST(OpenClMxmMergeGeneralizedKernel, ResumeFirstIterationDoesNotReconsumeInputs) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 30u;
        row.chunks.push_back(ordinary(true, 0u, 3u, {3u, 4u, 5u}, {1.0, 2.0, 3.0}));
        const RunOverrides overrides = exhausted_state(row, kRestartFirst, 0u);
        const RunResult    result    = run_kernel(row, 30u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, 0u);
        EXPECT_EQ(result.handled, 1u);
        EXPECT_EQ(result.row_count, 0u);
        EXPECT_EQ(result.pointer_alloc, 1u);
        EXPECT_EQ(result.completion_flags[0], kRestartFirst);
        EXPECT_TRUE(actual_entries(result, make_semiring(SemiringKind::IntIntInt)).empty());
    }

    TEST(OpenClMxmMergeGeneralizedKernel, RestartOffsetSkipsHandledBlocks) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow skipped;
        skipped.id = 1u;
        skipped.chunks.push_back(ordinary(true, 0u, 2u, {1u, 2u}, {1.0, 2.0}));
        SourceRow active;
        active.id = 2u;
        active.chunks.push_back(ordinary(true, 0u, 3u, {3u, 4u, 5u}, {3.0, 4.0, 5.0}));
        RunOverrides overrides;
        overrides.restart_offset = 1u;
        overrides.handled_flags  = {0u, 1u, 0u};
        const RunResult result   = run_rows({skipped, active}, 31u, make_semiring(SemiringKind::IntIntInt), overrides);
        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, 0u);
        EXPECT_EQ(result.handled_flags[1], 1u);
        EXPECT_EQ(result.handled_flags[2], 1u);
        EXPECT_EQ(result.row_counts[1], 0u);
        EXPECT_EQ(result.row_counts[2], 3u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, MultiPassChunksCarryCumulativeStarts) {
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
        const RunResult result = run_kernel(row, 32u);
        expect_output(row, result, 32u);

        const auto chunks = output_chunk_info(result);
        ASSERT_GT(chunks.size(), 1u);
        uint cumulative = 0u;
        for (const OutputChunkInfo& chunk : chunks) {
            EXPECT_EQ(chunk.start, cumulative);
            cumulative += chunk.count;
        }
        EXPECT_EQ(cumulative, expected_entries(row, make_semiring(SemiringKind::IntIntInt)).size());
    }

    TEST(OpenClMxmMergeGeneralizedKernel, ResamplingHeavyUnevenRowCompletes) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 12u;
        row.chunks.push_back(ordinary(true, 0u, 1u, {1u}, {1.0}));
        row.chunks.push_back(ordinary(true, 1u, 1u, {10000u}, {2.0}));
        row.chunks.push_back(ordinary(false, 2u, 0u, {5000u, 5001u, 5002u}, {3.0, 4.0, 5.0}));
        row.chunks.push_back(ordinary(true, 3u, 1u, {20000u}, {6.0}));
        expect_output(row, run_kernel(row, 33u), 33u);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, EmitsAdditiveIdentityResults) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 13u;
        row.chunks.push_back(ordinary(true, 0u, 4u, {3u, 3u, 3u, 4u}, {1.0, -1.0, 0.0, 0.0}));
        const RunResult result = run_kernel(row, 34u);
        expect_output(row, result, 34u);
        const auto actual = actual_entries(result, make_semiring(SemiringKind::IntIntInt));
        ASSERT_EQ(actual.size(), 2u);
        for (const auto& entry : actual) {
            EXPECT_DOUBLE_EQ(entry.second, 0.0);
        }
    }

    TEST(OpenClMxmMergeGeneralizedKernel, NonCommutativeAddUsesStripedOrder) {
        ASSERT_TRUE(ensure_opencl());
        const SemiringSpec semiring = make_semiring(SemiringKind::ScaleAddInt);
        SourceRow          row;
        row.id = 14u;
        row.chunks.push_back(ordinary(true, 0u, 3u, {5u, 5u, 5u}, {1.0, 2.0, 4.0}));
        const RunResult result = run_kernel(row, 35u, semiring);
        expect_output(row, result, 35u, semiring);
        const auto actual = actual_entries(result, semiring);
        ASSERT_EQ(actual.size(), 1u);
        EXPECT_DOUBLE_EQ(actual[0].second, 43.0);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, DirectChunkAppliesMultiplier) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 15u;
        row.chunks.push_back(direct(3.0, {2u, 6u}, {4.0, 5.0}));
        const RunResult result = run_kernel(row, 36u);
        expect_output(row, result, 36u);
        const auto actual = actual_entries(result, make_semiring(SemiringKind::IntIntInt));
        ASSERT_EQ(actual.size(), 2u);
        EXPECT_DOUBLE_EQ(actual[0].second, 12.0);
        EXPECT_DOUBLE_EQ(actual[1].second, 15.0);
    }

    TEST(OpenClMxmMergeGeneralizedKernel, ManyChunksPreserveAllSortedIndices) {
        ASSERT_TRUE(ensure_opencl());
        SourceRow row;
        row.id = 17u;
        // max_chunks > kThreads exercises MGG_LENGTH_SAMPLES_PER_THREAD > 1 in spla_mgg_sort_index.
        for (uint i = 0u; i < 16u; ++i) {
            const uint sort_key = (i & 1u) == 0u ? (32u - i) : i;
            row.chunks.push_back(ordinary(i == 0u, sort_key, 1u, {i + 1u}, {1.0}));
        }
        RunOverrides overrides;
        overrides.max_chunks = 16u;
        expect_output(row, run_kernel(row, 37u, make_semiring(SemiringKind::IntIntInt), overrides), 37u);
    }

    TEST(OpenClMxmMergeGeneralizedWrapper, MergesChunksAcrossMultipleSegments) {
        ASSERT_TRUE(ensure_opencl());
        auto*            acc   = spla::get_acc_cl();
        cl::CommandQueue queue = acc->get_queue_default();

        const uint                 seg_bytes = 512u;
        std::vector<unsigned char> host_seg0(seg_bytes, 0);
        std::vector<unsigned char> host_seg1(seg_bytes, 0);
        std::vector<unsigned char> host_seg2(seg_bytes, 0);

        const uint off0 = 16u;
        const uint off1 = 16u;
        const uint row  = 1u;

        // seg0: ordinary chunk (front=true, count=2, cols={1, 3}, vals={10, 20})
        write_u32(host_seg0, off0, row);
        write_u32(host_seg0, off0 + 4u, 2u);
        write_u32(host_seg0, off0 + 8u, 0u);
        write_u32(host_seg0, off0 + 12u, 2u);
        write_u32(host_seg0, off0 + 16u, 1u);
        write_typed(host_seg0, off0 + kMemberOffset, 10.0, ValueKind::Int);
        write_typed(host_seg0, off0 + kMemberOffset + 4u, 20.0, ValueKind::Int);
        write_u32(host_seg0, off0 + kMemberOffset + 8u, 1u);
        write_u32(host_seg0, off0 + kMemberOffset + 12u, 3u);

        // seg1: ordinary chunk (front=false, count=2, cols={3, 5}, vals={30, 40})
        write_u32(host_seg1, off1, row);
        write_u32(host_seg1, off1 + 4u, 2u);
        write_u32(host_seg1, off1 + 8u, 2u);
        write_u32(host_seg1, off1 + 12u, 0u);
        write_u32(host_seg1, off1 + 16u, 2u);
        write_typed(host_seg1, off1 + kMemberOffset, 30.0, ValueKind::Int);
        write_typed(host_seg1, off1 + kMemberOffset + 4u, 40.0, ValueKind::Int);
        write_u32(host_seg1, off1 + kMemberOffset + 8u, 3u);
        write_u32(host_seg1, off1 + kMemberOffset + 12u, 5u);

        const std::uint64_t ptr_to_seg0 = (0ull << 32) | static_cast<std::uint64_t>(off0) | 2ull;
        write_u64(host_seg1, off1 - 8u, ptr_to_seg0);
        const std::uint64_t head_to_seg1 = (1ull << 32) | static_cast<std::uint64_t>(off1);

        auto seg0 = make_initial_buffer(queue, host_seg0);
        auto seg1 = make_initial_buffer(queue, host_seg1);
        auto seg2 = make_initial_buffer(queue, host_seg2);

        const uint        path_stride           = kMaxChunks + 4u;
        auto              block_offsets         = make_initial_buffer(queue, std::vector<uint>{0u, 1u});
        auto              shared_rows           = make_initial_buffer(queue, std::vector<uint>{row});
        auto              output_row_list_heads = make_initial_buffer(queue, std::vector<std::uint64_t>{0ul, head_to_seg1});
        auto              output_row_count      = make_initial_buffer(queue, std::vector<uint>(2u, 0u));
        auto              chunk_alloc           = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              chunk_pre_alloc       = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              direct_indices_base   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              direct_values_base    = make_initial_buffer(queue, std::vector<int>{0});
        auto              chunks_pointers       = make_initial_buffer(queue, std::vector<std::uint64_t>(2u, 0ul));
        auto              chunk_pointer_alloc   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              run_flag              = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              restart_completion    = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              shared_rows_handled   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto              restart_samples       = make_initial_buffer(queue, std::vector<uint>(kThreads, 0u));
        std::vector<uint> init_paths(path_stride, 0u);
        init_paths[kMaxChunks + 2u] = 0xffffffffu;
        auto restart_paths          = make_initial_buffer(queue, init_paths);
        auto chunk_pointer_pos      = make_initial_buffer(queue, std::vector<uint>{0u});

        spla::cl_mxm::MergeGeneralizedConfig config;
        config.threads                   = kThreads;
        config.input_elements_per_thread = kInputElements;
        config.max_chunks                = kMaxChunks;
        config.path_options              = kPathOptions;
        config.left_type                 = spla::INT.as<spla::Type>();
        config.right_type                = spla::INT.as<spla::Type>();
        config.value_type                = spla::INT.as<spla::Type>();
        config.add_op                    = spla::PLUS_INT.as<spla::OpBinary>();
        config.multiply_op               = spla::MULT_INT.as<spla::OpBinary>();
        config.additive_identity         = "0";

        spla::cl_mxm::MergeGeneralizedBuffers buffers;
        buffers.block_offsets                            = block_offsets;
        buffers.shared_rows                              = shared_rows;
        buffers.output_row_list_heads                    = output_row_list_heads;
        buffers.output_row_count                         = output_row_count;
        buffers.chunks                                   = seg2;
        buffers.chunk_segments                           = std::vector<cl::Buffer>{seg0, seg1, seg2};
        buffers.chunk_alloc                              = chunk_alloc;
        buffers.chunk_pre_alloc                          = chunk_pre_alloc;
        buffers.direct_indices_base                      = direct_indices_base;
        buffers.direct_values_base                       = direct_values_base;
        buffers.chunks_pointers                          = chunks_pointers;
        buffers.chunk_pointer_alloc                      = chunk_pointer_alloc;
        buffers.run_flag                                 = run_flag;
        buffers.restart_completion                       = restart_completion;
        buffers.shared_rows_handled                      = shared_rows_handled;
        buffers.restart_sample_offsets                   = restart_samples;
        buffers.restart_chunk_elements_consumed_and_path = restart_paths;
        buffers.chunk_pointer_pos                        = chunk_pointer_pos;
        buffers.block_count                              = 1u;
        buffers.row_slots                                = 2u;
        buffers.chunk_size                               = seg_bytes;
        buffers.chunk_pointer_capacity                   = 2u;
        buffers.restart_offset                           = 0u;
        buffers.direct_indices_count                     = 1u;
        buffers.direct_values_count                      = 1u;
        buffers.restart_sample_offsets_count             = kThreads;
        buffers.restart_path_count                       = path_stride;
        buffers.segment                                  = 2u;

        ASSERT_EQ(spla::cl_mxm::merge_generalized(queue, config, buffers), spla::Status::Ok);
        queue.finish();

        const auto flags     = read_buffer<uint>(queue, run_flag, 1u);
        const auto counts    = read_buffer<uint>(queue, output_row_count, 2u);
        const auto ptr_alloc = read_buffer<uint>(queue, chunk_pointer_alloc, 1u);
        const auto ptrs      = read_buffer<std::uint64_t>(queue, chunks_pointers, 1u);
        const auto out_seg2  = read_buffer<unsigned char>(queue, seg2, seg_bytes);

        EXPECT_EQ(flags[0], 0u);
        EXPECT_EQ(counts[row], 3u);
        EXPECT_EQ(ptr_alloc[0], 1u);
        EXPECT_EQ(spla::cl_mxm::spla_chunk_pointer_segment(ptrs[0]), 2u);

        const uint out_off = spla::cl_mxm::spla_chunk_pointer_offset(ptrs[0]);
        EXPECT_EQ(read_u32(out_seg2, out_off + 4u), 3u);
        std::vector<uint>   cols;
        std::vector<double> vals;
        for (uint i = 0u; i < 3u; ++i) {
            vals.push_back(read_typed(out_seg2, out_off + kMemberOffset + i * 4u, ValueKind::Int));
            cols.push_back(read_u32(out_seg2, out_off + kMemberOffset + 12u + i * 4u));
        }
        EXPECT_EQ(cols, (std::vector<uint>{1u, 3u, 5u}));
        EXPECT_EQ(vals, (std::vector<double>{10.0, 50.0, 40.0}));
    }

}// namespace

SPLA_GTEST_MAIN_WITH_FINALIZE
