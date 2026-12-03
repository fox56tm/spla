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

#include <core/top.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_merge_max_chunks.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using uint = spla::uint;

namespace {

    using spla::cl_mxm::MergeMaxChunksBuffers;
    using spla::cl_mxm::MergeMaxChunksConfig;
    using spla::cl_mxm::MergeMaxChunksLimits;

    constexpr uint kThreads       = 8u;
    constexpr uint kInputElements = 2u;
    constexpr uint kMaxChunks     = 4u;
    constexpr uint kPathOptions   = 4u;

    constexpr uint kChunkPrefixBytes  = 16u;
    constexpr uint kChunkHeaderBytes  = 32u;
    constexpr uint kChunkMemberOffset = 24u;
    constexpr uint kIndexBytes        = 4u;
    constexpr uint kConsumedFlag      = 0x80000000u;

    constexpr uint kFailPool         = 0x1u;
    constexpr uint kFailPointers     = 0x2u;
    constexpr uint kRestartOff       = 0u;
    constexpr uint kRestartWrongCase = 1u;
    constexpr uint kRestartFirst     = 2u;
    constexpr uint kRestartFinish    = 3u;
    constexpr uint kRestartUnknown   = 4u;

    const char kPathScanProbeSource[] = R"(
__kernel void spla_mmc_path_scan_probe(__global uint* out) {
    out[0] = (uint) MMC_PATH_SCAN_SIZE;
}
)";

    const char kSampleProbeSource[] = R"(
__kernel void spla_mmc_sample_probe(__global const MMC_INDEX_TYPE* direct_indices,
                                    __global const uint* indexing,
                                    __global const uint* element_counts,
                                    __global const ulong* index_offsets,
                                    __global uint* out) {
    __local MxMMergeMaxChunksCommon common;
    __local uint sample_ids[MMC_MAX_CHUNKS * LM_SIZE(MMC_PATH_OPTIONS)];
    const uint lid = get_local_id(0);
    if (lid == 0u) {
        common.num_chunks = MMC_MAX_CHUNKS;
    }
    if (lid < MMC_MAX_CHUNKS) {
        common.indexing[lid]      = indexing[lid];
        common.element_count[lid] = element_counts[lid];
        common.index_kind[lid]    = 1u;
        common.index_offset[lid]  = index_offsets[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    spla_mmc_load_samples(&common,
                          (__global const uchar*) direct_indices,
                          (__global const uchar*) direct_indices,
                          sample_ids,
                          lid,
                          MMC_THREADS);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        for (uint wip = 0u; wip < MMC_MAX_CHUNKS; ++wip) {
            for (uint sample = 0u; sample < MMC_PATH_OPTIONS; ++sample) {
                out[wip * MMC_PATH_OPTIONS + sample] = sample_ids[MMC_SAMPLE_ID_SLOT(wip, sample)];
            }
        }
    }
}
)";


    enum class ValueKind {
        Int,
        UInt,
        Float
    };

    enum class AddMode {
        Sum,
        Scale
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
        SemiringKind                  kind        = SemiringKind::IntIntInt;
        ValueKind                     left        = ValueKind::Int;
        ValueKind                     right       = ValueKind::Int;
        ValueKind                     value       = ValueKind::Int;
        AddMode                       add         = AddMode::Sum;
        uint                          left_bytes  = 4u;
        uint                          right_bytes = 4u;
        uint                          value_bytes = 4u;
        std::string                   identity    = "0";
        spla::ref_ptr<spla::Type>     left_type;
        spla::ref_ptr<spla::Type>     right_type;
        spla::ref_ptr<spla::Type>     value_type;
        spla::ref_ptr<spla::OpBinary> add_op;
        spla::ref_ptr<spla::OpBinary> multiply_op;
    };

    struct ChunkSpec {
        ChunkKind           kind        = ChunkKind::Ordinary;
        bool                front       = true;
        uint                first_count = 0u;
        uint                sort_key    = 0u;
        double              multiplier  = 1.0;
        std::vector<uint>   indices;
        std::vector<double> values;
        uint                direct_index_offset = 0u;
        uint                direct_value_offset = 0u;

        uint num() const { return static_cast<uint>(indices.size()); }

        uint count() const {
            if (kind == ChunkKind::Direct) {
                return num();
            }
            return front ? first_count : num() - first_count;
        }
    };

    struct RowSpec {
        uint                   row = 0u;
        std::vector<ChunkSpec> chunks;
    };

    struct RunCase {
        std::vector<RowSpec> rows;
        SemiringSpec         semiring;
    };

    struct RestartChunkSpec {
        std::uint64_t index_offset  = 0ul;
        uint          index_kind    = 0u;
        std::uint64_t value_offset  = 0ul;
        uint          value_kind    = 0u;
        double        multiplier    = 1.0;
        uint          element_count = 0u;
    };

    struct RunOptions {
        uint                          restart_offset         = 0u;
        bool                          set_restart_completion = false;
        std::vector<uint>             restart_completion;
        bool                          set_handled = false;
        std::vector<uint>             handled;
        bool                          set_restart_data = false;
        std::vector<uint>             restart_num_chunks;
        std::vector<RestartChunkSpec> restart_chunks;
        bool                          exhaust_pool          = false;
        int                           pool_output_chunks    = 0;
        int                           pointer_capacity      = -1;
        uint                          initial_pointer_alloc = 0u;
        uint                          pointer_pos_initial   = 0u;
        uint                          run_flag_initial      = 0u;
    };

    struct ExpectedRow {
        uint                row = 0u;
        std::vector<uint>   indices;
        std::vector<double> values;
    };

    struct RunResult {
        spla::Status                       status        = spla::Status::Error;
        uint                               flag          = 0u;
        uint                               chunk_alloc   = 0u;
        uint                               pointer_alloc = 0u;
        uint                               pointer_pos   = 0u;
        std::vector<uint>                  handled;
        std::vector<uint>                  row_counts;
        std::vector<std::uint64_t>         pointers;
        std::vector<unsigned char>         pool;
        std::vector<std::pair<uint, uint>> consumed_checks;
        std::vector<uint>                  restart_completion;
        std::vector<uint>                  restart_num_chunks;
        std::vector<uint>                  restart_element_count;
        std::vector<uint>                  restart_index_kind;
        std::vector<std::uint64_t>         restart_index_offset;
        std::vector<uint>                  restart_value_kind;
        std::vector<std::uint64_t>         restart_value_offset;
        std::vector<unsigned char>         restart_multiplier;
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
                spec.multiply_op = make_binary_op<int, int, float>("mmc_mult_int_int_to_float",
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
                spec.add         = AddMode::Scale;
                spec.add_op      = make_binary_op<int, int, int>("mmc_scale_add_int",
                                                                 "(int a, int b) { return a * 3 + b; }",
                                                                 [](int a, int b) { return a * 3 + b; });
                spec.multiply_op = spla::MULT_INT;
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

    MergeMaxChunksConfig make_config(const SemiringSpec& semiring) {
        MergeMaxChunksConfig config;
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

    uint align16(uint value) {
        return (value + 15u) & ~15u;
    }

    uint chunk_bytes(const ChunkSpec& chunk, const SemiringSpec& semiring) {
        const uint prefix = kChunkPrefixBytes;
        const uint body   = chunk.kind == ChunkKind::Direct
                                    ? kChunkHeaderBytes + 32u
                                    : kChunkHeaderBytes + chunk.num() * (semiring.value_bytes + kIndexBytes);
        return align16(prefix + body);
    }

    uint output_chunk_bytes(uint count, const SemiringSpec& semiring) {
        return align16(kChunkHeaderBytes + count * (semiring.value_bytes + kIndexBytes));
    }

    void write_u32(std::vector<unsigned char>& pool, std::size_t offset, uint value) {
        std::memcpy(pool.data() + offset, &value, sizeof(uint));
    }

    void write_u64(std::vector<unsigned char>& pool, std::size_t offset, std::uint64_t value) {
        std::memcpy(pool.data() + offset, &value, sizeof(std::uint64_t));
    }

    void write_typed(std::vector<unsigned char>& target, std::size_t offset, double value, ValueKind kind) {
        switch (kind) {
            case ValueKind::Int: {
                const std::int32_t typed = static_cast<std::int32_t>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
            case ValueKind::UInt: {
                const std::uint32_t typed = static_cast<std::uint32_t>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
            case ValueKind::Float: {
                const float typed = static_cast<float>(value);
                std::memcpy(target.data() + offset, &typed, sizeof(typed));
                break;
            }
        }
    }

    uint read_u32(const std::vector<unsigned char>& pool, std::size_t offset) {
        uint value = 0u;
        std::memcpy(&value, pool.data() + offset, sizeof(uint));
        return value;
    }

    double read_typed(const std::vector<unsigned char>& pool, std::size_t offset, ValueKind kind) {
        switch (kind) {
            case ValueKind::Int: {
                std::int32_t value = 0;
                std::memcpy(&value, pool.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
            case ValueKind::UInt: {
                std::uint32_t value = 0u;
                std::memcpy(&value, pool.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
            case ValueKind::Float: {
                float value = 0.0f;
                std::memcpy(&value, pool.data() + offset, sizeof(value));
                return static_cast<double>(value);
            }
        }
        return 0.0;
    }

    void place_chunk(std::vector<unsigned char>& pool,
                     uint                        offset,
                     const RowSpec&              row,
                     const ChunkSpec&            chunk,
                     const SemiringSpec&         semiring) {
        write_u32(pool, offset, row.row);
        write_u32(pool, offset + 4u, chunk.num());
        write_u32(pool,
                  offset + 8u,
                  chunk.kind == ChunkKind::Direct ? 0xFFFFFFFFu
                                                  : (chunk.front ? 0u : chunk.num() - chunk.first_count));
        write_u32(pool, offset + 12u, chunk.kind == ChunkKind::Direct || chunk.front ? chunk.first_count : 0u);
        write_u32(pool, offset + 16u, chunk.sort_key);
        if (chunk.kind == ChunkKind::Direct) {
            write_u64(pool, offset + 32u, chunk.direct_index_offset);
            write_u64(pool, offset + 40u, chunk.direct_value_offset);
            write_typed(pool, offset + 48u, chunk.multiplier, semiring.left);
            return;
        }
        for (uint i = 0u; i < chunk.num(); ++i) {
            write_typed(pool, offset + kChunkMemberOffset + i * semiring.value_bytes, chunk.values[i], semiring.value);
            write_u32(pool,
                      offset + kChunkMemberOffset + chunk.num() * semiring.value_bytes + i * kIndexBytes,
                      chunk.indices[i]);
        }
    }

    double multiply_value(const SemiringSpec& semiring, double multiplier, double value) {
        switch (semiring.kind) {
            case SemiringKind::IntIntFloat: {
                const auto product = static_cast<std::int32_t>(multiplier) * static_cast<std::int32_t>(value);
                return static_cast<double>(static_cast<float>(product));
            }
            case SemiringKind::FloatFloatFloat:
                return static_cast<double>(static_cast<float>(multiplier) * static_cast<float>(value));
            case SemiringKind::UIntUIntUInt:
                return static_cast<double>(static_cast<std::uint32_t>(multiplier) *
                                           static_cast<std::uint32_t>(value));
            default:
                return static_cast<double>(static_cast<std::int32_t>(multiplier) *
                                           static_cast<std::int32_t>(value));
        }
    }

    double combine_values(double current, double value, AddMode mode) {
        if (mode == AddMode::Scale) {
            return current * 3.0 + value;
        }
        return current + value;
    }

    ExpectedRow expected_row(const RowSpec& row, const SemiringSpec& semiring) {
        std::vector<std::pair<uint, double>> entries;
        for (const ChunkSpec& chunk : row.chunks) {
            const uint begin = chunk.kind == ChunkKind::Direct || chunk.front ? 0u : chunk.first_count;
            const uint end   = chunk.kind == ChunkKind::Direct || !chunk.front ? chunk.num() : chunk.first_count;
            for (uint i = end; i > begin; --i) {
                const double value = chunk.kind == ChunkKind::Direct
                                             ? multiply_value(semiring, chunk.multiplier, chunk.values[i - 1u])
                                             : chunk.values[i - 1u];
                entries.emplace_back(chunk.indices[i - 1u], value);
            }
        }
        std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        ExpectedRow result;
        result.row = row.row;
        for (const auto& entry : entries) {
            if (!result.indices.empty() && result.indices.back() == entry.first) {
                result.values.back() = combine_values(result.values.back(), entry.second, semiring.add);
            } else {
                result.indices.push_back(entry.first);
                result.values.push_back(entry.second);
            }
        }
        return result;
    }

    RunResult run_case(const RunCase& test, uint case_id, const RunOptions& options = RunOptions{}) {
        static_cast<void>(case_id);
        auto*      accelerator = spla::get_acc_cl();
        auto&      queue       = accelerator->get_queue_default();
        auto&      context     = accelerator->get_context();
        const uint blocks      = static_cast<uint>(test.rows.size());
        const auto semiring    = test.semiring;

        std::vector<RowSpec>       rows = test.rows;
        std::vector<uint>          direct_indices;
        std::vector<unsigned char> direct_values;
        uint                       source_end = kChunkPrefixBytes;
        uint                       max_output = 1u;

        for (RowSpec& row : rows) {
            max_output = std::max(max_output, static_cast<uint>(expected_row(row, semiring).indices.size()));
            for (ChunkSpec& chunk : row.chunks) {
                if (chunk.kind == ChunkKind::Direct) {
                    chunk.direct_index_offset = static_cast<uint>(direct_indices.size()) * kIndexBytes;
                    chunk.direct_value_offset = static_cast<uint>(direct_values.size());
                    direct_indices.insert(direct_indices.end(), chunk.indices.begin(), chunk.indices.end());
                    for (double value : chunk.values) {
                        const std::size_t offset = direct_values.size();
                        direct_values.resize(offset + semiring.right_bytes, 0u);
                        write_typed(direct_values, offset, value, semiring.right);
                    }
                }
                source_end += chunk_bytes(chunk, semiring);
            }
        }

        const uint reserved_output =
                options.pool_output_chunks > 0
                        ? static_cast<uint>(options.pool_output_chunks) * output_chunk_bytes(max_output, semiring)
                        : 4096u;
        const std::size_t                  pool_bytes = source_end + reserved_output;
        std::vector<unsigned char>         pool(pool_bytes, 0u);
        std::vector<std::pair<uint, uint>> consumed_checks;
        std::uint64_t                      head = 0ul;

        uint row_slots = 1u;
        for (const RowSpec& row : rows) {
            row_slots = std::max(row_slots, row.row + 1u);
        }
        std::vector<std::uint64_t> heads(row_slots, 0ul);

        uint offset = kChunkPrefixBytes;
        for (const RowSpec& row : rows) {
            for (std::size_t i = 0u; i < row.chunks.size(); ++i) {
                const ChunkSpec& chunk   = row.chunks[i];
                const uint       current = offset;
                offset += chunk_bytes(chunk, semiring);
                place_chunk(pool, current, row, chunk, semiring);

                const uint count_field  = chunk.kind == ChunkKind::Direct || chunk.front
                                                  ? chunk.first_count
                                                  : chunk.num() - chunk.first_count;
                const uint field_offset = chunk.kind == ChunkKind::Direct || chunk.front ? 12u : 8u;
                consumed_checks.emplace_back(current + field_offset, count_field | kConsumedFlag);

                if (i + 1u < row.chunks.size()) {
                    const ChunkSpec&    next    = row.chunks[i + 1u];
                    const std::uint64_t encoded = static_cast<std::uint64_t>(offset) | (next.front ? 2ul : 0ul);
                    write_u64(pool, current - (chunk.front ? kChunkPrefixBytes : 8u), encoded);
                }
                if (i == 0u) {
                    head = static_cast<std::uint64_t>(current) | (chunk.front ? 2ul : 0ul);
                }
            }
            heads[row.row] = head;
        }

        const uint        status_slots  = blocks + options.restart_offset;
        const uint        restart_slots = blocks * kMaxChunks;
        std::vector<uint> block_offsets(blocks + 1u);
        std::iota(block_offsets.begin(), block_offsets.end(), 0u);
        std::vector<uint> shared_rows(blocks);
        for (uint i = 0u; i < blocks; ++i) {
            shared_rows[i] = rows[i].row;
        }

        std::vector<uint> completion(status_slots, 0u);
        if (options.set_restart_completion) {
            for (std::size_t i = 0u; i < std::min<std::size_t>(status_slots, options.restart_completion.size()); ++i) {
                completion[i] = options.restart_completion[i];
            }
        }
        std::vector<uint> handled(status_slots, 0u);
        if (options.set_handled) {
            for (std::size_t i = 0u; i < std::min<std::size_t>(status_slots, options.handled.size()); ++i) {
                handled[i] = options.handled[i];
            }
        }

        std::vector<uint>          restart_num_chunks(blocks, 0u);
        std::vector<uint>          restart_element_count(restart_slots, 0u);
        std::vector<uint>          restart_index_kind(restart_slots, 0u);
        std::vector<std::uint64_t> restart_indices(restart_slots, 0ul);
        std::vector<uint>          restart_value_kind(restart_slots, 0u);
        std::vector<std::uint64_t> restart_values(restart_slots, 0ul);
        std::vector<unsigned char> restart_multipliers(restart_slots * semiring.left_bytes, 0u);

        if (options.set_restart_data) {
            for (std::size_t i = 0u; i < std::min<std::size_t>(blocks, options.restart_num_chunks.size()); ++i) {
                restart_num_chunks[i] = options.restart_num_chunks[i];
            }
            for (std::size_t i = 0u; i < std::min<std::size_t>(restart_slots, options.restart_chunks.size()); ++i) {
                const RestartChunkSpec& spec = options.restart_chunks[i];
                restart_element_count[i]     = spec.element_count;
                restart_indices[i]           = spec.index_offset;
                restart_index_kind[i]        = spec.index_kind;
                restart_values[i]            = spec.value_offset;
                restart_value_kind[i]        = spec.value_kind;
                write_typed(restart_multipliers, i * semiring.left_bytes, spec.multiplier, semiring.left);
            }
        }

        const uint pointer_capacity = options.pointer_capacity >= 0 ? static_cast<uint>(options.pointer_capacity) : blocks;
        const uint pointer_slots    = std::max(blocks, pointer_capacity);
        const uint chunk_alloc      = options.exhaust_pool ? static_cast<uint>(pool_bytes) : source_end;

        MergeMaxChunksBuffers buffers;
        buffers.block_offsets               = make_initial_buffer<uint>(queue, block_offsets);
        buffers.shared_rows                 = make_initial_buffer<uint>(queue, shared_rows);
        buffers.output_row_list_heads       = make_initial_buffer<std::uint64_t>(queue, heads);
        buffers.output_row_count            = make_initial_buffer<uint>(queue, std::vector<uint>(row_slots, 0u));
        buffers.chunks                      = cl::Buffer(context,
                                                         CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                                         pool.size(),
                                                         pool.data());
        buffers.chunk_alloc                 = make_initial_buffer<uint>(queue, std::vector<uint>{chunk_alloc});
        buffers.chunks_pointers             = make_buffer<std::uint64_t>(queue, pointer_slots);
        buffers.chunk_pointer_alloc         = make_initial_buffer<uint>(queue, std::vector<uint>{options.initial_pointer_alloc});
        buffers.run_flag                    = make_initial_buffer<uint>(queue, std::vector<uint>{options.run_flag_initial});
        buffers.restart_completion          = make_initial_buffer<uint>(queue, completion);
        buffers.shared_rows_handled         = make_initial_buffer<uint>(queue, handled);
        buffers.direct_indices_base         = make_initial_buffer<uint>(queue, direct_indices, 1u);
        buffers.direct_values_base          = make_initial_buffer<unsigned char>(queue, direct_values, semiring.right_bytes);
        buffers.restart_chunk_indices       = make_initial_buffer<std::uint64_t>(queue, restart_indices);
        buffers.restart_chunk_indices_kind  = make_initial_buffer<uint>(queue, restart_index_kind);
        buffers.restart_chunk_values        = make_initial_buffer<std::uint64_t>(queue, restart_values);
        buffers.restart_chunk_values_kind   = make_initial_buffer<uint>(queue, restart_value_kind);
        buffers.restart_multiplier          = make_initial_buffer<unsigned char>(queue, restart_multipliers);
        buffers.restart_chunk_element_count = make_initial_buffer<uint>(queue, restart_element_count);
        buffers.restart_num_chunks          = make_initial_buffer<uint>(queue, restart_num_chunks);
        buffers.chunk_pointer_pos           = make_initial_buffer<uint>(queue, std::vector<uint>{options.pointer_pos_initial});
        buffers.block_count                 = blocks;
        buffers.row_slots                   = row_slots;
        buffers.chunk_size                  = static_cast<uint>(pool_bytes);
        buffers.chunk_pointer_capacity      = pointer_capacity;
        buffers.restart_offset              = options.restart_offset;
        buffers.direct_indices_count        = std::max<uint>(1u, static_cast<uint>(direct_indices.size()));
        buffers.direct_values_count         = std::max<uint>(1u, static_cast<uint>(direct_values.size() / semiring.right_bytes));

        RunResult result;
        result.status        = spla::cl_mxm::merge_max_chunks(queue, make_config(semiring), buffers);
        result.flag          = read_buffer<uint>(queue, buffers.run_flag, 1u)[0];
        result.chunk_alloc   = read_buffer<uint>(queue, buffers.chunk_alloc, 1u)[0];
        result.pointer_alloc = read_buffer<uint>(queue, buffers.chunk_pointer_alloc, 1u)[0];
        result.pointer_pos   = read_buffer<uint>(queue, buffers.chunk_pointer_pos, 1u)[0];
        result.handled       = read_buffer<uint>(queue, buffers.shared_rows_handled, status_slots);
        result.row_counts    = read_buffer<uint>(queue, buffers.output_row_count, row_slots);
        result.pointers      = read_buffer<std::uint64_t>(queue, buffers.chunks_pointers, pointer_slots);

        result.pool                  = read_buffer<unsigned char>(queue, buffers.chunks, pool_bytes);
        result.consumed_checks       = std::move(consumed_checks);
        result.restart_completion    = read_buffer<uint>(queue, buffers.restart_completion, status_slots);
        result.restart_num_chunks    = read_buffer<uint>(queue, buffers.restart_num_chunks, blocks);
        result.restart_element_count = read_buffer<uint>(queue, buffers.restart_chunk_element_count, restart_slots);
        result.restart_index_kind    = read_buffer<uint>(queue, buffers.restart_chunk_indices_kind, restart_slots);
        result.restart_index_offset  = read_buffer<std::uint64_t>(queue, buffers.restart_chunk_indices, restart_slots);
        result.restart_value_kind    = read_buffer<uint>(queue, buffers.restart_chunk_values_kind, restart_slots);
        result.restart_value_offset  = read_buffer<std::uint64_t>(queue, buffers.restart_chunk_values, restart_slots);
        result.restart_multiplier    = read_buffer<unsigned char>(queue, buffers.restart_multiplier,
                                                                  restart_slots * semiring.left_bytes);
        return result;
    }


    void expect_value(double actual, double expected, ValueKind kind) {
        switch (kind) {
            case ValueKind::Int:
                EXPECT_EQ(static_cast<std::int32_t>(actual), static_cast<std::int32_t>(expected));
                break;
            case ValueKind::UInt:
                EXPECT_EQ(static_cast<std::uint32_t>(actual), static_cast<std::uint32_t>(expected));
                break;
            case ValueKind::Float:
                EXPECT_FLOAT_EQ(static_cast<float>(actual), static_cast<float>(expected));
                break;
        }
    }

    void expect_chunk_output(const RunResult&    result,
                             const ExpectedRow&  expected,
                             const SemiringSpec& semiring) {
        std::vector<std::pair<uint, double>> entries;
        bool                                 found = false;
        for (uint p = 0u; p < result.pointer_alloc; ++p) {
            const uint offset = static_cast<uint>(result.pointers[p]);
            if (offset + kChunkHeaderBytes > result.pool.size() || read_u32(result.pool, offset) != expected.row) {
                continue;
            }
            found            = true;
            const uint count = read_u32(result.pool, offset + 4u);
            for (uint i = 0u; i < count; ++i) {
                const double value = read_typed(result.pool,
                                                offset + kChunkMemberOffset + i * semiring.value_bytes,
                                                semiring.value);
                const uint   index = read_u32(result.pool,
                                              offset + kChunkMemberOffset + count * semiring.value_bytes + i * kIndexBytes);
                entries.emplace_back(index, value);
            }
        }
        ASSERT_TRUE(found);
        std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        std::vector<uint>   indices;
        std::vector<double> values;
        for (const auto& entry : entries) {
            if (!indices.empty() && indices.back() == entry.first) {
                values.back() = combine_values(values.back(), entry.second, semiring.add);
            } else {
                indices.push_back(entry.first);
                values.push_back(entry.second);
            }
        }

        ASSERT_EQ(indices, expected.indices);
        ASSERT_EQ(values.size(), expected.values.size());
        for (std::size_t i = 0u; i < indices.size(); ++i) {
            expect_value(values[i], expected.values[i], semiring.value);
        }
    }

    void expect_output(const RunResult& result, const RunCase& test) {
        ASSERT_EQ(result.status, spla::Status::Ok);
        ASSERT_EQ(result.flag, 0u);
        ASSERT_EQ(result.pointer_alloc, test.rows.size());
        ASSERT_EQ(result.handled, std::vector<uint>(test.rows.size(), 1u));

        for (const auto& check : result.consumed_checks) {
            EXPECT_EQ(read_u32(result.pool, check.first), check.second);
        }

        for (const RowSpec& row : test.rows) {
            const ExpectedRow expected = expected_row(row, test.semiring);
            EXPECT_EQ(result.row_counts[row.row], expected.indices.size());
            expect_chunk_output(result, expected, test.semiring);
        }
    }

    ChunkSpec ordinary(bool front, uint first_count, uint sort_key, std::vector<uint> indices, std::vector<double> values) {
        ChunkSpec chunk;
        chunk.front       = front;
        chunk.first_count = first_count;
        chunk.sort_key    = sort_key;
        chunk.indices     = std::move(indices);
        chunk.values      = std::move(values);
        return chunk;
    }

    ChunkSpec direct(double multiplier, uint sort_key, std::vector<uint> indices, std::vector<double> values) {
        ChunkSpec chunk;
        chunk.kind        = ChunkKind::Direct;
        chunk.first_count = static_cast<uint>(indices.size());
        chunk.sort_key    = sort_key;
        chunk.multiplier  = multiplier;
        chunk.indices     = std::move(indices);
        chunk.values      = std::move(values);
        return chunk;
    }

    TEST(OpenClMxmMergeMaxChunksWrapper, DerivesConfiguration) {
        ASSERT_TRUE(ensure_opencl());
        MergeMaxChunksConfig config = make_config(make_semiring(SemiringKind::IntIntInt));
        MergeMaxChunksLimits limits{256u, 64u * 1024u, 32u, 32u};
        EXPECT_EQ(spla::cl_mxm::mmc_elements_per_thread(config), 4u);
        EXPECT_EQ(spla::cl_mxm::mmc_path_bits(config), 3u);
        EXPECT_EQ(spla::cl_mxm::mmc_path_encoding_bits(config), 32u);
        EXPECT_EQ(spla::cl_mxm::mmc_length_samples_per_thread(config), 3u);
        EXPECT_EQ(spla::cl_mxm::mmc_path_scan_size(config), 32u);
        EXPECT_EQ(spla::cl_mxm::mmc_wd_scan_sum_size(config), 8u);
        EXPECT_EQ(spla::cl_mxm::mmc_wd_scan_max_size(config), 32u);
        EXPECT_GT(spla::cl_mxm::merge_max_chunks_local_memory_bytes(config, limits), 0u);
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(config, limits), spla::Status::Ok);
    }

    TEST(OpenClMxmMergeMaxChunksWrapper, ValidatesConfiguration) {
        ASSERT_TRUE(ensure_opencl());
        MergeMaxChunksConfig config = make_config(make_semiring(SemiringKind::IntIntInt));
        MergeMaxChunksLimits limits{256u, 64u * 1024u, 32u, 32u};

        MergeMaxChunksConfig invalid_threads = config;
        invalid_threads.threads              = 3u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(invalid_threads, limits),
                  spla::Status::InvalidArgument);

        MergeMaxChunksConfig invalid_input      = config;
        invalid_input.input_elements_per_thread = 3u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(invalid_input, limits),
                  spla::Status::InvalidArgument);

        MergeMaxChunksConfig invalid_chunks = config;
        invalid_chunks.max_chunks           = 0u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(invalid_chunks, limits),
                  spla::Status::InvalidArgument);

        MergeMaxChunksConfig invalid_options = config;
        invalid_options.path_options         = 0u;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(invalid_options, limits),
                  spla::Status::InvalidArgument);

        MergeMaxChunksConfig invalid_op = config;
        invalid_op.add_op               = spla::MULT_FLOAT;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(invalid_op, limits),
                  spla::Status::InvalidArgument);

        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(config, MergeMaxChunksLimits{256u, 1u, 32u, 32u}),
                  spla::Status::InvalidArgument);
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_config(config, MergeMaxChunksLimits{}),
                  spla::Status::NoAcceleration);
    }

    TEST(OpenClMxmMergeMaxChunksWrapper, ValidatesBuffers) {
        ASSERT_TRUE(ensure_opencl());
        auto&                       queue  = spla::get_acc_cl()->get_queue_default();
        const MergeMaxChunksConfig  config = make_config(make_semiring(SemiringKind::IntIntInt));
        const MergeMaxChunksBuffers empty;
        EXPECT_EQ(spla::cl_mxm::validate_merge_max_chunks_buffers(config, empty), spla::Status::InvalidArgument);
        EXPECT_EQ(spla::cl_mxm::merge_max_chunks(queue, config, empty), spla::Status::InvalidArgument);
    }

    TEST(OpenClMxmMergeMaxChunksWrapper, DerivesPowerOfTwoPathScanSize) {
        ASSERT_TRUE(ensure_opencl());
        auto& queue = spla::get_acc_cl()->get_queue_default();

        const std::string      probe_source = std::string(source_mxm_merge_max_chunks) + kPathScanProbeSource;
        spla::CLProgramBuilder builder;
        ASSERT_NO_THROW(builder.set_name("mmc_derived_path_scan_probe")
                                .add_define("MMC_THREADS", static_cast<int>(kThreads))
                                .add_define("MMC_MAX_CHUNKS", static_cast<int>(kMaxChunks))
                                .add_define("MMC_PATH_OPTIONS", static_cast<int>(kPathOptions))
                                .add_define("MMC_PATH_BITS", static_cast<int>(3u))
                                .add_define("MMC_LENGTH_SAMPLES_PER_THREAD", static_cast<int>(3u))
                                .add_define("LM_NUM_MEM_BANKS",
                                            static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()))
                                .set_source(probe_source.c_str())
                                .acquire());

        cl::Buffer out    = make_buffer<uint>(queue, 1u);
        auto       kernel = builder.make_kernel("spla_mmc_path_scan_probe");
        kernel.setArg(0, out);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1u), cl::NDRange(1u));
        EXPECT_EQ(read_buffer<uint>(queue, out, 1u)[0], 32u);
    }

    TEST(OpenClMxmMergeMaxChunksWrapper, UsesSortedSourceForSampling) {
        ASSERT_TRUE(ensure_opencl());
        auto& queue = spla::get_acc_cl()->get_queue_default();

        const std::string      probe_source = std::string(source_mxm_merge_max_chunks) + kSampleProbeSource;
        spla::CLProgramBuilder builder;
        ASSERT_NO_THROW(builder.set_name("mmc_sample_probe")
                                .add_define("MMC_THREADS", static_cast<int>(kThreads))
                                .add_define("MMC_MAX_CHUNKS", static_cast<int>(kMaxChunks))
                                .add_define("MMC_PATH_OPTIONS", static_cast<int>(kPathOptions))
                                .add_define("MMC_PATH_BITS", static_cast<int>(3u))
                                .add_define("MMC_LENGTH_SAMPLES_PER_THREAD", static_cast<int>(3u))
                                .add_define("LM_NUM_MEM_BANKS",
                                            static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()))
                                .set_source(probe_source.c_str())
                                .acquire());

        std::vector<uint> indices(36u);
        std::iota(indices.begin(), indices.end(), 0u);
        const std::vector<uint>    indexing       = {3u, 2u, 1u, 0u};
        const std::vector<uint>    counts         = {9u, 9u, 9u, 9u};
        const std::vector<uint>    sample_offsets = {0u, 3u, 6u, 8u};
        std::vector<std::uint64_t> index_offsets;
        for (uint chunk = 0u; chunk < kMaxChunks; ++chunk) {
            index_offsets.push_back(static_cast<std::uint64_t>(chunk * counts[chunk] * kIndexBytes));
        }

        cl::Buffer direct  = make_initial_buffer<uint>(queue, indices);
        cl::Buffer order   = make_initial_buffer<uint>(queue, indexing);
        cl::Buffer sizes   = make_initial_buffer<uint>(queue, counts);
        cl::Buffer offsets = make_initial_buffer<std::uint64_t>(queue, index_offsets);
        cl::Buffer out     = make_buffer<uint>(queue, kMaxChunks * kPathOptions);

        auto kernel = builder.make_kernel("spla_mmc_sample_probe");
        kernel.setArg(0, direct);
        kernel.setArg(1, order);
        kernel.setArg(2, sizes);
        kernel.setArg(3, offsets);
        kernel.setArg(4, out);
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(kThreads), cl::NDRange(kThreads));

        std::vector<uint> expected;
        for (uint wip = 0u; wip < kMaxChunks; ++wip) {
            const uint base = indexing[wip] * counts[0u];
            for (uint sample = 0u; sample < kPathOptions; ++sample) {
                expected.push_back(base + sample_offsets[sample]);
            }
        }
        EXPECT_EQ(read_buffer<uint>(queue, out, expected.size()), expected);
    }

    TEST(OpenClMxmMergeMaxChunks, OneChunkWithDuplicateColumns) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 7u;
        row.chunks.push_back(ordinary(true, 4u, 5u, {9u, 3u, 9u, 4u}, {1, 2, 3, 4}));
        test.rows.push_back(row);
        expect_output(run_case(test, 1u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, TwoChunksWithSwappedSortKeys) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 3u;
        row.chunks.push_back(ordinary(true, 2u, 12u, {8u, 1u, 2u}, {10, 20, 30}));
        row.chunks.push_back(ordinary(false, 1u, 1u, {1u, 5u, 6u}, {1, 2, 3}));
        test.rows.push_back(row);
        expect_output(run_case(test, 2u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, ThreeChunksWithMixedMarkers) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 11u;
        row.chunks.push_back(ordinary(true, 2u, 2u, {4u, 1u, 3u}, {1, 2, 3}));
        row.chunks.push_back(ordinary(false, 1u, 7u, {2u, 1u, 9u}, {4, 5, 6}));
        row.chunks.push_back(ordinary(true, 2u, 3u, {7u, 0u}, {7, 8}));
        test.rows.push_back(row);
        expect_output(run_case(test, 3u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, DirectChunkUsesMultiplier) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 5u;
        row.chunks.push_back(direct(3, 1u, {6u, 2u}, {2, 4}));
        row.chunks.push_back(ordinary(true, 1u, 9u, {2u, 8u}, {5, 6}));
        test.rows.push_back(row);
        expect_output(run_case(test, 4u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, ManyChunksWithReversedSortKeys) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row                        = 71u;
        const std::vector<uint> counts = {10u, 10u, 10u, 4u};
        uint                    base   = 0u;
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            std::vector<uint>   indices;
            std::vector<double> values;
            for (uint i = 0u; i < counts[chunk]; ++i) {
                indices.push_back(base + i);
                values.push_back(static_cast<double>(base + i + 1u));
            }
            base += counts[chunk];
            row.chunks.push_back(ordinary(true, counts[chunk], 4u - chunk, indices, values));
        }
        test.rows.push_back(row);

        RunOptions options;
        options.pointer_capacity   = 16;
        const RunResult   result   = run_case(test, 22u, options);
        const ExpectedRow expected = expected_row(row, test.semiring);
        ASSERT_EQ(result.status, spla::Status::Ok);
        ASSERT_EQ(result.flag, 0u);
        ASSERT_EQ(result.handled, std::vector<uint>(1u, 1u));
        EXPECT_GT(result.pointer_alloc, 1u);
        EXPECT_EQ(result.row_counts[row.row], expected.indices.size());
        expect_chunk_output(result, expected, test.semiring);
    }

    TEST(OpenClMxmMergeMaxChunks, ZeroCountAndTileBoundaryPadding) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 13u;
        row.chunks.push_back(ordinary(true, 0u, 4u, {}, {}));
        std::vector<uint>   indices(17u);
        std::vector<double> values(17u);
        for (uint i = 0u; i < 17u; ++i) {
            indices[i] = (i * 7u) % 23u;
            values[i]  = static_cast<double>(i + 1u);
        }
        row.chunks.push_back(ordinary(true, 17u, 1u, indices, values));
        test.rows.push_back(row);
        expect_output(run_case(test, 5u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, IntIntFloatSemiring) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntFloat);
        RowSpec row;
        row.row = 19u;
        row.chunks.push_back(direct(3, 1u, {6u, 2u}, {2, 4}));
        row.chunks.push_back(ordinary(true, 1u, 9u, {2u, 8u}, {5, 6}));
        test.rows.push_back(row);
        expect_output(run_case(test, 6u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, FloatFloatFloatSemiring) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::FloatFloatFloat);
        RowSpec row;
        row.row = 23u;
        row.chunks.push_back(direct(2.0, 1u, {6u, 2u}, {1.5, 2.5}));
        row.chunks.push_back(ordinary(true, 2u, 9u, {2u, 8u, 4u}, {3.5, 4.5, 5.5}));
        test.rows.push_back(row);
        expect_output(run_case(test, 7u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, UIntUIntUIntSemiring) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::UIntUIntUInt);
        RowSpec row;
        row.row = 29u;
        row.chunks.push_back(direct(4, 2u, {3u, 1u}, {2, 5}));
        row.chunks.push_back(ordinary(true, 1u, 7u, {1u, 9u}, {8, 9}));
        test.rows.push_back(row);
        expect_output(run_case(test, 8u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, CustomAdditiveCombine) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::ScaleAddInt);
        RowSpec row;
        row.row = 17u;
        row.chunks.push_back(ordinary(true, 3u, 2u, {4u, 4u, 1u}, {-3, 8, 2}));
        row.chunks.push_back(ordinary(false, 1u, 6u, {1u, 9u, 4u}, {5, -1, -9}));
        test.rows.push_back(row);
        expect_output(run_case(test, 9u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, LeavesPresetRunFlagUntouched) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 29u;
        row.chunks.push_back(ordinary(true, 2u, 5u, {1u, 2u}, {3, 4}));
        test.rows.push_back(row);

        RunOptions options;
        options.run_flag_initial = kFailPool | kFailPointers;
        const RunResult result   = run_case(test, 29u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPool | kFailPointers);
        EXPECT_EQ(result.handled, std::vector<uint>(1u, 0u));
        EXPECT_EQ(result.pointer_alloc, 0u);
        EXPECT_EQ(result.row_counts[row.row], 0u);
    }

    TEST(OpenClMxmMergeMaxChunks, ForcesChunkPoolFailure) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 31u;
        row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
        test.rows.push_back(row);

        RunOptions options;
        options.exhaust_pool        = true;
        options.pointer_pos_initial = 7u;
        const RunResult result      = run_case(test, 10u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPool);
        EXPECT_EQ(result.pointer_alloc, 0u);
        EXPECT_EQ(result.pointer_pos, 7u);
        EXPECT_EQ(result.handled, std::vector<uint>(1u, 0u));
        EXPECT_EQ(result.row_counts[row.row], 0u);
        EXPECT_EQ(result.restart_completion[0], kRestartWrongCase);
        EXPECT_EQ(result.restart_num_chunks[0], 1u);
        EXPECT_EQ(result.restart_element_count[0], 2u);
        EXPECT_EQ(result.restart_index_kind[0], 1u);
        EXPECT_EQ(result.restart_value_kind[0], 0u);
        EXPECT_EQ(read_typed(result.restart_multiplier, 0u, test.semiring.left), 3.0);
    }

    TEST(OpenClMxmMergeMaxChunks, ForcesChunkPointerFailure) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 37u;
        row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
        test.rows.push_back(row);

        RunOptions options;
        options.pointer_capacity      = 1;
        options.initial_pointer_alloc = 1u;
        const RunResult result        = run_case(test, 11u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPointers);
        EXPECT_EQ(result.pointer_alloc, 2u);
        EXPECT_EQ(result.pointer_pos, 1u);
        EXPECT_EQ(result.handled, std::vector<uint>(1u, 0u));
        EXPECT_EQ(result.row_counts[row.row], 0u);
        EXPECT_EQ(result.restart_completion[0], kRestartWrongCase);
        EXPECT_EQ(result.restart_num_chunks[0], 1u);
    }

    TEST(OpenClMxmMergeMaxChunks, ReportsBothFailureBits) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        for (uint i = 0u; i < 3u; ++i) {
            RowSpec row;
            row.row = 41u + i;
            row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
            test.rows.push_back(row);
        }

        RunOptions options;
        options.pool_output_chunks = 2;
        options.pointer_capacity   = 1;
        const RunResult result     = run_case(test, 12u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPool | kFailPointers);
        EXPECT_EQ(result.pointer_alloc, 2u);
        EXPECT_EQ(result.pointer_pos, 1u);
        EXPECT_EQ(std::accumulate(result.handled.begin(), result.handled.end(), 0u), 1u);

        uint written = 0u;
        for (uint p = 0u; p < result.pointer_alloc; ++p) {
            written += result.pointers[p] != 0ul ? 1u : 0u;
        }
        EXPECT_EQ(written, 1u);
    }

    TEST(OpenClMxmMergeMaxChunks, TracksChunkPointerPositionOnlyAtCapacity) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 47u;
        row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
        test.rows.push_back(row);

        RunOptions options;
        options.pointer_capacity      = 1;
        options.initial_pointer_alloc = 2u;
        options.pointer_pos_initial   = 7u;
        const RunResult result        = run_case(test, 13u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, kFailPointers);
        EXPECT_EQ(result.pointer_alloc, 3u);
        EXPECT_EQ(result.pointer_pos, 7u);
    }

    TEST(OpenClMxmMergeMaxChunks, RestartStatesRoundTrip) {
        ASSERT_TRUE(ensure_opencl());
        const std::vector<uint> states{kRestartOff, kRestartWrongCase, kRestartFirst, kRestartFinish, kRestartUnknown};

        for (uint state : states) {
            RunCase test;
            test.semiring = make_semiring(SemiringKind::IntIntInt);
            RowSpec row;
            row.row = 53u + state;
            row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
            test.rows.push_back(row);

            RunOptions options;
            if (state != kRestartOff) {
                options.set_restart_completion = true;
                options.restart_completion     = std::vector<uint>{state};
            }
            if (state >= kRestartFirst) {
                RestartChunkSpec spec;
                spec.index_kind            = 1u;
                spec.value_kind            = 0u;
                spec.multiplier            = 3.0;
                spec.element_count         = 2u;
                options.set_restart_data   = true;
                options.restart_num_chunks = std::vector<uint>{1u};
                options.restart_chunks     = std::vector<RestartChunkSpec>(kMaxChunks);
                options.restart_chunks[0]  = spec;
            }

            const RunResult result = run_case(test, 14u + state, options);
            ASSERT_EQ(result.status, spla::Status::Ok) << state;
            ASSERT_EQ(result.flag, 0u) << state;
            ASSERT_EQ(result.handled, std::vector<uint>(1u, 1u)) << state;
            EXPECT_EQ(result.row_counts[row.row], 2u) << state;
            EXPECT_EQ(result.pointer_alloc, 1u) << state;

            ExpectedRow expected;
            expected.row     = row.row;
            expected.indices = std::vector<uint>{2u, 6u};
            expected.values  = std::vector<double>{12.0, 6.0};
            expect_chunk_output(result, expected, test.semiring);

            EXPECT_EQ(result.restart_completion[0], state) << state;
        }
    }

    TEST(OpenClMxmMergeMaxChunks, RestartOffsetSkipsHandledBlocks) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        for (uint i = 0u; i < 2u; ++i) {
            RowSpec row;
            row.row = 61u + i;
            row.chunks.push_back(direct(3, 1u, {2u, 6u}, {4, 2}));
            test.rows.push_back(row);
        }

        RestartChunkSpec spec;
        spec.index_offset  = 8ul;
        spec.index_kind    = 1u;
        spec.value_offset  = 8ul;
        spec.value_kind    = 0u;
        spec.multiplier    = 3.0;
        spec.element_count = 2u;

        RunOptions options;
        options.restart_offset             = 1u;
        options.set_restart_completion     = true;
        options.restart_completion         = std::vector<uint>{0u, kRestartWrongCase, kRestartFinish};
        options.set_handled                = true;
        options.handled                    = std::vector<uint>{0u, 1u, 0u};
        options.set_restart_data           = true;
        options.restart_num_chunks         = std::vector<uint>{0u, 1u};
        options.restart_chunks             = std::vector<RestartChunkSpec>(2u * kMaxChunks);
        options.restart_chunks[kMaxChunks] = spec;

        const RunResult result = run_case(test, 20u, options);

        EXPECT_EQ(result.status, spla::Status::Ok);
        EXPECT_EQ(result.flag, 0u);
        EXPECT_EQ(result.pointer_alloc, 1u);
        EXPECT_EQ(result.handled, std::vector<uint>({0u, 1u, 1u}));
        EXPECT_EQ(result.row_counts[61u], 0u);
        EXPECT_EQ(result.row_counts[62u], 2u);
        EXPECT_EQ(result.restart_completion[1], kRestartWrongCase);
        EXPECT_EQ(result.restart_completion[2], kRestartFinish);

        ExpectedRow expected;
        expected.row     = 62u;
        expected.indices = std::vector<uint>{2u, 6u};
        expected.values  = std::vector<double>{12.0, 6.0};
        expect_chunk_output(result, expected, test.semiring);
    }

    TEST(OpenClMxmMergeMaxChunks, KeepsAdditiveIdentityValues) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 67u;
        row.chunks.push_back(direct(0, 1u, {4u, 4u}, {2, 3}));
        row.chunks.push_back(ordinary(true, 2u, 9u, {1u, 2u}, {0, 0}));
        test.rows.push_back(row);
        expect_output(run_case(test, 21u), test);
    }

    TEST(OpenClMxmMergeMaxChunks, MergesChunksAcrossMultipleSegments) {
        ASSERT_TRUE(ensure_opencl());
        auto*            acc   = spla::get_acc_cl();
        cl::CommandQueue queue = acc->get_queue_default();

        const uint                 seg_bytes = 512u;
        std::vector<unsigned char> host_seg0(seg_bytes, 0);
        std::vector<unsigned char> host_seg1(seg_bytes, 0);
        std::vector<unsigned char> host_seg2(seg_bytes, 0);

        const uint off0 = 16u;
        const uint off1 = 16u;
        const uint row  = 2u;

        // seg0: ordinary chunk (front=true, count=2, cols={1, 3}, vals={10, 20})
        write_u32(host_seg0, off0, row);
        write_u32(host_seg0, off0 + 4u, 2u);
        write_u32(host_seg0, off0 + 8u, 0u);
        write_u32(host_seg0, off0 + 12u, 2u);
        write_u32(host_seg0, off0 + 16u, 1u);
        write_typed(host_seg0, off0 + kChunkMemberOffset, 10.0, ValueKind::Int);
        write_typed(host_seg0, off0 + kChunkMemberOffset + 4u, 20.0, ValueKind::Int);
        write_u32(host_seg0, off0 + kChunkMemberOffset + 8u, 1u);
        write_u32(host_seg0, off0 + kChunkMemberOffset + 12u, 3u);

        // seg1: ordinary chunk (front=false, count=2, cols={3, 5}, vals={30, 40})
        write_u32(host_seg1, off1, row);
        write_u32(host_seg1, off1 + 4u, 2u);
        write_u32(host_seg1, off1 + 8u, 2u);
        write_u32(host_seg1, off1 + 12u, 0u);
        write_u32(host_seg1, off1 + 16u, 2u);
        write_typed(host_seg1, off1 + kChunkMemberOffset, 30.0, ValueKind::Int);
        write_typed(host_seg1, off1 + kChunkMemberOffset + 4u, 40.0, ValueKind::Int);
        write_u32(host_seg1, off1 + kChunkMemberOffset + 8u, 3u);
        write_u32(host_seg1, off1 + kChunkMemberOffset + 12u, 5u);

        const std::uint64_t ptr_to_seg0 = (0ull << 32) | static_cast<std::uint64_t>(off0) | 2ull;
        write_u64(host_seg1, off1 - 8u, ptr_to_seg0);
        const std::uint64_t head_to_seg1 = (1ull << 32) | static_cast<std::uint64_t>(off1);

        auto seg0 = make_initial_buffer(queue, host_seg0);
        auto seg1 = make_initial_buffer(queue, host_seg1);
        auto seg2 = make_initial_buffer(queue, host_seg2);

        auto block_offsets         = make_initial_buffer(queue, std::vector<uint>{0u, 1u});
        auto shared_rows           = make_initial_buffer(queue, std::vector<uint>{row});
        auto output_row_list_heads = make_initial_buffer(queue, std::vector<std::uint64_t>{0ul, 0ul, head_to_seg1});
        auto output_row_count      = make_initial_buffer(queue, std::vector<uint>(3u, 0u));
        auto chunk_alloc           = make_initial_buffer(queue, std::vector<uint>{0u});
        auto chunks_pointers       = make_initial_buffer(queue, std::vector<std::uint64_t>(2u, 0ul));
        auto chunk_pointer_alloc   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto run_flag              = make_initial_buffer(queue, std::vector<uint>{0u});
        auto restart_completion    = make_initial_buffer(queue, std::vector<uint>{0u});
        auto shared_rows_handled   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto direct_indices_base   = make_initial_buffer(queue, std::vector<uint>{0u});
        auto direct_values_base    = make_initial_buffer(queue, std::vector<int>{0});
        auto restart_indices       = make_initial_buffer(queue, std::vector<std::uint64_t>(kMaxChunks, 0ul));
        auto restart_indices_kind  = make_initial_buffer(queue, std::vector<uint>(kMaxChunks, 0u));
        auto restart_values        = make_initial_buffer(queue, std::vector<std::uint64_t>(kMaxChunks, 0ul));
        auto restart_values_kind   = make_initial_buffer(queue, std::vector<uint>(kMaxChunks, 0u));
        auto restart_multiplier    = make_initial_buffer(queue, std::vector<int>(kMaxChunks, 0));
        auto restart_counts        = make_initial_buffer(queue, std::vector<uint>(kMaxChunks, 0u));
        auto restart_num_chunks    = make_initial_buffer(queue, std::vector<uint>{0u});
        auto chunk_pointer_pos     = make_initial_buffer(queue, std::vector<uint>{0u});

        spla::cl_mxm::MergeMaxChunksConfig config;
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

        spla::cl_mxm::MergeMaxChunksBuffers buffers;
        buffers.block_offsets               = block_offsets;
        buffers.shared_rows                 = shared_rows;
        buffers.output_row_list_heads       = output_row_list_heads;
        buffers.output_row_count            = output_row_count;
        buffers.chunks                      = seg2;
        buffers.chunk_segments              = std::vector<cl::Buffer>{seg0, seg1, seg2};
        buffers.chunk_alloc                 = chunk_alloc;
        buffers.chunks_pointers             = chunks_pointers;
        buffers.chunk_pointer_alloc         = chunk_pointer_alloc;
        buffers.run_flag                    = run_flag;
        buffers.restart_completion          = restart_completion;
        buffers.shared_rows_handled         = shared_rows_handled;
        buffers.direct_indices_base         = direct_indices_base;
        buffers.direct_values_base          = direct_values_base;
        buffers.restart_chunk_indices       = restart_indices;
        buffers.restart_chunk_indices_kind  = restart_indices_kind;
        buffers.restart_chunk_values        = restart_values;
        buffers.restart_chunk_values_kind   = restart_values_kind;
        buffers.restart_multiplier          = restart_multiplier;
        buffers.restart_chunk_element_count = restart_counts;
        buffers.restart_num_chunks          = restart_num_chunks;
        buffers.chunk_pointer_pos           = chunk_pointer_pos;
        buffers.block_count                 = 1u;
        buffers.row_slots                   = 3u;
        buffers.chunk_size                  = seg_bytes;
        buffers.chunk_pointer_capacity      = 2u;
        buffers.restart_offset              = 0u;
        buffers.direct_indices_count        = 1u;
        buffers.direct_values_count         = 1u;
        buffers.segment                     = 2u;

        ASSERT_EQ(spla::cl_mxm::merge_max_chunks(queue, config, buffers), spla::Status::Ok);
        queue.finish();

        const auto flags     = read_buffer<uint>(queue, run_flag, 1u);
        const auto counts    = read_buffer<uint>(queue, output_row_count, 3u);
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
            vals.push_back(read_typed(out_seg2, out_off + kChunkMemberOffset + i * 4u, ValueKind::Int));
            cols.push_back(read_u32(out_seg2, out_off + kChunkMemberOffset + 12u + i * 4u));
        }
        EXPECT_EQ(cols, (std::vector<uint>{1u, 3u, 5u}));
        EXPECT_EQ(vals, (std::vector<double>{10.0, 50.0, 40.0}));
    }

    TEST(OpenClMxmMergeMaxChunks, LargeOverlappingChunksPropagateSampleCounts) {
        ASSERT_TRUE(ensure_opencl());
        RunCase test;
        test.semiring = make_semiring(SemiringKind::IntIntInt);
        RowSpec row;
        row.row = 9u;

        constexpr uint kCount = 32u;
        for (uint chunk = 0u; chunk < kMaxChunks; ++chunk) {
            std::vector<uint>   indices(kCount);
            std::vector<double> values(kCount);
            for (uint i = 0u; i < kCount; ++i) {
                indices[i] = i;
                values[i]  = static_cast<double>(chunk + 1u);
            }
            row.chunks.push_back(ordinary(true, kCount, chunk + 1u, indices, values));
        }
        test.rows.push_back(row);

        RunOptions options;
        options.pointer_capacity   = 16;
        const RunResult   result   = run_case(test, kCount, options);
        const ExpectedRow expected = expected_row(row, test.semiring);
        ASSERT_EQ(result.status, spla::Status::Ok);
        ASSERT_EQ(result.flag, 0u);
        ASSERT_EQ(result.handled, std::vector<uint>(1u, 1u));
        EXPECT_GT(result.pointer_alloc, 1u);
        EXPECT_EQ(result.row_counts[row.row], expected.indices.size());
        expect_chunk_output(result, expected, test.semiring);
    }

}// namespace


SPLA_GTEST_MAIN_WITH_FINALIZE
