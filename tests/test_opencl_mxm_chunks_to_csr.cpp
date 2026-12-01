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

#include <core/ttype.hpp>
#include <opencl/cl_mxm_chunks_to_csr.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using uint = spla::uint;

namespace {

    constexpr std::size_t kPoolBytes     = 1024u;
    constexpr std::size_t kOutputSlots   = 64u;
    constexpr uint        kConsumedFlag  = 0x80000000u;
    constexpr uint        kStartingFlag  = 0x40000000u;
    constexpr uint        kOffsetMask    = 0x3FFFFFFFu;
    constexpr uint        kDirectLast    = 0xFFFFFFFFu;
    constexpr uint64_t    kIndexSentinel = 0xFEEEFEEEu;

    struct OversizedType {
        unsigned char bytes[16];
    };

    enum class ValueKind {
        Int,
        UInt,
        Float
    };

    enum class IndexKind {
        I32,
        I64
    };

    struct ChunkSpec {
        uint                  firstrow       = 0u;
        uint                  num            = 0u;
        uint                  first_count    = 0u;
        uint                  last_count     = 0u;
        uint                  sort_key       = 0u;
        bool                  has_starting   = false;
        uint                  starting       = 0u;
        bool                  first_consumed = false;
        bool                  last_consumed  = false;
        bool                  direct         = false;
        uint                  direct_idx_off = 0u;
        uint                  direct_val_off = 0u;
        std::vector<uint64_t> indices;
        std::vector<double>   values;
    };

    struct CaseSpec {
        std::vector<ChunkSpec> chunks;
        std::vector<uint>      result_offsets;
        uint                   pointer_alloc     = 0u;
        uint                   global_items      = 4u;
        uint                   local_size        = 4u;
        ValueKind              value_kind        = ValueKind::Int;
        ValueKind              direct_value_kind = ValueKind::Int;
        IndexKind              index_kind        = IndexKind::I32;
    };

    struct PreparedCase {
        std::vector<unsigned char> pool;
        std::vector<uint64_t>      pointers;
        std::vector<unsigned char> direct_indices;
        std::vector<unsigned char> direct_values;
        std::vector<double>        expected_values;
        std::vector<uint64_t>      expected_indices;
    };

    struct CaseResult {
        std::vector<double>   values;
        std::vector<uint64_t> indices;
        std::vector<double>   expected_values;
        std::vector<uint64_t> expected_indices;
    };

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    std::size_t align16(std::size_t value) {
        return (value + 15u) & ~std::size_t(15u);
    }

    uint value_bytes(ValueKind kind) {
        (void) kind;
        return 4u;
    }

    uint index_bytes(IndexKind kind) {
        return kind == IndexKind::I64 ? 8u : 4u;
    }

    spla::ref_ptr<spla::Type> spla_type_for(ValueKind kind) {
        switch (kind) {
            case ValueKind::Int:
                return spla::INT;
            case ValueKind::UInt:
                return spla::UINT;
            case ValueKind::Float:
                return spla::FLOAT;
        }
        return spla::INT;
    }

    double value_sentinel(ValueKind kind) {
        switch (kind) {
            case ValueKind::Int:
                return -777.0;
            case ValueKind::UInt:
                return 4000000000.0;
            case ValueKind::Float:
                return -777.0;
        }
        return -777.0;
    }

    template<typename T>
    void write_bytes(std::vector<unsigned char>& bytes, std::size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }

    void write_value(std::vector<unsigned char>& bytes, std::size_t offset, ValueKind kind, double value) {
        switch (kind) {
            case ValueKind::Int:
                write_bytes<std::int32_t>(bytes, offset, static_cast<std::int32_t>(value));
                break;
            case ValueKind::UInt:
                write_bytes<std::uint32_t>(bytes, offset, static_cast<std::uint32_t>(value));
                break;
            case ValueKind::Float:
                write_bytes<float>(bytes, offset, static_cast<float>(value));
                break;
        }
    }

    void write_index(std::vector<unsigned char>& bytes, std::size_t offset, IndexKind kind, uint64_t value) {
        if (kind == IndexKind::I64) {
            write_bytes<std::uint64_t>(bytes, offset, value);
        } else {
            write_bytes<std::uint32_t>(bytes, offset, static_cast<std::uint32_t>(value));
        }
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

    cl::Buffer make_byte_buffer(cl::CommandQueue& queue, const std::vector<unsigned char>& bytes) {
        std::vector<unsigned char> data = bytes;
        if (data.empty()) {
            data.push_back(0u);
        }
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          data.size(),
                          data.data());
    }

    template<typename T>
    std::vector<T> read_buffer(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
        std::vector<T> result(count, T{});
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0u, count * sizeof(T), result.data());
        return result;
    }

    std::vector<uint64_t> read_indices(cl::CommandQueue& queue, cl::Buffer& buffer, IndexKind kind) {
        if (kind == IndexKind::I64) {
            return read_buffer<std::uint64_t>(queue, buffer, kOutputSlots);
        }
        const auto narrow = read_buffer<std::uint32_t>(queue, buffer, kOutputSlots);
        return std::vector<uint64_t>(narrow.begin(), narrow.end());
    }

    std::size_t chunk_bytes(const ChunkSpec& chunk, const CaseSpec& spec) {
        if (chunk.direct) {
            return align16(64u);
        }
        return align16(32u + std::size_t(chunk.num) *
                                     (value_bytes(spec.value_kind) + index_bytes(spec.index_kind)));
    }

    void write_chunk(std::vector<unsigned char>& pool,
                     std::size_t                 offset,
                     const ChunkSpec&            chunk,
                     const CaseSpec&             spec) {
        uint first_count = chunk.first_count;
        if (chunk.has_starting) {
            first_count = (chunk.starting & kOffsetMask) | kStartingFlag;
        }
        if (chunk.first_consumed) {
            first_count |= kConsumedFlag;
        }
        uint last_count = chunk.last_count;
        if (chunk.last_consumed) {
            last_count |= kConsumedFlag;
        }
        if (chunk.direct) {
            last_count = kDirectLast;
        }

        write_index(pool, offset, spec.index_kind, chunk.firstrow);
        write_bytes<std::uint32_t>(pool, offset + index_bytes(spec.index_kind), chunk.num);
        write_bytes<std::uint32_t>(pool,
                                   offset + index_bytes(spec.index_kind) + 4u,
                                   last_count);
        write_bytes<std::uint32_t>(pool,
                                   offset + index_bytes(spec.index_kind) + 8u,
                                   first_count);
        write_bytes<std::uint32_t>(pool,
                                   offset + index_bytes(spec.index_kind) + 12u,
                                   chunk.sort_key);

        if (chunk.direct) {
            write_bytes<std::uint64_t>(pool, offset + 32u, static_cast<std::uint64_t>(chunk.direct_idx_off));
            write_bytes<std::uint64_t>(pool, offset + 40u, static_cast<std::uint64_t>(chunk.direct_val_off));
            write_value(pool, offset + 48u, spec.direct_value_kind, 1.0);
            return;
        }

        const std::size_t value_offset = offset + 24u;
        const std::size_t index_offset = value_offset + std::size_t(chunk.num) * value_bytes(spec.value_kind);
        for (uint i = 0u; i < chunk.num; ++i) {
            write_value(pool, value_offset + std::size_t(i) * value_bytes(spec.value_kind),
                        spec.value_kind, chunk.values[i]);
            write_index(pool, index_offset + std::size_t(i) * index_bytes(spec.index_kind),
                        spec.index_kind, chunk.indices[i]);
        }
    }

    PreparedCase prepare(const CaseSpec& spec) {
        PreparedCase prepared;
        prepared.pool.assign(kPoolBytes, 0u);
        prepared.expected_values.assign(kOutputSlots, value_sentinel(spec.value_kind));
        prepared.expected_indices.assign(kOutputSlots, kIndexSentinel);

        std::size_t cursor = 16u;
        for (const ChunkSpec& source : spec.chunks) {
            ChunkSpec chunk = source;
            if (chunk.direct) {
                chunk.direct_idx_off = static_cast<uint>(prepared.direct_indices.size());
                chunk.direct_val_off = static_cast<uint>(prepared.direct_values.size());
                for (const uint64_t index : chunk.indices) {
                    const std::size_t position = prepared.direct_indices.size();
                    prepared.direct_indices.resize(position + index_bytes(spec.index_kind));
                    write_index(prepared.direct_indices, position, spec.index_kind, index);
                }
                for (const double value : chunk.values) {
                    const std::size_t position = prepared.direct_values.size();
                    prepared.direct_values.resize(position + value_bytes(spec.direct_value_kind));
                    write_value(prepared.direct_values, position, spec.direct_value_kind, value);
                }
            }

            const std::size_t offset = cursor;
            cursor += chunk_bytes(chunk, spec);
            prepared.pointers.push_back(static_cast<std::uint64_t>(offset));
            write_chunk(prepared.pool, offset, chunk, spec);

            uint       chunksize = chunk.num;
            uint       skip      = 0u;
            uint64_t   firstrow  = chunk.firstrow;
            const uint starting  = chunk.has_starting ? (chunk.starting & kOffsetMask) : 0u;
            if (starting == 0u) {
                if (chunk.first_consumed) {
                    skip = chunk.first_count & ~(kConsumedFlag | kStartingFlag);
                    chunksize -= skip;
                    ++firstrow;
                }
                if (chunk.last_consumed && !chunk.direct) {
                    chunksize -= chunk.last_count & ~kConsumedFlag;
                }
            }
            const uint writeoffset = starting + spec.result_offsets[static_cast<std::size_t>(firstrow)];
            for (uint i = 0u; i < chunksize; ++i) {
                prepared.expected_values[writeoffset + i]  = chunk.values[skip + i];
                prepared.expected_indices[writeoffset + i] = chunk.indices[skip + i];
            }
        }
        return prepared;
    }

    spla::cl_mxm::ChunksToCsrConfig make_config(const CaseSpec& spec) {
        spla::cl_mxm::ChunksToCsrConfig config;
        config.threads           = spec.local_size;
        config.index_bits        = spec.index_kind == IndexKind::I64 ? 64u : 32u;
        config.value_type        = spla_type_for(spec.value_kind);
        config.direct_value_type = spla_type_for(spec.direct_value_kind);
        return config;
    }

    spla::cl_mxm::ChunksToCsrLimits make_limits(const CaseSpec& spec) {
        return spla::cl_mxm::ChunksToCsrLimits{spec.global_items / spec.local_size, spec.local_size};
    }

    template<typename V, typename I>
    spla::cl_mxm::ChunksToCsrBuffers make_buffers(cl::CommandQueue&     queue,
                                                  const CaseSpec&       spec,
                                                  const PreparedCase&   prepared,
                                                  const std::vector<V>& values,
                                                  const std::vector<I>& initial_indices) {
        spla::cl_mxm::ChunksToCsrBuffers buffers;
        buffers.chunks              = make_initial_buffer<unsigned char>(queue, prepared.pool);
        buffers.direct_indices_base = make_byte_buffer(queue, prepared.direct_indices);
        buffers.direct_values_base  = make_byte_buffer(queue, prepared.direct_values);
        buffers.chunks_pointers     = make_initial_buffer<std::uint64_t>(
                queue, prepared.pointers, std::max<std::size_t>(prepared.pointers.size(), 1u));
        buffers.chunk_pointer_alloc = make_initial_buffer<uint>(queue, std::vector<uint>{spec.pointer_alloc});
        buffers.value_out           = make_initial_buffer<V>(queue, values);
        buffers.index_out           = make_initial_buffer<I>(queue, initial_indices);
        buffers.result_offsets      = make_initial_buffer<uint>(queue, spec.result_offsets);

        buffers.chunk_size             = static_cast<uint>(prepared.pool.size());
        buffers.chunk_pointer_capacity = static_cast<uint>(std::max<std::size_t>(prepared.pointers.size(), 1u));
        buffers.row_slots              = static_cast<uint>(spec.result_offsets.size() - 1u);
        buffers.output_count           = static_cast<uint>(kOutputSlots);
        buffers.direct_indices_count   = static_cast<uint>(prepared.direct_indices.size() / index_bytes(spec.index_kind));
        buffers.direct_values_count    = static_cast<uint>(prepared.direct_values.size() / value_bytes(spec.direct_value_kind));
        return buffers;
    }

    template<typename V, typename I>
    CaseResult run_typed(const CaseSpec& spec, const PreparedCase& prepared) {
        auto*          accelerator = spla::get_acc_cl();
        auto&          queue       = accelerator->get_queue_default();
        std::vector<V> values(kOutputSlots, static_cast<V>(value_sentinel(spec.value_kind)));
        std::vector<I> initial_indices(kOutputSlots, static_cast<I>(kIndexSentinel));

        const auto config  = make_config(spec);
        const auto limits  = make_limits(spec);
        auto       buffers = make_buffers(queue, spec, prepared, values, initial_indices);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, buffers, limits), spla::Status::Ok);

        values                              = read_buffer<V>(queue, buffers.value_out, kOutputSlots);
        const std::vector<uint64_t> indices = read_indices(queue, buffers.index_out, spec.index_kind);

        CaseResult result;
        result.values.assign(values.begin(), values.end());
        result.indices          = indices;
        result.expected_values  = prepared.expected_values;
        result.expected_indices = prepared.expected_indices;
        return result;
    }

    CaseResult run_case(const CaseSpec& spec, const PreparedCase& prepared) {
        if (spec.index_kind == IndexKind::I64) {
            if (spec.value_kind == ValueKind::Float) {
                return run_typed<float, std::uint64_t>(spec, prepared);
            }
            if (spec.value_kind == ValueKind::UInt) {
                return run_typed<std::uint32_t, std::uint64_t>(spec, prepared);
            }
            return run_typed<std::int32_t, std::uint64_t>(spec, prepared);
        }

        if (spec.value_kind == ValueKind::Float) {
            return run_typed<float, std::uint32_t>(spec, prepared);
        }
        if (spec.value_kind == ValueKind::UInt) {
            return run_typed<std::uint32_t, std::uint32_t>(spec, prepared);
        }
        return run_typed<std::int32_t, std::uint32_t>(spec, prepared);
    }

    void expect_case(const CaseSpec& spec) {
        const PreparedCase prepared = prepare(spec);
        const CaseResult   result   = run_case(spec, prepared);

        ASSERT_EQ(result.values.size(), kOutputSlots);
        ASSERT_EQ(result.indices.size(), kOutputSlots);
        ASSERT_EQ(result.expected_values.size(), kOutputSlots);
        ASSERT_EQ(result.expected_indices.size(), kOutputSlots);
        for (std::size_t i = 0u; i < kOutputSlots; ++i) {
            EXPECT_DOUBLE_EQ(result.values[i], result.expected_values[i]) << "value slot " << i;
            EXPECT_EQ(result.indices[i], result.expected_indices[i]) << "index slot " << i;
        }
    }

    ChunkSpec ordinary(uint firstrow, const std::vector<uint64_t>& indices, const std::vector<double>& values) {
        ChunkSpec chunk;
        chunk.firstrow = firstrow;
        chunk.num      = static_cast<uint>(indices.size());
        chunk.indices  = indices;
        chunk.values   = values;
        return chunk;
    }

    ChunkSpec direct(uint firstrow, const std::vector<uint64_t>& indices, const std::vector<double>& values) {
        ChunkSpec chunk   = ordinary(firstrow, indices, values);
        chunk.direct      = true;
        chunk.first_count = chunk.num;
        return chunk;
    }

    spla::cl_mxm::ChunksToCsrConfig make_validation_config() {
        spla::cl_mxm::ChunksToCsrConfig config;
        config.threads           = 4u;
        config.index_bits        = 32u;
        config.value_type        = spla::INT;
        config.direct_value_type = spla::INT;
        return config;
    }

    spla::cl_mxm::ChunksToCsrBuffers make_validation_buffers(cl::CommandQueue&                      queue,
                                                             const spla::cl_mxm::ChunksToCsrConfig& config) {
        spla::cl_mxm::ChunksToCsrBuffers buffers;
        buffers.chunks              = make_buffer<unsigned char>(queue, 64u);
        buffers.chunks_pointers     = make_buffer<std::uint64_t>(queue, 2u);
        buffers.chunk_pointer_alloc = make_buffer<uint>(queue, 1u);
        buffers.direct_indices_base = make_buffer<uint>(queue, 4u);
        buffers.direct_values_base  = make_buffer<unsigned char>(queue, 4u);
        buffers.value_out           = make_buffer<uint>(queue, 4u);
        buffers.index_out           = make_buffer<uint>(queue, 4u);
        buffers.result_offsets      = make_buffer<uint>(queue, 4u);

        buffers.chunk_size             = 64u;
        buffers.chunk_pointer_capacity = 2u;
        buffers.row_slots              = 3u;
        buffers.output_count           = 4u;
        buffers.direct_indices_count   = 4u;
        buffers.direct_values_count    = 4u / static_cast<uint>(config.direct_value_type->get_size());
        return buffers;
    }

    TEST(OpenClMxmChunksToCsrKernel, PlainChunk) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 20u, 60u};
        spec.pointer_alloc  = 1u;
        spec.chunks.push_back(ordinary(1u, {11u, 12u, 13u}, {1.0, 2.0, 3.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, SeveralChunksWithStartingOffset) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 60u};
        spec.pointer_alloc  = 2u;

        ChunkSpec first     = ordinary(1u, {101u, 102u}, {1.0, 2.0});
        first.has_starting  = true;
        first.starting      = 2u;
        ChunkSpec second    = ordinary(1u, {103u, 104u}, {3.0, 4.0});
        second.has_starting = true;
        second.starting     = 6u;
        spec.chunks.push_back(first);
        spec.chunks.push_back(second);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, StartingOffsetSkipsConsumedTrims) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 20u, 60u};
        spec.pointer_alloc  = 1u;

        ChunkSpec chunk      = ordinary(1u, {91u, 92u, 93u}, {1.0, 2.0, 3.0});
        chunk.has_starting   = true;
        chunk.starting       = 4u;
        chunk.first_consumed = true;
        chunk.first_count    = 1u;
        chunk.last_consumed  = true;
        chunk.last_count     = 1u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ConsumedFirstCount) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 30u, 60u};
        spec.pointer_alloc  = 1u;

        ChunkSpec chunk      = ordinary(1u, {21u, 22u, 23u, 24u, 25u}, {1.0, 2.0, 3.0, 4.0, 5.0});
        chunk.first_consumed = true;
        chunk.first_count    = 2u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ConsumedLastCount) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 60u};
        spec.pointer_alloc  = 1u;

        ChunkSpec chunk     = ordinary(1u, {31u, 32u, 33u, 34u, 35u}, {1.0, 2.0, 3.0, 4.0, 5.0});
        chunk.last_consumed = true;
        chunk.last_count    = 2u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, DirectChunk) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 60u};
        spec.pointer_alloc  = 1u;
        spec.chunks.push_back(direct(1u, {41u, 42u, 43u}, {4.0, 5.0, 6.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ZeroLengthEffectiveChunk) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 60u};
        spec.pointer_alloc  = 1u;

        ChunkSpec chunk      = ordinary(1u, {51u, 52u, 53u, 54u}, {1.0, 2.0, 3.0, 4.0});
        chunk.first_consumed = true;
        chunk.first_count    = 4u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, WideIndices) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 20u, 60u};
        spec.pointer_alloc  = 1u;
        spec.index_kind     = IndexKind::I64;
        spec.chunks.push_back(ordinary(1u,
                                       {0x100000005ull, 0x100000006ull, 0x100000007ull},
                                       {7.0, 8.0, 9.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, DirectChunkWideIndices) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 20u, 60u};
        spec.pointer_alloc  = 1u;
        spec.index_kind     = IndexKind::I64;
        spec.chunks.push_back(direct(1u,
                                     {0x100000011ull, 0x100000012ull, 0x100000013ull},
                                     {7.0, 8.0, 9.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, NonIntValueType) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets    = {0u, 20u, 60u};
        spec.pointer_alloc     = 1u;
        spec.value_kind        = ValueKind::Float;
        spec.direct_value_kind = ValueKind::Float;
        spec.chunks.push_back(ordinary(1u, {61u, 62u, 63u}, {1.5, -2.25, 3.75}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ZeroPointerAlloc) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 60u};
        spec.pointer_alloc  = 0u;
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, GridStrideBeyondWorkgroupCount) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 60u};
        spec.pointer_alloc  = 9u;
        spec.global_items   = 4u;
        spec.local_size     = 2u;
        for (uint i = 0u; i < 9u; ++i) {
            spec.chunks.push_back(ordinary(i + 1u, {100ull + i}, {static_cast<double>(i + 1u)}));
        }
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_global_work_items(make_config(spec), make_limits(spec)),
                  spec.global_items);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, DirectValueTypeConversion) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets    = {0u, 10u, 60u};
        spec.pointer_alloc     = 1u;
        spec.value_kind        = ValueKind::Int;
        spec.direct_value_kind = ValueKind::Float;
        spec.chunks.push_back(direct(1u, {71u, 72u, 73u}, {4.0, 5.0, 6.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, InterleavedRows) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 20u, 30u, 40u, 60u};
        spec.pointer_alloc  = 4u;
        spec.chunks.push_back(ordinary(1u, {11u}, {1.0}));
        spec.chunks.push_back(ordinary(3u, {13u}, {3.0}));
        spec.chunks.push_back(ordinary(2u, {12u}, {2.0}));
        spec.chunks.push_back(ordinary(4u, {14u}, {4.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ConsumedFirstCountCrossesRow) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets  = {0u, 10u, 20u, 30u, 60u};
        spec.pointer_alloc   = 1u;
        ChunkSpec chunk      = ordinary(1u, {21u, 22u, 23u, 24u}, {1.0, 2.0, 3.0, 4.0});
        chunk.first_consumed = true;
        chunk.first_count    = 2u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, DirectChunkWithConsumedFirstCount) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets  = {0u, 10u, 20u, 60u};
        spec.pointer_alloc   = 1u;
        ChunkSpec chunk      = direct(1u, {41u, 42u, 43u}, {4.0, 5.0, 6.0});
        chunk.first_consumed = true;
        chunk.first_count    = 1u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, OverlappingFirstLastTrims) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets  = {0u, 10u, 60u};
        spec.pointer_alloc   = 1u;
        ChunkSpec chunk      = ordinary(1u, {51u, 52u, 53u, 54u}, {1.0, 2.0, 3.0, 4.0});
        chunk.first_consumed = true;
        chunk.first_count    = 2u;
        chunk.last_consumed  = true;
        chunk.last_count     = 2u;
        spec.chunks.push_back(chunk);
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, LargeResultOffsetsSentinel) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, static_cast<uint>(kOutputSlots - 1u)};
        spec.pointer_alloc  = 1u;
        spec.chunks.push_back(ordinary(2u, {61u}, {1.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, UnsignedValueOutput) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets    = {0u, 10u, 60u};
        spec.pointer_alloc     = 1u;
        spec.value_kind        = ValueKind::UInt;
        spec.direct_value_kind = ValueKind::UInt;
        spec.chunks.push_back(ordinary(1u, {71u, 72u, 73u}, {1.0, 2.0, 3.0}));
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, ExtraPointerAllocWithEmptyChunks) {
        ASSERT_TRUE(ensure_opencl());
        CaseSpec spec;
        spec.result_offsets = {0u, 10u, 60u};
        spec.pointer_alloc  = 4u;
        spec.chunks.push_back(ordinary(1u, {81u, 82u}, {1.0, 2.0}));
        for (uint i = 0u; i < 3u; ++i) {
            spec.chunks.push_back(ordinary(1u, {}, {}));
        }
        expect_case(spec);
    }

    TEST(OpenClMxmChunksToCsrKernel, MultiSegmentGather) {
        ASSERT_TRUE(ensure_opencl());
        auto* accelerator = spla::get_acc_cl();
        auto& queue       = accelerator->get_queue_default();

        CaseSpec spec0;
        spec0.result_offsets = {0u, 10u, 20u};
        spec0.pointer_alloc  = 2u;
        spec0.chunks.push_back(ordinary(0u, {1u, 2u}, {10.0, 20.0}));

        CaseSpec spec1;
        spec1.result_offsets = {0u, 10u, 20u};
        spec1.pointer_alloc  = 2u;
        spec1.chunks.push_back(ordinary(1u, {3u, 4u}, {30.0, 40.0}));

        const PreparedCase prep0 = prepare(spec0);
        const PreparedCase prep1 = prepare(spec1);

        const auto seg0_offset = static_cast<uint>(prep0.pointers[0]);
        const auto seg1_offset = static_cast<uint>(prep1.pointers[0]);

        const std::vector<std::uint64_t> packed_pointers = {
                spla::cl_mxm::spla_chunk_pack_pointer(0u, seg0_offset),
                spla::cl_mxm::spla_chunk_pack_pointer(1u, seg1_offset)};

        const auto config = make_config(spec0);
        const auto limits = make_limits(spec0);

        std::vector<std::int32_t> initial_values(kOutputSlots, static_cast<std::int32_t>(value_sentinel(ValueKind::Int)));
        std::vector<uint>         initial_indices(kOutputSlots, static_cast<uint>(kIndexSentinel));

        auto buf_seg0             = make_initial_buffer<unsigned char>(queue, prep0.pool);
        auto buf_seg1             = make_initial_buffer<unsigned char>(queue, prep1.pool);
        auto buf_ptrs             = make_initial_buffer<std::uint64_t>(queue, packed_pointers);
        auto buf_alloc            = make_initial_buffer<uint>(queue, std::vector<uint>{2u});
        auto buf_val              = make_initial_buffer<std::int32_t>(queue, initial_values);
        auto buf_idx              = make_initial_buffer<uint>(queue, initial_indices);
        auto buf_offsets          = make_initial_buffer<uint>(queue, spec0.result_offsets);
        auto buf_dummy_direct_idx = make_byte_buffer(queue, {});
        auto buf_dummy_direct_val = make_byte_buffer(queue, {});

        spla::cl_mxm::ChunksToCsrBuffers buffers;
        buffers.chunks_pointers        = buf_ptrs;
        buffers.chunk_pointer_alloc    = buf_alloc;
        buffers.direct_indices_base    = buf_dummy_direct_idx;
        buffers.direct_values_base     = buf_dummy_direct_val;
        buffers.value_out              = buf_val;
        buffers.index_out              = buf_idx;
        buffers.result_offsets         = buf_offsets;
        buffers.chunk_size             = static_cast<uint>(kPoolBytes);
        buffers.chunk_pointer_capacity = 2u;
        buffers.row_slots              = static_cast<uint>(spec0.result_offsets.size() - 1u);
        buffers.output_count           = static_cast<uint>(kOutputSlots);

        // First pass: segment 0
        buffers.chunks  = buf_seg0;
        buffers.segment = 0u;
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, buffers, limits), spla::Status::Ok);

        // Second pass: segment 1
        buffers.chunks  = buf_seg1;
        buffers.segment = 1u;
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, buffers, limits), spla::Status::Ok);

        const auto result_values  = read_buffer<std::int32_t>(queue, buf_val, kOutputSlots);
        const auto result_indices = read_indices(queue, buf_idx, IndexKind::I32);

        // Row 0 starts at offset 0: chunk from segment 0
        EXPECT_EQ(result_values[0], 10);
        EXPECT_EQ(result_values[1], 20);
        EXPECT_EQ(result_indices[0], 1u);
        EXPECT_EQ(result_indices[1], 2u);

        // Row 1 starts at offset 10: chunk from segment 1
        EXPECT_EQ(result_values[10], 30);
        EXPECT_EQ(result_values[11], 40);
        EXPECT_EQ(result_indices[10], 3u);
        EXPECT_EQ(result_indices[11], 4u);
    }

    TEST(OpenClMxmChunksToCsrWrapper, ValidatesConfig) {
        const spla::cl_mxm::ChunksToCsrLimits limits{4u, 256u};
        auto                                  config = make_validation_config();
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::Ok);

        config.value_type = spla::ref_ptr<spla::Type>();
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config                   = make_validation_config();
        config.direct_value_type = spla::ref_ptr<spla::Type>();
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        auto oversized    = spla::TType<OversizedType>::make_type("BIG16", "X", "big16", "16 byte test type", 0);
        config            = make_validation_config();
        config.value_type = oversized;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config                   = make_validation_config();
        config.direct_value_type = oversized;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config            = make_validation_config();
        config.index_bits = 16u;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config         = make_validation_config();
        config.threads = 0u;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config         = make_validation_config();
        config.threads = 3u;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        config         = make_validation_config();
        config.threads = 512u;
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(config, limits), spla::Status::InvalidArgument);

        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_config(make_validation_config(), spla::cl_mxm::ChunksToCsrLimits{}),
                  spla::Status::NoAcceleration);
    }

    TEST(OpenClMxmChunksToCsrWrapper, ValidatesBuffers) {
        ASSERT_TRUE(ensure_opencl());
        auto&      queue  = spla::get_acc_cl()->get_queue_default();
        const auto config = make_validation_config();
        const auto valid  = make_validation_buffers(queue, config);
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_buffers(config, valid), spla::Status::Ok);

        auto null_value_config       = config;
        null_value_config.value_type = spla::ref_ptr<spla::Type>();
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_buffers(null_value_config, valid),
                  spla::Status::InvalidArgument);

        auto null_direct_config              = config;
        null_direct_config.direct_value_type = spla::ref_ptr<spla::Type>();
        EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_buffers(null_direct_config, valid),
                  spla::Status::InvalidArgument);

        auto expect_invalid = [&](auto mutator) {
            auto buffers = valid;
            mutator(buffers);
            EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_buffers(config, buffers), spla::Status::InvalidArgument);
        };

        expect_invalid([](auto& buffers) { buffers.chunks = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.chunks_pointers = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.chunk_pointer_alloc = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.direct_indices_base = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.direct_values_base = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.value_out = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.index_out = cl::Buffer(); });
        expect_invalid([](auto& buffers) { buffers.result_offsets = cl::Buffer(); });

        expect_invalid([&](auto& buffers) { buffers.chunks = make_buffer<unsigned char>(queue, 63u); });
        expect_invalid([&](auto& buffers) {
            buffers.chunks         = cl::Buffer();
            buffers.chunk_segments = {make_buffer<unsigned char>(queue, 64u), make_buffer<unsigned char>(queue, 63u)};
        });
        expect_invalid([&](auto& buffers) {
            buffers.chunks         = cl::Buffer();
            buffers.chunk_segments = {make_buffer<unsigned char>(queue, 64u), cl::Buffer()};
        });
        {
            auto seg_valid           = valid;
            seg_valid.chunks         = cl::Buffer();
            seg_valid.chunk_segments = {make_buffer<unsigned char>(queue, 64u), make_buffer<unsigned char>(queue, 64u)};
            EXPECT_EQ(spla::cl_mxm::validate_chunks_to_csr_buffers(config, seg_valid), spla::Status::Ok);
        }
        expect_invalid([](auto& buffers) { buffers.chunk_size = 31u; });
        expect_invalid([](auto& buffers) { buffers.chunk_pointer_capacity = 3u; });
        expect_invalid([&](auto& buffers) { buffers.chunk_pointer_alloc = make_buffer<unsigned char>(queue, 1u); });
        expect_invalid([](auto& buffers) { buffers.direct_indices_count = 5u; });
        expect_invalid([](auto& buffers) { buffers.direct_values_count = 5u; });
        expect_invalid([](auto& buffers) { buffers.output_count = 5u; });
        expect_invalid([&](auto& buffers) { buffers.result_offsets = make_buffer<uint>(queue, 3u); });
        expect_invalid([&](auto& buffers) { buffers.row_slots = 4u; });
    }

    TEST(OpenClMxmChunksToCsrWrapper, EntryPointStatuses) {
        ASSERT_TRUE(ensure_opencl());
        auto&      queue  = spla::get_acc_cl()->get_queue_default();
        const auto config = make_validation_config();
        const auto valid  = make_validation_buffers(queue, config);
        const auto limits = spla::cl_mxm::ChunksToCsrLimits{4u, 256u};

        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, valid, spla::cl_mxm::ChunksToCsrLimits{}),
                  spla::Status::NoAcceleration);

        auto bad_config       = config;
        bad_config.index_bits = 16u;
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, bad_config, valid, limits),
                  spla::Status::InvalidArgument);

        auto bad_buffers      = valid;
        bad_buffers.value_out = cl::Buffer();
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, bad_buffers, limits),
                  spla::Status::InvalidArgument);
    }

    TEST(OpenClMxmChunksToCsrWrapper, PropagatesEnqueueFailure) {
        ASSERT_TRUE(ensure_opencl());
        auto&            queue  = spla::get_acc_cl()->get_queue_default();
        const auto       config = make_validation_config();
        const auto       valid  = make_validation_buffers(queue, config);
        cl::CommandQueue invalid_queue;

        EXPECT_EQ(spla::cl_mxm::chunks_to_csr(invalid_queue,
                                              config,
                                              valid,
                                              spla::cl_mxm::ChunksToCsrLimits{4u, 256u}),
                  spla::Status::Error);
    }

    TEST(OpenClMxmChunksToCsrWrapper, OccupancyDerivedGrid) {
        auto config    = make_validation_config();
        config.threads = 256u;
        const spla::cl_mxm::ChunksToCsrLimits limits{4u, 256u};
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_threads(config, limits), 256u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_blocks_per_cu(config, limits), 1u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_global_work_items(config, limits), 1024u);

        config.threads = 64u;
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_threads(config, limits), 64u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_blocks_per_cu(config, limits), 4u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_global_work_items(config, limits), 1024u);

        const spla::cl_mxm::ChunksToCsrLimits small{2u, 64u};
        config.threads = 256u;
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_threads(config, small), 64u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_blocks_per_cu(config, small), 1u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_global_work_items(config, small), 128u);

        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_threads(config, spla::cl_mxm::ChunksToCsrLimits{}), 0u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_blocks_per_cu(config, spla::cl_mxm::ChunksToCsrLimits{}), 0u);
        EXPECT_EQ(spla::cl_mxm::chunks_to_csr_global_work_items(config, spla::cl_mxm::ChunksToCsrLimits{}), 0u);
    }

    TEST(OpenClMxmChunksToCsrWrapper, DefaultThreadCountIs64) {
        spla::cl_mxm::ChunksToCsrConfig config;
        EXPECT_EQ(config.threads, 64u);
    }

    TEST(OpenClMxmChunksToCsrKernel, MultiSegmentSingleLaunch) {
        ASSERT_TRUE(ensure_opencl());
        auto* accelerator = spla::get_acc_cl();
        auto& queue       = accelerator->get_queue_default();

        // Test both 3 segments (CTC_NUM_SEGMENTS=8) and 9 segments (CTC_NUM_SEGMENTS=16) in one launch each.
        for (const uint seg_count : {3u, 9u}) {
            std::vector<cl::Buffer>    seg_buffers;
            std::vector<std::uint64_t> packed_pointers;
            std::vector<uint>          result_offsets(static_cast<std::size_t>(seg_count) + 1u);
            for (uint s = 0u; s <= seg_count; ++s) {
                result_offsets[s] = s * 4u;
            }

            for (uint s = 0u; s < seg_count; ++s) {
                CaseSpec spec;
                spec.result_offsets = result_offsets;
                spec.pointer_alloc  = seg_count;
                spec.chunks.push_back(ordinary(s, {s + 10u, s + 20u}, {static_cast<double>(s + 1u) * 10.0, static_cast<double>(s + 1u) * 100.0}));
                const PreparedCase prep = prepare(spec);
                seg_buffers.push_back(make_initial_buffer<unsigned char>(queue, prep.pool));
                packed_pointers.push_back(spla::cl_mxm::spla_chunk_pack_pointer(s, static_cast<uint>(prep.pointers[0])));
            }

            CaseSpec cfg_spec;
            cfg_spec.result_offsets = result_offsets;
            const auto config       = make_config(cfg_spec);
            const auto limits       = make_limits(cfg_spec);

            const std::size_t         out_slots = static_cast<std::size_t>(seg_count) * 4u + 4u;
            std::vector<std::int32_t> initial_values(out_slots, static_cast<std::int32_t>(value_sentinel(ValueKind::Int)));
            std::vector<uint>         initial_indices(out_slots, static_cast<uint>(kIndexSentinel));

            auto buf_ptrs             = make_initial_buffer<std::uint64_t>(queue, packed_pointers);
            auto buf_alloc            = make_initial_buffer<uint>(queue, std::vector<uint>{seg_count});
            auto buf_val              = make_initial_buffer<std::int32_t>(queue, initial_values);
            auto buf_idx              = make_initial_buffer<uint>(queue, initial_indices);
            auto buf_offsets          = make_initial_buffer<uint>(queue, result_offsets);
            auto buf_dummy_direct_idx = make_byte_buffer(queue, {});
            auto buf_dummy_direct_val = make_byte_buffer(queue, {});

            spla::cl_mxm::ChunksToCsrBuffers buffers;
            buffers.chunk_segments         = seg_buffers;
            buffers.chunks_pointers        = buf_ptrs;
            buffers.chunk_pointer_alloc    = buf_alloc;
            buffers.direct_indices_base    = buf_dummy_direct_idx;
            buffers.direct_values_base     = buf_dummy_direct_val;
            buffers.value_out              = buf_val;
            buffers.index_out              = buf_idx;
            buffers.result_offsets         = buf_offsets;
            buffers.chunk_size             = static_cast<uint>(kPoolBytes);
            buffers.chunk_pointer_capacity = seg_count;
            buffers.row_slots              = seg_count;
            buffers.output_count           = static_cast<uint>(out_slots);

            EXPECT_EQ(spla::cl_mxm::chunks_to_csr(queue, config, buffers, limits), spla::Status::Ok);
            queue.finish();

            const auto values  = read_buffer<std::int32_t>(queue, buf_val, out_slots);
            const auto indices = read_buffer<uint>(queue, buf_idx, out_slots);
            for (uint s = 0u; s < seg_count; ++s) {
                const std::size_t base = static_cast<std::size_t>(s) * 4u;
                EXPECT_EQ(indices[base], s + 10u);
                EXPECT_EQ(indices[base + 1u], s + 20u);
                EXPECT_EQ(values[base], static_cast<std::int32_t>((s + 1u) * 10u));
                EXPECT_EQ(values[base + 1u], static_cast<std::int32_t>((s + 1u) * 100u));
            }
        }
    }

}// namespace

SPLA_GTEST_MAIN_WITH_FINALIZE
