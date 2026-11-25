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
#include <opencl/generated/auto_a_row_storage.hpp>

#include <cstdint>
#include <string>
#include <vector>

using uint = spla::uint;

static const char* const kTestKernelName = "spla_arow_helpers_test_kernel";

static const char kTestKernelSource[] = R"(
__kernel void spla_arow_helpers_test_kernel(__global AROW_INDEX_TYPE*             g_row_output,
                                           __global AROW_REFERENCE_TYPE*         g_ref_output,
                                           __global AROW_ENCODED_ROW_TYPE*       g_encoded_output,
                                           __global AROW_INDEX_TYPE*             g_decoded_output,
                                           __global uint*                        g_restart_encoded_output,
                                           __global AROW_INDEX_TYPE*             g_restart_decoded_output,
                                           __global const AROW_INDEX_TYPE*       g_rows_input,
                                           __global const AROW_ENCODED_ROW_TYPE* g_refs_input,
                                           __global const uint*                  g_restart_input,
                                           __global const AROW_INDEX_TYPE*       g_first_row_input,
                                           const uint                            operation) {
    const uint lid = get_local_id(0);

    __local AROW_INDEX_TYPE s_row_ids[LM_SIZE(AROW_NNZ_PER_BLOCK)];
#if AROW_ENCODING
    __local AROW_REFERENCE_TYPE s_references_storage[LM_SIZE(AROW_NNZ_PER_BLOCK)];
    volatile __local AROW_REFERENCE_TYPE* s_references = s_references_storage;
#else
    volatile __local AROW_REFERENCE_TYPE* s_references = (volatile __local AROW_REFERENCE_TYPE*)&s_row_ids[0];
#endif

    if (operation == 0u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
#if AROW_ENCODING
            g_ref_output[slot] = s_references[LM_ADDR(slot)];
#endif
        }
        return;
    }

    if (operation == 1u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            spla_arow_store_reference(s_row_ids, slot, g_rows_input[slot]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
        }
        return;
    }

    if (operation == 2u || operation == 3u) {
        spla_arow_clear(s_row_ids, s_references, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            spla_arow_store_reference(s_row_ids, slot, g_rows_input[slot]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            if (operation == 2u) {
                spla_arow_store_row(s_row_ids, s_references, slot, g_refs_input[slot], g_rows_input[slot]);
            } else {
                spla_arow_store_encoded_row(s_row_ids, s_references, slot, g_refs_input[slot]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
            g_row_output[slot] = s_row_ids[LM_ADDR(slot)];
#if AROW_ENCODING
            g_ref_output[slot] = s_references[LM_ADDR(slot)];
#endif
            const AROW_ENCODED_ROW_TYPE encoded = spla_arow_get_encoded_row(s_row_ids, s_references, slot);
            g_encoded_output[slot]               = encoded;
            g_decoded_output[slot]               = spla_arow_decode_row(s_row_ids, encoded);
        }
        return;
    }

    for (uint slot = lid; slot < AROW_NNZ_PER_BLOCK; slot += AROW_THREADS) {
        g_restart_encoded_output[slot] = spla_arow_restart_row_encode(g_rows_input[slot], g_first_row_input[slot]);
        g_restart_decoded_output[slot] = spla_arow_restart_row_decode(g_restart_input[slot], g_first_row_input[slot]);
    }
}
)";

static bool ensure_opencl() {
    auto* library = spla::Library::get();
    if (library->get_accelerator() != nullptr) {
        return true;
    }
    return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           library->get_accelerator() != nullptr;
}

template<typename T>
static cl::Buffer make_input_buffer(cl::CommandQueue& queue, const std::vector<T>& values) {
    auto context = queue.getInfo<CL_QUEUE_CONTEXT>();
    return cl::Buffer(context,
                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                      values.size() * sizeof(T),
                      const_cast<T*>(values.data()));
}

template<typename T>
static std::vector<T> read_buffer(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
    std::vector<T> result(count);
    queue.enqueueReadBuffer(buffer, CL_TRUE, 0, count * sizeof(T), result.data());
    return result;
}

enum class ARowOp : uint {
    Clear           = 0,
    StoreReference  = 1,
    StoreRow        = 2,
    StoreEncodedRow = 3,
    Restart         = 4
};

struct ARowConfig {
    uint index_bits;
    uint nnz_per_block;
    uint threads;
    bool encoding;
    uint reference_bits;
};

template<typename Index, typename Encoded, typename Reference>
struct ARowRunResult {
    std::vector<Index>     row_output;
    std::vector<Reference> ref_output;
    std::vector<Encoded>   encoded_output;
    std::vector<Index>     decoded_output;
    std::vector<uint>      restart_encoded_output;
    std::vector<Index>     restart_decoded_output;
};

static uint arow_reference_bits(const ARowConfig& config) {
    if (config.reference_bits != 0u) {
        return config.reference_bits;
    }
    std::uint32_t value = config.nnz_per_block == 0u ? 0u : config.nnz_per_block - 1u;
    uint          bits  = 0;
    while (value != 0u) {
        ++bits;
        value >>= 1u;
    }
    return bits > 16u ? 32u : 16u;
}

template<typename Index, typename Encoded, typename Reference>
static ARowRunResult<Index, Encoded, Reference> run_a_row_case(const ARowConfig&           config,
                                                               ARowOp                      op,
                                                               const std::vector<Index>&   rows,
                                                               const std::vector<Encoded>& refs,
                                                               const std::vector<uint>&    restarts,
                                                               const std::vector<Index>&   first_rows) {
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();
    auto  context     = queue.getInfo<CL_QUEUE_CONTEXT>();

    const auto slots = static_cast<std::size_t>(config.nnz_per_block);

    cl::Buffer row_output(context, CL_MEM_READ_WRITE, slots * sizeof(Index));
    cl::Buffer ref_output(context, CL_MEM_READ_WRITE, slots * sizeof(Reference));
    cl::Buffer encoded_output(context, CL_MEM_READ_WRITE, slots * sizeof(Encoded));
    cl::Buffer decoded_output(context, CL_MEM_READ_WRITE, slots * sizeof(Index));
    cl::Buffer restart_encoded_output(context, CL_MEM_READ_WRITE, slots * sizeof(uint));
    cl::Buffer restart_decoded_output(context, CL_MEM_READ_WRITE, slots * sizeof(Index));

    cl::Buffer  rows_input            = make_input_buffer(queue, rows);
    cl::Buffer  refs_input            = make_input_buffer(queue, refs);
    cl::Buffer  restart_input         = make_input_buffer(queue, restarts);
    cl::Buffer  first_row_input       = make_input_buffer(queue, first_rows);
    cl::Buffer& reference_output_used = config.encoding ? ref_output : row_output;

    std::string            source = std::string(source_a_row_storage) + kTestKernelSource;
    spla::CLProgramBuilder builder;
    builder.set_name("a_row_storage_test")
            .add_define("AROW_INDEX_BITS", static_cast<int>(config.index_bits))
            .add_define("AROW_ENCODING", config.encoding ? 1 : 0)
            .add_define("AROW_REFERENCE_BITS", static_cast<int>(arow_reference_bits(config)))
            .add_define("AROW_NNZ_PER_BLOCK", static_cast<int>(config.nnz_per_block))
            .add_define("AROW_THREADS", static_cast<int>(config.threads))
            .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
            .set_source(source.c_str())
            .acquire();

    auto kernel = builder.make_kernel(kTestKernelName);
    kernel.setArg(0, row_output);
    kernel.setArg(1, reference_output_used);
    kernel.setArg(2, encoded_output);
    kernel.setArg(3, decoded_output);
    kernel.setArg(4, restart_encoded_output);
    kernel.setArg(5, restart_decoded_output);
    kernel.setArg(6, rows_input);
    kernel.setArg(7, refs_input);
    kernel.setArg(8, restart_input);
    kernel.setArg(9, first_row_input);
    kernel.setArg(10, static_cast<uint>(op));

    queue.enqueueNDRangeKernel(kernel,
                               cl::NullRange,
                               cl::NDRange(config.threads),
                               cl::NDRange(config.threads));

    ARowRunResult<Index, Encoded, Reference> result;
    result.row_output             = read_buffer<Index>(queue, row_output, slots);
    result.ref_output             = read_buffer<Reference>(queue, ref_output, slots);
    result.encoded_output         = read_buffer<Encoded>(queue, encoded_output, slots);
    result.decoded_output         = read_buffer<Index>(queue, decoded_output, slots);
    result.restart_encoded_output = read_buffer<uint>(queue, restart_encoded_output, slots);
    result.restart_decoded_output = read_buffer<Index>(queue, restart_decoded_output, slots);
    return result;
}

template<typename Index>
static std::vector<Index> make_rows(std::size_t count, Index base = static_cast<Index>(0)) {
    std::vector<Index> result(count);
    for (std::size_t i = 0; i < count; ++i) {
        result[i] = static_cast<Index>(base + static_cast<Index>(i));
    }
    return result;
}

static ARowConfig make_config(uint index_bits, bool encoding, uint nnz_per_block = 8u, uint threads = 4u) {
    return ARowConfig{index_bits, nnz_per_block, threads, encoding, 0u};
}

TEST(a_row_storage, generated_source_has_no_kernel) {
    EXPECT_EQ(std::string(source_a_row_storage).find("__kernel"), std::string::npos);
}

TEST(a_row_storage, store_row_encoded_32bit_reference) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto config                     = make_config(32, true);
    config.reference_bits           = 32u;
    const auto                 rows = make_rows<std::uint32_t>(config.nnz_per_block, 100u);
    const auto                 refs = std::vector<std::uint32_t>{7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u};
    std::vector<std::uint32_t> expected(config.nnz_per_block);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = rows[refs[i]];
    }
    const auto run = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.ref_output, refs);
    EXPECT_EQ(run.encoded_output, refs);
    EXPECT_EQ(run.decoded_output, expected);
}

TEST(a_row_storage, clear_direct_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, false);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 11u);
    const auto refs   = make_rows<std::uint32_t>(config.nnz_per_block);
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::Clear, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, std::vector<std::uint32_t>(config.nnz_per_block, 0u));
}

TEST(a_row_storage, clear_encoded_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, true);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 11u);
    const auto refs   = make_rows<std::uint32_t>(config.nnz_per_block);
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::Clear, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.ref_output, std::vector<std::uint16_t>(config.nnz_per_block, 0u));
}

TEST(a_row_storage, store_reference_direct_32_is_noop) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, false);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 11u);
    const auto refs   = make_rows<std::uint32_t>(config.nnz_per_block);
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::StoreReference, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, std::vector<std::uint32_t>(config.nnz_per_block, 0u));
}

TEST(a_row_storage, store_reference_encoded_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, true);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 11u);
    const auto refs   = make_rows<std::uint32_t>(config.nnz_per_block);
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::StoreReference, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.ref_output, std::vector<std::uint16_t>(config.nnz_per_block, 0u));
}

TEST(a_row_storage, store_row_direct_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, false);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 100u);
    const auto refs   = make_rows<std::uint32_t>(config.nnz_per_block, 500u);
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.encoded_output, rows);
    EXPECT_EQ(run.decoded_output, rows);
}

TEST(a_row_storage, store_row_encoded_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_config(32, true);
    const auto                 rows   = make_rows<std::uint32_t>(config.nnz_per_block, 100u);
    const auto                 refs   = std::vector<std::uint32_t>{7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u};
    std::vector<std::uint32_t> expected(config.nnz_per_block);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = rows[refs[i]];
    }
    const auto run = run_a_row_case<std::uint32_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.encoded_output, refs);
    EXPECT_EQ(run.decoded_output, expected);
}

TEST(a_row_storage, store_encoded_row_direct_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(32, false);
    const auto rows   = make_rows<std::uint32_t>(config.nnz_per_block, 100u);
    const auto refs   = std::vector<std::uint32_t>{3u, 1u, 7u, 2u, 0u, 5u, 6u, 4u};
    const auto run    = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::StoreEncodedRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, refs);
    EXPECT_EQ(run.encoded_output, refs);
    EXPECT_EQ(run.decoded_output, refs);
}

TEST(a_row_storage, store_encoded_row_encoded_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_config(32, true);
    const auto                 rows   = make_rows<std::uint32_t>(config.nnz_per_block, 100u);
    const auto                 refs   = std::vector<std::uint32_t>{3u, 1u, 7u, 2u, 0u, 5u, 6u, 4u};
    std::vector<std::uint32_t> expected(config.nnz_per_block);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = rows[refs[i]];
    }
    const auto run = run_a_row_case<std::uint32_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::StoreEncodedRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.encoded_output, refs);
    EXPECT_EQ(run.decoded_output, expected);
}

TEST(a_row_storage, restart_direct_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config   = make_config(32, false);
    const auto                 first    = make_rows<std::uint32_t>(config.nnz_per_block, 1000u);
    const auto                 rows     = make_rows<std::uint32_t>(config.nnz_per_block, 1000u);
    const auto                 restarts = make_rows<uint>(config.nnz_per_block, 5u);
    std::vector<std::uint32_t> decoded(config.nnz_per_block);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        decoded[i] = first[i] + restarts[i];
    }
    const auto run = run_a_row_case<std::uint32_t, std::uint32_t, std::uint32_t>(
            config, ARowOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    EXPECT_EQ(run.restart_encoded_output, std::vector<uint>(config.nnz_per_block, 0u));
    EXPECT_EQ(run.restart_decoded_output, decoded);
}

TEST(a_row_storage, restart_encoded_32) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config   = make_config(32, true);
    const auto first    = make_rows<std::uint32_t>(config.nnz_per_block, 1000u);
    const auto rows     = make_rows<std::uint32_t>(config.nnz_per_block, 70000u);
    const auto restarts = make_rows<uint>(config.nnz_per_block, 5u);
    const auto run      = run_a_row_case<std::uint32_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    EXPECT_EQ(run.restart_encoded_output, rows);
    std::vector<std::uint32_t> decoded(config.nnz_per_block);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        decoded[i] = static_cast<std::uint32_t>(restarts[i]);
    }
    EXPECT_EQ(run.restart_decoded_output, decoded);
}

TEST(a_row_storage, store_row_direct_64) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config = make_config(64, false);
    const auto rows   = make_rows<std::uint64_t>(config.nnz_per_block, 0x100000000ull);
    const auto refs   = make_rows<std::uint64_t>(config.nnz_per_block);
    const auto run    = run_a_row_case<std::uint64_t, std::uint64_t, std::uint64_t>(
            config, ARowOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.encoded_output, rows);
    EXPECT_EQ(run.decoded_output, rows);
}

TEST(a_row_storage, store_row_encoded_64) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_config(64, true);
    const auto                 rows   = make_rows<std::uint64_t>(config.nnz_per_block, 0x100000000ull);
    const auto                 refs   = std::vector<std::uint32_t>{7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u};
    std::vector<std::uint64_t> expected(config.nnz_per_block);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = rows[refs[i]];
    }
    const auto run = run_a_row_case<std::uint64_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    EXPECT_EQ(run.row_output, rows);
    EXPECT_EQ(run.encoded_output, refs);
    EXPECT_EQ(run.decoded_output, expected);
}

TEST(a_row_storage, restart_direct_64) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config   = make_config(64, false);
    const auto                 first    = make_rows<std::uint64_t>(config.nnz_per_block, 0x100000000ull);
    const auto                 rows     = make_rows<std::uint64_t>(config.nnz_per_block, 0x100000000ull);
    const auto                 restarts = make_rows<uint>(config.nnz_per_block, 9u);
    std::vector<std::uint64_t> decoded(config.nnz_per_block);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        decoded[i] = first[i] + restarts[i];
    }
    const auto run = run_a_row_case<std::uint64_t, std::uint64_t, std::uint64_t>(
            config, ARowOp::Restart, rows, make_rows<std::uint64_t>(config.nnz_per_block), restarts, first);

    EXPECT_EQ(run.restart_encoded_output, std::vector<uint>(config.nnz_per_block, 0u));
    EXPECT_EQ(run.restart_decoded_output, decoded);
}

TEST(a_row_storage, restart_encoded_64) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config   = make_config(64, true);
    const auto first    = make_rows<std::uint64_t>(config.nnz_per_block, 5u);
    const auto rows     = make_rows<std::uint64_t>(config.nnz_per_block, 0x100000000ull);
    const auto restarts = make_rows<uint>(config.nnz_per_block, 9u);
    const auto run      = run_a_row_case<std::uint64_t, std::uint32_t, std::uint16_t>(
            config, ARowOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    std::vector<uint>          encoded(config.nnz_per_block);
    std::vector<std::uint64_t> decoded(config.nnz_per_block);
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        encoded[i] = static_cast<uint>(rows[i]);
        decoded[i] = static_cast<std::uint64_t>(restarts[i]);
    }
    EXPECT_EQ(run.restart_encoded_output, encoded);
    EXPECT_EQ(run.restart_decoded_output, decoded);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
