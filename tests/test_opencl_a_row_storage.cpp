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

#include <opencl/cl_a_row_storage.hpp>

#include <cstdint>
#include <limits>
#include <vector>

using uint = spla::uint;

using namespace spla::cl_mxm;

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

template<typename Index, typename Encoded, typename Reference>
struct ARowRunResult {
    spla::Status           status;
    std::vector<Index>     row_output;
    std::vector<Reference> ref_output;
    std::vector<Encoded>   encoded_output;
    std::vector<Index>     decoded_output;
    std::vector<uint>      restart_encoded_output;
    std::vector<Index>     restart_decoded_output;
};

template<typename Index, typename Encoded, typename Reference>
static ARowRunResult<Index, Encoded, Reference> run_a_row_case(const ARowStorageConfig&    config,
                                                               ARowTestOp                  op,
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

    ARowStorageTestBuffers buffers;
    buffers.row_output             = row_output;
    buffers.ref_output             = ref_output;
    buffers.encoded_output         = encoded_output;
    buffers.decoded_output         = decoded_output;
    buffers.restart_encoded_output = restart_encoded_output;
    buffers.restart_decoded_output = restart_decoded_output;
    buffers.rows_input             = make_input_buffer(queue, rows);
    buffers.refs_input             = make_input_buffer(queue, refs);
    buffers.restart_input          = make_input_buffer(queue, restarts);
    buffers.first_row_input        = make_input_buffer(queue, first_rows);

    ARowRunResult<Index, Encoded, Reference> result;
    result.status = run_a_row_storage_test(queue, config, op, buffers);
    if (result.status != spla::Status::Ok) {
        return result;
    }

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

static ARowStorageConfig make_config(uint index_bits, bool encoding, uint nnz_per_block = 8u, uint threads = 4u) {
    return ARowStorageConfig{index_bits, nnz_per_block, threads, encoding};
}

TEST(a_row_storage, reference_bits) {
    EXPECT_EQ(arow_reference_bits(0u), 16u);
    EXPECT_EQ(arow_reference_bits(1u), 16u);
    EXPECT_EQ(arow_reference_bits(256u), 16u);
    EXPECT_EQ(arow_reference_bits(65536u), 16u);
    EXPECT_EQ(arow_reference_bits(65537u), 32u);
    EXPECT_EQ(arow_reference_bits(std::numeric_limits<uint>::max()), 32u);
}

TEST(a_row_storage, config_and_local_memory) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config  = make_config(32, false);
    const auto encoded = make_config(32, true);
    const auto wide    = make_config(64, true);
    const auto banks   = spla::get_acc_cl()->get_num_of_mem_banks();
    const auto slots   = arow_local_slots(config.nnz_per_block, banks);

    EXPECT_EQ(validate_arow_storage_config(config), spla::Status::Ok);
    EXPECT_EQ(validate_arow_storage_config(encoded), spla::Status::Ok);
    EXPECT_EQ(arow_local_memory_bytes(config), slots * sizeof(std::uint32_t));
    EXPECT_EQ(arow_local_memory_bytes(encoded), slots * (sizeof(std::uint32_t) + sizeof(std::uint16_t)));
    EXPECT_EQ(arow_local_memory_bytes(wide), slots * (sizeof(std::uint64_t) + sizeof(std::uint16_t)));
    EXPECT_EQ(arow_index_bytes(wide), sizeof(std::uint64_t));
    EXPECT_EQ(arow_encoded_row_bytes(wide), sizeof(std::uint32_t));
}

TEST(a_row_storage, config_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const uint max_wgs = spla::get_acc_cl()->get_max_wgs();
    EXPECT_EQ(validate_arow_storage_config(make_config(16, false)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_arow_storage_config(make_config(32, false, 8u, 0u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_arow_storage_config(make_config(32, false, 0u, 4u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_arow_storage_config(make_config(32, false, 7u, 4u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_arow_storage_config(make_config(32, false, 8u, max_wgs + 1u)),
              spla::Status::InvalidArgument);
    auto invalid_reference           = make_config(32, true);
    invalid_reference.reference_bits = 24u;
    EXPECT_EQ(validate_arow_storage_config(invalid_reference), spla::Status::InvalidArgument);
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
            config, ARowTestOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Clear, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Clear, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreReference, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreReference, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreEncodedRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreEncodedRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::StoreRow, rows, refs, make_rows<uint>(config.nnz_per_block), rows);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Restart, rows, make_rows<std::uint64_t>(config.nnz_per_block), restarts, first);

    ASSERT_EQ(run.status, spla::Status::Ok);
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
            config, ARowTestOp::Restart, rows, make_rows<std::uint32_t>(config.nnz_per_block), restarts, first);

    ASSERT_EQ(run.status, spla::Status::Ok);
    std::vector<uint>          encoded(config.nnz_per_block);
    std::vector<std::uint64_t> decoded(config.nnz_per_block);
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        encoded[i] = static_cast<uint>(rows[i]);
        decoded[i] = static_cast<std::uint64_t>(restarts[i]);
    }
    EXPECT_EQ(run.restart_encoded_output, encoded);
    EXPECT_EQ(run.restart_decoded_output, decoded);
}

TEST(a_row_storage, buffer_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();
    auto  context     = queue.getInfo<CL_QUEUE_CONTEXT>();

    const auto config  = make_config(32, false);
    const auto rows    = make_rows<std::uint32_t>(config.nnz_per_block, 1u);
    const auto refs    = make_rows<std::uint32_t>(config.nnz_per_block);
    const auto restart = make_rows<uint>(config.nnz_per_block);

    ARowStorageTestBuffers buffers;
    buffers.row_output             = cl::Buffer(context, CL_MEM_READ_WRITE, config.nnz_per_block * sizeof(std::uint32_t));
    buffers.ref_output             = cl::Buffer(context, CL_MEM_READ_WRITE, sizeof(std::uint16_t));
    buffers.encoded_output         = cl::Buffer(context, CL_MEM_READ_WRITE, config.nnz_per_block * sizeof(std::uint32_t));
    buffers.decoded_output         = cl::Buffer(context, CL_MEM_READ_WRITE, config.nnz_per_block * sizeof(std::uint32_t));
    buffers.restart_encoded_output = cl::Buffer(context, CL_MEM_READ_WRITE, config.nnz_per_block * sizeof(uint));
    buffers.restart_decoded_output = cl::Buffer(context, CL_MEM_READ_WRITE, config.nnz_per_block * sizeof(std::uint32_t));
    buffers.rows_input             = make_input_buffer(queue, rows);
    buffers.refs_input             = make_input_buffer(queue, refs);
    buffers.restart_input          = make_input_buffer(queue, restart);
    buffers.first_row_input        = make_input_buffer(queue, rows);

    EXPECT_EQ(run_a_row_storage_test(queue, config, static_cast<ARowTestOp>(9u), buffers),
              spla::Status::InvalidArgument);

    cl::Buffer short_buffer(context, CL_MEM_READ_WRITE, sizeof(std::uint32_t));
    buffers.row_output = short_buffer;
    EXPECT_EQ(run_a_row_storage_test(queue, config, ARowTestOp::StoreRow, buffers),
              spla::Status::InvalidArgument);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
