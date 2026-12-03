#include "test_common.hpp"

#include <opencl/cl_mxm_chunk_estimate.hpp>

using namespace spla::cl_mxm;

static constexpr std::size_t GIB = 1024ull * 1024ull * 1024ull;

static ChunkPoolInput make_input(std::size_t a_rows, std::size_t a_cols,
                                 std::size_t b_rows, std::size_t b_cols,
                                 std::size_t a_nnz, std::size_t b_nnz,
                                 std::size_t value_bytes  = 4,
                                 std::size_t index_bytes  = 4,
                                 std::size_t global_bytes = 8 * GIB) {
    ChunkPoolInput input;
    input.a_rows                  = a_rows;
    input.a_cols                  = a_cols;
    input.b_rows                  = b_rows;
    input.b_cols                  = b_cols;
    input.a_nnz                   = a_nnz;
    input.b_nnz                   = b_nnz;
    input.value_bytes             = value_bytes;
    input.index_bytes             = index_bytes;
    input.device_global_mem_bytes = global_bytes;
    return input;
}

static void expect_zero(const ChunkPoolEstimate& estimate) {
    EXPECT_TRUE(estimate.is_zero);
    EXPECT_DOUBLE_EQ(estimate.a_avg_row, 0.0);
    EXPECT_DOUBLE_EQ(estimate.b_avg_row, 0.0);
    EXPECT_DOUBLE_EQ(estimate.avg_row_overlap, 0.0);
    EXPECT_DOUBLE_EQ(estimate.single_chunk_estimate, 0.0);
    EXPECT_DOUBLE_EQ(estimate.merges, 0.0);
    EXPECT_DOUBLE_EQ(estimate.output_estimate, 0.0);
    EXPECT_DOUBLE_EQ(estimate.intermediate_estimate, 0.0);
    EXPECT_DOUBLE_EQ(estimate.mergepointer_estimate, 0.0);
    EXPECT_EQ(estimate.expected_nnz, 0u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 0u);
    EXPECT_EQ(estimate.chunk_pointer_count, 0u);
    EXPECT_EQ(estimate.chunk_pointer_bytes, 0u);
}

TEST(estimate, zero_a_rows) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(0, 4, 4, 2, 0, 5), ChunkPoolTraits{}, estimate), spla::Status::Ok);
    expect_zero(estimate);
}

TEST(estimate, zero_b_rows) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 0, 2, 6, 0), ChunkPoolTraits{}, estimate), spla::Status::Ok);
    expect_zero(estimate);
}

TEST(estimate, zero_b_cols) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 0, 6, 0), ChunkPoolTraits{}, estimate), spla::Status::Ok);
    expect_zero(estimate);
}

TEST(estimate, zero_a_nnz) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 0, 5), ChunkPoolTraits{}, estimate), spla::Status::Ok);
    expect_zero(estimate);
}

TEST(estimate, zero_b_nnz) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 0), ChunkPoolTraits{}, estimate), spla::Status::Ok);
    expect_zero(estimate);
}

TEST(estimate, invalid_dimensions) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 5, 4, 2, 6, 5), ChunkPoolTraits{}, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, invalid_device_memory) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5, 4, 4, 0), ChunkPoolTraits{}, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, invalid_value_bytes) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5, 0, 4), ChunkPoolTraits{}, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, invalid_index_bytes) {
    ChunkPoolEstimate estimate;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5, 4, 0), ChunkPoolTraits{}, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, invalid_threads) {
    ChunkPoolEstimate estimate;
    ChunkPoolTraits   traits;
    traits.threads = 0;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5), traits, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, invalid_retain_elements_per_thread) {
    ChunkPoolEstimate estimate;
    ChunkPoolTraits   traits;
    traits.retain_elements_per_thread = 0;
    EXPECT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5), traits, estimate),
              spla::Status::InvalidArgument);
    expect_zero(estimate);
}

TEST(estimate, small_reference) {
    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5), ChunkPoolTraits{}, estimate), spla::Status::Ok);

    EXPECT_FALSE(estimate.is_zero);
    EXPECT_DOUBLE_EQ(estimate.a_avg_row, 2.0);
    EXPECT_DOUBLE_EQ(estimate.b_avg_row, 1.25);
    EXPECT_DOUBLE_EQ(estimate.avg_row_overlap, 0.625);
    EXPECT_NEAR(estimate.output_estimate, 5.67187512293458, 1e-6);
    EXPECT_DOUBLE_EQ(estimate.single_chunk_estimate, 1.89453125);
    EXPECT_DOUBLE_EQ(estimate.merges, 3.0);
    EXPECT_NEAR(estimate.intermediate_estimate, 6.251953260507435, 1e-6);
    EXPECT_NEAR(estimate.mergepointer_estimate, 16384.04884338379, 1e-6);
    EXPECT_EQ(estimate.expected_nnz, 10000000u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 80786448u);
    EXPECT_EQ(estimate.chunk_pointer_count, 65536u);
    EXPECT_EQ(estimate.chunk_pointer_bytes, 524288u);
}

TEST(estimate, dense_overlap_one) {
    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(make_input(4, 4, 4, 4, 16, 16), ChunkPoolTraits{}, estimate), spla::Status::Ok);

    EXPECT_DOUBLE_EQ(estimate.avg_row_overlap, 1.0);
    EXPECT_NEAR(estimate.output_estimate, 17.600000381469727, 1e-6);
    EXPECT_DOUBLE_EQ(estimate.merges, 5.0);
    EXPECT_NEAR(estimate.intermediate_estimate, estimate.output_estimate, 1e-6);
    EXPECT_EQ(estimate.expected_nnz, 10000000u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 80786448u);
}

TEST(estimate, early_chunk_break) {
    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(make_input(1000, 100, 100, 10000, 100000, 200000),
                                  ChunkPoolTraits{}, estimate),
              spla::Status::Ok);

    EXPECT_DOUBLE_EQ(estimate.single_chunk_estimate, 2000.0);
    EXPECT_DOUBLE_EQ(estimate.merges, 1.0);
    EXPECT_NEAR(estimate.intermediate_estimate, 220000004.76837158, 1.0);
    EXPECT_EQ(estimate.expected_nnz, 220000004u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 1843286480u);
    EXPECT_EQ(estimate.chunk_pointer_count, 6940536u);
    EXPECT_EQ(estimate.chunk_pointer_bytes, 55524288u);
}

TEST(estimate, max_clamp_and_global_cap) {
    const auto input = make_input(100000, 100000, 100000, 100000,
                                  10000000, 100000000, 4, 4, 8 * GIB);

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);

    EXPECT_NEAR(estimate.output_estimate, 6973644397.144148, 1e-4);
    EXPECT_DOUBLE_EQ(estimate.single_chunk_estimate, 1000.0);
    EXPECT_DOUBLE_EQ(estimate.merges, 1.0);
    EXPECT_NEAR(estimate.intermediate_estimate, 11000000238.41858, 1e-3);
    EXPECT_EQ(estimate.expected_nnz, 500000000u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 2863311536u);
    EXPECT_EQ(estimate.chunk_pool_bytes % 16u, 0u);
}

TEST(estimate, max_clamp_and_3gib_cap) {
    const auto input = make_input(100000, 100000, 100000, 100000,
                                  10000000, 100000000, 4, 4, 32 * GIB);

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);

    EXPECT_EQ(estimate.expected_nnz, 500000000u);
    EXPECT_EQ(estimate.chunk_pool_bytes, 3221225472u);
    EXPECT_EQ(estimate.chunk_pointer_count, 343815543u);
    EXPECT_EQ(estimate.chunk_pointer_bytes, 2750524344u);
}

TEST(estimate, custom_pool_traits) {
    ChunkPoolEstimate estimate;
    ChunkPoolTraits   traits;
    traits.threads                    = 256;
    traits.retain_elements_per_thread = 4;
    ASSERT_EQ(estimate_chunk_pool(make_input(1000, 100, 100, 10000, 100000, 200000), traits, estimate),
              spla::Status::Ok);

    EXPECT_DOUBLE_EQ(estimate.single_chunk_estimate, 2000.0);
    EXPECT_DOUBLE_EQ(estimate.merges, 1.0);
    EXPECT_EQ(estimate.chunk_pointer_count, 924911u);
    EXPECT_EQ(estimate.chunk_pointer_bytes, 7399288u);
}

TEST(estimate, generic_value_width) {
    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(make_input(3, 4, 4, 2, 6, 5, 8, 4),
                                  ChunkPoolTraits{}, estimate),
              spla::Status::Ok);

    EXPECT_EQ(estimate.chunk_pool_bytes, 120786448u);
    EXPECT_EQ(estimate.expected_nnz, 10000000u);
}

TEST(estimate, accounts_for_chunk_header_overhead) {
    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(make_input(1000, 100, 100, 10000, 100000, 200000),
                                  ChunkPoolTraits{}, estimate),
              spla::Status::Ok);

    const std::size_t expected_data_bytes     = estimate.expected_nnz * (4u + 4u);
    const std::size_t expected_overhead_bytes = static_cast<std::size_t>(
            static_cast<double>(ChunkPoolTraits::chunk_header_overhead_bytes) * estimate.mergepointer_estimate);
    EXPECT_EQ(ChunkPoolTraits::chunk_header_overhead_bytes, 48u);
    EXPECT_GE(estimate.chunk_pool_bytes, expected_data_bytes + expected_overhead_bytes);
}

SPLA_GTEST_MAIN
