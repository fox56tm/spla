#include "test_common.hpp"

#include <opencl/cl_mxm_temp_mem.hpp>

#include <cstddef>
#include <limits>

using namespace spla::cl_mxm;

static std::size_t reference_range_bytes(uint rows) {
    const std::size_t bytes = static_cast<std::size_t>(rows) * 8u;
    return (bytes + 15u) / 16u * 16u;
}

TEST(temp_mem, zero_rows) {
    EXPECT_EQ(temp_mem_size_bytes(0u), std::size_t(0));
}

TEST(temp_mem, rows_sharing_alignment_unit) {
    EXPECT_EQ(temp_mem_size_bytes(1u), std::size_t(16));
    EXPECT_EQ(temp_mem_size_bytes(2u), std::size_t(16));
}

TEST(temp_mem, rows_crossing_alignment_unit) {
    EXPECT_EQ(temp_mem_size_bytes(3u), std::size_t(32));
    EXPECT_EQ(temp_mem_size_bytes(17u), std::size_t(144));
    EXPECT_EQ(temp_mem_size_bytes(1024u), std::size_t(8192));
}

TEST(temp_mem, max_row_count) {
    const uint rows = std::numeric_limits<uint>::max();
    EXPECT_EQ(temp_mem_size_bytes(rows), std::size_t(34359738368ull));
    EXPECT_EQ(temp_mem_size_bytes(rows), reference_range_bytes(rows));
}

TEST(temp_mem, matches_galatic_range_formula) {
    for (uint rows = 0; rows < 257u; ++rows) {
        EXPECT_EQ(temp_mem_size_bytes(rows), reference_range_bytes(rows));
    }
}

SPLA_GTEST_MAIN
