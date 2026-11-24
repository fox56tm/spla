#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_mxm_work_split.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

using uint = spla::uint;

using namespace spla::cl_mxm;

static constexpr uint PATTERN = 0xABu;

static bool ensure_opencl() {
    auto* lib = spla::Library::get();
    if (lib->get_accelerator() != nullptr) {
        return true;
    }
    return lib->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           lib->get_accelerator() != nullptr;
}

struct BlockCase {
    std::vector<uint> offsets;
    uint              a_rows         = 0;
    uint              nnz            = 0;
    uint              nnz_per_block  = 8;
    uint              extra_padding  = 0;
    bool              provide_buffer = true;
};

struct RunResult {
    spla::Status      status;
    std::vector<uint> values;
};

static uint required_blocks(const BlockCase& test_case) {
    const uint blocks = test_case.nnz / test_case.nnz_per_block;
    return test_case.nnz % test_case.nnz_per_block ? blocks + 1 : blocks;
}

static std::vector<std::vector<uint>> allowed_writers(const BlockCase& test_case) {
    std::vector<std::vector<uint>> allowed(required_blocks(test_case) + 1);
    const int                      n = static_cast<int>(test_case.nnz_per_block);

    for (uint id = 0; id <= test_case.a_rows; ++id) {
        const int next = id < test_case.a_rows ? static_cast<int>(id + 1) : static_cast<int>(test_case.a_rows);
        const int a    = static_cast<int>(test_case.offsets[id]);
        const int b    = static_cast<int>(test_case.offsets[next]);

        int begin = a > 0 ? (a + n - 1) / n : 0;
        int end   = b > 0 ? (b - 1) / n : 0;
        for (; begin <= end; ++begin) {
            allowed[begin].push_back(id);
        }

        if (id == test_case.a_rows) {
            const int sentinel = b > 0 ? (b + n - 1) / n : 0;
            allowed[sentinel].push_back(test_case.a_rows - 1);
        }
    }

    return allowed;
}

static RunResult run_block_starts(const BlockCase& test_case) {
    auto* acc       = spla::get_acc_cl();
    auto& ctx       = acc->get_context();
    auto& queue     = acc->get_queue_default();
    auto* allocator = acc->get_alloc_tmp();

    cl::Buffer offsets(ctx,
                       CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                       sizeof(uint) * test_case.offsets.size(),
                       const_cast<uint*>(test_case.offsets.data()));

    WorkSplitInput input;
    input.offsets_a = offsets;
    input.a_rows    = test_case.a_rows;
    input.a_cols    = 4;
    input.b_rows    = 4;
    input.b_cols    = 2;
    input.nnz_a     = test_case.nnz;

    WorkSplitConfig config;
    config.threads        = 4;
    config.nnz_per_thread = 2;
    EXPECT_EQ(config.nnz_per_block(), test_case.nnz_per_block);

    WorkSplitState state;
    const auto     capacity = static_cast<std::size_t>(required_blocks(test_case)) + 2 + test_case.extra_padding;
    if (test_case.provide_buffer) {
        std::vector<uint> initial(capacity, PATTERN);
        state.block_starts = cl::Buffer(ctx,
                                        CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                        sizeof(uint) * capacity,
                                        initial.data());
    }

    const auto status = determine_block_starts(queue, input, config, state, allocator);
    queue.finish();

    std::vector<uint> values;
    if (status == spla::Status::Ok && state.block_starts.get() != nullptr) {
        const auto byte_size = state.block_starts.getInfo<CL_MEM_SIZE>();
        values.resize(byte_size / sizeof(uint));
        queue.enqueueReadBuffer(state.block_starts, CL_TRUE, 0, byte_size, values.data());
    }
    allocator->free_all();

    return {status, values};
}

static void expect_block_starts(const RunResult& result, const BlockCase& test_case) {
    ASSERT_EQ(result.status, spla::Status::Ok);

    const auto allowed = allowed_writers(test_case);
    ASSERT_GE(result.values.size(), allowed.size() + 1);
    for (std::size_t block = 0; block < allowed.size(); ++block) {
        EXPECT_NE(std::find(allowed[block].begin(), allowed[block].end(), result.values[block]),
                  allowed[block].end())
                << "block " << block;
    }
    for (std::size_t i = allowed.size() + 1; i < result.values.size(); ++i) {
        EXPECT_EQ(result.values[i], PATTERN) << "padding " << i;
    }
}

TEST(block_starts, spans_and_sentinel) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 3, 3, 9, 14};
    test_case.a_rows  = 4;
    test_case.nnz     = 14;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, single_long_row) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 20};
    test_case.a_rows  = 1;
    test_case.nnz     = 20;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, exact_boundaries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 8, 16};
    test_case.a_rows  = 2;
    test_case.nnz     = 16;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, empty_first_row_signed_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 5};
    test_case.a_rows  = 2;
    test_case.nnz     = 5;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, concurrent_writers_membership) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 0, 5};
    test_case.a_rows  = 3;
    test_case.nnz     = 5;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, zero_nnz_still_launches) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0};
    test_case.a_rows  = 1;
    test_case.nnz     = 0;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, zero_nnz_many_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 0};
    test_case.a_rows  = 2;
    test_case.nnz     = 0;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, extra_work_items_ignored) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets       = {0, 3};
    test_case.a_rows        = 1;
    test_case.nnz           = 3;
    test_case.extra_padding = 64;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, allocates_when_missing) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets        = {0, 3};
    test_case.a_rows         = 1;
    test_case.nnz            = 3;
    test_case.provide_buffer = false;

    const auto result = run_block_starts(test_case);
    ASSERT_EQ(result.status, spla::Status::Ok);
    ASSERT_GE(result.values.size(), 3u);
    EXPECT_EQ(result.values[0], 0u);
    EXPECT_EQ(result.values[1], 0u);
}

TEST(block_starts, invalid_dimensions_and_zero_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc = spla::get_acc_cl();

    WorkSplitInput input;
    input.offsets_a = cl::Buffer(acc->get_context(), CL_MEM_READ_ONLY, sizeof(uint) * 2);
    input.a_rows    = 1;
    input.a_cols    = 5;
    input.b_rows    = 4;
    input.b_cols    = 2;
    input.nnz_a     = 3;

    WorkSplitConfig config;
    config.threads        = 4;
    config.nnz_per_thread = 2;

    WorkSplitState state;
    EXPECT_EQ(determine_block_starts(acc->get_queue_default(), input, config, state, acc->get_alloc_tmp()),
              spla::Status::InvalidArgument);
    EXPECT_EQ(state.block_starts.get(), nullptr);

    input.a_rows    = 0;
    input.a_cols    = 4;
    input.offsets_a = cl::Buffer();
    EXPECT_EQ(determine_block_starts(acc->get_queue_default(), input, config, state, acc->get_alloc_tmp()),
              spla::Status::InvalidArgument);
    EXPECT_EQ(state.block_starts.get(), nullptr);
    acc->get_alloc_tmp()->free_all();
}

SPLA_GTEST_MAIN_WITH_FINALIZE
