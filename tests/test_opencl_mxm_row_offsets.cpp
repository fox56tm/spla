#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_mxm_row_offsets.hpp>

#include <cstddef>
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

static std::vector<uint> reference_offsets(const std::vector<uint>& counts) {
    std::vector<uint> offsets(counts.size(), 0u);
    for (std::size_t i = 1u; i < counts.size(); ++i) {
        offsets[i] = offsets[i - 1u] + counts[i - 1u];
    }
    return offsets;
}

struct RunResult {
    spla::Status      status;
    std::vector<uint> output;
};

static RunResult run_case(const std::vector<uint>& counts, std::size_t extra_slots = 0u) {
    auto* acc       = spla::get_acc_cl();
    auto& queue     = acc->get_queue_default();
    auto* allocator = acc->get_alloc_tmp();

    std::vector<uint> host(counts.size() + extra_slots, 0u);
    for (std::size_t i = 0u; i < counts.size(); ++i) {
        host[i] = counts[i];
    }

    cl::Buffer buffer(acc->get_context(),
                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                      host.size() * sizeof(uint),
                      host.data());

    const spla::Status status =
            compute_row_offsets(queue, buffer, static_cast<uint>(counts.size() - 1u), allocator);

    std::vector<uint> output(counts.size(), 0u);
    if (status == spla::Status::Ok) {
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, counts.size() * sizeof(uint), output.data());
    }
    allocator->free_all();
    return RunResult{status, output};
}

TEST(row_offsets, counts_to_offsets_with_zero_sentinel) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<uint> counts{3u, 0u, 2u, 1u, 0u, 0u};
    const RunResult         run = run_case(counts);

    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, reference_offsets(counts));
    EXPECT_EQ(run.output.back(), 6u);
}

TEST(row_offsets, spans_multiple_scan_groups) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    std::vector<uint> counts(2001u, 0u);
    for (std::size_t i = 0u; i + 1u < counts.size(); ++i) {
        counts[i] = i % 17u == 0u ? 3u : 1u;
    }

    const RunResult run = run_case(counts);

    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, reference_offsets(counts));
    EXPECT_EQ(run.output.back(), 2000u + 2u * 118u);
}

TEST(row_offsets, zero_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<uint> counts{0u};
    const RunResult         run = run_case(counts, 4u);

    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, reference_offsets(counts));
}

TEST(row_offsets, nonzero_sentinel_does_not_affect_offsets) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<uint> counts{1u, 2u, 7u};
    const RunResult         run = run_case(counts);

    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, reference_offsets(counts));
    EXPECT_EQ(run.output.back(), 3u);
}

TEST(row_offsets, invalid_arguments) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc       = spla::get_acc_cl();
    auto& queue     = acc->get_queue_default();
    auto* allocator = acc->get_alloc_tmp();

    const std::vector<uint> counts{1u, 2u, 0u};
    cl::Buffer              buffer(acc->get_context(),
                                   CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   counts.size() * sizeof(uint),
                                   const_cast<uint*>(counts.data()));

    EXPECT_EQ(compute_row_offsets(queue, buffer, 2u, nullptr), spla::Status::InvalidArgument);

    cl::Buffer null_buffer;
    EXPECT_EQ(compute_row_offsets(queue, null_buffer, 2u, allocator), spla::Status::InvalidArgument);

    std::vector<uint> small_counts(3u, 0u);
    cl::Buffer        small_buffer(acc->get_context(),
                                   CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   small_counts.size() * sizeof(uint),
                                   small_counts.data());
    EXPECT_EQ(compute_row_offsets(queue, small_buffer, 3u, allocator), spla::Status::InvalidArgument);

    const uint max_int = static_cast<uint>(std::numeric_limits<int>::max());
    EXPECT_EQ(compute_row_offsets(queue, buffer, max_int, allocator), spla::Status::InvalidArgument);

    allocator->free_all();
}

SPLA_GTEST_MAIN_WITH_FINALIZE
