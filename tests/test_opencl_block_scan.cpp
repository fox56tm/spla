#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_block_scan.hpp>
#include <opencl/generated/auto_work_distribution.hpp>

#include <algorithm>
#include <limits>
#include <string>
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

struct BlockScanRunResult {
    spla::Status     status;
    std::vector<int> output;
};

static BlockScanRunResult run_block_scan_case(const BlockScanConfig&  config,
                                              BlockScanOp             op,
                                              const std::vector<int>& values,
                                              std::size_t             value_slots  = 0,
                                              std::size_t             result_slots = 0) {
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t allocation_slots = value_slots == 0 ? config.size : value_slots;
    const std::size_t read_slots       = result_slots == 0 ? config.size : result_slots;

    std::vector<int>  host_values(allocation_slots, 0);
    const std::size_t copy_count = std::min(values.size(), allocation_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_values[i] = values[i];
    }

    cl::Buffer values_buffer(accelerator->get_context(),
                             CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                             allocation_slots * sizeof(int),
                             host_values.data());
    cl::Buffer result_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, read_slots * sizeof(int));

    BlockScanRunResult run;
    run.status = run_block_scan_int(queue, config, op, values_buffer, result_buffer);
    run.output.assign(config.size, 0);
    if (run.status == spla::Status::Ok) {
        queue.enqueueReadBuffer(result_buffer, CL_TRUE, 0, config.size * sizeof(int), run.output.data());
    }
    return run;
}

static std::vector<int> exclusive_sum(const std::vector<int>& values) {
    std::vector<int> result(values.size(), 0);
    for (std::size_t i = 1; i < values.size(); ++i) {
        result[i] = result[i - 1u] + values[i - 1u];
    }
    return result;
}

static std::vector<int> exclusive_max(const std::vector<int>& values) {
    std::vector<int> result(values.size(), std::numeric_limits<int>::min());
    for (std::size_t i = 1; i < values.size(); ++i) {
        result[i] = std::max(result[i - 1u], values[i - 1u]);
    }
    return result;
}

struct BlockScanUintRunResult {
    spla::Status      status;
    std::vector<uint> output;
};

static BlockScanUintRunResult run_block_scan_uint_case(const BlockScanConfig&   config,
                                                       BlockScanOp              op,
                                                       const std::vector<uint>& values) {
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();

    std::vector<uint> host_values = values;
    cl::Buffer        values_buffer(accelerator->get_context(),
                                    CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                    config.size * sizeof(uint),
                                    host_values.data());
    cl::Buffer        result_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, config.size * sizeof(uint));

    BlockScanUintRunResult run;
    run.status = run_block_scan_uint(queue, config, op, values_buffer, result_buffer);
    run.output.assign(config.size, 0u);
    if (run.status == spla::Status::Ok) {
        queue.enqueueReadBuffer(result_buffer, CL_TRUE, 0, config.size * sizeof(uint), run.output.data());
    }
    return run;
}

static std::vector<uint> exclusive_sum_uint(const std::vector<uint>& values) {
    std::vector<uint> result(values.size(), 0u);
    for (std::size_t i = 1; i < values.size(); ++i) {
        result[i] = result[i - 1u] + values[i - 1u];
    }
    return result;
}

static std::vector<uint> exclusive_max_uint(const std::vector<uint>& values) {
    std::vector<uint> result(values.size(), std::numeric_limits<uint>::min());
    for (std::size_t i = 1; i < values.size(); ++i) {
        result[i] = std::max(result[i - 1u], values[i - 1u]);
    }
    return result;
}

TEST(block_scan, sum_multiple_items_per_thread) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig config{4u, 16u};
    std::vector<int>      values(16u);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int>(i + 1u);
    }

    const BlockScanRunResult run = run_block_scan_case(config, BlockScanOp::Sum, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, exclusive_sum(values));
}

TEST(block_scan, max_multiple_items_per_thread) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig  config{4u, 16u};
    const std::vector<int> values = {3, -2, 7, 0, 5, -9, 4, 6, -1, 8, 2, -4, 10, 1, -6, 9};

    const BlockScanRunResult run = run_block_scan_case(config, BlockScanOp::Max, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, exclusive_max(values));
}

TEST(block_scan, sum_uint) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig config{4u, 16u};
    std::vector<uint>     values(16u);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<uint>(i + 1u);
    }

    const BlockScanUintRunResult run = run_block_scan_uint_case(config, BlockScanOp::Sum, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, exclusive_sum_uint(values));
}

TEST(block_scan, max_uint) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig   config{4u, 16u};
    const std::vector<uint> values = {3u, 0u, 7u, 12u, 5u, 18u, 4u, 6u,
                                      1u, 8u, 2u, 20u, 10u, 11u, 9u, 15u};

    const BlockScanUintRunResult run = run_block_scan_uint_case(config, BlockScanOp::Max, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, exclusive_max_uint(values));
}

TEST(block_scan, large_size) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig config{8u, 64u};
    std::vector<int>      values(64u);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int>((i % 7u) + 1u);
    }

    const BlockScanRunResult run = run_block_scan_case(config, BlockScanOp::Sum, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, exclusive_sum(values));
}

TEST(block_scan, config_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{4u, 16u}), spla::Status::Ok);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{0u, 16u}), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{3u, 16u}), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{4u, 0u}), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{4u, 15u}), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{8u, 4u}), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_block_scan_config(BlockScanConfig{4u, 18u}), spla::Status::InvalidArgument);
}

TEST(block_scan, buffer_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const BlockScanConfig  config{4u, 16u};
    const std::vector<int> values(16u, 1);

    EXPECT_EQ(run_block_scan_case(config, BlockScanOp::Sum, values, 15u).status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_block_scan_case(config, BlockScanOp::Sum, values, 16u, 15u).status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_block_scan_case(config, static_cast<BlockScanOp>(7), values).status,
              spla::Status::InvalidArgument);
}

TEST(block_scan, work_distribution_uses_shared_scan) {
    const std::string source = source_work_distribution;

    EXPECT_EQ(source.find("WD_SCAN_TREE"), std::string::npos);
    EXPECT_EQ(source.find("SPLA_BLOCK_SCAN_TREE"), std::string::npos);
    EXPECT_NE(source.find("SPLA_DEFINE_BLOCK_SCAN_SCALAR"), std::string::npos);
    EXPECT_NE(source.find("spla_block_scan_sum_int"), std::string::npos);
    EXPECT_NE(source.find("spla_block_scan_max_int"), std::string::npos);
    EXPECT_NE(source.find("spla_block_scan_sum_uint"), std::string::npos);
    EXPECT_NE(source.find("spla_block_scan_max_uint"), std::string::npos);
}

TEST(block_scan, single_item_per_thread_and_raking_multilevel) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL is not available";
    }

    for (const uint threads : {16u, 32u, 64u, 128u}) {
        const BlockScanConfig config{threads, threads};
        std::vector<int>      values(threads);
        for (uint i = 0; i < threads; ++i) {
            values[i] = static_cast<int>((i % 7u) + 1u);
        }

        const BlockScanRunResult sum_run = run_block_scan_case(config, BlockScanOp::Sum, values);
        ASSERT_EQ(sum_run.status, spla::Status::Ok);
        EXPECT_EQ(sum_run.output, exclusive_sum(values));

        const BlockScanRunResult max_run = run_block_scan_case(config, BlockScanOp::Max, values);
        ASSERT_EQ(max_run.status, spla::Status::Ok);
        EXPECT_EQ(max_run.output, exclusive_max(values));
    }
}

TEST(block_scan, subgroup_detection_and_program_builder) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL is not available";
    }

    auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);
    EXPECT_GE(accelerator->get_opencl_c_major(), 1u);

    static const char* kProbeSource = R"(
        __kernel void probe_subgroups(__global int* out) {
            out[0] = SPLA_HAS_SUBGROUPS;
        }
    )";

    spla::CLProgramBuilder builder;
    builder.set_name("probe_subgroups_default")
            .set_source(kProbeSource)
            .acquire();

    auto&      queue = accelerator->get_queue_default();
    cl::Buffer out_buf(accelerator->get_context(), CL_MEM_WRITE_ONLY, sizeof(int));
    auto       kernel = builder.make_kernel("probe_subgroups");
    kernel.setArg(0, out_buf);
    queue.enqueueNDRangeKernel(kernel, cl::NDRange(), cl::NDRange(1), cl::NDRange(1));

    int has_subgroups_flag = -1;
    queue.enqueueReadBuffer(out_buf, CL_TRUE, 0, sizeof(int), &has_subgroups_flag);
    EXPECT_EQ(has_subgroups_flag, accelerator->has_subgroups() ? 1 : 0);

    spla::CLProgramBuilder fallback_builder;
    fallback_builder.set_name("probe_subgroups_fallback")
            .add_define("SPLA_HAS_SUBGROUPS", 0)
            .set_source(kProbeSource)
            .acquire();

    auto fallback_kernel = fallback_builder.make_kernel("probe_subgroups");
    fallback_kernel.setArg(0, out_buf);
    queue.enqueueNDRangeKernel(fallback_kernel, cl::NDRange(), cl::NDRange(1), cl::NDRange(1));
    queue.enqueueReadBuffer(out_buf, CL_TRUE, 0, sizeof(int), &has_subgroups_flag);
    EXPECT_EQ(has_subgroups_flag, 0);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
