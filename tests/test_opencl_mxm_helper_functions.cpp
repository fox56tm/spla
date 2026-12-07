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

#include <opencl/cl_mxm_helper_functions.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_helper_functions.hpp>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

using uint = spla::uint;
using spla::CLProgramBuilder;
using spla::Status;

namespace cl_mxm = spla::cl_mxm;

namespace {

    constexpr uint kValueCount = 8u;
    constexpr uint kWarpSize   = 32u;

    std::size_t local_1warp() {
        return kWarpSize;
    }

    std::size_t local_4warps() {
        return static_cast<std::size_t>(kWarpSize) * 4u;
    }

    const char kScalarKernelSource[] = R"(
__kernel void spla_mxm_scalar_update_kernel(__global UPDATE_VALUE_TYPE* g_min,
                                            __global UPDATE_VALUE_TYPE* g_max) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint gid  = (uint) get_global_id(0);
    const uint lid  = (uint) get_local_id(0);
    const uint lane = lid % MXM_WARP_SIZE;

    UPDATE_VALUE_TYPE min_value = 1000u + ((gid * 37u) % 4096u);
    UPDATE_VALUE_TYPE max_value = min_value;
    if (lane == 0u) {
        min_value = 0xffffffffu;
        max_value = 0u;
    }

    spla_mxm_update_min_value_global(g_min, min_value, scratch);
    spla_mxm_update_max_value_global(g_max, max_value, scratch);
}

__kernel void spla_mxm_scalar_lane_boundary_kernel(__global UPDATE_VALUE_TYPE* g_min,
                                                   __global UPDATE_VALUE_TYPE* g_max) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint lid = (uint) get_local_id(0);

    UPDATE_VALUE_TYPE min_value = 1000u + lid;
    UPDATE_VALUE_TYPE max_value = min_value;
    if (lid == 0u) {
        min_value = 0xffffffffu;
        max_value = 0u;
    }
    if (lid == 8u) {
        min_value = 1u;
        max_value = 0xffffffffu;
    }
    if (lid == 16u) {
        min_value = 2u;
        max_value = 0xfffffffeu;
    }
    if (lid == 24u) {
        min_value = 3u;
        max_value = 0xfffffffdu;
    }

    spla_mxm_update_min_value_global(g_min, min_value, scratch);
    spla_mxm_update_max_value_global(g_max, max_value, scratch);
}
)";

    const char kArrayKernelSource[] = R"(
__kernel void spla_mxm_array_min_kernel(__global UPDATE_VALUE_TYPE* g_min, const int num) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
    }
    values[UPDATE_VALUE_COUNT - 1u] = 1u;
    spla_mxm_update_min_value_array_global(g_min, values, num, scratch);
}

__kernel void spla_mxm_array_max_kernel(__global UPDATE_VALUE_TYPE* g_max, const int num) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
    }
    values[UPDATE_VALUE_COUNT - 1u] = 0xffffffffu;
    spla_mxm_update_max_value_array_global(g_max, values, num, scratch);
}

__kernel void spla_mxm_array_min_full_kernel(__global UPDATE_VALUE_TYPE* g_min) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
    }
    values[UPDATE_VALUE_COUNT - 1u] = 1u;
    spla_mxm_update_min_value_array_full_global(g_min, values, scratch);
}

__kernel void spla_mxm_array_max_full_kernel(__global UPDATE_VALUE_TYPE* g_max) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
    }
    values[UPDATE_VALUE_COUNT - 1u] = 0xffffffffu;
    spla_mxm_update_max_value_array_full_global(g_max, values, scratch);
}
)";

    const char kLocalKernelSource[] = R"(
__kernel void spla_mxm_local_scalar_update_kernel(__global UPDATE_VALUE_TYPE* g_min,
                                                  __global UPDATE_VALUE_TYPE* g_max) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    __local UPDATE_VALUE_TYPE         acc_min;
    __local UPDATE_VALUE_TYPE         acc_max;
    const uint lid = (uint) get_local_id(0);
    if (lid == 0u) {
        acc_min = 0xffffffffu;
        acc_max = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE min_value = 1000u + ((gid * 37u) % 4096u);
    UPDATE_VALUE_TYPE max_value = min_value;
    if (lid % MXM_WARP_SIZE == 0u) {
        min_value = 0xffffffffu;
        max_value = 0u;
    }

    spla_mxm_update_min_value_local(&acc_min, min_value, scratch);
    spla_mxm_update_max_value_local(&acc_max, max_value, scratch);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        const uint group = (uint) get_group_id(0);
        g_min[group]     = acc_min;
        g_max[group]     = acc_max;
    }
}

__kernel void spla_mxm_local_array_update_kernel(__global UPDATE_VALUE_TYPE* g_min,
                                                 __global UPDATE_VALUE_TYPE* g_max,
                                                 const UPDATE_VALUE_TYPE     initial_min,
                                                 const UPDATE_VALUE_TYPE     initial_max,
                                                 const int                   num) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    __local UPDATE_VALUE_TYPE         acc_min;
    __local UPDATE_VALUE_TYPE         acc_max;
    const uint lid = (uint) get_local_id(0);
    if (lid == 0u) {
        acc_min = initial_min;
        acc_max = initial_max;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE min_values[UPDATE_VALUE_COUNT];
    UPDATE_VALUE_TYPE max_values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        min_values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
        max_values[i] = min_values[i];
    }
    min_values[UPDATE_VALUE_COUNT - 1u] = 1u;
    max_values[UPDATE_VALUE_COUNT - 1u] = 0xffffffffu;

    spla_mxm_update_min_value_array_local(&acc_min, min_values, num, scratch);
    spla_mxm_update_max_value_array_local(&acc_max, max_values, num, scratch);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        const uint group = (uint) get_group_id(0);
        g_min[group]     = acc_min;
        g_max[group]     = acc_max;
    }
}

__kernel void spla_mxm_local_array_full_kernel(__global UPDATE_VALUE_TYPE* g_min,
                                               __global UPDATE_VALUE_TYPE* g_max,
                                               const UPDATE_VALUE_TYPE     initial_min,
                                               const UPDATE_VALUE_TYPE     initial_max) {
    volatile __local UPDATE_VALUE_TYPE scratch[LM_SIZE(MXM_WARP_SIZE * 4u)];
    __local UPDATE_VALUE_TYPE         acc_min;
    __local UPDATE_VALUE_TYPE         acc_max;
    const uint lid = (uint) get_local_id(0);
    if (lid == 0u) {
        acc_min = initial_min;
        acc_max = initial_max;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint gid = (uint) get_global_id(0);
    UPDATE_VALUE_TYPE min_values[UPDATE_VALUE_COUNT];
    UPDATE_VALUE_TYPE max_values[UPDATE_VALUE_COUNT];
    for (uint i = 0u; i < UPDATE_VALUE_COUNT; ++i) {
        min_values[i] = 1000u + ((gid * 17u + i * 53u) % 4096u);
        max_values[i] = min_values[i];
    }
    min_values[UPDATE_VALUE_COUNT - 1u] = 1u;
    max_values[UPDATE_VALUE_COUNT - 1u] = 0xffffffffu;

    spla_mxm_update_min_value_array_full_local(&acc_min, min_values, scratch);
    spla_mxm_update_max_value_array_full_local(&acc_max, max_values, scratch);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        const uint group = (uint) get_group_id(0);
        g_min[group]     = acc_min;
        g_max[group]     = acc_max;
    }
}
)";

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return true;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == Status::Ok &&
               library->get_accelerator() != nullptr;
    }

    cl_mxm::HelperFunctionsConfig make_config() {
        cl_mxm::HelperFunctionsConfig config;
        config.value_type  = spla::UINT;
        config.value_count = kValueCount;
        return config;
    }

    cl::Kernel make_kernel(const cl_mxm::HelperFunctionsConfig& config, const char* source, const char* name) {
        const std::string program_source = std::string(source_mxm_helper_functions) + source;
        CLProgramBuilder  builder;
        builder.add_define("LM_NUM_MEM_BANKS", static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()));
        cl_mxm::setup_mxm_helper_functions_builder(builder, config)
                .set_name(name)
                .set_source(program_source.c_str())
                .acquire();
        return builder.make_kernel(name);
    }

    cl::Buffer make_buffer(cl::CommandQueue& queue, const uint initial) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          sizeof(uint),
                          const_cast<uint*>(&initial));
    }

    uint read_value(cl::CommandQueue& queue, cl::Buffer& buffer) {
        uint value = 0u;
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, sizeof(uint), &value);
        return value;
    }

    uint scalar_min_value(const uint gid) {
        return 1000u + ((gid * 37u) % 4096u);
    }

    uint array_value(const uint gid, const uint index) {
        return 1000u + ((gid * 17u + index * 53u) % 4096u);
    }

    struct ScalarResult {
        uint min;
        uint max;
    };

    struct LocalResult {
        std::vector<uint> min;
        std::vector<uint> max;
    };

    ScalarResult run_scalar_case(const std::size_t local_size,
                                 const std::size_t groups,
                                 const char*       kernel_name = "spla_mxm_scalar_update_kernel") {
        auto& queue  = spla::get_acc_cl()->get_queue_default();
        auto  g_min  = make_buffer(queue, std::numeric_limits<uint>::max());
        auto  g_max  = make_buffer(queue, 0u);
        auto  kernel = make_kernel(make_config(), kScalarKernelSource, kernel_name);
        kernel.setArg(0, g_min);
        kernel.setArg(1, g_max);
        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(local_size * groups),
                                   cl::NDRange(local_size));

        return ScalarResult{read_value(queue, g_min), read_value(queue, g_max)};
    }

    uint run_array_case(const char*       kernel_name,
                        const uint        initial,
                        const int         num,
                        const bool        full,
                        const std::size_t local_size,
                        const std::size_t groups) {
        auto& queue  = spla::get_acc_cl()->get_queue_default();
        auto  value  = make_buffer(queue, initial);
        auto  kernel = make_kernel(make_config(), kArrayKernelSource, kernel_name);
        kernel.setArg(0, value);
        if (!full) {
            kernel.setArg(1, num);
        }
        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(local_size * groups),
                                   cl::NDRange(local_size));
        return read_value(queue, value);
    }

    cl::Buffer make_buffer(cl::CommandQueue& queue, const std::vector<uint>& initial) {
        return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                          CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          initial.size() * sizeof(uint),
                          const_cast<uint*>(initial.data()));
    }

    std::vector<uint> read_values(cl::CommandQueue& queue, cl::Buffer& buffer, const std::size_t count) {
        std::vector<uint> values(count);
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, count * sizeof(uint), values.data());
        return values;
    }

    LocalResult run_local_scalar_case(const std::size_t local_size, const std::size_t groups) {
        auto& queue  = spla::get_acc_cl()->get_queue_default();
        auto  g_min  = make_buffer(queue, std::vector<uint>(groups, std::numeric_limits<uint>::max()));
        auto  g_max  = make_buffer(queue, std::vector<uint>(groups, 0u));
        auto  kernel = make_kernel(make_config(), kLocalKernelSource, "spla_mxm_local_scalar_update_kernel");
        kernel.setArg(0, g_min);
        kernel.setArg(1, g_max);
        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(local_size * groups),
                                   cl::NDRange(local_size));

        return LocalResult{read_values(queue, g_min, groups), read_values(queue, g_max, groups)};
    }

    LocalResult run_local_array_case(const char*       kernel_name,
                                     const uint        initial_min,
                                     const uint        initial_max,
                                     const int         num,
                                     const bool        full,
                                     const std::size_t local_size,
                                     const std::size_t groups) {
        auto& queue  = spla::get_acc_cl()->get_queue_default();
        auto  g_min  = make_buffer(queue, std::vector<uint>(groups, initial_min));
        auto  g_max  = make_buffer(queue, std::vector<uint>(groups, initial_max));
        auto  kernel = make_kernel(make_config(), kLocalKernelSource, kernel_name);
        kernel.setArg(0, g_min);
        kernel.setArg(1, g_max);
        kernel.setArg(2, initial_min);
        kernel.setArg(3, initial_max);
        if (!full) {
            kernel.setArg(4, num);
        }
        queue.enqueueNDRangeKernel(kernel,
                                   cl::NullRange,
                                   cl::NDRange(local_size * groups),
                                   cl::NDRange(local_size));

        return LocalResult{read_values(queue, g_min, groups), read_values(queue, g_max, groups)};
    }

    uint expected_scalar_min_for_group(const std::size_t local_size, const std::size_t group) {
        uint result = std::numeric_limits<uint>::max();
        for (std::size_t lane = 1u; lane < local_size; ++lane) {
            if (lane % kWarpSize == 0u) {
                continue;
            }
            result = std::min(result, scalar_min_value(static_cast<uint>(group * local_size + lane)));
        }
        return result;
    }

    uint expected_scalar_max_for_group(const std::size_t local_size, const std::size_t group) {
        uint result = 0u;
        for (std::size_t lane = 1u; lane < local_size; ++lane) {
            if (lane % kWarpSize == 0u) {
                continue;
            }
            result = std::max(result, scalar_min_value(static_cast<uint>(group * local_size + lane)));
        }
        return result;
    }

    uint expected_scalar_min(const std::size_t local_size, const std::size_t groups) {
        uint result = std::numeric_limits<uint>::max();
        for (std::size_t group = 0u; group < groups; ++group) {
            result = std::min(result, expected_scalar_min_for_group(local_size, group));
        }
        return result;
    }

    uint expected_scalar_max(const std::size_t local_size, const std::size_t groups) {
        uint result = 0u;
        for (std::size_t group = 0u; group < groups; ++group) {
            result = std::max(result, expected_scalar_max_for_group(local_size, group));
        }
        return result;
    }

    uint expected_array_min_for_group(const int         num,
                                      const std::size_t local_size,
                                      const std::size_t group,
                                      const bool        full) {
        uint      result = std::numeric_limits<uint>::max();
        const int count  = full ? static_cast<int>(kValueCount) : num;
        for (std::size_t item = 0u; item < local_size; ++item) {
            const uint gid = static_cast<uint>(group * local_size + item);
            for (int i = 0; i < count; ++i) {
                const uint index = static_cast<uint>(i);
                const uint value = index == kValueCount - 1u ? 1u : array_value(gid, index);
                result           = std::min(result, value);
            }
        }
        return result;
    }

    uint expected_array_max_for_group(const int         num,
                                      const std::size_t local_size,
                                      const std::size_t group,
                                      const bool        full) {
        uint      result = 0u;
        const int count  = full ? static_cast<int>(kValueCount) : num;
        for (std::size_t item = 0u; item < local_size; ++item) {
            const uint gid = static_cast<uint>(group * local_size + item);
            for (int i = 0; i < count; ++i) {
                const uint index = static_cast<uint>(i);
                const uint value =
                        index == kValueCount - 1u ? std::numeric_limits<uint>::max() : array_value(gid, index);
                result = std::max(result, value);
            }
        }
        return result;
    }

    uint expected_array_min(const int num, const std::size_t local_size, const std::size_t groups, const bool full) {
        uint result = std::numeric_limits<uint>::max();
        for (std::size_t group = 0u; group < groups; ++group) {
            result = std::min(result, expected_array_min_for_group(num, local_size, group, full));
        }
        return result;
    }

    uint expected_array_max(const int num, const std::size_t local_size, const std::size_t groups, const bool full) {
        uint result = 0u;
        for (std::size_t group = 0u; group < groups; ++group) {
            result = std::max(result, expected_array_max_for_group(num, local_size, group, full));
        }
        return result;
    }

}// namespace

TEST(mxm_helper_functions, generated_source_has_no_kernel) {
    const std::string src(source_mxm_helper_functions);
    const std::size_t k_pos = src.find("__kernel");
    if (k_pos != std::string::npos) {
        EXPECT_NE(src.find("SPLA_REDUCE_ENABLE_KERNELS"), std::string::npos);
        if (ensure_opencl()) {
            CLProgramBuilder builder;
            builder.add_define("LM_NUM_MEM_BANKS", static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()));
            cl_mxm::setup_mxm_helper_functions_builder(builder, make_config()).acquire();
            EXPECT_EQ(builder.get_program()->get_program().getInfo<CL_PROGRAM_NUM_KERNELS>(), 0u);
        }
    }
}

TEST(mxm_helper_functions, host_wrapper_validation) {
    cl_mxm::HelperFunctionsConfig config;
    EXPECT_EQ(cl_mxm::validate_mxm_helper_functions_config(config), Status::InvalidArgument);

    config = make_config();
    EXPECT_EQ(cl_mxm::validate_mxm_helper_functions_config(config), Status::Ok);

    config.value_count = 0u;
    EXPECT_EQ(cl_mxm::validate_mxm_helper_functions_config(config), Status::InvalidArgument);

    config            = make_config();
    config.value_type = spla::FLOAT;
    EXPECT_EQ(cl_mxm::validate_mxm_helper_functions_config(config), Status::InvalidArgument);

    config             = make_config();
    config.value_count = 9u;
    EXPECT_EQ(cl_mxm::validate_mxm_helper_functions_config(config), Status::InvalidArgument);
}

TEST(mxm_helper_functions, host_wrapper_builder) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    CLProgramBuilder builder;
    builder.add_define("LM_NUM_MEM_BANKS", static_cast<int>(spla::get_acc_cl()->get_num_of_mem_banks()));
    cl_mxm::setup_mxm_helper_functions_builder(builder, make_config()).acquire();
    const auto& program = builder.get_program();
    ASSERT_TRUE(program);
    ASSERT_EQ(program->get_defines_count(), 3u);
    EXPECT_EQ(program->get_define(0).first, "LM_NUM_MEM_BANKS");
    EXPECT_EQ(program->get_define(1).first, "UPDATE_VALUE_TYPE");
    EXPECT_EQ(program->get_define(1).second, "uint");
    EXPECT_EQ(program->get_define(2).first, "UPDATE_VALUE_COUNT");
    EXPECT_EQ(program->get_define(2).second, "8");
    EXPECT_NE(program->get_source().find(source_mxm_helper_functions), std::string::npos);
}

TEST(mxm_helper_functions, scalar_update_single_warp) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result = run_scalar_case(local_1warp(), 1u);
    EXPECT_EQ(result.min, expected_scalar_min(local_1warp(), 1u));
    EXPECT_EQ(result.max, expected_scalar_max(local_1warp(), 1u));
}

TEST(mxm_helper_functions, scalar_update_multiple_warps_and_groups) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result = run_scalar_case(local_4warps(), 2u);
    EXPECT_EQ(result.min, expected_scalar_min(local_4warps(), 2u));
    EXPECT_EQ(result.max, expected_scalar_max(local_4warps(), 2u));
}

TEST(mxm_helper_functions, scalar_update_uses_fixed_32_lane_boundaries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result = run_scalar_case(local_1warp(), 1u, "spla_mxm_scalar_lane_boundary_kernel");
    EXPECT_EQ(result.min, 1u);
    EXPECT_EQ(result.max, 0xffffffffu);
}

TEST(mxm_helper_functions, array_update_all_items) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto min = run_array_case("spla_mxm_array_min_kernel",
                                    std::numeric_limits<uint>::max(),
                                    kValueCount,
                                    false,
                                    local_4warps(),
                                    2u);
    const auto max = run_array_case("spla_mxm_array_max_kernel",
                                    0u,
                                    kValueCount,
                                    false,
                                    local_4warps(),
                                    2u);

    EXPECT_EQ(min, expected_array_min(kValueCount, local_4warps(), 2u, false));
    EXPECT_EQ(max, expected_array_max(kValueCount, local_4warps(), 2u, false));
}

TEST(mxm_helper_functions, array_update_partial_items_ignores_tail) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const int  num = static_cast<int>(kValueCount) - 1;
    const auto min = run_array_case("spla_mxm_array_min_kernel",
                                    std::numeric_limits<uint>::max(),
                                    num,
                                    false,
                                    local_1warp(),
                                    1u);
    const auto max = run_array_case("spla_mxm_array_max_kernel",
                                    0u,
                                    num,
                                    false,
                                    local_1warp(),
                                    1u);

    EXPECT_EQ(min, expected_array_min(num, local_1warp(), 1u, false));
    EXPECT_EQ(max, expected_array_max(num, local_1warp(), 1u, false));
}

TEST(mxm_helper_functions, array_update_negative_num_folds_nothing) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto min = run_array_case("spla_mxm_array_min_kernel", 42u, -1, false, local_1warp(), 1u);
    const auto max = run_array_case("spla_mxm_array_max_kernel", 42u, -1, false, local_1warp(), 1u);

    EXPECT_EQ(min, 42u);
    EXPECT_EQ(max, 42u);
}

TEST(mxm_helper_functions, array_update_seeds_from_shared_value) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const int  num = static_cast<int>(kValueCount) - 1;
    const auto min = run_array_case("spla_mxm_array_min_kernel", 1u, num, false, local_1warp(), 1u);
    const auto max = run_array_case("spla_mxm_array_max_kernel",
                                    std::numeric_limits<uint>::max(),
                                    num,
                                    false,
                                    local_1warp(),
                                    1u);

    EXPECT_EQ(min, 1u);
    EXPECT_EQ(max, std::numeric_limits<uint>::max());
}

TEST(mxm_helper_functions, array_full_wrappers) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto min = run_array_case("spla_mxm_array_min_full_kernel",
                                    std::numeric_limits<uint>::max(),
                                    kValueCount,
                                    true,
                                    local_4warps(),
                                    1u);
    const auto max = run_array_case("spla_mxm_array_max_full_kernel",
                                    0u,
                                    kValueCount,
                                    true,
                                    local_4warps(),
                                    1u);

    EXPECT_EQ(min, expected_array_min(kValueCount, local_4warps(), 1u, true));
    EXPECT_EQ(max, expected_array_max(kValueCount, local_4warps(), 1u, true));
}

TEST(mxm_helper_functions, local_scalar_update_per_workgroup) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result = run_local_scalar_case(local_4warps(), 2u);
    ASSERT_EQ(result.min.size(), 2u);
    ASSERT_EQ(result.max.size(), 2u);
    for (std::size_t group = 0u; group < 2u; ++group) {
        EXPECT_EQ(result.min[group], expected_scalar_min_for_group(local_4warps(), group));
        EXPECT_EQ(result.max[group], expected_scalar_max_for_group(local_4warps(), group));
    }
}

TEST(mxm_helper_functions, local_array_update_partial_items_per_workgroup) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const int  num    = static_cast<int>(kValueCount) - 1;
    const auto result = run_local_array_case("spla_mxm_local_array_update_kernel",
                                             std::numeric_limits<uint>::max(),
                                             0u,
                                             num,
                                             false,
                                             local_4warps(),
                                             2u);
    ASSERT_EQ(result.min.size(), 2u);
    ASSERT_EQ(result.max.size(), 2u);
    for (std::size_t group = 0u; group < 2u; ++group) {
        EXPECT_EQ(result.min[group], expected_array_min_for_group(num, local_4warps(), group, false));
        EXPECT_EQ(result.max[group], expected_array_max_for_group(num, local_4warps(), group, false));
    }
}

TEST(mxm_helper_functions, local_array_update_negative_num_folds_nothing) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result =
            run_local_array_case("spla_mxm_local_array_update_kernel", 42u, 42u, -1, false, local_1warp(), 1u);
    ASSERT_EQ(result.min.size(), 1u);
    ASSERT_EQ(result.max.size(), 1u);
    EXPECT_EQ(result.min[0], 42u);
    EXPECT_EQ(result.max[0], 42u);
}

TEST(mxm_helper_functions, local_array_update_seeds_from_local_accumulator) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const int  num    = static_cast<int>(kValueCount) - 1;
    const auto result = run_local_array_case("spla_mxm_local_array_update_kernel",
                                             1u,
                                             std::numeric_limits<uint>::max(),
                                             num,
                                             false,
                                             local_1warp(),
                                             1u);
    ASSERT_EQ(result.min.size(), 1u);
    ASSERT_EQ(result.max.size(), 1u);
    EXPECT_EQ(result.min[0], 1u);
    EXPECT_EQ(result.max[0], std::numeric_limits<uint>::max());
}

TEST(mxm_helper_functions, local_array_full_wrappers) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto result = run_local_array_case("spla_mxm_local_array_full_kernel",
                                             std::numeric_limits<uint>::max(),
                                             0u,
                                             kValueCount,
                                             true,
                                             local_4warps(),
                                             2u);
    ASSERT_EQ(result.min.size(), 2u);
    ASSERT_EQ(result.max.size(), 2u);
    for (std::size_t group = 0u; group < 2u; ++group) {
        EXPECT_EQ(result.min[group], expected_array_min_for_group(kValueCount, local_4warps(), group, true));
        EXPECT_EQ(result.max[group], expected_array_max_for_group(kValueCount, local_4warps(), group, true));
    }
}

SPLA_GTEST_MAIN_WITH_FINALIZE
