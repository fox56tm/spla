#ifndef SPLA_CL_MXM_WORK_SPLIT_HPP
#define SPLA_CL_MXM_WORK_SPLIT_HPP

#include <core/common.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_work_split.hpp>

#include <spla/config.hpp>

#include <limits>

namespace spla {
    namespace cl_mxm {

        struct WorkSplitConfig {
            uint threads                    = 128;
            uint nnz_per_thread             = 2;
            uint input_elements_per_thread  = 2;
            uint retain_elements_per_thread = 1;

            uint nnz_per_block() const { return threads * nnz_per_thread; }

            uint combine_elements() const {
                return input_elements_per_thread + retain_elements_per_thread;
            }

            uint out_block_size() const { return combine_elements() * threads; }

            uint long_row_cutoff() const { return out_block_size() / 2; }
        };

        struct WorkSplitInput {
            cl::Buffer offsets_a;
            cl::Buffer indices_a;
            cl::Buffer values_a;
            cl::Buffer offsets_b;
            cl::Buffer indices_b;
            cl::Buffer values_b;

            uint a_rows = 0;
            uint a_cols = 0;
            uint b_rows = 0;
            uint b_cols = 0;
            uint nnz_a  = 0;
        };

        struct WorkSplitState {
            cl::Buffer block_starts;
        };

        static inline Status determine_block_starts(cl::CommandQueue&      queue,
                                                    const WorkSplitInput&  input,
                                                    const WorkSplitConfig& config,
                                                    WorkSplitState&        state,
                                                    CLAlloc*               allocator) {
            if (allocator == nullptr || input.a_rows == 0 || input.a_cols != input.b_rows ||
                config.threads == 0 || config.nnz_per_thread == 0 ||
                input.nnz_a > static_cast<uint>(std::numeric_limits<int>::max()) ||
                input.offsets_a.get() == nullptr) {
                return Status::InvalidArgument;
            }

            const uint nnz_per_block   = config.nnz_per_block();
            const uint required_blocks = div_up(input.nnz_a, nnz_per_block);
            const auto block_bytes     = static_cast<std::size_t>(required_blocks + 2) * sizeof(uint);
            const auto offset_bytes    = (static_cast<std::size_t>(input.a_rows) + 1) * sizeof(uint);

            if (input.offsets_a.getInfo<CL_MEM_SIZE>() < offset_bytes) {
                return Status::InvalidArgument;
            }

            if (state.block_starts.get() == nullptr) {
                state.block_starts = allocator->alloc(block_bytes);
            }
            if (state.block_starts.get() == nullptr ||
                state.block_starts.getInfo<CL_MEM_SIZE>() < block_bytes) {
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            builder.set_name("mxm_work_split")
                    .add_define("NNZ_PER_BLOCK", static_cast<int>(nnz_per_block))
                    .set_source(source_mxm_work_split)
                    .acquire();

            auto kernel = builder.make_kernel("determine_block_starts");
            kernel.setArg(0, static_cast<int>(input.a_rows));
            kernel.setArg(1, input.offsets_a);
            kernel.setArg(2, state.block_starts);

            const uint wgs = get_acc_cl()->get_default_wgs();
            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(align(input.a_rows + 1, wgs)),
                                       cl::NDRange(wgs));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_WORK_SPLIT_HPP
