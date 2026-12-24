#ifndef SPLA_CL_MXM_WORK_SPLIT_HPP
#define SPLA_CL_MXM_WORK_SPLIT_HPP

#include <core/common.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_work_split.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace spla {
    namespace cl_mxm {

        struct WorkSplitConfig {
            uint threads                            = 128;
            uint nnz_per_thread                     = 2;
            uint input_elements_per_thread          = 2;
            uint retain_elements_per_thread         = 1;
            uint chunk_allocations_size             = 256;
            uint num_flags                          = 128;
            uint num_counters                       = 3;
            uint merge_type_counters                = 4;
            uint generalized_merge_max_path_options = 256;
            uint helper_overhead                    = 4;

            uint nnz_per_block() const { return threads * nnz_per_thread; }

            uint combine_elements() const {
                return input_elements_per_thread + retain_elements_per_thread;
            }

            uint out_block_size() const { return combine_elements() * threads; }

            uint long_row_cutoff() const { return out_block_size() / 2; }

            std::uint64_t chunk_alloc_budget() const {
                return static_cast<std::uint64_t>(chunk_allocations_size) + num_flags + num_counters +
                       merge_type_counters;
            }

            std::uint64_t chunk_element_budget(uint last_shared_rows) const {
                return static_cast<std::uint64_t>(last_shared_rows) *
                       (static_cast<std::uint64_t>(generalized_merge_max_path_options) + helper_overhead);
            }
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
            cl::Buffer completion_status;
            cl::Buffer output_row_list_head;
            cl::Buffer output_row_chunk_count;
            cl::Buffer output_row_offsets;
            cl::Buffer chunk_alloc_flags;
            cl::Buffer shared_rows_handled;
            cl::Buffer restart_completion;
            cl::Buffer chunk_counter;
            cl::Buffer chunk_element_info;

            uint last_shared_rows = 0;
        };

        static inline Status determine_block_starts(cl::CommandQueue&      queue,
                                                    const WorkSplitInput&  input,
                                                    const WorkSplitConfig& config,
                                                    WorkSplitState&        state,
                                                    CLAlloc*               allocator) {
            const int max_int = std::numeric_limits<int>::max();
            if (allocator == nullptr || input.a_rows == 0 || input.a_cols != input.b_rows ||
                config.threads == 0 || config.nnz_per_thread == 0 ||
                input.a_rows > static_cast<uint>(max_int) ||
                input.nnz_a > static_cast<uint>(max_int) || input.offsets_a.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument,
                        "determine_block_starts: invalid input/config a_rows=" << input.a_rows
                                                                               << " a_cols=" << input.a_cols
                                                                               << " b_rows=" << input.b_rows
                                                                               << " nnz_a=" << input.nnz_a
                                                                               << " threads=" << config.threads
                                                                               << " nnz_per_thread=" << config.nnz_per_thread);
                return Status::InvalidArgument;
            }

            const uint nnz_per_block   = config.nnz_per_block();
            const uint required_blocks = div_up(input.nnz_a, nnz_per_block);
            const auto block_slots     = static_cast<std::size_t>(required_blocks) + 2;
            const auto block_bytes     = block_slots * sizeof(uint);
            const auto offset_slots    = static_cast<std::size_t>(input.a_rows) + 1;
            const auto offset_bytes    = offset_slots * sizeof(uint);

            const auto chunk_alloc_budget   = config.chunk_alloc_budget();
            const auto chunk_element_budget = config.chunk_element_budget(state.last_shared_rows);
            const auto max_int64            = static_cast<std::uint64_t>(max_int);
            if (state.last_shared_rows > static_cast<uint>(max_int) ||
                chunk_alloc_budget > max_int64 || chunk_element_budget > max_int64) {
                LOG_MSG(Status::InvalidArgument,
                        "determine_block_starts: budget exceeds INT_MAX last_shared_rows=" << state.last_shared_rows
                                                                                           << " chunk_alloc_budget=" << chunk_alloc_budget
                                                                                           << " chunk_element_budget=" << chunk_element_budget);
                return Status::InvalidArgument;
            }
            const auto chunk_alloc_slots   = static_cast<std::size_t>(chunk_alloc_budget);
            const auto chunk_element_slots = static_cast<std::size_t>(chunk_element_budget);

            if (input.offsets_a.getInfo<CL_MEM_SIZE>() < offset_bytes) {
                LOG_MSG(Status::InvalidArgument,
                        "determine_block_starts: offsets_a buffer too small (" << input.offsets_a.getInfo<CL_MEM_SIZE>()
                                                                               << " < " << offset_bytes << ")");
                return Status::InvalidArgument;
            }

            if (state.block_starts.get() == nullptr) {
                state.block_starts = allocator->alloc(block_bytes);
            }
            if (state.block_starts.get() == nullptr ||
                state.block_starts.getInfo<CL_MEM_SIZE>() < block_bytes) {
                LOG_MSG(Status::InvalidArgument,
                        "determine_block_starts: block_starts buffer missing or smaller than " << block_bytes);
                return Status::InvalidArgument;
            }

            auto buffer_ok = [](const cl::Buffer& buffer, std::size_t slots, std::size_t element_size) {
                if (slots == 0) {
                    return true;
                }
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= slots * element_size;
            };

            if (!buffer_ok(state.output_row_list_head, input.a_rows, sizeof(std::uint64_t)) ||
                !buffer_ok(state.output_row_chunk_count, input.a_rows, sizeof(uint)) ||
                !buffer_ok(state.output_row_offsets, offset_slots, sizeof(uint)) ||
                !buffer_ok(state.completion_status, block_slots, sizeof(uint)) ||
                !buffer_ok(state.chunk_alloc_flags, chunk_alloc_slots, sizeof(uint)) ||
                !buffer_ok(state.chunk_counter, block_slots, sizeof(uint)) ||
                !buffer_ok(state.shared_rows_handled, state.last_shared_rows, sizeof(uint)) ||
                !buffer_ok(state.restart_completion, state.last_shared_rows, sizeof(uint)) ||
                !buffer_ok(state.chunk_element_info, chunk_element_slots, sizeof(uint))) {
                LOG_MSG(Status::InvalidArgument,
                        "determine_block_starts: state buffer check failed a_rows=" << input.a_rows
                                                                                    << " block_slots=" << block_slots
                                                                                    << " last_shared_rows=" << state.last_shared_rows);
                return Status::InvalidArgument;
            }

            cl::Buffer dummy;
            auto       bind = [&](const cl::Buffer& buffer) -> cl::Buffer {
                if (buffer.get() != nullptr) {
                    return buffer;
                }
                if (dummy.get() == nullptr) {
                    dummy = allocator->alloc(sizeof(uint));
                }
                return dummy;
            };

            CLProgramBuilder builder;
            builder.set_name("mxm_work_split")
                    .add_define("NNZ_PER_BLOCK", static_cast<int>(nnz_per_block))
                    .set_source(source_mxm_work_split)
                    .acquire();

            auto kernel = builder.make_kernel("determine_block_starts");
            kernel.setArg(0, static_cast<int>(input.a_rows));
            kernel.setArg(1, input.offsets_a);
            kernel.setArg(2, state.block_starts);
            kernel.setArg(3, state.output_row_list_head);
            kernel.setArg(4, state.output_row_chunk_count);
            kernel.setArg(5, state.output_row_offsets);
            kernel.setArg(6, static_cast<int>(required_blocks));
            kernel.setArg(7, state.completion_status);
            kernel.setArg(8, static_cast<int>(chunk_alloc_budget));
            kernel.setArg(9, state.chunk_alloc_flags);
            kernel.setArg(10, static_cast<int>(state.last_shared_rows));
            kernel.setArg(11, bind(state.shared_rows_handled));
            kernel.setArg(12, bind(state.restart_completion));
            kernel.setArg(13, state.chunk_counter);
            kernel.setArg(14, static_cast<int>(chunk_element_budget));
            kernel.setArg(15, bind(state.chunk_element_info));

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
