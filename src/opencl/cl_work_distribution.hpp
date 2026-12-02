#ifndef SPLA_CL_WORK_DISTRIBUTION_HPP
#define SPLA_CL_WORK_DISTRIBUTION_HPP

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_mxm_work_split.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_work_distribution.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace spla {
    namespace cl_mxm {

        struct WorkDistributionConfig {
            uint threads                     = 0;
            uint elements_per_thread_in      = 0;
            uint max_elements_per_thread_out = 0;
            uint block_in                    = 0;
            uint block_out                   = 0;
        };

        struct WorkDistributionLimits {
            uint        max_wgs       = std::numeric_limits<uint>::max();
            std::size_t max_local_mem = std::numeric_limits<std::size_t>::max();
            uint        mem_banks     = 32;
        };

        struct WorkDistributionBuffers {
            CLAlloc*    allocator               = nullptr;
            std::size_t work_sum_bytes          = 0;
            std::size_t work_element_out_bytes  = 0;
            std::size_t within_element_id_bytes = 0;
            int         num_distribute          = -1;
        };

        static constexpr int WORK_STATE_AVAILABLE            = 0;
        static constexpr int WORK_STATE_REMOVE               = 1;
        static constexpr int WORK_STATE_REMOVE_AND_AVAILABLE = 2;

        static inline bool is_power_of_two(uint value) {
            return value != 0 && (value & (value - 1u)) == 0;
        }

        static inline std::size_t work_sum_slots(const WorkDistributionConfig& config) {
            return static_cast<std::size_t>(config.threads) * config.elements_per_thread_in + 1u;
        }

        static inline std::size_t work_offsets_slots(const WorkDistributionConfig& config) {
            return static_cast<std::size_t>(config.threads) * config.max_elements_per_thread_out;
        }

        static inline std::size_t pow2_at_least(std::size_t value) {
            std::size_t result = 1;
            while (result < value) {
                result <<= 1u;
            }
            return result;
        }

        static inline std::size_t scan_sum_pow2(const WorkDistributionConfig& config) {
            return pow2_at_least(static_cast<std::size_t>(config.threads) * config.elements_per_thread_in);
        }

        static inline std::size_t scan_max_pow2(const WorkDistributionConfig& config) {
            return pow2_at_least(work_offsets_slots(config));
        }

        static inline std::size_t local_memory_slots(std::size_t slots, uint mem_banks) {
            return mem_banks == 0 ? slots : slots + slots / mem_banks;
        }

        /**
         * @brief Computes workgroup local-memory footprint for `work_distribution.cl`, keeping `work_sum` unpadded
         * and applying bank-conflict padding to `scan_sum`, `work_offsets`, and `scan_max`.
         */
        static inline std::size_t local_memory_bytes(const WorkDistributionConfig& config, uint mem_banks = 32) {
            const std::size_t slots = work_sum_slots(config) +
                                      local_memory_slots(scan_sum_pow2(config), mem_banks) +
                                      local_memory_slots(work_offsets_slots(config), mem_banks) +
                                      local_memory_slots(scan_max_pow2(config), mem_banks);
            return slots * sizeof(int);
        }

        static inline WorkDistributionConfig from_work_split(const WorkSplitConfig& config) {
            WorkDistributionConfig result;
            result.threads                     = config.threads;
            result.elements_per_thread_in      = config.nnz_per_thread;
            result.max_elements_per_thread_out = config.combine_elements();
            result.block_in                    = 0;
            result.block_out                   = 0;
            return result;
        }

        static inline WorkDistributionLimits current_work_distribution_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return WorkDistributionLimits{};
            }
            return WorkDistributionLimits{accelerator->get_max_wgs(),
                                          accelerator->get_max_local_mem(),
                                          accelerator->get_num_of_mem_banks()};
        }

        static inline Status validate_config(const WorkDistributionConfig& config,
                                             const WorkDistributionLimits& limits = current_work_distribution_limits()) {
            if (!is_power_of_two(config.threads) || config.elements_per_thread_in == 0 ||
                config.max_elements_per_thread_out == 0 || config.block_in > 1 || config.block_out > 1 ||
                config.threads > limits.max_wgs) {
                return Status::InvalidArgument;
            }

            const auto int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
            if (work_sum_slots(config) > int_max || work_offsets_slots(config) > int_max ||
                local_memory_bytes(config, limits.mem_banks) > limits.max_local_mem) {
                return Status::InvalidArgument;
            }

            return Status::Ok;
        }

        static inline Status validate_buffers(const WorkDistributionConfig&  config,
                                              const WorkDistributionBuffers& buffers) {
            if (buffers.allocator == nullptr || buffers.num_distribute < 0) {
                return Status::InvalidArgument;
            }

            const std::size_t out_bytes = work_offsets_slots(config) * sizeof(int);
            if (buffers.work_sum_bytes < work_sum_slots(config) * sizeof(int) ||
                buffers.work_element_out_bytes < out_bytes || buffers.within_element_id_bytes < out_bytes) {
                return Status::InvalidArgument;
            }

            return Status::Ok;
        }

        static inline CLProgramBuilder make_work_distribution_program(const WorkDistributionConfig& config) {
            auto*            accelerator = get_acc_cl();
            CLProgramBuilder builder;
            builder.set_name("work_distribution")
                    .add_define("WD_THREADS", static_cast<int>(config.threads))
                    .add_define("WD_ELEMENTS_PER_THREAD_IN", static_cast<int>(config.elements_per_thread_in))
                    .add_define("WD_MAX_ELEMENTS_PER_THREAD_OUT",
                                static_cast<int>(config.max_elements_per_thread_out))
                    .add_define("WD_SCAN_SUM_SIZE", static_cast<int>(scan_sum_pow2(config)))
                    .add_define("WD_SCAN_MAX_SIZE", static_cast<int>(scan_max_pow2(config)))
                    .add_define("WD_BLOCKIN", static_cast<int>(config.block_in))
                    .add_define("WD_BLOCKOUT", static_cast<int>(config.block_out))
                    .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                    .set_source(source_work_distribution)
                    .acquire();
            return builder;
        }

        static inline Status run_scan_sum(cl::CommandQueue&              queue,
                                          const WorkDistributionConfig&  config,
                                          const WorkDistributionBuffers& buffers,
                                          cl::Buffer&                    values,
                                          cl::Buffer&                    result,
                                          uint                           num_items) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (validate_config(config) != Status::Ok || validate_buffers(config, buffers) != Status::Ok ||
                num_items > config.threads * config.elements_per_thread_in || values.get() == nullptr ||
                result.get() == nullptr) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel("wd_scan_sum_kernel");
            kernel.setArg(0, values);
            kernel.setArg(1, result);
            kernel.setArg(2, num_items);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_max_scan(cl::CommandQueue&              queue,
                                          const WorkDistributionConfig&  config,
                                          const WorkDistributionBuffers& buffers,
                                          cl::Buffer&                    values,
                                          cl::Buffer&                    result) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (validate_config(config) != Status::Ok || validate_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }

            const std::size_t bytes = work_offsets_slots(config) * sizeof(int);
            if (values.get() == nullptr || result.get() == nullptr ||
                values.getInfo<CL_MEM_SIZE>() < bytes || result.getInfo<CL_MEM_SIZE>() < bytes) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel("wd_max_scan_kernel");
            kernel.setArg(0, values);
            kernel.setArg(1, result);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_assign_impl(cl::CommandQueue&              queue,
                                             const WorkDistributionConfig&  config,
                                             const WorkDistributionBuffers& buffers,
                                             cl::Buffer&                    work_sum,
                                             cl::Buffer&                    work_element_out,
                                             cl::Buffer&                    within_element_id,
                                             cl::Buffer&                    out_elements,
                                             int                            num_distribute,
                                             const char*                    kernel_name) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (num_distribute < 0 || validate_config(config) != Status::Ok ||
                validate_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }

            const std::size_t sum_bytes   = work_sum_slots(config) * sizeof(int);
            const std::size_t out_bytes   = work_offsets_slots(config) * sizeof(int);
            const std::size_t count_bytes = static_cast<std::size_t>(config.threads) * sizeof(uint);
            if (work_sum.get() == nullptr || work_element_out.get() == nullptr ||
                within_element_id.get() == nullptr || out_elements.get() == nullptr ||
                work_sum.getInfo<CL_MEM_SIZE>() < sum_bytes ||
                work_element_out.getInfo<CL_MEM_SIZE>() < out_bytes ||
                within_element_id.getInfo<CL_MEM_SIZE>() < out_bytes ||
                out_elements.getInfo<CL_MEM_SIZE>() < count_bytes) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel(kernel_name);
            kernel.setArg(0, work_sum);
            kernel.setArg(1, work_element_out);
            kernel.setArg(2, within_element_id);
            kernel.setArg(3, out_elements);
            kernel.setArg(4, num_distribute);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_assign_striped(cl::CommandQueue&              queue,
                                                const WorkDistributionConfig&  config,
                                                const WorkDistributionBuffers& buffers,
                                                cl::Buffer&                    work_sum,
                                                cl::Buffer&                    work_element_out,
                                                cl::Buffer&                    within_element_id,
                                                cl::Buffer&                    out_elements,
                                                int                            num_distribute) {
            return run_assign_impl(queue,
                                   config,
                                   buffers,
                                   work_sum,
                                   work_element_out,
                                   within_element_id,
                                   out_elements,
                                   num_distribute,
                                   "wd_assign_striped_kernel");
        }

        static inline Status run_assign_blocked(cl::CommandQueue&              queue,
                                                const WorkDistributionConfig&  config,
                                                const WorkDistributionBuffers& buffers,
                                                cl::Buffer&                    work_sum,
                                                cl::Buffer&                    work_element_out,
                                                cl::Buffer&                    within_element_id,
                                                cl::Buffer&                    out_elements,
                                                int                            num_distribute) {
            return run_assign_impl(queue,
                                   config,
                                   buffers,
                                   work_sum,
                                   work_element_out,
                                   within_element_id,
                                   out_elements,
                                   num_distribute,
                                   "wd_assign_blocked_kernel");
        }

        static inline Status run_state(cl::CommandQueue&              queue,
                                       const WorkDistributionConfig&  config,
                                       const WorkDistributionBuffers& buffers,
                                       cl::Buffer&                    work_sum,
                                       cl::Buffer&                    result,
                                       int                            op,
                                       int                            amount) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (op < WORK_STATE_AVAILABLE || op > WORK_STATE_REMOVE_AND_AVAILABLE || amount < 0 ||
                validate_config(config) != Status::Ok || validate_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }

            const std::size_t sum_bytes    = work_sum_slots(config) * sizeof(int);
            const std::size_t result_bytes = sizeof(int);
            if (work_sum.get() == nullptr || result.get() == nullptr ||
                work_sum.getInfo<CL_MEM_SIZE>() < sum_bytes || result.getInfo<CL_MEM_SIZE>() < result_bytes) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel("wd_state_kernel");
            kernel.setArg(0, work_sum);
            kernel.setArg(1, result);
            kernel.setArg(2, op);
            kernel.setArg(3, amount);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_consumer_smoke(cl::CommandQueue&              queue,
                                                const WorkDistributionConfig&  config,
                                                const WorkDistributionBuffers& buffers,
                                                cl::Buffer&                    counts,
                                                cl::Buffer&                    stream_slots,
                                                cl::Buffer&                    stream_within,
                                                cl::Buffer&                    result,
                                                int                            num_distribute) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (num_distribute < 0 || validate_config(config) != Status::Ok ||
                validate_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }

            const std::size_t counts_bytes = (work_sum_slots(config) - 1u) * sizeof(int);
            const std::size_t stream_bytes = work_offsets_slots(config) * sizeof(int);
            if (counts.get() == nullptr || stream_slots.get() == nullptr || stream_within.get() == nullptr ||
                result.get() == nullptr || counts.getInfo<CL_MEM_SIZE>() < counts_bytes ||
                stream_slots.getInfo<CL_MEM_SIZE>() < stream_bytes ||
                stream_within.getInfo<CL_MEM_SIZE>() < stream_bytes || result.getInfo<CL_MEM_SIZE>() < sizeof(int)) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel("wd_consumer_smoke_kernel");
            kernel.setArg(0, counts);
            kernel.setArg(1, stream_slots);
            kernel.setArg(2, stream_within);
            kernel.setArg(3, result);
            kernel.setArg(4, num_distribute);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_initialize(cl::CommandQueue&              queue,
                                            const WorkDistributionConfig&  config,
                                            const WorkDistributionBuffers& buffers,
                                            cl::Buffer&                    counts,
                                            cl::Buffer&                    work_sum,
                                            cl::Buffer&                    thread_work_count) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (validate_config(config) != Status::Ok || validate_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }

            const std::size_t sum_bytes   = work_sum_slots(config) * sizeof(int);
            const std::size_t count_bytes = (work_sum_slots(config) - 1u) * sizeof(int);
            if (counts.get() == nullptr || work_sum.get() == nullptr || thread_work_count.get() == nullptr ||
                counts.getInfo<CL_MEM_SIZE>() < count_bytes || work_sum.getInfo<CL_MEM_SIZE>() < sum_bytes ||
                thread_work_count.getInfo<CL_MEM_SIZE>() < count_bytes) {
                return Status::InvalidArgument;
            }

            auto builder = make_work_distribution_program(config);
            auto kernel  = builder.make_kernel("wd_initialize_kernel");
            kernel.setArg(0, counts);
            kernel.setArg(1, work_sum);
            kernel.setArg(2, thread_work_count);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_WORK_DISTRIBUTION_HPP
