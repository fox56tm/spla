#ifndef SPLA_CL_BLOCK_SCAN_HPP
#define SPLA_CL_BLOCK_SCAN_HPP

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_block_scan.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <limits>

namespace spla {
    namespace cl_mxm {

        enum class BlockScanOp {
            Sum,
            Max
        };

        struct BlockScanConfig {
            uint threads = 0;
            uint size    = 0;
        };

        static inline bool is_block_scan_power_of_two(uint value) {
            return value != 0 && (value & (value - 1u)) == 0;
        }

        static inline std::size_t block_scan_local_slots(std::size_t slots, uint mem_banks) {
            return mem_banks == 0 ? slots : slots + slots / mem_banks;
        }

        static inline Status validate_block_scan_config(const BlockScanConfig& config) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            if (!is_block_scan_power_of_two(config.threads) || !is_block_scan_power_of_two(config.size) ||
                config.size < config.threads || config.size % config.threads != 0 ||
                config.threads > accelerator->get_max_wgs()) {
                return Status::InvalidArgument;
            }

            const std::size_t slots = block_scan_local_slots(config.size, accelerator->get_num_of_mem_banks());
            if (slots * sizeof(int) > accelerator->get_max_local_mem()) {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        /**
         * @brief Runs block-level exclusive scan on int buffer (BlockScanWarpScans and subgroup-enabled SPLA_DEFINE_BLOCK_SCAN when OpenCL 2.x cl_khr_subgroups or OpenCL 3.0 __opencl_c_subgroups is available, else 2-level BlockScanRaking).
         */
        static inline Status run_block_scan_int(cl::CommandQueue&      queue,
                                                const BlockScanConfig& config,
                                                BlockScanOp            op,
                                                cl::Buffer&            values,
                                                cl::Buffer&            result) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            if ((op != BlockScanOp::Sum && op != BlockScanOp::Max) ||
                validate_block_scan_config(config) != Status::Ok || values.get() == nullptr ||
                result.get() == nullptr || values.getInfo<CL_MEM_SIZE>() < config.size * sizeof(int) ||
                result.getInfo<CL_MEM_SIZE>() < config.size * sizeof(int)) {
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            builder.set_name("block_scan_int")
                    .add_define("BS_THREADS", static_cast<int>(config.threads))
                    .add_define("BS_SIZE", static_cast<int>(config.size))
                    .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                    .set_source(source_block_scan)
                    .acquire();

            const char* kernel_name = op == BlockScanOp::Sum ? "spla_block_scan_sum_int_kernel"
                                                             : "spla_block_scan_max_int_kernel";
            auto        kernel      = builder.make_kernel(kernel_name);
            kernel.setArg(0, values);
            kernel.setArg(1, result);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

        static inline Status run_block_scan_uint(cl::CommandQueue&      queue,
                                                 const BlockScanConfig& config,
                                                 BlockScanOp            op,
                                                 cl::Buffer&            values,
                                                 cl::Buffer&            result) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            if ((op != BlockScanOp::Sum && op != BlockScanOp::Max) ||
                validate_block_scan_config(config) != Status::Ok || values.get() == nullptr ||
                result.get() == nullptr || values.getInfo<CL_MEM_SIZE>() < config.size * sizeof(uint) ||
                result.getInfo<CL_MEM_SIZE>() < config.size * sizeof(uint)) {
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            builder.set_name("block_scan_uint")
                    .add_define("BS_THREADS", static_cast<int>(config.threads))
                    .add_define("BS_SIZE", static_cast<int>(config.size))
                    .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                    .set_source(source_block_scan)
                    .acquire();

            const char* kernel_name = op == BlockScanOp::Sum ? "spla_block_scan_sum_uint_kernel"
                                                             : "spla_block_scan_max_uint_kernel";
            auto        kernel      = builder.make_kernel(kernel_name);
            kernel.setArg(0, values);
            kernel.setArg(1, result);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NDRange(),
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_BLOCK_SCAN_HPP
