#ifndef SPLA_CL_SORT_AND_COMBINE_HPP
#define SPLA_CL_SORT_AND_COMBINE_HPP

#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_sort_and_combine.hpp>

#include <spla/config.hpp>
#include <spla/op.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace spla {
    namespace cl_mxm {

        enum class SortAndCombineValueType : uint {
            Int   = 0,
            UInt  = 1,
            Float = 2
        };

        struct SortAndCombineConfig {
            uint                    key_bits            = 32;
            uint                    threads             = 4;
            uint                    elements_per_thread = 4;
            uint                    sort_bits           = 0;
            SortAndCombineValueType value_type          = SortAndCombineValueType::Int;
        };

        enum class SortAndCombineTestOp : uint {
            Sort = 0
        };

        struct SortAndCombineTestBuffers {
            cl::Buffer keys_input;
            cl::Buffer values_input;
            cl::Buffer keys_output;
            cl::Buffer values_output;
        };

        static inline bool sac_is_power_of_two(uint value) {
            return value != 0u && (value & (value - 1u)) == 0u;
        }

        static inline std::size_t sac_key_bytes(const SortAndCombineConfig& config) {
            return config.key_bits == 64 ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
        }

        static inline std::size_t sac_value_bytes(const SortAndCombineConfig& config) {
            switch (config.value_type) {
                case SortAndCombineValueType::Int:
                    return sizeof(std::int32_t);
                case SortAndCombineValueType::UInt:
                    return sizeof(std::uint32_t);
                case SortAndCombineValueType::Float:
                    return sizeof(float);
                default:
                    return 0;
            }
        }

        static inline std::size_t sac_tile_slots(const SortAndCombineConfig& config) {
            return static_cast<std::size_t>(config.threads) * config.elements_per_thread;
        }

        static inline std::size_t sac_exchange_slots(const SortAndCombineConfig& config, uint mem_banks) {
            const auto slots = sac_tile_slots(config);
            if (config.elements_per_thread > 4u && sac_is_power_of_two(config.elements_per_thread) && mem_banks != 0u) {
                return slots + slots / mem_banks;
            }
            return slots;
        }

        static inline std::size_t sac_radix_local_bytes(const SortAndCombineConfig& config, uint /*mem_banks*/) {
            return static_cast<std::size_t>(16u) * config.threads * sizeof(std::uint32_t);
        }

        static inline std::size_t sac_local_memory_bytes(const SortAndCombineConfig& config, uint mem_banks) {
            const auto exchange_bytes = sac_exchange_slots(config, mem_banks) * (sac_key_bytes(config) + sac_value_bytes(config));
            const auto radix_bytes    = sac_radix_local_bytes(config, mem_banks);
            const auto first_bytes    = (static_cast<std::size_t>(config.threads) + 1u) * sac_key_bytes(config);
            return std::max(std::max(exchange_bytes, radix_bytes), first_bytes);
        }

        static inline Status validate_sort_and_combine_config(const SortAndCombineConfig& config) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            const auto tile = sac_tile_slots(config);
            if ((config.key_bits != 32 && config.key_bits != 64) || config.value_type > SortAndCombineValueType::Float ||
                !sac_is_power_of_two(config.threads) || !sac_is_power_of_two(config.elements_per_thread) ||
                config.threads > accelerator->get_max_wgs() || tile == 0 || tile > 65535u ||
                config.sort_bits > config.key_bits || tile > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                return Status::InvalidArgument;
            }
            if (sac_local_memory_bytes(config, accelerator->get_num_of_mem_banks()) > accelerator->get_max_local_mem()) {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status run_sort_and_combine_test(cl::CommandQueue&                queue,
                                                       const SortAndCombineConfig&      config,
                                                       SortAndCombineTestOp             op,
                                                       const SortAndCombineTestBuffers& buffers) {
            const Status validation_status = validate_sort_and_combine_config(config);
            if (validation_status != Status::Ok) {
                return validation_status;
            }
            if (op != SortAndCombineTestOp::Sort) {
                return Status::InvalidArgument;
            }

            const auto slots       = sac_tile_slots(config);
            const auto key_bytes   = sac_key_bytes(config);
            const auto value_bytes = sac_value_bytes(config);
            auto       has_slots   = [slots](const cl::Buffer& buffer, std::size_t element_bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= slots * element_bytes;
            };
            if (!has_slots(buffers.keys_input, key_bytes) || !has_slots(buffers.values_input, value_bytes) ||
                !has_slots(buffers.keys_output, key_bytes) || !has_slots(buffers.values_output, value_bytes)) {
                return Status::InvalidArgument;
            }

            ref_ptr<Type> value_type;
            switch (config.value_type) {
                case SortAndCombineValueType::Int:
                    value_type = get_ttype<std::int32_t>().as<Type>();
                    break;
                case SortAndCombineValueType::UInt:
                    value_type = get_ttype<std::uint32_t>().as<Type>();
                    break;
                case SortAndCombineValueType::Float:
                    value_type = get_ttype<float>().as<Type>();
                    break;
                default:
                    return Status::InvalidArgument;
            }

            auto*            accelerator = get_acc_cl();
            CLProgramBuilder builder;
            builder.set_name("sort_and_combine")
                    .add_define("SAC_KEY_BITS", static_cast<int>(config.key_bits))
                    .add_define("SAC_THREADS", static_cast<int>(config.threads))
                    .add_define("SAC_ELEMENTS_PER_THREAD", static_cast<int>(config.elements_per_thread))
                    .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                    .add_type("SAC_VALUE_TYPE", value_type)
                    .set_source(source_sort_and_combine)
                    .acquire();

            auto kernel = builder.make_kernel("spla_sac_sort_test_kernel");
            kernel.setArg(0, buffers.keys_input);
            kernel.setArg(1, buffers.values_input);
            kernel.setArg(2, buffers.keys_output);
            kernel.setArg(3, buffers.values_output);
            kernel.setArg(4, config.sort_bits);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_SORT_AND_COMBINE_HPP
