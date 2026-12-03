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
#include <string>

namespace spla {
    namespace cl_mxm {

        enum class SortAndCombineValueType : uint {
            Int   = 0,
            UInt  = 1,
            Float = 2,
            ULong = 3,
            Pair  = 4
        };

        static inline Status sort_and_combine_value_type(const ref_ptr<Type>&     type,
                                                         SortAndCombineValueType& result) {
            if (type.get() == nullptr) {
                return Status::InvalidArgument;
            }
            const std::string cpp_type(type->get_cpp());
            if (cpp_type == "int") {
                result = SortAndCombineValueType::Int;
            } else if (cpp_type == "uint") {
                result = SortAndCombineValueType::UInt;
            } else if (cpp_type == "float") {
                result = SortAndCombineValueType::Float;
            } else if (cpp_type == "ulong") {
                result = SortAndCombineValueType::ULong;
            } else if (cpp_type == "struct Pair") {
                result = SortAndCombineValueType::Pair;
            } else {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        struct SortAndCombineConfig {
            uint                    key_bits            = 32;
            uint                    threads             = 4;
            uint                    elements_per_thread = 4;
            uint                    sort_bits           = 0;
            SortAndCombineValueType value_type          = SortAndCombineValueType::Int;
        };

        struct SortAndCombineSortBuffers {
            cl::Buffer keys_input;
            cl::Buffer values_input;
            cl::Buffer keys_output;
            cl::Buffer values_output;
        };

        struct SortAndCombineCombineBuffers {
            cl::Buffer keys_input;
            cl::Buffer values_input;
            cl::Buffer keys_output;
            cl::Buffer values_output;
            cl::Buffer states_output;
            cl::Buffer count_output;
        };

        struct SortAndCombineCombineConfig {
            uint        col_bits          = 0;
            std::string additive_identity = "0";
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
                case SortAndCombineValueType::ULong:
                    return sizeof(std::uint64_t);
                case SortAndCombineValueType::Pair:
                    return sizeof(Pair);
                default:
                    return 0;
            }
        }

        static inline std::size_t sac_tile_slots(const SortAndCombineConfig& config) {
            return static_cast<std::size_t>(config.threads) * config.elements_per_thread;
        }

        /**
         * @brief Computes local-memory exchange slots for `SacRadixSortScratch`, enabling `LM_ADDR`-style
         * bank-conflict padding when `elements_per_thread >= 4` is a power of two.
         */
        static inline std::size_t sac_exchange_slots(const SortAndCombineConfig& config, uint mem_banks) {
            const auto slots = sac_tile_slots(config);
            if (config.elements_per_thread >= 4u && sac_is_power_of_two(config.elements_per_thread) && mem_banks != 0u) {
                return slots + slots / mem_banks;
            }
            return slots;
        }

        static inline std::size_t sac_radix_local_bytes(const SortAndCombineConfig& config, uint /*mem_banks*/) {
            return static_cast<std::size_t>(16u) * config.threads * sizeof(std::uint32_t);
        }

        static inline std::size_t sac_scratch_alignment(const SortAndCombineConfig& config) {
            return std::max(sizeof(std::uint32_t), sac_key_bytes(config));
        }

        /**
         * @brief Computes local-memory bytes reserved for `SacScratch::scan` (at least `2 * threads + 1`
         * `SacEntry` tuples, covering `states/indices/values[SAC_THREADS]` plus `part_*[SAC_SCAN_PART_SLOTS]`
         * used by the `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1` register-only `sub_group_shuffle_up` path,
         * the `SPLA_HAS_SUBGROUPS == 1` `WarpScanSmem`/`BlockScanWarpScans` SLM path, and the
         * `SPLA_HAS_SUBGROUPS == 0` 2-level raking fallback).
         */
        static inline std::size_t sac_scan_local_bytes(const SortAndCombineConfig& config) {
            const auto entry_bytes = sizeof(std::uint32_t) + sac_key_bytes(config) + sac_value_bytes(config);
            return (2u * static_cast<std::size_t>(config.threads) + 1u) * entry_bytes;
        }

        static inline std::size_t sac_local_memory_bytes(const SortAndCombineConfig& config, uint mem_banks) {
            const auto exchange_bytes = sac_exchange_slots(config, mem_banks) * (sac_key_bytes(config) + sac_value_bytes(config));
            const auto radix_bytes    = sac_radix_local_bytes(config, mem_banks);
            const auto first_bytes    = (static_cast<std::size_t>(config.threads) + 1u) * sac_key_bytes(config);
            const auto scan_bytes     = sac_scan_local_bytes(config);
            const auto alignment      = sac_scratch_alignment(config);
            const auto max_bytes      = std::max(std::max(exchange_bytes, radix_bytes), std::max(first_bytes, scan_bytes));
            return ((max_bytes + alignment - 1u) / alignment) * alignment;
        }

        static inline ref_ptr<Type> sac_resolve_value_type(const SortAndCombineConfig& config) {
            switch (config.value_type) {
                case SortAndCombineValueType::Int:
                    return get_ttype<std::int32_t>().as<Type>();
                case SortAndCombineValueType::UInt:
                    return get_ttype<std::uint32_t>().as<Type>();
                case SortAndCombineValueType::Float:
                    return get_ttype<float>().as<Type>();
                case SortAndCombineValueType::ULong: {
                    static const auto type = TType<std::uint64_t>::make_type(
                            "ULONG", "ulong", "ulong", "64-bit unsigned integer", 100);
                    return type.as<Type>();
                }
                case SortAndCombineValueType::Pair:
                    return PAIR;
                default:
                    return ref_ptr<Type>();
            }
        }

        static inline CLProgramBuilder& setup_sort_and_combine_builder(CLProgramBuilder&           builder,
                                                                       const SortAndCombineConfig& config,
                                                                       CLAccelerator*              accelerator,
                                                                       const ref_ptr<Type>&        value_type) {
            return builder.set_name("sort_and_combine")
                    .add_define("SAC_KEY_BITS", static_cast<int>(config.key_bits))
                    .add_define("SAC_THREADS", static_cast<int>(config.threads))
                    .add_define("SAC_ELEMENTS_PER_THREAD", static_cast<int>(config.elements_per_thread))
                    .add_define("WARP_SIZE", static_cast<int>(accelerator->get_wave_size()))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                    .add_type("SAC_VALUE_TYPE", value_type)
                    .set_source(source_sort_and_combine);
        }

        static inline Status validate_sort_and_combine_config(const SortAndCombineConfig& config) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            const auto tile = sac_tile_slots(config);
            if ((config.key_bits != 32 && config.key_bits != 64) || config.value_type > SortAndCombineValueType::Pair ||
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

        static inline Status validate_sort_and_combine_count(const SortAndCombineConfig& config) {
            return sac_tile_slots(config) <= 0x7fffu ? Status::Ok : Status::InvalidArgument;
        }

        static inline Status sort_and_combine_sort(cl::CommandQueue&                queue,
                                                   const SortAndCombineConfig&      config,
                                                   const SortAndCombineSortBuffers& buffers) {
            const Status validation_status = validate_sort_and_combine_config(config);
            if (validation_status != Status::Ok) {
                return validation_status;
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

            auto value_type = sac_resolve_value_type(config);
            if (value_type.get() == nullptr) {
                return Status::InvalidArgument;
            }

            auto*            accelerator = get_acc_cl();
            CLProgramBuilder builder;
            setup_sort_and_combine_builder(builder, config, accelerator, value_type).acquire();

            auto kernel = builder.make_kernel("spla_sac_sort_kernel");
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

        static inline Status sort_and_combine_combine(cl::CommandQueue&                   queue,
                                                      const SortAndCombineConfig&         config,
                                                      const SortAndCombineCombineConfig&  combine_config,
                                                      const ref_ptr<OpBinary>&            add_op,
                                                      const SortAndCombineCombineBuffers& buffers) {
            const Status validation_status = validate_sort_and_combine_config(config);
            if (validation_status != Status::Ok) {
                return validation_status;
            }
            const Status count_status = validate_sort_and_combine_count(config);
            if (count_status != Status::Ok) {
                return count_status;
            }

            auto value_type = sac_resolve_value_type(config);
            if (value_type.get() == nullptr || add_op.get() == nullptr || add_op->get_type_res().get() == nullptr ||
                add_op->get_type_res()->get_cpp() != value_type->get_cpp() ||
                combine_config.additive_identity.empty() || combine_config.col_bits >= config.key_bits ||
                combine_config.col_bits > config.sort_bits) {
                return Status::InvalidArgument;
            }

            const auto slots       = sac_tile_slots(config);
            const auto key_bytes   = sac_key_bytes(config);
            const auto value_bytes = sac_value_bytes(config);
            auto       has_slots   = [slots](const cl::Buffer& buffer, std::size_t element_bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= slots * element_bytes;
            };
            if (!has_slots(buffers.keys_input, key_bytes) || !has_slots(buffers.values_input, value_bytes) ||
                !has_slots(buffers.keys_output, key_bytes) || !has_slots(buffers.values_output, value_bytes) ||
                !has_slots(buffers.states_output, sizeof(std::uint32_t)) ||
                buffers.count_output.get() == nullptr ||
                buffers.count_output.getInfo<CL_MEM_SIZE>() < sizeof(std::uint32_t)) {
                return Status::InvalidArgument;
            }

            auto*            accelerator = get_acc_cl();
            CLProgramBuilder builder;
            setup_sort_and_combine_builder(builder, config, accelerator, value_type)
                    .add_define("SAC_COL_BITS", static_cast<int>(combine_config.col_bits))
                    .add_define("SAC_ADDITIVE_IDENTITY", combine_config.additive_identity)
                    .add_define("SAC_ADD_VALUES(a, b)", std::string("SAC_ADD(a, b)"))
                    .add_define("SAC_SAME_ELEMENT(a, b)", std::string("((a) == (b))"))
                    .add_define("SAC_SAME_ROW(a, b)", std::string("(((a) >> SAC_COL_BITS) == ((b) >> SAC_COL_BITS))"))
                    .add_op("SAC_ADD", add_op)
                    .acquire();

            auto kernel = builder.make_kernel("spla_sac_combine_kernel");
            kernel.setArg(0, buffers.keys_input);
            kernel.setArg(1, buffers.values_input);
            kernel.setArg(2, buffers.keys_output);
            kernel.setArg(3, buffers.values_output);
            kernel.setArg(4, buffers.states_output);
            kernel.setArg(5, buffers.count_output);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_SORT_AND_COMBINE_HPP
