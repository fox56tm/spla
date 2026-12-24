#ifndef SPLA_CL_MXM_MERGE_GENERALIZED_HPP
#define SPLA_CL_MXM_MERGE_GENERALIZED_HPP

#include <core/common.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_chunk.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/cl_sort_and_combine.hpp>
#include <opencl/cl_work_distribution.hpp>
#include <opencl/generated/auto_mxm_merge_generalized.hpp>

#include <spla/config.hpp>
#include <spla/op.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace spla {
    namespace cl_mxm {

        struct MergeGeneralizedConfig {
            uint              threads                   = 128u;
            uint              input_elements_per_thread = 2u;
            uint              max_chunks                = 256u;
            uint              path_options              = 8u;
            ref_ptr<Type>     left_type;
            ref_ptr<Type>     right_type;
            ref_ptr<Type>     value_type;
            ref_ptr<OpBinary> add_op;
            ref_ptr<OpBinary> multiply_op;
            std::string       additive_identity;
        };

        struct MergeGeneralizedLimits {
            uint        max_wgs       = 0u;
            std::size_t max_local_mem = 0u;
            uint        mem_banks     = 32u;
            uint        wave_size     = 32u;
        };

        struct MergeGeneralizedBuffers {
            cl::Buffer              block_offsets;
            cl::Buffer              shared_rows;
            cl::Buffer              output_row_list_heads;
            cl::Buffer              output_row_count;
            cl::Buffer              chunks;
            std::vector<cl::Buffer> chunk_segments;
            cl::Buffer              chunk_alloc;
            cl::Buffer              chunk_pre_alloc;
            cl::Buffer              direct_indices_base;
            cl::Buffer              direct_values_base;
            cl::Buffer              chunks_pointers;
            cl::Buffer              chunk_pointer_alloc;
            cl::Buffer              run_flag;
            cl::Buffer              restart_completion;
            cl::Buffer              shared_rows_handled;
            cl::Buffer              restart_sample_offsets;
            cl::Buffer              restart_chunk_elements_consumed_and_path;
            cl::Buffer              chunk_pointer_pos;
            uint                    block_count                  = 0u;
            uint                    row_slots                    = 0u;
            uint                    chunk_size                   = 0u;
            uint                    chunk_pointer_capacity       = 0u;
            uint                    restart_offset               = 0u;
            uint                    direct_indices_count         = 0u;
            uint                    direct_values_count          = 0u;
            uint                    restart_sample_offsets_count = 0u;
            uint                    restart_path_count           = 0u;
            uint                    segment                      = 0u;
        };

        static inline uint mgg_elements_per_thread(const MergeGeneralizedConfig& config) {
            return 2u * config.input_elements_per_thread;
        }

        static inline uint mgg_length_samples_per_thread(const MergeGeneralizedConfig& config) {
            if (config.threads == 0u) {
                return 0u;
            }
            return (config.max_chunks + config.threads - 1u) / config.threads;
        }

        static inline std::size_t mgg_wd_scan_sum_size(const MergeGeneralizedConfig& config) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = mgg_length_samples_per_thread(config);
            work_config.max_elements_per_thread_out = mgg_elements_per_thread(config);
            work_config.block_in                    = 0u;
            work_config.block_out                   = 0u;
            return scan_sum_pow2(work_config);
        }

        static inline std::size_t mgg_wd_scan_max_size(const MergeGeneralizedConfig& config) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = mgg_length_samples_per_thread(config);
            work_config.max_elements_per_thread_out = mgg_elements_per_thread(config);
            work_config.block_in                    = 0u;
            work_config.block_out                   = 0u;
            return scan_max_pow2(work_config);
        }

        static inline std::size_t mgg_type_bytes(const ref_ptr<Type>& type) {
            return type.get() == nullptr ? 0u : static_cast<std::size_t>(type->get_size());
        }

        static inline MergeGeneralizedLimits current_merge_generalized_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return MergeGeneralizedLimits{};
            }
            return MergeGeneralizedLimits{accelerator->get_max_wgs(),
                                          accelerator->get_max_local_mem(),
                                          accelerator->get_num_of_mem_banks(),
                                          accelerator->get_wave_size()};
        }

        static inline Status mgg_sort_config(const MergeGeneralizedConfig& config,
                                             SortAndCombineConfig&         result) {
            const Status status = sort_and_combine_value_type(config.value_type, result.value_type);
            if (status != Status::Ok) {
                return status;
            }
            result.threads             = config.threads;
            result.elements_per_thread = mgg_elements_per_thread(config);
            result.key_bits            = 32u;
            result.sort_bits           = 32u;
            return Status::Ok;
        }

        static inline std::size_t mgg_align_up(std::size_t value, std::size_t alignment) {
            return ((value + alignment - 1u) / alignment) * alignment;
        }

        static inline std::size_t mgg_common_local_bytes(const MergeGeneralizedConfig& config,
                                                         bool                          multi_segment = false) {
            const auto chunks       = static_cast<std::size_t>(config.max_chunks);
            const auto left_bytes   = mgg_type_bytes(config.left_type);
            const auto left_align   = std::max(sizeof(std::uint32_t), std::min<std::size_t>(left_bytes, 8u));
            const auto offset_bytes = multi_segment ? sizeof(std::uint64_t) : sizeof(std::uint32_t);

            std::size_t bytes = 12u * sizeof(std::uint32_t);
            bytes             = mgg_align_up(bytes, offset_bytes);
            bytes += 2u * chunks * offset_bytes;
            bytes = mgg_align_up(bytes, sizeof(std::uint32_t));
            bytes += 2u * chunks * sizeof(std::uint32_t);
            bytes = mgg_align_up(bytes, left_align);
            bytes += chunks * left_bytes;
            bytes = mgg_align_up(bytes, sizeof(std::uint32_t));
            bytes += 4u * chunks * sizeof(std::uint32_t);
            bytes += static_cast<std::size_t>(config.threads) * sizeof(std::uint32_t);
            bytes += 2u * sizeof(std::uint32_t);
            return mgg_align_up(bytes, sizeof(std::uint64_t));
        }

        static inline std::size_t mgg_reduce_local_bytes(const MergeGeneralizedConfig& config, uint mem_banks) {
            const auto slots = local_memory_slots(config.threads, mem_banks);
            return mgg_align_up(slots * sizeof(std::uint32_t), sizeof(std::uint64_t));
        }

        static inline std::size_t mgg_index_sort_local_bytes(const MergeGeneralizedConfig& config, uint mem_banks) {
            const auto length = mgg_length_samples_per_thread(config);
            auto       slots  = static_cast<std::size_t>(config.threads) * length;
            if (length > 4u && is_power_of_two(length)) {
                slots = local_memory_slots(slots, mem_banks);
            }
            const auto radix    = 16u * static_cast<std::size_t>(config.threads) * sizeof(std::uint32_t);
            const auto exchange = slots * (sizeof(std::uint32_t) + sizeof(std::uint32_t));
            return mgg_align_up(std::max(radix, exchange), sizeof(std::uint64_t));
        }

        static inline std::size_t mgg_work_local_bytes(const MergeGeneralizedConfig& config, uint mem_banks) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = mgg_length_samples_per_thread(config);
            work_config.max_elements_per_thread_out = mgg_elements_per_thread(config);
            work_config.block_in                    = 0u;
            work_config.block_out                   = 0u;
            return local_memory_bytes(work_config, mem_banks);
        }

        static inline std::size_t mgg_sac_local_bytes(const MergeGeneralizedConfig& config, uint mem_banks) {
            SortAndCombineConfig sort_config;
            if (mgg_sort_config(config, sort_config) != Status::Ok) {
                return 0u;
            }
            return sac_local_memory_bytes(sort_config, mem_banks);
        }

        static inline std::size_t mgg_out_local_bytes(const MergeGeneralizedConfig& config, uint mem_banks) {
            const auto slots       = local_memory_slots(config.threads, mem_banks);
            const auto value_bytes = mgg_type_bytes(config.value_type);
            return mgg_align_up(slots * (value_bytes + sizeof(std::uint32_t)), sizeof(std::uint64_t));
        }

        static inline std::size_t merge_generalized_local_memory_bytes(const MergeGeneralizedConfig& config,
                                                                       const MergeGeneralizedLimits& limits,
                                                                       bool                          multi_segment = false) {
            const auto scratch = std::max({mgg_reduce_local_bytes(config, limits.mem_banks),
                                           mgg_index_sort_local_bytes(config, limits.mem_banks),
                                           mgg_work_local_bytes(config, limits.mem_banks),
                                           mgg_sac_local_bytes(config, limits.mem_banks),
                                           mgg_out_local_bytes(config, limits.mem_banks)});
            return mgg_common_local_bytes(config, multi_segment) + mgg_align_up(scratch, sizeof(std::uint64_t));
        }

        static inline Status validate_merge_generalized_config(const MergeGeneralizedConfig& config,
                                                               const MergeGeneralizedLimits& limits        = current_merge_generalized_limits(),
                                                               bool                          multi_segment = false) {
            if (limits.max_wgs == 0u || limits.max_local_mem == 0u || limits.mem_banks == 0u ||
                limits.wave_size == 0u) {
                return Status::NoAcceleration;
            }
            if (config.left_type.get() == nullptr || config.right_type.get() == nullptr ||
                config.value_type.get() == nullptr || config.add_op.get() == nullptr ||
                config.multiply_op.get() == nullptr || config.additive_identity.empty()) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_config: null type/op or empty identity");
                return Status::InvalidArgument;
            }
            const auto left_bytes  = mgg_type_bytes(config.left_type);
            const auto right_bytes = mgg_type_bytes(config.right_type);
            const auto value_bytes = mgg_type_bytes(config.value_type);
            if (left_bytes == 0u || left_bytes > sizeof(std::uint64_t) || right_bytes == 0u ||
                right_bytes > sizeof(std::uint64_t) || value_bytes == 0u ||
                value_bytes > sizeof(std::uint64_t)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_config: invalid type sizes left=" << left_bytes
                                                                                      << " right=" << right_bytes
                                                                                      << " value=" << value_bytes);
                return Status::InvalidArgument;
            }
            const std::string left_cpp(config.left_type->get_cpp());
            const std::string right_cpp(config.right_type->get_cpp());
            const std::string value_cpp(config.value_type->get_cpp());
            if (config.add_op->get_type_res().get() == nullptr ||
                config.add_op->get_type_arg_0().get() == nullptr ||
                config.add_op->get_type_arg_1().get() == nullptr ||
                std::string(config.add_op->get_type_res()->get_cpp()) != value_cpp ||
                std::string(config.add_op->get_type_arg_0()->get_cpp()) != value_cpp ||
                std::string(config.add_op->get_type_arg_1()->get_cpp()) != value_cpp) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_config: add_op type mismatch");
                return Status::InvalidArgument;
            }
            if (config.multiply_op->get_type_res().get() == nullptr ||
                config.multiply_op->get_type_arg_0().get() == nullptr ||
                config.multiply_op->get_type_arg_1().get() == nullptr ||
                std::string(config.multiply_op->get_type_res()->get_cpp()) != value_cpp ||
                std::string(config.multiply_op->get_type_arg_0()->get_cpp()) != left_cpp ||
                std::string(config.multiply_op->get_type_arg_1()->get_cpp()) != right_cpp) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_config: multiply_op type mismatch");
                return Status::InvalidArgument;
            }

            SortAndCombineConfig sort_config;
            if (mgg_sort_config(config, sort_config) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_config: mgg_sort_config failed");
                return Status::InvalidArgument;
            }
            if (!is_power_of_two(config.threads) || config.threads < 2u || config.threads > limits.max_wgs ||
                config.input_elements_per_thread == 0u || config.input_elements_per_thread > 4u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_config: invalid threads=" << config.threads
                                                                              << " max_wgs=" << limits.max_wgs
                                                                              << " input_elements_per_thread=" << config.input_elements_per_thread);
                return Status::InvalidArgument;
            }
            const auto elements = static_cast<std::size_t>(mgg_elements_per_thread(config));
            const auto tile     = static_cast<std::size_t>(config.threads) * elements;
            if (tile == 0u || tile > 0x7fffu || tile > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                tile < config.max_chunks) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_config: invalid tile=" << tile << " max_chunks=" << config.max_chunks);
                return Status::InvalidArgument;
            }
            if (config.max_chunks == 0u || config.max_chunks > 0xffffu || config.path_options == 0u ||
                config.path_options > 0xffffu) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_config: invalid max_chunks=" << config.max_chunks
                                                                                 << " path_options=" << config.path_options);
                return Status::InvalidArgument;
            }
            const auto samples = static_cast<std::size_t>(config.threads) *
                                 mgg_length_samples_per_thread(config);
            if (samples == 0u || samples > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                mgg_wd_scan_sum_size(config) > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                mgg_wd_scan_max_size(config) > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_config: invalid samples or scan size");
                return Status::InvalidArgument;
            }
            if (merge_generalized_local_memory_bytes(config, limits, multi_segment) > limits.max_local_mem) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_config: local memory exceeds limit ("
                                << merge_generalized_local_memory_bytes(config, limits, multi_segment)
                                << " > " << limits.max_local_mem << ")");
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status validate_merge_generalized_buffers(const MergeGeneralizedConfig&  config,
                                                                const MergeGeneralizedBuffers& buffers) {
            if (buffers.block_count == 0u || buffers.row_slots == 0u || buffers.chunk_size == 0u ||
                buffers.chunk_pointer_capacity == 0u ||
                buffers.chunk_pointer_capacity > 0x7fffffffu || buffers.direct_indices_count == 0u ||
                buffers.direct_values_count == 0u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_buffers: invalid scalar params block_count="
                                << buffers.block_count << " row_slots=" << buffers.row_slots
                                << " chunk_size=" << buffers.chunk_size
                                << " chunk_pointer_capacity=" << buffers.chunk_pointer_capacity);
                return Status::InvalidArgument;
            }
            if (buffers.block_count > std::numeric_limits<uint>::max() / config.threads) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_buffers: global work size overflow block_count="
                                << buffers.block_count << " threads=" << config.threads);
                return Status::InvalidArgument;
            }
            const std::size_t handled_slots = static_cast<std::size_t>(buffers.block_count) + buffers.restart_offset;
            const std::size_t sample_slots  = static_cast<std::size_t>(buffers.block_count) * config.threads;
            const std::size_t path_slots    = static_cast<std::size_t>(buffers.block_count) *
                                           (static_cast<std::size_t>(config.max_chunks) + 4u);
            if (handled_slots == 0u || handled_slots > static_cast<std::size_t>(std::numeric_limits<uint>::max()) ||
                buffers.restart_sample_offsets_count < sample_slots || buffers.restart_path_count < path_slots) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_buffers: invalid slot counts handled_slots="
                                << handled_slots << " sample_offsets_count=" << buffers.restart_sample_offsets_count
                                << " sample_slots=" << sample_slots
                                << " path_count=" << buffers.restart_path_count << " path_slots=" << path_slots);
                return Status::InvalidArgument;
            }

            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };
            const auto scalar_bytes = sizeof(std::uint32_t);
            const auto index_bytes  = sizeof(std::uint32_t);
            const auto path_bytes   = sizeof(std::uint64_t);
            const auto right_bytes  = mgg_type_bytes(config.right_type);
            if (validate_chunk_segments(buffers.chunks, buffers.chunk_size, buffers.chunk_segments) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_generalized_buffers: chunk segment validation failed");
                return Status::InvalidArgument;
            }
            if (!has_bytes(buffers.block_offsets,
                           (static_cast<std::size_t>(buffers.block_count) + 1u) * scalar_bytes) ||
                !has_bytes(buffers.shared_rows, static_cast<std::size_t>(buffers.block_count) * scalar_bytes) ||
                !has_bytes(buffers.output_row_list_heads, static_cast<std::size_t>(buffers.row_slots) * path_bytes) ||
                !has_bytes(buffers.output_row_count, static_cast<std::size_t>(buffers.row_slots) * scalar_bytes) ||
                !has_bytes(buffers.chunk_alloc, scalar_bytes) ||
                !has_bytes(buffers.chunk_pre_alloc, scalar_bytes) ||
                !has_bytes(buffers.direct_indices_base,
                           static_cast<std::size_t>(buffers.direct_indices_count) * index_bytes) ||
                !has_bytes(buffers.direct_values_base,
                           static_cast<std::size_t>(buffers.direct_values_count) * right_bytes) ||
                !has_bytes(buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * path_bytes) ||
                !has_bytes(buffers.chunk_pointer_alloc, scalar_bytes) ||
                !has_bytes(buffers.run_flag, scalar_bytes) ||
                !has_bytes(buffers.restart_completion, handled_slots * scalar_bytes) ||
                !has_bytes(buffers.shared_rows_handled, handled_slots * scalar_bytes) ||
                !has_bytes(buffers.restart_sample_offsets,
                           static_cast<std::size_t>(buffers.restart_sample_offsets_count) * scalar_bytes) ||
                !has_bytes(buffers.restart_chunk_elements_consumed_and_path,
                           static_cast<std::size_t>(buffers.restart_path_count) * scalar_bytes) ||
                !has_bytes(buffers.chunk_pointer_pos, scalar_bytes)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_generalized_buffers: required buffer missing or undersized block_count="
                                << buffers.block_count << " sample_slots=" << sample_slots);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_merge_generalized_builder(CLProgramBuilder&              builder,
                                                                        const MergeGeneralizedConfig&  config,
                                                                        const MergeGeneralizedLimits&  limits,
                                                                        const std::vector<cl::Buffer>& chunk_segments = {}) {
            setup_chunk_multi_segment_builder(builder, chunk_segments);
            return builder.set_name("mxm_merge_generalized")
                    .add_define("MGG_THREADS", static_cast<int>(config.threads))
                    .add_define("MGG_INPUT_ELEMENTS_PER_THREAD", static_cast<int>(config.input_elements_per_thread))
                    .add_define("MGG_MAX_CHUNKS", static_cast<int>(config.max_chunks))
                    .add_define("MGG_PATH_OPTIONS", static_cast<int>(config.path_options))
                    .add_define("MGG_KEY_BITS", 32)
                    .add_define("MGG_ELEMENTS_PER_THREAD", static_cast<int>(mgg_elements_per_thread(config)))
                    .add_define("MGG_LENGTH_SAMPLES_PER_THREAD",
                                static_cast<int>(mgg_length_samples_per_thread(config)))
                    .add_define("WD_SCAN_SUM_SIZE", static_cast<int>(mgg_wd_scan_sum_size(config)))
                    .add_define("WD_SCAN_MAX_SIZE", static_cast<int>(mgg_wd_scan_max_size(config)))
                    .add_define("MGG_ADDITIVE_IDENTITY", config.additive_identity)
                    .add_define("MGG_INDEX_TYPE", "uint")
                    .add_define("WARP_SIZE", static_cast<int>(limits.wave_size))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(limits.mem_banks))
                    .add_type("MGG_LEFT_TYPE", config.left_type)
                    .add_type("MGG_RIGHT_TYPE", config.right_type)
                    .add_type("MGG_VALUE_TYPE", config.value_type)
                    .add_define("MGG_ADD(a, b)", std::string("MGG_ADD_OP(a, b)"))
                    .add_define("MGG_MUL(a, b)", std::string("MGG_MUL_OP(a, b)"))
                    .add_op("MGG_ADD_OP", config.add_op)
                    .add_op("MGG_MUL_OP", config.multiply_op)
                    .set_source(source_mxm_merge_generalized);
        }

        static inline Status merge_generalized(cl::CommandQueue&              queue,
                                               const MergeGeneralizedConfig&  config,
                                               const MergeGeneralizedBuffers& buffers) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto limits        = current_merge_generalized_limits();
            const bool multi_segment = buffers.chunk_segments.size() > 1u;
            if (validate_merge_generalized_config(config, limits, multi_segment) != Status::Ok ||
                validate_merge_generalized_buffers(config, buffers) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "merge_generalized: config or buffer validation failed");
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            setup_merge_generalized_builder(builder, config, limits, buffers.chunk_segments).acquire();
            auto kernel = builder.make_kernel("spla_mxm_merge_generalized_kernel");
            kernel.setArg(0, buffers.block_offsets);
            kernel.setArg(1, buffers.shared_rows);
            kernel.setArg(2, buffers.output_row_list_heads);
            kernel.setArg(3, buffers.output_row_count);
            kernel.setArg(4, buffers.chunks);
            kernel.setArg(5, buffers.chunk_alloc);
            kernel.setArg(6, buffers.chunk_pre_alloc);
            kernel.setArg(7, buffers.direct_indices_base);
            kernel.setArg(8, buffers.direct_values_base);
            kernel.setArg(9, buffers.chunk_size);
            kernel.setArg(10, buffers.chunks_pointers);
            kernel.setArg(11, buffers.chunk_pointer_alloc);
            kernel.setArg(12, buffers.chunk_pointer_capacity);
            kernel.setArg(13, buffers.run_flag);
            kernel.setArg(14, buffers.restart_completion);
            kernel.setArg(15, buffers.shared_rows_handled);
            kernel.setArg(16, buffers.restart_sample_offsets);
            kernel.setArg(17, buffers.restart_chunk_elements_consumed_and_path);
            kernel.setArg(18, buffers.restart_offset);
            kernel.setArg(19, buffers.chunk_pointer_pos);
            kernel.setArg(20, buffers.segment);
            bind_chunk_multi_segment_args(kernel, 21u, buffers.chunk_segments);

            const auto global = static_cast<std::size_t>(buffers.block_count) * config.threads;
            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(global),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_MERGE_GENERALIZED_HPP
