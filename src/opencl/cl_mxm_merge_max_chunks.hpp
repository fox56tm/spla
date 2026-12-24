#ifndef SPLA_CL_MXM_MERGE_MAX_CHUNKS_HPP
#define SPLA_CL_MXM_MERGE_MAX_CHUNKS_HPP

#include <core/common.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_chunk.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/cl_sort_and_combine.hpp>
#include <opencl/cl_work_distribution.hpp>
#include <opencl/generated/auto_mxm_merge_max_chunks.hpp>

#include <spla/config.hpp>
#include <spla/op.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace spla {
    namespace cl_mxm {

        struct MergeMaxChunksConfig {
            uint              threads                   = 256u;
            uint              input_elements_per_thread = 4u;
            uint              max_chunks                = 16u;
            uint              path_options              = 8u;
            ref_ptr<Type>     left_type;
            ref_ptr<Type>     right_type;
            ref_ptr<Type>     value_type;
            ref_ptr<OpBinary> add_op;
            ref_ptr<OpBinary> multiply_op;
            std::string       additive_identity;
        };

        struct MergeMaxChunksLimits {
            uint        max_wgs       = 0u;
            std::size_t max_local_mem = 0u;
            uint        mem_banks     = 32u;
            uint        wave_size     = 32u;
        };

        struct MergeMaxChunksBuffers {
            cl::Buffer              block_offsets;
            cl::Buffer              shared_rows;
            cl::Buffer              output_row_list_heads;
            cl::Buffer              output_row_count;
            cl::Buffer              chunks;
            std::vector<cl::Buffer> chunk_segments;
            cl::Buffer              chunk_alloc;
            cl::Buffer              chunks_pointers;
            cl::Buffer              chunk_pointer_alloc;
            cl::Buffer              run_flag;
            cl::Buffer              restart_completion;
            cl::Buffer              shared_rows_handled;
            cl::Buffer              direct_indices_base;
            cl::Buffer              direct_values_base;
            cl::Buffer              restart_chunk_indices;
            cl::Buffer              restart_chunk_indices_kind;
            cl::Buffer              restart_chunk_values;
            cl::Buffer              restart_chunk_values_kind;
            cl::Buffer              restart_multiplier;
            cl::Buffer              restart_chunk_element_count;
            cl::Buffer              restart_num_chunks;
            cl::Buffer              chunk_pointer_pos;
            uint                    block_count            = 0u;
            uint                    row_slots              = 0u;
            uint                    chunk_size             = 0u;
            uint                    chunk_pointer_capacity = 0u;
            uint                    restart_offset         = 0u;
            uint                    direct_indices_count   = 0u;
            uint                    direct_values_count    = 0u;
            uint                    segment                = 0u;
        };

        static inline uint mmc_bit_width(uint value) {
            uint bits = 0u;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits;
        }

        static inline uint mmc_elements_per_thread(const MergeMaxChunksConfig& config) {
            return 2u * config.input_elements_per_thread;
        }

        static inline uint mmc_path_bits(const MergeMaxChunksConfig& config) {
            const uint chunk_bits  = config.max_chunks == 0u ? 0u : mmc_bit_width(config.max_chunks - 1u);
            const uint option_bits = mmc_bit_width(config.path_options);
            return std::max(chunk_bits, option_bits);
        }

        static inline uint mmc_path_encoding_bits(const MergeMaxChunksConfig& config) {
            const std::size_t bits = static_cast<std::size_t>(config.max_chunks) * mmc_path_bits(config);
            return bits <= 32u ? 32u : 64u;
        }

        static inline std::size_t mmc_sample_count(const MergeMaxChunksConfig& config) {
            return static_cast<std::size_t>(config.max_chunks) * (static_cast<std::size_t>(config.path_options) + 1u);
        }

        static inline uint mmc_length_samples_per_thread(const MergeMaxChunksConfig& config) {
            if (config.threads == 0u) {
                return 0u;
            }
            return static_cast<uint>((mmc_sample_count(config) + config.threads - 1u) / config.threads);
        }

        static inline uint mmc_path_scan_size(const MergeMaxChunksConfig& config) {
            const std::size_t slots = static_cast<std::size_t>(config.threads) * mmc_length_samples_per_thread(config);
            return slots == 0u ? 0u : static_cast<uint>(pow2_at_least(slots));
        }

        static inline std::size_t mmc_wd_scan_sum_size(const MergeMaxChunksConfig& config) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = 1u;
            work_config.max_elements_per_thread_out = mmc_elements_per_thread(config);
            work_config.block_in                    = 1u;
            work_config.block_out                   = 0u;
            return scan_sum_pow2(work_config);
        }

        static inline std::size_t mmc_wd_scan_max_size(const MergeMaxChunksConfig& config) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = 1u;
            work_config.max_elements_per_thread_out = mmc_elements_per_thread(config);
            work_config.block_in                    = 1u;
            work_config.block_out                   = 0u;
            return scan_max_pow2(work_config);
        }

        static inline std::size_t mmc_type_bytes(const ref_ptr<Type>& type) {
            return type.get() == nullptr ? 0u : static_cast<std::size_t>(type->get_size());
        }

        static inline MergeMaxChunksLimits current_merge_max_chunks_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return MergeMaxChunksLimits{};
            }
            return MergeMaxChunksLimits{accelerator->get_max_wgs(),
                                        accelerator->get_max_local_mem(),
                                        accelerator->get_num_of_mem_banks(),
                                        accelerator->get_wave_size()};
        }

        static inline Status mmc_sort_config(const MergeMaxChunksConfig& config,
                                             SortAndCombineConfig&       result) {
            const Status status = sort_and_combine_value_type(config.value_type, result.value_type);
            if (status != Status::Ok) {
                return status;
            }
            result.threads             = config.threads;
            result.elements_per_thread = mmc_elements_per_thread(config);
            result.key_bits            = 32u;
            result.sort_bits           = 32u;
            return Status::Ok;
        }

        static inline std::size_t mmc_align_up(std::size_t value, std::size_t alignment) {
            return ((value + alignment - 1u) / alignment) * alignment;
        }

        static inline std::size_t mmc_common_local_bytes(const MergeMaxChunksConfig& config) {
            const auto chunks     = static_cast<std::size_t>(config.max_chunks);
            const auto path_bytes = mmc_path_encoding_bits(config) == 64u ? sizeof(std::uint64_t)
                                                                          : sizeof(std::uint32_t);
            const auto left_bytes = mmc_type_bytes(config.left_type);
            const auto left_align = std::max(sizeof(std::uint32_t), std::min<std::size_t>(left_bytes, 8u));

            std::size_t bytes = 10u * sizeof(std::uint32_t);
            bytes += path_bytes;
            bytes = mmc_align_up(bytes, sizeof(std::uint64_t));
            bytes += 2u * chunks * sizeof(std::uint64_t);
            bytes = mmc_align_up(bytes, sizeof(std::uint32_t));
            bytes += 2u * chunks * sizeof(std::uint32_t);
            bytes = mmc_align_up(bytes, left_align);
            bytes += chunks * left_bytes;
            bytes = mmc_align_up(bytes, sizeof(std::uint32_t));
            bytes += 3u * chunks * sizeof(std::uint32_t);
            return mmc_align_up(bytes, sizeof(std::uint64_t));
        }

        static inline std::size_t mmc_index_sort_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            static_cast<void>(mem_banks);
            const auto slots    = static_cast<std::size_t>(config.threads);
            const auto radix    = 16u * slots * sizeof(std::uint32_t);
            const auto exchange = slots * (sizeof(std::uint32_t) + sizeof(std::uint32_t));
            return mmc_align_up(std::max(radix, exchange), sizeof(std::uint64_t));
        }

        static inline std::size_t mmc_sample_sort_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            const auto length = mmc_length_samples_per_thread(config);
            auto       slots  = static_cast<std::size_t>(config.threads) * length;
            if (length > 4u && is_power_of_two(length)) {
                slots = local_memory_slots(slots, mem_banks);
            }
            const auto radix    = 16u * static_cast<std::size_t>(config.threads) * sizeof(std::uint32_t);
            const auto exchange = slots * (sizeof(std::uint32_t) + 2u * sizeof(std::uint32_t));
            return mmc_align_up(std::max(radix, exchange), sizeof(std::uint64_t));
        }

        static inline std::size_t mmc_sample_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            const auto path_bytes   = mmc_path_encoding_bits(config) == 64u ? sizeof(std::uint64_t)
                                                                            : sizeof(std::uint32_t);
            const auto path_slots   = local_memory_slots(mmc_path_scan_size(config), mem_banks);
            const auto sample_slots = local_memory_slots(mmc_length_samples_per_thread(config), mem_banks);
            const auto down_slots   = local_memory_slots(static_cast<std::size_t>(config.threads) + 1u, mem_banks);
            const auto option_slots = local_memory_slots(config.path_options, mem_banks);

            std::size_t bytes = 2u * path_slots * path_bytes;
            bytes += 2u * sample_slots * sizeof(std::uint32_t);
            bytes += sample_slots * 2u * sizeof(std::uint32_t);
            bytes += 2u * down_slots * sizeof(std::uint32_t);
            bytes += static_cast<std::size_t>(config.max_chunks) * option_slots * sizeof(std::uint32_t);
            bytes += sizeof(std::uint32_t);
            return mmc_align_up(bytes, sizeof(std::uint64_t));
        }

        static inline std::size_t mmc_work_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = 1u;
            work_config.max_elements_per_thread_out = mmc_elements_per_thread(config);
            work_config.block_in                    = 1u;
            work_config.block_out                   = 0u;
            return local_memory_bytes(work_config, mem_banks);
        }

        static inline std::size_t mmc_sac_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            SortAndCombineConfig sort_config;
            if (mmc_sort_config(config, sort_config) != Status::Ok) {
                return 0u;
            }
            return sac_local_memory_bytes(sort_config, mem_banks);
        }

        static inline std::size_t mmc_out_local_bytes(const MergeMaxChunksConfig& config, uint mem_banks) {
            const auto slots       = local_memory_slots(config.threads, mem_banks);
            const auto value_bytes = mmc_type_bytes(config.value_type);
            return mmc_align_up(slots * (value_bytes + sizeof(std::uint32_t)), sizeof(std::uint64_t));
        }

        static inline std::size_t merge_max_chunks_local_memory_bytes(const MergeMaxChunksConfig& config,
                                                                      const MergeMaxChunksLimits& limits) {
            const auto scratch = std::max({mmc_index_sort_local_bytes(config, limits.mem_banks),
                                           mmc_sample_sort_local_bytes(config, limits.mem_banks),
                                           mmc_sample_local_bytes(config, limits.mem_banks),
                                           mmc_work_local_bytes(config, limits.mem_banks),
                                           mmc_sac_local_bytes(config, limits.mem_banks),
                                           mmc_out_local_bytes(config, limits.mem_banks)});
            return mmc_common_local_bytes(config) + mmc_align_up(scratch, sizeof(std::uint64_t));
        }

        static inline Status validate_merge_max_chunks_config(const MergeMaxChunksConfig& config,
                                                              const MergeMaxChunksLimits& limits = current_merge_max_chunks_limits()) {
            if (limits.max_wgs == 0u || limits.max_local_mem == 0u || limits.mem_banks == 0u ||
                limits.wave_size == 0u) {
                return Status::NoAcceleration;
            }
            if (config.left_type.get() == nullptr || config.right_type.get() == nullptr ||
                config.value_type.get() == nullptr || config.add_op.get() == nullptr ||
                config.multiply_op.get() == nullptr || config.additive_identity.empty()) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: null type/op or empty identity");
                return Status::InvalidArgument;
            }
            const auto left_bytes  = mmc_type_bytes(config.left_type);
            const auto right_bytes = mmc_type_bytes(config.right_type);
            const auto value_bytes = mmc_type_bytes(config.value_type);
            if (left_bytes == 0u || left_bytes > sizeof(std::uint64_t) || right_bytes == 0u ||
                right_bytes > sizeof(std::uint64_t) || value_bytes == 0u ||
                value_bytes > sizeof(std::uint64_t)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_config: invalid type sizes left=" << left_bytes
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
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: add_op type mismatch");
                return Status::InvalidArgument;
            }
            if (config.multiply_op->get_type_res().get() == nullptr ||
                config.multiply_op->get_type_arg_0().get() == nullptr ||
                config.multiply_op->get_type_arg_1().get() == nullptr ||
                std::string(config.multiply_op->get_type_res()->get_cpp()) != value_cpp ||
                std::string(config.multiply_op->get_type_arg_0()->get_cpp()) != left_cpp ||
                std::string(config.multiply_op->get_type_arg_1()->get_cpp()) != right_cpp) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: multiply_op type mismatch");
                return Status::InvalidArgument;
            }

            SortAndCombineConfig sort_config;
            if (mmc_sort_config(config, sort_config) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: mmc_sort_config failed");
                return Status::InvalidArgument;
            }
            if (!is_power_of_two(config.threads) || config.threads < 2u || config.threads > limits.max_wgs ||
                !is_power_of_two(config.input_elements_per_thread) ||
                config.input_elements_per_thread == 0u || config.input_elements_per_thread > 4u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_config: invalid threads=" << config.threads
                                                                             << " max_wgs=" << limits.max_wgs
                                                                             << " input_elements_per_thread=" << config.input_elements_per_thread);
                return Status::InvalidArgument;
            }
            const auto elements = static_cast<std::size_t>(mmc_elements_per_thread(config));
            const auto tile     = static_cast<std::size_t>(config.threads) * elements;
            if (tile == 0u || tile > 0x7fffu ||
                tile > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: invalid tile=" << tile);
                return Status::InvalidArgument;
            }
            if (config.max_chunks == 0u || config.max_chunks > 0xffffu || config.path_options == 0u ||
                config.path_options > 0xffffu) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_config: invalid max_chunks=" << config.max_chunks
                                                                                << " path_options=" << config.path_options);
                return Status::InvalidArgument;
            }
            const auto path_bits = mmc_path_bits(config);
            if (path_bits == 0u || path_bits >= 32u ||
                static_cast<std::size_t>(config.path_options) >= (std::size_t{1u} << path_bits) ||
                static_cast<std::size_t>(config.max_chunks) * path_bits > 64u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_config: invalid path_bits=" << path_bits
                                                                               << " max_chunks=" << config.max_chunks
                                                                               << " path_options=" << config.path_options);
                return Status::InvalidArgument;
            }
            const auto path_scan_size = static_cast<std::size_t>(mmc_path_scan_size(config));
            if (path_scan_size == 0u || path_scan_size > static_cast<std::size_t>(std::numeric_limits<uint>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_config: invalid path_scan_size=" << path_scan_size);
                return Status::InvalidArgument;
            }
            if (merge_max_chunks_local_memory_bytes(config, limits) > limits.max_local_mem) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_config: local memory exceeds limit ("
                                << merge_max_chunks_local_memory_bytes(config, limits) << " > " << limits.max_local_mem << ")");
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status validate_merge_max_chunks_buffers(const MergeMaxChunksConfig&  config,
                                                               const MergeMaxChunksBuffers& buffers) {
            if (buffers.block_count == 0u || buffers.row_slots == 0u || buffers.chunk_size == 0u ||
                buffers.chunk_pointer_capacity == 0u ||
                buffers.chunk_pointer_capacity > 0x7fffffffu || buffers.direct_indices_count == 0u ||
                buffers.direct_values_count == 0u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_buffers: invalid scalar params block_count="
                                << buffers.block_count << " row_slots=" << buffers.row_slots
                                << " chunk_size=" << buffers.chunk_size
                                << " chunk_pointer_capacity=" << buffers.chunk_pointer_capacity);
                return Status::InvalidArgument;
            }
            if (buffers.block_count > std::numeric_limits<uint>::max() / config.max_chunks) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_buffers: restart_slots overflow block_count="
                                << buffers.block_count << " max_chunks=" << config.max_chunks);
                return Status::InvalidArgument;
            }
            const auto restart_slots = static_cast<std::size_t>(buffers.block_count) * config.max_chunks;
            const auto handled_slots = static_cast<std::size_t>(buffers.block_count) + buffers.restart_offset;
            if (restart_slots > static_cast<std::size_t>(std::numeric_limits<uint>::max()) ||
                handled_slots == 0u ||
                handled_slots > static_cast<std::size_t>(std::numeric_limits<uint>::max())) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_buffers: invalid restart_slots=" << restart_slots
                                                                                    << " handled_slots=" << handled_slots);
                return Status::InvalidArgument;
            }

            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };
            const auto scalar_bytes = sizeof(std::uint32_t);
            const auto index_bytes  = sizeof(std::uint32_t);
            const auto path_bytes   = sizeof(std::uint64_t);
            const auto left_bytes   = mmc_type_bytes(config.left_type);
            const auto right_bytes  = mmc_type_bytes(config.right_type);
            if (validate_chunk_segments(buffers.chunks, buffers.chunk_size, buffers.chunk_segments) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_max_chunks_buffers: chunk segment validation failed");
                return Status::InvalidArgument;
            }
            if (!has_bytes(buffers.block_offsets,
                           (static_cast<std::size_t>(buffers.block_count) + 1u) * scalar_bytes) ||
                !has_bytes(buffers.shared_rows, static_cast<std::size_t>(buffers.block_count) * scalar_bytes) ||
                !has_bytes(buffers.output_row_list_heads,
                           static_cast<std::size_t>(buffers.row_slots) * path_bytes) ||
                !has_bytes(buffers.output_row_count, static_cast<std::size_t>(buffers.row_slots) * scalar_bytes) ||
                !has_bytes(buffers.chunk_alloc, scalar_bytes) ||
                !has_bytes(buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * path_bytes) ||
                !has_bytes(buffers.chunk_pointer_alloc, scalar_bytes) ||
                !has_bytes(buffers.run_flag, scalar_bytes) ||
                !has_bytes(buffers.restart_completion, handled_slots * scalar_bytes) ||
                !has_bytes(buffers.shared_rows_handled, handled_slots * scalar_bytes) ||
                !has_bytes(buffers.direct_indices_base,
                           static_cast<std::size_t>(buffers.direct_indices_count) * index_bytes) ||
                !has_bytes(buffers.direct_values_base,
                           static_cast<std::size_t>(buffers.direct_values_count) * right_bytes) ||
                !has_bytes(buffers.restart_chunk_indices, restart_slots * path_bytes) ||
                !has_bytes(buffers.restart_chunk_indices_kind, restart_slots * scalar_bytes) ||
                !has_bytes(buffers.restart_chunk_values, restart_slots * path_bytes) ||
                !has_bytes(buffers.restart_chunk_values_kind, restart_slots * scalar_bytes) ||
                !has_bytes(buffers.restart_multiplier, restart_slots * left_bytes) ||
                !has_bytes(buffers.restart_chunk_element_count, restart_slots * scalar_bytes) ||
                !has_bytes(buffers.restart_num_chunks, static_cast<std::size_t>(buffers.block_count) * scalar_bytes) ||
                !has_bytes(buffers.chunk_pointer_pos, scalar_bytes)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_max_chunks_buffers: required buffer missing or undersized block_count="
                                << buffers.block_count << " restart_slots=" << restart_slots);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_merge_max_chunks_builder(CLProgramBuilder&              builder,
                                                                       const MergeMaxChunksConfig&    config,
                                                                       const MergeMaxChunksLimits&    limits,
                                                                       const std::vector<cl::Buffer>& chunk_segments = {}) {
            setup_chunk_multi_segment_builder(builder, chunk_segments);
            return builder.set_name("mxm_merge_max_chunks")
                    .add_define("MMC_THREADS", static_cast<int>(config.threads))
                    .add_define("MMC_INPUT_ELEMENTS_PER_THREAD", static_cast<int>(config.input_elements_per_thread))
                    .add_define("MMC_MAX_CHUNKS", static_cast<int>(config.max_chunks))
                    .add_define("MMC_PATH_OPTIONS", static_cast<int>(config.path_options))
                    .add_define("MMC_PATH_BITS", static_cast<int>(mmc_path_bits(config)))
                    .add_define("MMC_KEY_BITS", 32)
                    .add_define("MMC_PATH_ENCODING_BITS", static_cast<int>(mmc_path_encoding_bits(config)))
                    .add_define("MMC_LENGTH_SAMPLES_PER_THREAD", static_cast<int>(mmc_length_samples_per_thread(config)))
                    .add_define("MMC_PATH_SCAN_SIZE", static_cast<int>(mmc_path_scan_size(config)))
                    .add_define("MMC_ADDITIVE_IDENTITY", config.additive_identity)
                    .add_define("MMC_INDEX_TYPE", "uint")
                    .add_define("WARP_SIZE", static_cast<int>(limits.wave_size))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(limits.mem_banks))
                    .add_type("MMC_LEFT_TYPE", config.left_type)
                    .add_type("MMC_RIGHT_TYPE", config.right_type)
                    .add_type("MMC_VALUE_TYPE", config.value_type)
                    .add_define("MMC_ADD(a, b)", std::string("MMC_ADD_OP(a, b)"))
                    .add_define("MMC_MUL(a, b)", std::string("MMC_MUL_OP(a, b)"))
                    .add_op("MMC_ADD_OP", config.add_op)
                    .add_op("MMC_MUL_OP", config.multiply_op)
                    .set_source(source_mxm_merge_max_chunks);
        }

        static inline Status merge_max_chunks(cl::CommandQueue&            queue,
                                              const MergeMaxChunksConfig&  config,
                                              const MergeMaxChunksBuffers& buffers) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto limits = current_merge_max_chunks_limits();
            if (validate_merge_max_chunks_config(config, limits) != Status::Ok ||
                validate_merge_max_chunks_buffers(config, buffers) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "merge_max_chunks: config or buffer validation failed");
                return Status::InvalidArgument;
            }
            if (buffers.block_count > std::numeric_limits<uint>::max() / config.threads) {
                LOG_MSG(Status::InvalidArgument,
                        "merge_max_chunks: global work size overflow block_count=" << buffers.block_count
                                                                                  << " threads=" << config.threads);
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            setup_merge_max_chunks_builder(builder, config, limits, buffers.chunk_segments).acquire();
            auto kernel = builder.make_kernel("spla_mxm_merge_max_chunks_kernel");
            kernel.setArg(0, buffers.block_offsets);
            kernel.setArg(1, buffers.shared_rows);
            kernel.setArg(2, buffers.output_row_list_heads);
            kernel.setArg(3, buffers.output_row_count);
            kernel.setArg(4, buffers.chunks);
            kernel.setArg(5, buffers.chunk_alloc);
            kernel.setArg(6, buffers.chunk_size);
            kernel.setArg(7, buffers.chunks_pointers);
            kernel.setArg(8, buffers.chunk_pointer_alloc);
            kernel.setArg(9, buffers.chunk_pointer_capacity);
            kernel.setArg(10, buffers.run_flag);
            kernel.setArg(11, buffers.restart_completion);
            kernel.setArg(12, buffers.shared_rows_handled);
            kernel.setArg(13, buffers.direct_indices_base);
            kernel.setArg(14, buffers.direct_values_base);
            kernel.setArg(15, buffers.restart_chunk_indices);
            kernel.setArg(16, buffers.restart_chunk_indices_kind);
            kernel.setArg(17, buffers.restart_chunk_values);
            kernel.setArg(18, buffers.restart_chunk_values_kind);
            kernel.setArg(19, buffers.restart_multiplier);
            kernel.setArg(20, buffers.restart_chunk_element_count);
            kernel.setArg(21, buffers.restart_num_chunks);
            kernel.setArg(22, buffers.restart_offset);
            kernel.setArg(23, buffers.chunk_pointer_pos);
            kernel.setArg(24, buffers.segment);
            bind_chunk_multi_segment_args(kernel, 25u, buffers.chunk_segments);

            const auto global = buffers.block_count * config.threads;
            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(global),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_MERGE_MAX_CHUNKS_HPP
