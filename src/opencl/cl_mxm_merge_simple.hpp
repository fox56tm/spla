#ifndef SPLA_CL_MXM_MERGE_SIMPLE_HPP
#define SPLA_CL_MXM_MERGE_SIMPLE_HPP

#include <core/common.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_chunk.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/cl_sort_and_combine.hpp>
#include <opencl/cl_work_distribution.hpp>
#include <opencl/generated/auto_mxm_merge_simple.hpp>

#include <spla/config.hpp>
#include <spla/op.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace spla {
    namespace cl_mxm {

        struct MergeSimpleConfig {
            uint              threads                   = 256u;
            uint              input_elements_per_thread = 4u;
            uint              key_bits                  = 32u;
            ref_ptr<Type>     value_type;
            ref_ptr<OpBinary> add_op;
            std::string       additive_identity;
        };

        struct MergeSimpleLimits {
            uint        max_wgs       = 0u;
            std::size_t max_local_mem = 0u;
            uint        mem_banks     = 32u;
            uint        wave_size     = 32u;
        };

        struct MergeSimpleBuffers {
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
            cl::Buffer              shared_rows_handled;
            cl::Buffer              chunk_pointer_pos;
            uint                    block_count            = 0u;
            uint                    shared_row_count       = 0u;
            uint                    row_slots              = 0u;
            uint                    chunk_size             = 0u;
            uint                    chunk_pointer_capacity = 0u;
            uint                    restart_offset         = 0u;
            uint                    segment                = 0u;
        };

        static inline uint merge_simple_bit_width(uint value) {
            uint bits = 0u;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits;
        }

        static inline uint merge_simple_elements_per_thread(const MergeSimpleConfig& config) {
            return 2u * config.input_elements_per_thread;
        }

        static inline uint merge_simple_col_bits(const MergeSimpleConfig& config) {
            if (config.key_bits == 64u) {
                return 32u;
            }
            return 32u - merge_simple_bit_width(config.threads - 1u);
        }

        static inline uint merge_simple_sort_bits(const MergeSimpleConfig& config) {
            if (config.key_bits == 32u) {
                return 32u;
            }
            return 32u + merge_simple_bit_width(config.threads - 1u) + 1u;
        }

        static inline std::size_t merge_simple_key_bytes(const MergeSimpleConfig& config) {
            return config.key_bits == 64u ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
        }

        static inline MergeSimpleLimits current_merge_simple_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return MergeSimpleLimits{};
            }
            return MergeSimpleLimits{accelerator->get_max_wgs(),
                                     accelerator->get_max_local_mem(),
                                     accelerator->get_num_of_mem_banks(),
                                     accelerator->get_wave_size()};
        }

        static inline Status merge_simple_sort_config(const MergeSimpleConfig& config,
                                                      SortAndCombineConfig&    result) {
            const Status status = sort_and_combine_value_type(config.value_type, result.value_type);
            if (status != Status::Ok) {
                return status;
            }
            result.threads             = config.threads;
            result.elements_per_thread = merge_simple_elements_per_thread(config);
            result.key_bits            = config.key_bits;
            result.sort_bits           = merge_simple_sort_bits(config);
            return Status::Ok;
        }

        static inline std::size_t merge_simple_common_local_bytes(const MergeSimpleConfig& config,
                                                                  uint                     mem_banks) {
            const auto threads     = static_cast<std::size_t>(config.threads);
            const auto meta_slots  = local_memory_slots(2u * threads, mem_banks);
            const auto index_slots = local_memory_slots(threads, mem_banks);
            return 4u * sizeof(std::uint32_t) + index_slots * sizeof(std::uint32_t) +
                   meta_slots * (sizeof(std::uint64_t) + 2u * sizeof(std::uint32_t));
        }

        /**
         * @brief Computes work-distribution local-memory footprint for `MxMMergeSimpleWork`.
         *
         * In `union MxMMergeSimpleScratch`, `work.work_sum` is unpadded (`2 * threads + 1` ints), so
         * `work.scan_sum` aliases the tail of `load.counts`; the kernel therefore executes
         * `barrier(CLK_LOCAL_MEM_FENCE)` after reading `load.counts` and before `wd_initialize`.
         */
        static inline std::size_t merge_simple_work_local_bytes(const MergeSimpleConfig& config,
                                                                uint                     mem_banks) {
            WorkDistributionConfig work_config;
            work_config.threads                     = config.threads;
            work_config.elements_per_thread_in      = 2u;
            work_config.max_elements_per_thread_out = merge_simple_elements_per_thread(config);
            work_config.block_in                    = 1u;
            work_config.block_out                   = 0u;
            return local_memory_bytes(work_config, mem_banks);
        }

        static inline std::size_t merge_simple_sac_local_bytes(const MergeSimpleConfig& config,
                                                               uint                     mem_banks) {
            SortAndCombineConfig sac_config;
            if (merge_simple_sort_config(config, sac_config) != Status::Ok) {
                return 0u;
            }
            return sac_local_memory_bytes(sac_config, mem_banks);
        }

        static inline std::size_t merge_simple_out_local_bytes(const MergeSimpleConfig& config,
                                                               std::size_t              value_bytes,
                                                               uint                     mem_banks) {
            const auto slots = local_memory_slots(config.threads, mem_banks);
            return slots * (value_bytes + 5u * sizeof(std::uint32_t));
        }

        static inline std::size_t merge_simple_local_memory_bytes(const MergeSimpleConfig& config,
                                                                  const MergeSimpleLimits& limits) {
            const auto value_bytes = config.value_type.get() == nullptr
                                             ? static_cast<std::size_t>(0u)
                                             : static_cast<std::size_t>(config.value_type->get_size());
            const auto key_bytes   = merge_simple_key_bytes(config);
            const auto alignment   = std::max(sizeof(std::uint64_t), key_bytes);
            const auto scratch     = std::max(std::max(merge_simple_work_local_bytes(config, limits.mem_banks),
                                                       merge_simple_sac_local_bytes(config, limits.mem_banks)),
                                              merge_simple_out_local_bytes(config, value_bytes, limits.mem_banks));
            const auto aligned     = ((scratch + alignment - 1u) / alignment) * alignment;
            return merge_simple_common_local_bytes(config, limits.mem_banks) + aligned;
        }

        static inline Status validate_merge_simple_config(const MergeSimpleConfig& config,
                                                          const MergeSimpleLimits& limits = current_merge_simple_limits()) {
            if (limits.max_wgs == 0u || limits.max_local_mem == 0u || limits.mem_banks == 0u ||
                limits.wave_size == 0u) {
                return Status::NoAcceleration;
            }
            if (config.value_type.get() == nullptr || config.add_op.get() == nullptr ||
                config.add_op->get_type_res().get() == nullptr ||
                config.add_op->get_type_res()->get_cpp() != config.value_type->get_cpp() ||
                config.additive_identity.empty()) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_config: invalid type/op or empty identity");
                return Status::InvalidArgument;
            }
            const auto value_size = static_cast<std::size_t>(config.value_type->get_size());
            if (value_size == 0u || value_size > sizeof(std::uint64_t)) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_config: invalid value_size=" << value_size);
                return Status::InvalidArgument;
            }

            SortAndCombineConfig sac_config;
            if (merge_simple_sort_config(config, sac_config) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_config: merge_simple_sort_config failed");
                return Status::InvalidArgument;
            }

            if (!is_power_of_two(config.threads) || config.threads < 2u || config.threads > limits.max_wgs ||
                config.input_elements_per_thread == 0u || config.input_elements_per_thread > 4u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_simple_config: invalid threads=" << config.threads
                                                                         << " max_wgs=" << limits.max_wgs
                                                                         << " input_elements_per_thread=" << config.input_elements_per_thread);
                return Status::InvalidArgument;
            }

            const auto elements = static_cast<std::size_t>(merge_simple_elements_per_thread(config));
            const auto tile     = static_cast<std::size_t>(config.threads) * elements;
            if (tile == 0u || tile > 0x7fffu ||
                tile > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_config: invalid tile=" << tile);
                return Status::InvalidArgument;
            }

            if (config.key_bits != 32u && config.key_bits != 64u) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_config: invalid key_bits=" << config.key_bits);
                return Status::InvalidArgument;
            }
            const auto col_bits  = merge_simple_col_bits(config);
            const auto sort_bits = merge_simple_sort_bits(config);
            if (col_bits >= config.key_bits || sort_bits == 0u || sort_bits > config.key_bits || col_bits > sort_bits) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_simple_config: invalid bits col=" << col_bits << " sort=" << sort_bits
                                                                          << " key=" << config.key_bits);
                return Status::InvalidArgument;
            }
            if (merge_simple_local_memory_bytes(config, limits) > limits.max_local_mem) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_simple_config: local memory exceeds limit ("
                                << merge_simple_local_memory_bytes(config, limits) << " > " << limits.max_local_mem << ")");
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status validate_merge_simple_buffers(const MergeSimpleConfig&  config,
                                                           const MergeSimpleBuffers& buffers) {
            static_cast<void>(config);
            if (buffers.block_count == 0u || buffers.shared_row_count == 0u || buffers.row_slots == 0u ||
                buffers.chunk_size == 0u ||
                buffers.chunk_pointer_capacity == 0u || buffers.chunk_pointer_capacity > 0x7fffffffu) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_simple_buffers: invalid scalar params block_count="
                                << buffers.block_count << " shared_row_count=" << buffers.shared_row_count
                                << " row_slots=" << buffers.row_slots << " chunk_size=" << buffers.chunk_size
                                << " chunk_pointer_capacity=" << buffers.chunk_pointer_capacity);
                return Status::InvalidArgument;
            }
            const auto handled_slots = static_cast<std::size_t>(buffers.block_count) + buffers.restart_offset;
            if (handled_slots == 0u || handled_slots > static_cast<std::size_t>(std::numeric_limits<uint>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_buffers: invalid handled_slots=" << handled_slots);
                return Status::InvalidArgument;
            }

            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };
            const auto scalar_bytes = sizeof(std::uint32_t);
            if (validate_chunk_segments(buffers.chunks, buffers.chunk_size, buffers.chunk_segments) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "validate_merge_simple_buffers: chunk segment validation failed");
                return Status::InvalidArgument;
            }
            if (!has_bytes(buffers.block_offsets,
                           (static_cast<std::size_t>(buffers.block_count) + 1u) * scalar_bytes) ||
                !has_bytes(buffers.shared_rows,
                           static_cast<std::size_t>(buffers.shared_row_count) * scalar_bytes) ||
                !has_bytes(buffers.output_row_list_heads,
                           static_cast<std::size_t>(buffers.row_slots) * sizeof(std::uint64_t)) ||
                !has_bytes(buffers.output_row_count,
                           static_cast<std::size_t>(buffers.row_slots) * scalar_bytes) ||
                !has_bytes(buffers.chunk_alloc, scalar_bytes) ||
                !has_bytes(buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * sizeof(std::uint64_t)) ||
                !has_bytes(buffers.chunk_pointer_alloc, scalar_bytes) ||
                !has_bytes(buffers.run_flag, scalar_bytes) ||
                !has_bytes(buffers.shared_rows_handled, handled_slots * scalar_bytes) ||
                !has_bytes(buffers.chunk_pointer_pos, scalar_bytes)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_merge_simple_buffers: required buffer missing or undersized block_count="
                                << buffers.block_count << " shared_row_count=" << buffers.shared_row_count);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_merge_simple_builder(CLProgramBuilder&              builder,
                                                                   const MergeSimpleConfig&       config,
                                                                   const MergeSimpleLimits&       limits,
                                                                   const std::vector<cl::Buffer>& chunk_segments = {}) {
            setup_chunk_multi_segment_builder(builder, chunk_segments);
            return builder.set_name("mxm_merge_simple")
                    .add_define("MS_THREADS", static_cast<int>(config.threads))
                    .add_define("MS_ELEMENTS_PER_THREAD", static_cast<int>(merge_simple_elements_per_thread(config)))
                    .add_define("MS_KEY_BITS", static_cast<int>(config.key_bits))
                    .add_define("MS_COL_BITS", static_cast<int>(merge_simple_col_bits(config)))
                    .add_define("MS_ADDITIVE_IDENTITY", config.additive_identity)
                    .add_define("MS_INDEX_TYPE", "uint")
                    .add_define("WARP_SIZE", static_cast<int>(limits.wave_size))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(limits.mem_banks))
                    .add_type("MS_VALUE_TYPE", config.value_type)
                    .add_op("MS_ADD", config.add_op)
                    .set_source(source_mxm_merge_simple);
        }

        static inline Status merge_simple(cl::CommandQueue&         queue,
                                          const MergeSimpleConfig&  config,
                                          const MergeSimpleBuffers& buffers) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto limits = current_merge_simple_limits();
            if (validate_merge_simple_config(config, limits) != Status::Ok ||
                validate_merge_simple_buffers(config, buffers) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "merge_simple: config or buffer validation failed");
                return Status::InvalidArgument;
            }
            if (buffers.block_count > std::numeric_limits<uint>::max() / config.threads) {
                LOG_MSG(Status::InvalidArgument,
                        "merge_simple: global work size overflow block_count=" << buffers.block_count
                                                                              << " threads=" << config.threads);
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            setup_merge_simple_builder(builder, config, limits, buffers.chunk_segments).acquire();
            auto kernel = builder.make_kernel("spla_mxm_merge_simple_kernel");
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
            kernel.setArg(11, buffers.shared_rows_handled);
            kernel.setArg(12, buffers.restart_offset);
            kernel.setArg(13, buffers.chunk_pointer_pos);
            kernel.setArg(14, merge_simple_sort_bits(config));
            kernel.setArg(15, buffers.segment);
            bind_chunk_multi_segment_args(kernel, 16u, buffers.chunk_segments);

            const auto global = buffers.block_count * config.threads;
            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(global),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_MERGE_SIMPLE_HPP
