#ifndef SPLA_CL_MXM_CHUNKS_TO_CSR_HPP
#define SPLA_CL_MXM_CHUNKS_TO_CSR_HPP

#include <core/top.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_mxm_chunk.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/cl_work_distribution.hpp>
#include <opencl/generated/auto_mxm_chunks_to_csr.hpp>

#include <spla/config.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace spla {
    namespace cl_mxm {

        struct ChunksToCsrConfig {
            uint          threads    = 64u;// 64 threads per workgroup reduces wasted lanes/barriers on small chunks
            uint          index_bits = 32u;
            ref_ptr<Type> value_type;
            ref_ptr<Type> direct_value_type;
        };

        struct ChunksToCsrLimits {
            uint max_cu  = 0u;
            uint max_wgs = 0u;
        };

        struct ChunksToCsrBuffers {
            cl::Buffer              chunks;
            std::vector<cl::Buffer> chunk_segments;// Optional multi-segment pool; when non-empty, supersedes chunks/segment
            cl::Buffer              chunks_pointers;
            cl::Buffer              chunk_pointer_alloc;
            cl::Buffer              direct_indices_base;
            cl::Buffer              direct_values_base;
            cl::Buffer              value_out;
            cl::Buffer              index_out;
            cl::Buffer              result_offsets;
            uint                    chunk_size             = 0u;
            uint                    chunk_pointer_capacity = 0u;
            uint                    row_slots              = 0u;
            uint                    output_count           = 0u;
            uint                    direct_indices_count   = 0u;
            uint                    direct_values_count    = 0u;
            uint                    segment                = 0u;
        };

        static inline ChunksToCsrLimits current_chunks_to_csr_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return ChunksToCsrLimits{};
            }
            return ChunksToCsrLimits{accelerator->get_max_cu(), accelerator->get_max_wgs()};
        }

        static inline uint chunks_to_csr_threads(const ChunksToCsrConfig& config,
                                                 const ChunksToCsrLimits& limits) {
            if (limits.max_wgs == 0u) {
                return 0u;
            }
            return std::min(config.threads, limits.max_wgs);
        }

        static inline uint chunks_to_csr_blocks_per_cu(const ChunksToCsrConfig& config,
                                                       const ChunksToCsrLimits& limits) {
            const uint threads = chunks_to_csr_threads(config, limits);
            if (threads == 0u) {
                return 0u;
            }
            return std::max(1u, limits.max_wgs / threads);
        }

        static inline uint chunks_to_csr_global_work_items(const ChunksToCsrConfig& config,
                                                           const ChunksToCsrLimits& limits) {
            const uint threads = chunks_to_csr_threads(config, limits);
            const uint blocks  = chunks_to_csr_blocks_per_cu(config, limits);
            return threads * blocks * limits.max_cu;
        }

        static inline Status validate_chunks_to_csr_config(const ChunksToCsrConfig& config,
                                                           const ChunksToCsrLimits& limits = current_chunks_to_csr_limits()) {
            if (limits.max_cu == 0u || limits.max_wgs == 0u) {
                return Status::NoAcceleration;
            }
            if (config.value_type.get() == nullptr || config.direct_value_type.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument, "validate_chunks_to_csr_config: null value_type or direct_value_type");
                return Status::InvalidArgument;
            }
            const auto value_size        = static_cast<std::size_t>(config.value_type->get_size());
            const auto direct_value_size = static_cast<std::size_t>(config.direct_value_type->get_size());
            if (value_size == 0u || value_size > sizeof(std::uint64_t) ||
                direct_value_size == 0u || direct_value_size > sizeof(std::uint64_t)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunks_to_csr_config: invalid value_size=" << value_size
                                                                             << " direct_value_size=" << direct_value_size);
                return Status::InvalidArgument;
            }
            if (config.index_bits != 32u && config.index_bits != 64u) {
                LOG_MSG(Status::InvalidArgument, "validate_chunks_to_csr_config: invalid index_bits=" << config.index_bits);
                return Status::InvalidArgument;
            }
            const uint max_threads = std::min(256u, limits.max_wgs);
            if (!is_power_of_two(config.threads) || config.threads == 0u || config.threads > max_threads) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunks_to_csr_config: invalid threads=" << config.threads
                                                                          << " max_threads=" << max_threads);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status validate_chunks_to_csr_buffers(const ChunksToCsrConfig&  config,
                                                            const ChunksToCsrBuffers& buffers) {
            if (config.value_type.get() == nullptr || config.direct_value_type.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument, "validate_chunks_to_csr_buffers: null value_type or direct_value_type");
                return Status::InvalidArgument;
            }
            if (buffers.chunk_pointer_capacity == 0u ||
                buffers.row_slots >= std::numeric_limits<uint>::max()) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunks_to_csr_buffers: invalid chunk_pointer_capacity=" << buffers.chunk_pointer_capacity
                                                                                          << " row_slots=" << buffers.row_slots);
                return Status::InvalidArgument;
            }
            ChunkConfig chunk_config;
            chunk_config.value_type = config.value_type;
            chunk_config.index_bits = config.index_bits;
            if (buffers.chunk_size < make_chunk_layout(chunk_config).header_bytes) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunks_to_csr_buffers: chunk_size=" << buffers.chunk_size << " smaller than header");
                return Status::InvalidArgument;
            }
            const auto value_bytes        = static_cast<std::size_t>(config.value_type->get_size());
            const auto direct_value_bytes = static_cast<std::size_t>(config.direct_value_type->get_size());
            const auto index_bytes        = static_cast<std::size_t>(config.index_bits / 8u);
            const auto scalar_bytes       = sizeof(std::uint32_t);

            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };

            if (buffers.chunk_segments.empty()) {
                if (!has_bytes(buffers.chunks, buffers.chunk_size)) {
                    LOG_MSG(Status::InvalidArgument,
                            "validate_chunks_to_csr_buffers: chunks buffer missing or smaller than chunk_size=" << buffers.chunk_size);
                    return Status::InvalidArgument;
                }
            } else {
                if (buffers.chunk_segments.size() > std::numeric_limits<uint>::max()) {
                    LOG_MSG(Status::InvalidArgument,
                            "validate_chunks_to_csr_buffers: chunk_segments count exceeds uint32: " << buffers.chunk_segments.size());
                    return Status::InvalidArgument;
                }
                for (const auto& seg_buf : buffers.chunk_segments) {
                    if (!has_bytes(seg_buf, buffers.chunk_size)) {
                        LOG_MSG(Status::InvalidArgument,
                                "validate_chunks_to_csr_buffers: segment buffer missing or smaller than chunk_size=" << buffers.chunk_size);
                        return Status::InvalidArgument;
                    }
                }
            }

            if (!has_bytes(buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * sizeof(std::uint64_t)) ||
                !has_bytes(buffers.chunk_pointer_alloc, scalar_bytes) ||
                !has_bytes(buffers.result_offsets,
                           (static_cast<std::size_t>(buffers.row_slots) + 1u) * scalar_bytes) ||
                !has_bytes(buffers.value_out,
                           static_cast<std::size_t>(buffers.output_count) * value_bytes) ||
                !has_bytes(buffers.index_out,
                           static_cast<std::size_t>(buffers.output_count) * index_bytes) ||
                !has_bytes(buffers.direct_indices_base,
                           static_cast<std::size_t>(buffers.direct_indices_count) * index_bytes) ||
                !has_bytes(buffers.direct_values_base,
                           static_cast<std::size_t>(buffers.direct_values_count) * direct_value_bytes)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunks_to_csr_buffers: required buffer missing or undersized output_count="
                                << buffers.output_count << " row_slots=" << buffers.row_slots);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_chunks_to_csr_builder(CLProgramBuilder&        builder,
                                                                    const ChunksToCsrConfig& config,
                                                                    const ChunksToCsrLimits& limits,
                                                                    uint                     num_segments = 1u) {
            static_cast<void>(limits);
            return builder.set_name("mxm_chunks_to_csr")
                    .add_define("CTC_VALUE_TYPE", config.value_type->get_cpp())
                    .add_define("CTC_DIRECT_VALUE_TYPE", config.direct_value_type->get_cpp())
                    .add_define("CTC_INDEX_BITS", static_cast<int>(config.index_bits))
                    .add_define("CTC_NUM_SEGMENTS", static_cast<int>(num_segments))
                    .set_source(source_mxm_chunks_to_csr);
        }

        /**
         * @brief Gather finished chunks from one or more chunk pool segments into CSR output arrays.
         *
         * Batches up to 16 segment buffers per kernel launch (selecting CTC_NUM_SEGMENTS in {1, 8, 16})
         * so typical single- and multi-segment runs complete in one pass over chunks_pointers.
         */
        static inline Status chunks_to_csr(cl::CommandQueue&         queue,
                                           const ChunksToCsrConfig&  config,
                                           const ChunksToCsrBuffers& buffers,
                                           const ChunksToCsrLimits&  limits = current_chunks_to_csr_limits()) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto status = validate_chunks_to_csr_config(config, limits);
            if (status != Status::Ok) {
                return status;
            }
            if (validate_chunks_to_csr_buffers(config, buffers) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "chunks_to_csr: buffer validation failed");
                return Status::InvalidArgument;
            }

            const auto global64 = static_cast<std::uint64_t>(chunks_to_csr_global_work_items(config, limits));
            if (global64 == 0u || global64 > std::numeric_limits<uint>::max()) {
                LOG_MSG(Status::InvalidArgument, "chunks_to_csr: invalid global work items=" << global64);
                return Status::InvalidArgument;
            }
            const auto global = static_cast<uint>(global64);
            const auto local  = chunks_to_csr_threads(config, limits);

            const bool use_multi      = !buffers.chunk_segments.empty();
            const uint seg_base_start = use_multi ? 0u : buffers.segment;
            const uint total_segments = use_multi ? static_cast<uint>(buffers.chunk_segments.size()) : 1u;
            auto       seg_at         = [&](uint idx) -> const cl::Buffer& {
                return use_multi ? buffers.chunk_segments[idx] : buffers.chunks;
            };

            for (uint offset = 0u; offset < total_segments;) {
                const uint remaining       = total_segments - offset;
                const uint batch_cap       = (remaining == 1u) ? 1u : (remaining <= 8u ? 8u : 16u);
                const uint active_segments = std::min(remaining, batch_cap);

                CLProgramBuilder builder;
                setup_chunks_to_csr_builder(builder, config, limits, batch_cap).acquire();
                auto kernel = builder.make_kernel("spla_mxm_chunks_to_csr_kernel");
                kernel.setArg(0, buffers.chunks_pointers);
                kernel.setArg(1, buffers.chunk_pointer_alloc);
                kernel.setArg(2, buffers.direct_indices_base);
                kernel.setArg(3, buffers.direct_values_base);
                kernel.setArg(4, buffers.value_out);
                kernel.setArg(5, buffers.index_out);
                kernel.setArg(6, buffers.result_offsets);
                kernel.setArg(7, seg_base_start + offset);
                kernel.setArg(8, active_segments);
                for (uint i = 0u; i < batch_cap; ++i) {
                    const uint seg_idx = (i < active_segments) ? (offset + i) : offset;
                    kernel.setArg(9u + i, seg_at(seg_idx));
                }
#ifdef CL_HPP_ENABLE_EXCEPTIONS
                try {
                    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(global), cl::NDRange(local));
                } catch (const cl::Error&) {
                    return Status::Error;
                }
#else
                if (queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(global), cl::NDRange(local)) != CL_SUCCESS) {
                    return Status::Error;
                }
#endif
                offset += active_segments;
            }
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_CHUNKS_TO_CSR_HPP
