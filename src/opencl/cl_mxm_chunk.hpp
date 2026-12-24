#ifndef SPLA_CL_MXM_CHUNK_HPP
#define SPLA_CL_MXM_CHUNK_HPP

#include <core/common.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_chunk.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace spla {
    namespace cl_mxm {

        struct ChunkConfig {
            ref_ptr<Type> value_type;
            uint          index_bits = 32;
        };

        struct ChunkLayout {
            uint header_bytes           = 0;
            uint member_offset          = 0;
            uint index_bytes            = 0;
            uint value_bytes            = 0;
            uint direct_indices_offset  = 0;
            uint direct_values_offset   = 0;
            uint direct_multiplier_byte = 0;
        };

        static inline ChunkLayout make_chunk_layout(const ChunkConfig& config) {
            ChunkLayout layout;
            layout.header_bytes           = 32u;
            layout.member_offset          = 24u;
            layout.index_bytes            = config.index_bits == 64u ? 8u : 4u;
            layout.value_bytes            = static_cast<uint>(config.value_type->get_size());
            layout.direct_indices_offset  = 32u;
            layout.direct_values_offset   = 40u;
            layout.direct_multiplier_byte = 48u;
            return layout;
        }

        static inline std::size_t chunk_size_bytes(const ChunkConfig& config, const uint count, const bool next_pointers) {
            const ChunkLayout layout = make_chunk_layout(config);
            const std::size_t prefix = next_pointers ? 16u : 0u;
            const std::size_t raw    = prefix + static_cast<std::size_t>(count) * (layout.value_bytes + layout.index_bytes) + layout.header_bytes;
            return aligns(raw, 16u);
        }

        static inline std::size_t direct_chunk_size_bytes(const ChunkConfig& config, const bool next_pointers) {
            (void) config;
            const std::size_t prefix = next_pointers ? 16u : 0u;
            return aligns(prefix + 64u, 16u);
        }

        static inline bool chunk_size_fits_uint(const ChunkConfig& config, const uint count) {
            const std::size_t limit = static_cast<std::size_t>(std::numeric_limits<uint>::max());
            return chunk_size_bytes(config, count, true) <= limit && chunk_size_bytes(config, count, false) <= limit;
        }

        static inline CLProgramBuilder& setup_chunk_builder(CLProgramBuilder& builder, const ChunkConfig& config) {
            return builder.set_name("chunk")
                    .add_type("CHUNK_VALUE_TYPE", config.value_type)
                    .add_define("CHUNK_INDEX_BITS", static_cast<int>(config.index_bits))
                    .set_source(source_chunk);
        }

        static inline Status shared_row_atomics_status() {
            CLAccelerator* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }

            const std::string extensions = accelerator->get_device().getInfo<CL_DEVICE_EXTENSIONS>();
            if (extensions.find("cl_khr_int64_base_atomics") == std::string::npos) {
                return Status::NotImplemented;
            }

            return Status::Ok;
        }

        static inline Status validate_chunk_config(const ChunkConfig& config) {
            if (config.value_type.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument, "validate_chunk_config: value_type is null");
                return Status::InvalidArgument;
            }

            const int value_size = config.value_type->get_size();
            if ((config.index_bits != 32u && config.index_bits != 64u) || value_size <= 0 || value_size > 8) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunk_config: invalid index_bits=" << config.index_bits
                                                                     << " value_size=" << value_size);
                return Status::InvalidArgument;
            }

            if (!chunk_size_fits_uint(config, 0u)) {
                LOG_MSG(Status::InvalidArgument, "validate_chunk_config: chunk header exceeds uint32");
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline std::uint64_t spla_chunk_pack_pointer(const uint segment, const uint offset) {
            return (static_cast<std::uint64_t>(segment) << 32) | static_cast<std::uint64_t>(offset);
        }

        static inline uint spla_chunk_pointer_segment(const std::uint64_t pointer) {
            return static_cast<uint>(pointer >> 32);
        }

        static inline uint spla_chunk_pointer_offset(const std::uint64_t pointer) {
            return static_cast<uint>(pointer & 0xffffffffull);
        }

        static constexpr uint CHUNK_MAX_MULTI_SEGMENTS = 64u;

        static inline uint chunk_multi_segment_bucket(std::size_t segment_count) {
            if (segment_count <= 1u) {
                return 1u;
            }
            if (segment_count <= 8u) {
                return 8u;
            }
            if (segment_count <= 16u) {
                return 16u;
            }
            if (segment_count <= 32u) {
                return 32u;
            }
            if (segment_count <= CHUNK_MAX_MULTI_SEGMENTS) {
                return 64u;
            }
            return 0u;
        }

        static inline Status validate_chunk_segments(const cl::Buffer&              chunks,
                                                     uint                           chunk_size,
                                                     const std::vector<cl::Buffer>& chunk_segments) {
            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };
            if (!has_bytes(chunks, chunk_size)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_chunk_segments: chunks buffer missing or smaller than chunk_size=" << chunk_size);
                return Status::InvalidArgument;
            }
            if (chunk_segments.size() > 1u) {
                if (chunk_multi_segment_bucket(chunk_segments.size()) == 0u) {
                    return Status::NotImplemented;
                }
                for (const auto& seg : chunk_segments) {
                    if (!has_bytes(seg, chunk_size)) {
                        LOG_MSG(Status::InvalidArgument,
                                "validate_chunk_segments: segment buffer missing or smaller than chunk_size=" << chunk_size);
                        return Status::InvalidArgument;
                    }
                }
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_chunk_multi_segment_builder(CLProgramBuilder&              builder,
                                                                          const std::vector<cl::Buffer>& chunk_segments) {
            if (chunk_segments.size() > 1u) {
                builder.add_define("CHUNK_MULTI_SEGMENT", 1)
                        .add_define("CHUNK_NUM_SEGMENTS", static_cast<int>(chunk_multi_segment_bucket(chunk_segments.size())));
            } else {
                builder.add_define("CHUNK_MULTI_SEGMENT", 0);
            }
            return builder;
        }

        static inline void bind_chunk_multi_segment_args(cl::Kernel&                    kernel,
                                                         cl_uint                        first_arg_index,
                                                         const std::vector<cl::Buffer>& chunk_segments) {
            if (chunk_segments.size() <= 1u) {
                return;
            }
            const uint bucket = chunk_multi_segment_bucket(chunk_segments.size());
            for (uint i = 0u; i < bucket; ++i) {
                const std::size_t seg_idx = i < chunk_segments.size() ? i : 0u;
                kernel.setArg(first_arg_index + i, chunk_segments[seg_idx]);
            }
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_CHUNK_HPP
