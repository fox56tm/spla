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

namespace spla {
    namespace cl_mxm {

        struct ChunkConfig {
            ref_ptr<Type> value_type;
            ref_ptr<Type> left_type;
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

        static inline uint chunk_left_bits(const ChunkConfig& config) {
            return static_cast<uint>(config.left_type->get_size()) * 8u;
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
                    .add_type("CHUNK_LEFT_TYPE", config.left_type)
                    .add_define("CHUNK_INDEX_BITS", static_cast<int>(config.index_bits))
                    .add_define("CHUNK_LEFT_BITS", static_cast<int>(chunk_left_bits(config)))
                    .set_source(source_chunk);
        }

        static inline Status validate_chunk_config(const ChunkConfig& config) {
            if (config.value_type.get() == nullptr || config.left_type.get() == nullptr) {
                return Status::InvalidArgument;
            }

            const int value_size = config.value_type->get_size();
            const int left_size  = config.left_type->get_size();
            if ((config.index_bits != 32u && config.index_bits != 64u) || value_size <= 0 || value_size > 8 ||
                left_size <= 0 || left_size > 8 || (left_size & 3u) != 0) {
                return Status::InvalidArgument;
            }

            return chunk_size_fits_uint(config, 0u) ? Status::Ok : Status::InvalidArgument;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_CHUNK_HPP
