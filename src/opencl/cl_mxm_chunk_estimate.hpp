#ifndef SPLA_CL_MXM_CHUNK_ESTIMATE_HPP
#define SPLA_CL_MXM_CHUNK_ESTIMATE_HPP

#include <core/common.hpp>
#include <core/logger.hpp>

#include <spla/config.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace spla {
    namespace cl_mxm {

        struct ChunkPoolTraits {
            static constexpr float       overallocation_factor               = 1.1f;
            static constexpr int         chunk_pointer_overestimation_factor = 4;
            static constexpr float       chunk_overallocation_factor         = 1.0f;
            static constexpr std::size_t min_expected_nnz                    = 10000000;
            static constexpr std::size_t max_expected_nnz                    = 500000000;
            static constexpr float       last_chunk_buffer_requirement_ratio = 1.0f;
            uint                         threads                             = 128;
            uint                         retain_elements_per_thread          = 1;
            static constexpr std::size_t merge_pointer_reserve               = 16 * 1024;
            // Must stay <= 0xffffffffu (16-byte aligned, with headroom below 4 GiB for atomic_add) so uint32 offsets never wrap.
            static constexpr std::size_t max_pool_bytes              = 0xE0000000ull;
            static constexpr std::size_t index_alignment             = 16;
            static constexpr std::size_t chunk_header_overhead_bytes = 48;
        };

        struct ChunkPoolInput {
            std::size_t a_rows                  = 0;
            std::size_t a_cols                  = 0;
            std::size_t b_rows                  = 0;
            std::size_t b_cols                  = 0;
            std::size_t a_nnz                   = 0;
            std::size_t b_nnz                   = 0;
            std::size_t value_bytes             = 0;
            std::size_t index_bytes             = 0;
            std::size_t device_global_mem_bytes = 0;
        };

        struct ChunkPoolEstimate {
            bool        is_zero               = true;
            double      a_avg_row             = 0.0;
            double      b_avg_row             = 0.0;
            double      avg_row_overlap       = 0.0;
            double      single_chunk_estimate = 0.0;
            double      merges                = 0.0;
            double      output_estimate       = 0.0;
            double      intermediate_estimate = 0.0;
            double      mergepointer_estimate = 0.0;
            std::size_t expected_nnz          = 0;
            std::size_t chunk_pool_bytes      = 0;
            std::size_t chunk_pointer_count   = 0;
            std::size_t chunk_pointer_bytes   = 0;
        };

        static inline Status estimate_chunk_pool(const ChunkPoolInput&  input,
                                                 const ChunkPoolTraits& traits,
                                                 ChunkPoolEstimate&     estimate) {
            estimate = ChunkPoolEstimate{};

            if (input.a_rows == 0 || input.b_rows == 0 || input.b_cols == 0 ||
                input.a_nnz == 0 || input.b_nnz == 0) {
                return Status::Ok;
            }

            if (input.a_cols != input.b_rows || input.device_global_mem_bytes == 0 ||
                input.value_bytes == 0 || input.index_bytes == 0 ||
                traits.threads == 0 || traits.retain_elements_per_thread == 0) {
                LOG_MSG(Status::InvalidArgument,
                        "estimate_chunk_pool: invalid input/traits a_cols="
                                << input.a_cols << " b_rows=" << input.b_rows
                                << " global_mem=" << input.device_global_mem_bytes
                                << " value_bytes=" << input.value_bytes
                                << " index_bytes=" << input.index_bytes
                                << " threads=" << traits.threads
                                << " retain=" << traits.retain_elements_per_thread);
                return Status::InvalidArgument;
            }

            estimate.is_zero         = false;
            estimate.a_avg_row       = static_cast<double>(input.a_nnz) / static_cast<double>(input.a_rows);
            estimate.b_avg_row       = static_cast<double>(input.b_nnz) / static_cast<double>(input.b_rows);
            estimate.avg_row_overlap = estimate.b_avg_row / static_cast<double>(input.b_cols);

            const double threshold = static_cast<double>(traits.threads * traits.retain_elements_per_thread);

            estimate.output_estimate =
                    static_cast<double>(traits.overallocation_factor) *
                    static_cast<double>(input.a_rows) * estimate.b_avg_row *
                    (1.0 - std::pow(1.0 - estimate.avg_row_overlap, estimate.a_avg_row)) /
                    estimate.avg_row_overlap;

            estimate.single_chunk_estimate = estimate.b_avg_row;
            double current_overlap         = estimate.avg_row_overlap;
            estimate.merges                = 1.0;

            const double merge_limit = static_cast<double>(
                    static_cast<std::size_t>(estimate.a_avg_row + 1.0));

            while (estimate.merges < merge_limit) {
                if (estimate.single_chunk_estimate >= threshold) {
                    break;
                }
                estimate.single_chunk_estimate += (1.0 - current_overlap) * estimate.b_avg_row;
                current_overlap += (1.0 - current_overlap) * estimate.avg_row_overlap;
                estimate.merges += 1.0;
            }

            estimate.intermediate_estimate =
                    static_cast<double>(traits.overallocation_factor) * estimate.a_avg_row /
                    std::min(estimate.merges, estimate.a_avg_row) *
                    estimate.single_chunk_estimate * static_cast<double>(input.a_rows);

            const double max_estimate = std::max(estimate.intermediate_estimate, estimate.output_estimate);

            estimate.mergepointer_estimate = max_estimate / threshold +
                                             static_cast<double>(traits.merge_pointer_reserve);

            const double clamped = std::max(
                    static_cast<double>(traits.min_expected_nnz),
                    std::min(static_cast<double>(traits.max_expected_nnz),
                             static_cast<double>(traits.last_chunk_buffer_requirement_ratio) * max_estimate));

            estimate.expected_nnz = static_cast<std::size_t>(clamped);

            const double raw_pool_bytes =
                    static_cast<double>(std::max(input.value_bytes, input.value_bytes) + input.index_bytes) *
                            static_cast<double>(estimate.expected_nnz) *
                            static_cast<double>(traits.chunk_overallocation_factor) +
                    static_cast<double>(traits.chunk_header_overhead_bytes) *
                            estimate.mergepointer_estimate;

            const std::size_t upper_limit = std::min(
                    traits.max_pool_bytes, input.device_global_mem_bytes / 3);

            estimate.chunk_pool_bytes = aligns(
                    static_cast<std::size_t>(std::min(raw_pool_bytes, static_cast<double>(upper_limit))),
                    traits.index_alignment);

            estimate.chunk_pointer_count = static_cast<std::size_t>(
                    static_cast<double>(traits.chunk_pointer_overestimation_factor) *
                    estimate.mergepointer_estimate);
            estimate.chunk_pointer_bytes = estimate.chunk_pointer_count * sizeof(void*);

            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_CHUNK_ESTIMATE_HPP
