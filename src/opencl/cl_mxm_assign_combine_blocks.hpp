#ifndef SPLA_CL_MXM_ASSIGN_COMBINE_BLOCKS_HPP
#define SPLA_CL_MXM_ASSIGN_COMBINE_BLOCKS_HPP

#include <core/common.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_mxm_assign_combine_scan.hpp>
#include <opencl/cl_mxm_temp_mem.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <limits>

namespace spla {
    namespace cl_mxm {

        struct MergeCaseOffsets {
            std::size_t shared_rows_simple      = 0u;
            std::size_t shared_rows_max_chunks  = 0u;
            std::size_t shared_rows_generalized = 0u;
            std::size_t shared_rows_simple_rows = 0u;
        };

        struct AssignCombineConfig {
            uint merge_max_chunks        = 8u;
            uint merge_max_elements      = 512u;
            uint simple_merge_block_size = 128u;
        };

        static inline Status assign_combine_blocks(cl::CommandQueue&          queue,
                                                   uint                       active_rows,
                                                   cl::Buffer&                range_out,
                                                   std::size_t                temp_mem_size,
                                                   const cl::Buffer&          shared_rows,
                                                   const cl::Buffer&          max_per_row_elements,
                                                   const cl::Buffer&          chunk_counter,
                                                   cl::Buffer&                per_block_offsets,
                                                   cl::Buffer&                num_merge_blocks,
                                                   CLAlloc*                   tmp_alloc,
                                                   const AssignCombineConfig& config,
                                                   MergeCaseOffsets&          out,
                                                   const cl::Buffer*          dummy_override = nullptr) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (active_rows == 0u) {
                out = MergeCaseOffsets{};
                return Status::Ok;
            }

            const uint max_items = static_cast<uint>(std::numeric_limits<int>::max());
            if (tmp_alloc == nullptr || active_rows >= max_items || config.merge_max_chunks == 0u ||
                config.merge_max_elements == 0u || config.simple_merge_block_size == 0u) {
                LOG_MSG(Status::InvalidArgument,
                        "assign_combine_blocks: invalid config/args active_rows=" << active_rows
                                                                                  << " merge_max_chunks=" << config.merge_max_chunks
                                                                                  << " merge_max_elements=" << config.merge_max_elements
                                                                                  << " simple_merge_block_size=" << config.simple_merge_block_size);
                return Status::InvalidArgument;
            }

            const std::size_t rows_bytes     = static_cast<std::size_t>(active_rows) * sizeof(uint);
            const std::size_t offsets_bytes  = (static_cast<std::size_t>(3u) * active_rows + 1u) * sizeof(uint);
            const std::size_t counters_bytes = 4u * sizeof(uint);
            const std::size_t range_bytes    = temp_mem_size_bytes(active_rows);
            if (!detail::assign_scan_buffer_ok(shared_rows, active_rows, sizeof(uint)) ||
                !detail::assign_scan_buffer_ok(max_per_row_elements, active_rows, sizeof(uint)) ||
                !detail::assign_scan_buffer_ok(chunk_counter, active_rows, sizeof(uint)) ||
                !detail::assign_scan_buffer_ok(per_block_offsets,
                                               static_cast<std::size_t>(3u) * active_rows + 1u,
                                               sizeof(uint)) ||
                !detail::assign_scan_buffer_ok(num_merge_blocks, 4u, sizeof(uint)) ||
                !detail::assign_scan_buffer_ok(range_out, active_rows, 2u * sizeof(uint)) ||
                temp_mem_size < range_bytes || rows_bytes == 0u || offsets_bytes == 0u ||
                counters_bytes == 0u || range_bytes == 0u) {
                LOG_MSG(Status::InvalidArgument,
                        "assign_combine_blocks: invalid or undersized buffers active_rows=" << active_rows
                                                                                           << " temp_mem_size=" << temp_mem_size
                                                                                           << " range_bytes=" << range_bytes);
                return Status::InvalidArgument;
            }

            AssignScanConfig scan_config;
            scan_config.max_merge_chunks        = config.merge_max_chunks;
            scan_config.merge_max_elements      = config.merge_max_elements;
            scan_config.simple_merge_block_size = config.simple_merge_block_size;

            // Reuse a single dummy buffer across all scan passes in this invocation.
            cl::Buffer dummy = (dummy_override != nullptr && dummy_override->get() != nullptr)
                                       ? *dummy_override
                                       : detail::assign_scan_dummy(queue);

            if (active_rows < (1u << 9u) - 1u) {
                const Status status = scan_case_offsets(queue,
                                                        active_rows,
                                                        shared_rows,
                                                        max_per_row_elements,
                                                        chunk_counter,
                                                        per_block_offsets,
                                                        num_merge_blocks,
                                                        10u,
                                                        3u,
                                                        0u,
                                                        scan_config,
                                                        tmp_alloc,
                                                        &dummy);
                if (status != Status::Ok) {
                    return status;
                }
            } else if (active_rows < (1u << 20u) - 1u) {
                const Status status = scan_case_offsets(queue,
                                                        active_rows,
                                                        shared_rows,
                                                        max_per_row_elements,
                                                        chunk_counter,
                                                        per_block_offsets,
                                                        num_merge_blocks,
                                                        21u,
                                                        3u,
                                                        0u,
                                                        scan_config,
                                                        tmp_alloc,
                                                        &dummy);
                if (status != Status::Ok) {
                    return status;
                }
            } else {
                const uint offsets[3u] = {0u, 1u, 2u};
                for (uint i = 0u; i < 3u; ++i) {
                    const Status status = scan_case_offsets(queue,
                                                            active_rows,
                                                            shared_rows,
                                                            max_per_row_elements,
                                                            chunk_counter,
                                                            per_block_offsets,
                                                            num_merge_blocks,
                                                            32u,
                                                            1u,
                                                            offsets[i],
                                                            scan_config,
                                                            tmp_alloc,
                                                            &dummy);
                    if (status != Status::Ok) {
                        return status;
                    }
                }
            }

            uint comb_shared_rows = 0u;
            queue.enqueueReadBuffer(num_merge_blocks, CL_TRUE, 0u, sizeof(comb_shared_rows), &comb_shared_rows);
            const std::size_t marker_bytes  = (static_cast<std::size_t>(comb_shared_rows) + 1u) * sizeof(uint);
            const std::size_t marker_offset = static_cast<std::size_t>(3u) * active_rows * sizeof(uint);
            if (comb_shared_rows > active_rows ||
                per_block_offsets.getInfo<CL_MEM_SIZE>() < marker_offset + marker_bytes) {
                LOG_MSG(Status::InvalidArgument,
                        "assign_combine_blocks: invalid comb_shared_rows=" << comb_shared_rows
                                                                           << " active_rows=" << active_rows
                                                                           << " per_block_offsets_size=" << per_block_offsets.getInfo<CL_MEM_SIZE>()
                                                                           << " required=" << (marker_offset + marker_bytes));
                return Status::InvalidArgument;
            }

            cl::Buffer marker_out = tmp_alloc->alloc(marker_bytes);
            if (marker_out.get() == nullptr) {
                LOG_MSG(Status::Error, "assign_combine_blocks: failed to allocate marker_out bytes=" << marker_bytes);
                return Status::Error;
            }
            const uint zero_pattern = 0u;
            queue.enqueueFillBuffer(marker_out, zero_pattern, 0u, marker_bytes);
            Status status = scan_block_range_pairs(queue,
                                                   comb_shared_rows,
                                                   per_block_offsets,
                                                   max_per_row_elements,
                                                   chunk_counter,
                                                   range_out,
                                                   scan_config,
                                                   tmp_alloc,
                                                   &dummy);
            if (status == Status::Ok) {
                status = scan_block_marker_pairs(queue,
                                                 comb_shared_rows,
                                                 per_block_offsets,
                                                 per_block_offsets,
                                                 range_out,
                                                 marker_out,
                                                 num_merge_blocks,
                                                 scan_config,
                                                 tmp_alloc,
                                                 &dummy);
            }
            if (status == Status::Ok) {
                queue.enqueueCopyBuffer(marker_out, per_block_offsets, 0u, marker_offset, marker_bytes);
            }
            tmp_alloc->free(marker_out);
            if (status != Status::Ok) {
                return status;
            }

            uint counters[4u] = {0u, 0u, 0u, 0u};
            queue.enqueueReadBuffer(num_merge_blocks, CL_TRUE, 0u, sizeof(counters), counters);
            out = MergeCaseOffsets{counters[3u], counters[1u], counters[2u], counters[0u]};
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_ASSIGN_COMBINE_BLOCKS_HPP
