#ifndef SPLA_CL_MXM_ASSIGN_COMBINE_SCAN_HPP
#define SPLA_CL_MXM_ASSIGN_COMBINE_SCAN_HPP

#include <core/common.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_assign_combine_blocks.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>

namespace spla {
    namespace cl_mxm {

        struct AssignRange {
            uint begin;
            uint end;
            uint count;
        };

        struct AssignScanConfig {
            uint max_merge_chunks        = 8;
            uint merge_max_elements      = 512;
            uint simple_merge_block_size = 128;
        };

        enum class AssignScanValue {
            UInt,
            ULong,
            Range
        };

        struct AssignScanPlan {
            AssignScanValue  value;
            int              op_kind;
            std::string      mask;
            uint             case_bits        = 10;
            uint             case_num         = 3;
            uint             case_offset      = 0;
            uint             items_per_thread = 1u;
            AssignScanConfig config;
        };

        namespace detail {

            static inline uint assign_scan_value_bytes(AssignScanValue value) {
                switch (value) {
                    case AssignScanValue::UInt:
                        return sizeof(uint);
                    case AssignScanValue::ULong:
                        return sizeof(unsigned long);
                    case AssignScanValue::Range:
                        return sizeof(AssignRange);
                }
                return 0u;
            }

            static inline bool assign_scan_buffer_ok(const cl::Buffer& buffer,
                                                     std::size_t       slots,
                                                     std::size_t       element_bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= slots * element_bytes;
            }

            static inline cl::Buffer assign_scan_dummy(cl::CommandQueue& queue) {
                return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, sizeof(uint));
            }

            static inline const cl::Buffer& assign_scan_resolve_dummy(cl::CommandQueue& queue,
                                                                      const cl::Buffer* dummy_override,
                                                                      cl::Buffer&       local_dummy) {
                if (dummy_override != nullptr && dummy_override->get() != nullptr) {
                    return *dummy_override;
                }
                local_dummy = assign_scan_dummy(queue);
                return local_dummy;
            }

            static inline uint assign_scan_items_per_thread(AssignScanValue value) {
                switch (value) {
                    case AssignScanValue::Range:
                        return 15u;
                    case AssignScanValue::UInt:
                        return 15u;
                    case AssignScanValue::ULong:
                        return 8u;
                }
                return 1u;
            }

            static inline std::size_t assign_scan_local_bytes(uint block_size,
                                                              uint items_per_thread,
                                                              uint value_bytes) {
                const std::size_t partials = static_cast<std::size_t>(block_size + 1u + 8u) * value_bytes;
                const std::size_t exchange =
                        items_per_thread > 1u
                                ? static_cast<std::size_t>(block_size * items_per_thread +
                                                           (block_size * items_per_thread) / 16u + 8u) *
                                          value_bytes
                                : 0u;
                return partials + exchange;
            }

            static inline std::shared_ptr<CLProgram> assign_scan_program(const AssignScanPlan& plan,
                                                                         int                   load_kind,
                                                                         int                   store_kind,
                                                                         uint                  block_size,
                                                                         uint                  items_per_thread) {
                CLAccelerator*   accelerator = get_acc_cl();
                CLProgramBuilder builder;

                builder.set_name("mxm_assign_combine_blocks")
                        .add_define("SCAN_TYPE",
                                    plan.value == AssignScanValue::UInt
                                            ? "uint"
                                            : (plan.value == AssignScanValue::ULong ? "ulong" : "AssignRange"))
                        .add_define("OP_KIND", plan.op_kind)
                        .add_define("LOAD_KIND", load_kind)
                        .add_define("STORE_KIND", store_kind)
                        .add_define("SCAN_BLOCK_SIZE", static_cast<int>(block_size))
                        .add_define("SCAN_ITEMS_PER_THREAD", static_cast<int>(items_per_thread))
                        .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
                        .add_define("CASE_BITS", static_cast<int>(plan.case_bits))
                        .add_define("CASE_NUM", static_cast<int>(plan.case_num))
                        .add_define("CASE_OFFSET", static_cast<int>(plan.case_offset))
                        .add_define("SCAN_MASK", plan.mask)
                        .add_define("MERGE_MAX_ELEMENTS", static_cast<int>(plan.config.merge_max_elements))
                        .add_define("MAX_MERGE_CHUNKS", static_cast<int>(plan.config.max_merge_chunks))
                        .add_define("SIMPLE_MERGE_BLOCK_SIZE",
                                    static_cast<int>(plan.config.simple_merge_block_size))
                        .set_source(source_mxm_assign_combine_blocks)
                        .acquire();
                return builder.get_program();
            }

            /**
             * @brief In-place exclusive scan over a device buffer.
             *
             * Uses a single-kernel propagate fast path when @p n fits in one workgroup
             * (`groups == 1`), skipping carry allocation and prescan.
             */
            static inline Status assign_scan_inplace(cl::CommandQueue&     queue,
                                                     cl::Buffer&           values,
                                                     uint                  n,
                                                     const AssignScanPlan& plan,
                                                     CLAlloc*              allocator,
                                                     uint                  depth          = 0u,
                                                     const cl::Buffer*     dummy_override = nullptr) {
                if (n == 0u || allocator == nullptr) {
                    LOG_MSG(Status::InvalidArgument,
                            "assign_scan_inplace: invalid n=" << n << " allocator=" << (allocator != nullptr));
                    return Status::InvalidArgument;
                }
                if (n > static_cast<uint>(std::numeric_limits<int>::max())) {
                    LOG_MSG(Status::InvalidArgument, "assign_scan_inplace: n exceeds INT_MAX: " << n);
                    return Status::InvalidArgument;
                }

                CLAccelerator* accelerator = get_acc_cl();
                if (accelerator == nullptr) {
                    return Status::NoAcceleration;
                }

                const uint        block_size       = plan.value == AssignScanValue::Range ? 128u : 256u;
                const uint        items_per_thread = assign_scan_items_per_thread(plan.value);
                const uint        tile_size        = block_size * items_per_thread;
                const uint        groups           = div_up(n, tile_size);
                const uint        value_bytes      = assign_scan_value_bytes(plan.value);
                const std::size_t local_bytes      = assign_scan_local_bytes(block_size, items_per_thread, value_bytes);
                if (local_bytes > accelerator->get_max_local_mem()) {
                    return Status::CompilationError;
                }
                if (!assign_scan_buffer_ok(values, n, value_bytes)) {
                    LOG_MSG(Status::InvalidArgument,
                            "assign_scan_inplace: values buffer missing or undersized for n=" << n
                                                                                              << " value_bytes=" << value_bytes);
                    return Status::InvalidArgument;
                }
                if (depth > 32u) {
                    LOG_MSG(Status::InvalidArgument, "assign_scan_inplace: recursion depth > 32: " << depth);
                    return Status::InvalidArgument;
                }

                cl::Buffer        local_dummy;
                const cl::Buffer& dummy      = assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
                const cl::Buffer& g_ranges   = dummy;
                const cl::Buffer& g_shared   = dummy;
                const cl::Buffer& g_max      = dummy;
                const cl::Buffer& g_counter  = dummy;
                const cl::Buffer& g_offsets  = dummy;
                const cl::Buffer& g_counters = dummy;
                auto              program    = assign_scan_program(plan, 3, 3, block_size, items_per_thread);

                if (groups == 1u) {
                    cl::Kernel kernel = program->make_kernel("assign_combine_blocks_propagate");
                    kernel.setArg(0, values);
                    kernel.setArg(1, dummy);
                    kernel.setArg(2, g_shared);
                    kernel.setArg(3, g_max);
                    kernel.setArg(4, g_counter);
                    kernel.setArg(5, g_ranges);
                    kernel.setArg(6, g_offsets);
                    kernel.setArg(7, g_counters);
                    kernel.setArg(8, static_cast<int>(n));
                    kernel.setArg(9, static_cast<int>(n));
                    queue.enqueueNDRangeKernel(kernel,
                                               cl::NullRange,
                                               cl::NDRange(block_size),
                                               cl::NDRange(block_size));
                    return Status::Ok;
                }

                cl::Buffer carry = allocator->alloc(static_cast<std::size_t>(groups) * value_bytes);
                {
                    cl::Kernel kernel = program->make_kernel("assign_combine_blocks_prescan");
                    kernel.setArg(0, values);
                    kernel.setArg(1, carry);
                    kernel.setArg(2, g_shared);
                    kernel.setArg(3, g_max);
                    kernel.setArg(4, g_counter);
                    kernel.setArg(5, g_ranges);
                    kernel.setArg(6, static_cast<int>(n));
                    queue.enqueueNDRangeKernel(kernel,
                                               cl::NullRange,
                                               cl::NDRange(groups * block_size),
                                               cl::NDRange(block_size));
                }

                const Status nested = assign_scan_inplace(queue, carry, groups, plan, allocator, depth + 1u, &dummy);
                if (nested != Status::Ok) {
                    allocator->free(carry);
                    return nested;
                }

                cl::Kernel kernel = program->make_kernel("assign_combine_blocks_propagate");
                kernel.setArg(0, values);
                kernel.setArg(1, carry);
                kernel.setArg(2, g_shared);
                kernel.setArg(3, g_max);
                kernel.setArg(4, g_counter);
                kernel.setArg(5, g_ranges);
                kernel.setArg(6, g_offsets);
                kernel.setArg(7, g_counters);
                kernel.setArg(8, static_cast<int>(n));
                kernel.setArg(9, static_cast<int>(n));
                queue.enqueueNDRangeKernel(kernel,
                                           cl::NullRange,
                                           cl::NDRange(groups * block_size),
                                           cl::NDRange(block_size));

                allocator->free(carry);
                return Status::Ok;
            }

            /**
             * @brief Executes a parameterized scan pass over device buffers.
             *
             * Caches the compiled CLProgram across prescan/propagate and uses a single-kernel
             * propagate fast path when `groups == 1`.
             */
            static inline Status assign_scan_run(cl::CommandQueue&     queue,
                                                 uint                  n,
                                                 const cl::Buffer&     source,
                                                 const cl::Buffer&     shared_rows,
                                                 const cl::Buffer&     max_per_row,
                                                 const cl::Buffer&     chunk_counter,
                                                 const cl::Buffer&     ranges,
                                                 cl::Buffer&           output,
                                                 cl::Buffer&           per_block_offsets,
                                                 cl::Buffer&           counters,
                                                 int                   load_kind,
                                                 int                   store_kind,
                                                 const AssignScanPlan& plan,
                                                 CLAlloc*              allocator,
                                                 const cl::Buffer*     dummy_override = nullptr) {
                if (n == 0u) {
                    return Status::Ok;
                }
                if (n > static_cast<uint>(std::numeric_limits<int>::max()) || allocator == nullptr) {
                    LOG_MSG(Status::InvalidArgument,
                            "assign_scan_run: invalid n=" << n << " allocator=" << (allocator != nullptr));
                    return Status::InvalidArgument;
                }

                CLAccelerator* accelerator = get_acc_cl();
                if (accelerator == nullptr) {
                    return Status::NoAcceleration;
                }

                const uint        block_size       = plan.value == AssignScanValue::Range ? 128u : 256u;
                const uint        items_per_thread = assign_scan_items_per_thread(plan.value);
                const uint        tile_size        = block_size * items_per_thread;
                const uint        groups           = div_up(n, tile_size);
                const uint        value_bytes      = assign_scan_value_bytes(plan.value);
                const std::size_t local_bytes      = assign_scan_local_bytes(block_size, items_per_thread, value_bytes);
                if (local_bytes > accelerator->get_max_local_mem()) {
                    return Status::CompilationError;
                }
                if ((load_kind == 0 && (!assign_scan_buffer_ok(shared_rows, n, sizeof(uint)) ||
                                        !assign_scan_buffer_ok(max_per_row, n, sizeof(uint)) ||
                                        !assign_scan_buffer_ok(chunk_counter, n, sizeof(uint)))) ||
                    (load_kind == 1 && (!assign_scan_buffer_ok(shared_rows, n, sizeof(uint)) ||
                                        !assign_scan_buffer_ok(max_per_row, n, sizeof(uint)) ||
                                        !assign_scan_buffer_ok(chunk_counter, n, sizeof(uint)))) ||
                    (load_kind == 2 && !assign_scan_buffer_ok(ranges, static_cast<std::size_t>(n),
                                                              sizeof(AssignRange))) ||
                    (load_kind == 4 && !assign_scan_buffer_ok(ranges, static_cast<std::size_t>(n),
                                                              2u * sizeof(uint))) ||
                    (load_kind == 3 && !assign_scan_buffer_ok(source, n, value_bytes)) ||

                    (store_kind == 0 && (!assign_scan_buffer_ok(per_block_offsets,
                                                                static_cast<std::size_t>(3u) * n + 1u,
                                                                sizeof(uint)) ||
                                         !assign_scan_buffer_ok(counters, 4u, sizeof(uint)) ||
                                         !assign_scan_buffer_ok(shared_rows, n, sizeof(uint)))) ||
                    (store_kind == 1 && !assign_scan_buffer_ok(ranges, n, sizeof(AssignRange))) ||
                    (store_kind == 4 && !assign_scan_buffer_ok(output, n, 2u * sizeof(uint))) ||
                    (store_kind == 2 && (!assign_scan_buffer_ok(per_block_offsets,
                                                                static_cast<std::size_t>(n) + 1u,
                                                                sizeof(uint)) ||
                                         !assign_scan_buffer_ok(counters, 4u, sizeof(uint)))) ||
                    (store_kind == 3 && !assign_scan_buffer_ok(output, n, value_bytes))) {
                    LOG_MSG(Status::InvalidArgument,
                            "assign_scan_run: buffer check failed n=" << n
                                                                      << " load_kind=" << load_kind
                                                                      << " store_kind=" << store_kind);
                    return Status::InvalidArgument;
                }

                cl::Buffer        local_dummy;
                const cl::Buffer& dummy   = assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
                auto              program = assign_scan_program(plan, load_kind, store_kind, block_size, items_per_thread);

                if (groups == 1u) {
                    cl::Kernel apply = program->make_kernel("assign_combine_blocks_propagate");
                    apply.setArg(0, output);
                    apply.setArg(1, dummy);
                    apply.setArg(2, shared_rows);
                    apply.setArg(3, max_per_row);
                    apply.setArg(4, chunk_counter);
                    apply.setArg(5, ranges);
                    apply.setArg(6, per_block_offsets);
                    apply.setArg(7, counters);
                    apply.setArg(8, static_cast<int>(n));
                    apply.setArg(9, static_cast<int>(n));
                    queue.enqueueNDRangeKernel(apply,
                                               cl::NullRange,
                                               cl::NDRange(block_size),
                                               cl::NDRange(block_size));
                    return Status::Ok;
                }

                cl::Buffer carry = allocator->alloc(static_cast<std::size_t>(groups) * value_bytes);
                {
                    cl::Kernel kernel = program->make_kernel("assign_combine_blocks_prescan");
                    kernel.setArg(0, source);
                    kernel.setArg(1, carry);
                    kernel.setArg(2, shared_rows);
                    kernel.setArg(3, max_per_row);
                    kernel.setArg(4, chunk_counter);
                    kernel.setArg(5, ranges);
                    kernel.setArg(6, static_cast<int>(n));
                    queue.enqueueNDRangeKernel(kernel,
                                               cl::NullRange,
                                               cl::NDRange(groups * block_size),
                                               cl::NDRange(block_size));
                }

                const Status nested = assign_scan_inplace(queue, carry, groups, plan, allocator, 0u, &dummy);

                if (nested != Status::Ok) {
                    allocator->free(carry);
                    return nested;
                }

                cl::Kernel apply = program->make_kernel("assign_combine_blocks_propagate");
                apply.setArg(0, output);
                apply.setArg(1, carry);
                apply.setArg(2, shared_rows);
                apply.setArg(3, max_per_row);
                apply.setArg(4, chunk_counter);
                apply.setArg(5, ranges);
                apply.setArg(6, per_block_offsets);
                apply.setArg(7, counters);
                apply.setArg(8, static_cast<int>(n));
                apply.setArg(9, static_cast<int>(n));
                queue.enqueueNDRangeKernel(apply,
                                           cl::NullRange,
                                           cl::NDRange(groups * block_size),
                                           cl::NDRange(block_size));

                allocator->free(carry);
                return Status::Ok;
            }

            static inline AssignScanPlan assign_case_plan(uint                    case_bits,
                                                          uint                    case_num,
                                                          uint                    case_offset,
                                                          const AssignScanConfig& config) {
                AssignScanPlan plan;
                if (case_bits >= 31u) {
                    plan.value       = AssignScanValue::UInt;
                    plan.mask        = "~0x80000000u";
                    plan.case_bits   = 32u;
                    plan.case_num    = 1u;
                    plan.case_offset = case_offset;
                } else if (case_bits > 10u) {
                    plan.value       = AssignScanValue::ULong;
                    plan.mask        = "((((1UL << 20) - 1UL) << 42) | (((1UL << 20) - 1UL) << 21) | "
                                       "((1UL << 20) - 1UL))";
                    plan.case_bits   = case_bits;
                    plan.case_num    = case_num;
                    plan.case_offset = case_offset;
                } else {
                    plan.value       = AssignScanValue::UInt;
                    plan.mask        = "((((1u << 9) - 1u) << 20) | (((1u << 9) - 1u) << 10) | ((1u << 9) - 1u))";
                    plan.case_bits   = case_bits;
                    plan.case_num    = case_num;
                    plan.case_offset = case_offset;
                }
                plan.op_kind = 0;
                plan.config  = config;
                return plan;
            }

        }// namespace detail

        static inline Status scan_case_offsets(cl::CommandQueue&       queue,
                                               uint                    n,
                                               const cl::Buffer&       shared_rows,
                                               const cl::Buffer&       max_per_row,
                                               const cl::Buffer&       chunk_counter,
                                               cl::Buffer&             per_block_offsets,
                                               cl::Buffer&             counters,
                                               uint                    case_bits,
                                               uint                    case_num,
                                               uint                    case_offset,
                                               const AssignScanConfig& config,
                                               CLAlloc*                allocator,
                                               const cl::Buffer*       dummy_override = nullptr) {
            const AssignScanPlan plan = detail::assign_case_plan(case_bits, case_num, case_offset, config);
            cl::Buffer           local_dummy;
            const cl::Buffer&    dummy = detail::assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
            return detail::assign_scan_run(queue,
                                           n,
                                           dummy,
                                           shared_rows,
                                           max_per_row,
                                           chunk_counter,
                                           dummy,
                                           const_cast<cl::Buffer&>(dummy),
                                           per_block_offsets,
                                           counters,
                                           0,
                                           0,
                                           plan,
                                           allocator,
                                           &dummy);
        }

        static inline Status scan_block_ranges(cl::CommandQueue&       queue,
                                               uint                    n,
                                               const cl::Buffer&       shared_rows,
                                               const cl::Buffer&       max_per_row,
                                               const cl::Buffer&       chunk_counter,
                                               cl::Buffer&             ranges,
                                               const AssignScanConfig& config,
                                               CLAlloc*                allocator,
                                               const cl::Buffer*       dummy_override = nullptr) {
            AssignScanPlan plan;
            plan.value            = AssignScanValue::Range;
            plan.op_kind          = 1;
            plan.mask             = "0u";
            plan.items_per_thread = 15u;
            plan.config           = config;
            cl::Buffer        local_dummy;
            const cl::Buffer& dummy = detail::assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
            return detail::assign_scan_run(queue,
                                           n,
                                           dummy,
                                           shared_rows,
                                           max_per_row,
                                           chunk_counter,
                                           ranges,
                                           ranges,
                                           const_cast<cl::Buffer&>(dummy),
                                           const_cast<cl::Buffer&>(dummy),
                                           1,
                                           1,
                                           plan,
                                           allocator,
                                           &dummy);
        }

        static inline Status scan_block_range_pairs(cl::CommandQueue&       queue,
                                                    uint                    n,
                                                    const cl::Buffer&       shared_rows,
                                                    const cl::Buffer&       max_per_row,
                                                    const cl::Buffer&       chunk_counter,
                                                    cl::Buffer&             range_pairs,
                                                    const AssignScanConfig& config,
                                                    CLAlloc*                allocator,
                                                    const cl::Buffer*       dummy_override = nullptr) {
            AssignScanPlan plan;
            plan.value            = AssignScanValue::Range;
            plan.op_kind          = 1;
            plan.mask             = "0u";
            plan.items_per_thread = 15u;
            plan.config           = config;
            cl::Buffer        local_dummy;
            const cl::Buffer& dummy = detail::assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
            return detail::assign_scan_run(queue,
                                           n,
                                           dummy,
                                           shared_rows,
                                           max_per_row,
                                           chunk_counter,
                                           dummy,
                                           range_pairs,
                                           const_cast<cl::Buffer&>(dummy),
                                           const_cast<cl::Buffer&>(dummy),
                                           1,
                                           4,
                                           plan,
                                           allocator,
                                           &dummy);
        }

        static inline Status scan_block_markers(cl::CommandQueue&       queue,
                                                uint                    n,
                                                const cl::Buffer&       shared_rows,
                                                const cl::Buffer&       block_offsets,
                                                const cl::Buffer&       ranges,
                                                cl::Buffer&             per_block_offsets,
                                                cl::Buffer&             counters,
                                                const AssignScanConfig& config,
                                                CLAlloc*                allocator,
                                                const cl::Buffer*       dummy_override = nullptr) {
            AssignScanPlan plan;
            plan.value   = AssignScanValue::UInt;
            plan.op_kind = 0;
            plan.mask    = "~0x80000000u";
            plan.config  = config;
            cl::Buffer        local_dummy;
            const cl::Buffer& dummy = detail::assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
            return detail::assign_scan_run(queue,
                                           n,
                                           dummy,
                                           shared_rows,
                                           block_offsets,
                                           dummy,
                                           ranges,
                                           const_cast<cl::Buffer&>(dummy),
                                           per_block_offsets,
                                           counters,
                                           2,
                                           2,
                                           plan,
                                           allocator,
                                           &dummy);
        }

        static inline Status scan_block_marker_pairs(cl::CommandQueue&       queue,
                                                     uint                    n,
                                                     const cl::Buffer&       shared_rows,
                                                     const cl::Buffer&       block_offsets,
                                                     const cl::Buffer&       range_pairs,
                                                     cl::Buffer&             per_block_offsets,
                                                     cl::Buffer&             counters,
                                                     const AssignScanConfig& config,
                                                     CLAlloc*                allocator,
                                                     const cl::Buffer*       dummy_override = nullptr) {
            AssignScanPlan plan;
            plan.value   = AssignScanValue::UInt;
            plan.op_kind = 0;
            plan.mask    = "~0x80000000u";
            plan.config  = config;
            cl::Buffer        local_dummy;
            const cl::Buffer& dummy = detail::assign_scan_resolve_dummy(queue, dummy_override, local_dummy);
            return detail::assign_scan_run(queue,
                                           n,
                                           dummy,
                                           shared_rows,
                                           block_offsets,
                                           dummy,
                                           range_pairs,
                                           const_cast<cl::Buffer&>(dummy),
                                           per_block_offsets,
                                           counters,
                                           4,
                                           2,
                                           plan,
                                           allocator,
                                           &dummy);
        }


    }// namespace cl_mxm

}// namespace spla

#endif//SPLA_CL_MXM_ASSIGN_COMBINE_SCAN_HPP
