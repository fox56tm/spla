#ifndef SPLA_CL_MXM_COMPUTE_SPGEMM_PART_HPP
#define SPLA_CL_MXM_COMPUTE_SPGEMM_PART_HPP

#include <core/common.hpp>
#include <core/top.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/cl_sort_and_combine.hpp>
#include <opencl/cl_work_distribution.hpp>
#include <opencl/generated/auto_mxm_compute_spgemm_part.hpp>

#include <spla/op.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace spla {

    namespace cl_mxm {

        struct ComputeSpgemmPartConfig {
            uint              threads                    = 128u;
            uint              nnz_per_thread             = 2u;
            uint              input_elements_per_thread  = 2u;
            uint              retain_elements_per_thread = 1u;
            uint              merge_max_path_options     = 8u;
            uint              blocks_per_mp              = 1u;
            int               sort_type_mode             = -1;
            uint              index_bits                 = 32u;
            uint              pointer_mask               = 0u;
            uint              status_mask                = 0u;
            ref_ptr<Type>     left_type;
            ref_ptr<Type>     right_type;
            ref_ptr<Type>     value_type;
            ref_ptr<OpBinary> add_op;
            ref_ptr<OpBinary> mul_op;
            std::string       additive_identity;
        };

        struct ComputeSpgemmPartLimits {
            uint        max_wgs       = 0u;
            std::size_t max_local_mem = 0u;
            uint        mem_banks     = 32u;
            uint        wave_size     = 32u;
            uint        max_cu        = 0u;
        };

        struct ComputeSpgemmPartBuffers {
            cl::Buffer values_a;
            cl::Buffer indices_a;
            cl::Buffer offsets_a;
            cl::Buffer values_b;
            cl::Buffer indices_b;
            cl::Buffer offsets_b;
            cl::Buffer starting_ids;
            cl::Buffer nnz;
            cl::Buffer chunks;
            cl::Buffer chunk_alloc;
            cl::Buffer chunk_worst_case;
            cl::Buffer chunks_pointers;
            cl::Buffer chunk_pointer_alloc;
            cl::Buffer output_row_count;
            cl::Buffer output_row_list_heads;
            cl::Buffer output_row_chunk_count;
            cl::Buffer shared_rows_tracker;
            cl::Buffer shared_rows_alloc;
            cl::Buffer expected_row_overlap;
            cl::Buffer expected_row_overlap_inv;
            cl::Buffer run_flags;
            cl::Buffer completion_status;
            cl::Buffer chunk_counter;
            cl::Buffer chunk_pointer_position;
            cl::Buffer direct_indices_base;
            cl::Buffer direct_values_base;
            uint       nnz_count              = 0u;
            uint       nnz_b_count            = 0u;
            uint       rows                   = 0u;
            uint       cols                   = 0u;
            uint       row_slots              = 0u;
            uint       shared_row_capacity    = 0u;
            uint       chunk_size             = 0u;
            uint       chunk_pointer_capacity = 0u;
            uint       direct_indices_count   = 0u;
            uint       direct_values_count    = 0u;
            uint       cut_off                = 0u;
        };

        static inline uint csp_bit_width(std::size_t value) {
            uint bits = 0u;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits;
        }

        static inline uint csp_clz64(std::uint64_t value) {
            if (value == 0u) {
                return 64u;
            }
            uint bits = 0u;
            while ((value & (std::uint64_t{1u} << 63u)) == 0u) {
                ++bits;
                value <<= 1u;
            }
            return bits;
        }

        static inline std::size_t csp_align_up(std::size_t value, std::size_t alignment) {
            return alignment == 0u ? value : ((value + alignment - 1u) / alignment) * alignment;
        }

        static inline uint csp_nnz_per_block(const ComputeSpgemmPartConfig& config) {
            return config.threads * config.nnz_per_thread;
        }

        static inline uint csp_combine_elements_per_thread(const ComputeSpgemmPartConfig& config) {
            return config.input_elements_per_thread + config.retain_elements_per_thread;
        }

        static inline uint csp_merge_elements_per_thread(const ComputeSpgemmPartConfig& config) {
            return config.merge_max_path_options * 8u;
        }

        static inline std::size_t csp_index_bytes(const ComputeSpgemmPartConfig& config) {
            return config.index_bits == 64u ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
        }

        static inline std::size_t csp_type_bytes(const ref_ptr<Type>& type) {
            return type.get() == nullptr ? 0u : static_cast<std::size_t>(type->get_size());
        }

        static inline uint compute_spgemm_part_block_count(const ComputeSpgemmPartConfig& config, uint nnz) {
            const auto elements = csp_nnz_per_block(config);
            if (elements == 0u || nnz == 0u) {
                return 0u;
            }
            return static_cast<uint>(div_up(static_cast<std::size_t>(nnz), static_cast<std::size_t>(elements)));
        }

        static inline uint compute_spgemm_part_sort_type_mode(const ComputeSpgemmPartConfig& config,
                                                              uint                           rows,
                                                              uint                           cols,
                                                              uint                           block_size) {
            if (config.sort_type_mode >= 0) {
                return static_cast<uint>(config.sort_type_mode);
            }
            if (rows < 0x10000u && cols < 0x10000u) {
                return 0u;
            }
            if (block_size != 0u &&
                static_cast<std::uint64_t>(cols) < ((std::uint64_t{1u} << csp_clz64(block_size)) - 1u)) {
                return 1u;
            }
            return 2u;
        }

        static inline uint csp_key_bits(uint sort_type_mode) {
            return sort_type_mode == 2u ? 64u : 32u;
        }

        static inline uint csp_row_bits(const ComputeSpgemmPartConfig& config,
                                        uint                           sort_type_mode,
                                        uint                           rows,
                                        uint                           block_size) {
            if (sort_type_mode == 1u) {
                return std::max(16u, csp_bit_width(static_cast<std::size_t>(block_size)));
            }
            static_cast<void>(config);
            return std::max(1u, csp_bit_width(rows));
        }

        static inline uint csp_col_bits(uint cols) {
            return std::max(1u, csp_bit_width(cols));
        }

        static inline uint csp_cut_off(const ComputeSpgemmPartConfig& config, uint requested) {
            if (requested != 0u) {
                return requested;
            }
            return static_cast<uint>(csp_combine_elements_per_thread(config) * config.threads / 2u);
        }

        static inline ComputeSpgemmPartLimits current_compute_spgemm_part_limits() {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return ComputeSpgemmPartLimits{};
            }
            return ComputeSpgemmPartLimits{accelerator->get_max_wgs(),
                                           accelerator->get_max_local_mem(),
                                           accelerator->get_num_of_mem_banks(),
                                           accelerator->get_wave_size(),
                                           accelerator->get_max_cu()};
        }

        static inline Status csp_sort_config(const ComputeSpgemmPartConfig& config,
                                             uint                           rows,
                                             uint                           cols,
                                             SortAndCombineConfig&          result) {
            const auto status = sort_and_combine_value_type(config.value_type, result.value_type);
            if (status != Status::Ok) {
                return status;
            }
            const auto mode     = compute_spgemm_part_sort_type_mode(config, rows, cols, csp_nnz_per_block(config));
            const auto key_bits = csp_key_bits(mode);
            const auto row_bits = csp_row_bits(config, mode, rows, csp_nnz_per_block(config));
            const auto col_bits = csp_col_bits(cols);
            if (row_bits + col_bits > key_bits) {
                return Status::InvalidArgument;
            }
            result.key_bits            = key_bits;
            result.threads             = config.threads;
            result.elements_per_thread = csp_merge_elements_per_thread(config);
            result.sort_bits           = row_bits + col_bits;
            return Status::Ok;
        }

        static inline std::size_t csp_common_local_bytes(const ComputeSpgemmPartConfig& config,
                                                         const ComputeSpgemmPartLimits& limits,
                                                         uint                           rows,
                                                         uint                           cols) {
            const auto nnz_slots = local_memory_slots(csp_nnz_per_block(config), limits.mem_banks);

            const auto stage_slots       = local_memory_slots(static_cast<std::size_t>(config.threads) *
                                                                      csp_combine_elements_per_thread(config),
                                                              limits.mem_banks);
            const auto current_row_slots = std::max(stage_slots,
                                                    local_memory_slots(static_cast<std::size_t>(config.threads) + 1u,
                                                                       limits.mem_banks));
            const auto mode              = compute_spgemm_part_sort_type_mode(config, rows, cols,
                                                                              csp_nnz_per_block(config));
            const auto index_bytes       = csp_index_bytes(config);
            const auto reference_bits    = std::max(16u, csp_bit_width(csp_nnz_per_block(config)));
            const auto reference_bytes   = mode == 1u
                                                   ? (reference_bits <= 16u ? sizeof(std::uint16_t)
                                                                            : sizeof(std::uint32_t))
                                                   : index_bytes;
            const auto encoded_row_bytes = mode == 1u ? sizeof(std::uint32_t) : index_bytes;
            const auto scalar_bytes      = 21u * sizeof(std::uint32_t) + 2u * encoded_row_bytes +
                                      sizeof(std::uint64_t) + 4u * index_bytes;

            std::size_t bytes = csp_align_up(scalar_bytes, sizeof(std::uint64_t));
            bytes += nnz_slots * (2u * index_bytes + csp_type_bytes(config.left_type) +
                                  2u * sizeof(std::uint32_t));
            bytes += nnz_slots * reference_bytes;
            bytes += stage_slots * (encoded_row_bytes + index_bytes + csp_type_bytes(config.value_type) +
                                    2u * sizeof(std::uint32_t));
            bytes += current_row_slots * encoded_row_bytes;
            bytes += stage_slots * (index_bytes + csp_type_bytes(config.value_type) + sizeof(std::uint32_t));
            return csp_align_up(bytes, sizeof(std::uint64_t));
        }

        static inline std::size_t csp_scratch_local_bytes(const ComputeSpgemmPartConfig& config,
                                                          const ComputeSpgemmPartLimits& limits,
                                                          uint                           rows,
                                                          uint                           cols) {
            SortAndCombineConfig sort_config;
            if (csp_sort_config(config, rows, cols, sort_config) != Status::Ok) {
                return 0u;
            }
            const auto nnz_slots     = local_memory_slots(csp_nnz_per_block(config), limits.mem_banks);
            const auto work_slots    = local_memory_slots(static_cast<std::size_t>(config.threads) *
                                                                  csp_combine_elements_per_thread(config),
                                                          limits.mem_banks);
            const auto scan_slots    = local_memory_slots(512u, limits.mem_banks);
            const auto mode          = compute_spgemm_part_sort_type_mode(config, rows, cols,
                                                                          csp_nnz_per_block(config));
            const auto encoded_bytes = mode == 1u ? sizeof(std::uint32_t) : csp_index_bytes(config);
            const auto minmax        = local_memory_slots(config.threads, limits.mem_banks) * csp_index_bytes(config);
            const auto compact       = nnz_slots * (csp_index_bytes(config) + encoded_bytes +
                                              csp_type_bytes(config.left_type) + sizeof(std::uint32_t));
            const auto sac           = sac_local_memory_bytes(sort_config, limits.mem_banks);
            const auto scratch       = std::max(sac, std::max(minmax, compact));
            const auto work          = (local_memory_slots(static_cast<std::size_t>(csp_nnz_per_block(config)) + 1u,
                                                           limits.mem_banks) +
                               3u * nnz_slots + 2u * work_slots + scan_slots) *
                              sizeof(std::uint32_t);

            return csp_align_up(scratch + work, sizeof(std::uint64_t));
        }

        static inline std::size_t compute_spgemm_part_local_memory_bytes(const ComputeSpgemmPartConfig& config,
                                                                         const ComputeSpgemmPartLimits& limits,
                                                                         uint                           rows,
                                                                         uint                           cols) {
            return csp_common_local_bytes(config, limits, rows, cols) +
                   csp_scratch_local_bytes(config, limits, rows, cols);
        }

        static inline Status validate_compute_spgemm_part_config(const ComputeSpgemmPartConfig& config,
                                                                 const ComputeSpgemmPartLimits& limits =
                                                                         current_compute_spgemm_part_limits(),
                                                                 uint rows = 0u,
                                                                 uint cols = 0u) {
            if (limits.max_wgs == 0u || limits.max_local_mem == 0u || limits.mem_banks == 0u ||
                limits.wave_size == 0u) {
                return Status::NoAcceleration;
            }
            if (config.left_type.get() == nullptr || config.right_type.get() == nullptr ||
                config.value_type.get() == nullptr || config.add_op.get() == nullptr ||
                config.mul_op.get() == nullptr || config.additive_identity.empty() ||
                config.add_op->get_type_res().get() == nullptr || config.mul_op->get_type_res().get() == nullptr ||
                config.add_op->get_type_arg_0().get() == nullptr || config.add_op->get_type_arg_1().get() == nullptr ||
                config.mul_op->get_type_arg_0().get() == nullptr || config.mul_op->get_type_arg_1().get() == nullptr) {
                return Status::InvalidArgument;
            }
            const auto left_bytes  = csp_type_bytes(config.left_type);
            const auto right_bytes = csp_type_bytes(config.right_type);
            const auto value_bytes = csp_type_bytes(config.value_type);
            if (left_bytes == 0u || left_bytes > sizeof(std::uint64_t) || right_bytes == 0u ||
                right_bytes > sizeof(std::uint64_t) || value_bytes == 0u ||
                value_bytes > sizeof(std::uint64_t)) {
                return Status::InvalidArgument;
            }
            const auto cpp_value = config.value_type->get_cpp();
            if (config.add_op->get_type_res()->get_cpp() != cpp_value ||
                config.add_op->get_type_arg_0()->get_cpp() != cpp_value ||
                config.add_op->get_type_arg_1()->get_cpp() != cpp_value ||
                config.mul_op->get_type_res()->get_cpp() != cpp_value ||
                config.mul_op->get_type_arg_0()->get_cpp() != config.left_type->get_cpp() ||
                config.mul_op->get_type_arg_1()->get_cpp() != config.right_type->get_cpp()) {
                return Status::InvalidArgument;
            }
            if (!is_power_of_two(config.threads) || config.threads < limits.wave_size ||
                config.threads > limits.max_wgs ||
                config.nnz_per_thread == 0u || config.input_elements_per_thread == 0u ||
                config.retain_elements_per_thread == 0u || !is_power_of_two(config.merge_max_path_options) ||
                config.blocks_per_mp == 0u || (config.index_bits != 32u && config.index_bits != 64u)) {
                return Status::InvalidArgument;
            }
            if (config.sort_type_mode >= 0 && config.sort_type_mode > 2) {
                return Status::InvalidArgument;
            }
            SortAndCombineConfig sort_config;
            if (csp_combine_elements_per_thread(config) > 32u ||
                csp_sort_config(config, rows, cols, sort_config) != Status::Ok) {
                return Status::InvalidArgument;
            }
            const auto nnz_slots = static_cast<std::size_t>(csp_nnz_per_block(config));
            if (nnz_slots == 0u || nnz_slots > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                return Status::InvalidArgument;
            }
            if (csp_merge_elements_per_thread(config) == 0u || csp_cut_off(config, 0u) == 0u) {
                return Status::InvalidArgument;
            }
            if (rows != 0u && cols != 0u &&
                compute_spgemm_part_local_memory_bytes(config, limits, rows, cols) > limits.max_local_mem) {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline Status validate_compute_spgemm_part_buffers(const ComputeSpgemmPartConfig&  config,
                                                                  const ComputeSpgemmPartBuffers& buffers) {
            const auto block_count = compute_spgemm_part_block_count(config, buffers.nnz_count);
            const auto index_bytes = csp_index_bytes(config);
            const auto scalar      = sizeof(std::uint32_t);
            const auto per_group   = static_cast<std::size_t>(block_count) * scalar;
            if (block_count == 0u || buffers.nnz_b_count == 0u || buffers.rows == 0u || buffers.cols == 0u ||
                buffers.row_slots < buffers.rows || buffers.shared_row_capacity < buffers.rows || buffers.chunk_size == 0u ||
                buffers.chunk_pointer_capacity == 0u || csp_cut_off(config, buffers.cut_off) == 0u ||
                static_cast<std::size_t>(block_count) + 2u >
                        static_cast<std::size_t>(std::numeric_limits<uint>::max())) {
                return Status::InvalidArgument;
            }

            auto has_bytes = [](const cl::Buffer& buffer, std::size_t bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= bytes;
            };
            if (!has_bytes(buffers.values_a, static_cast<std::size_t>(buffers.nnz_count) *
                                                     csp_type_bytes(config.left_type)) ||
                !has_bytes(buffers.indices_a, static_cast<std::size_t>(buffers.nnz_count) * index_bytes) ||
                !has_bytes(buffers.offsets_a, (static_cast<std::size_t>(buffers.rows) + 1u) * sizeof(uint)) ||
                !has_bytes(buffers.values_b, static_cast<std::size_t>(buffers.nnz_b_count) *
                                                     csp_type_bytes(config.right_type)) ||
                !has_bytes(buffers.indices_b, static_cast<std::size_t>(buffers.nnz_b_count) * index_bytes) ||
                !has_bytes(buffers.offsets_b, (static_cast<std::size_t>(buffers.cols) + 1u) * sizeof(uint)) ||
                !has_bytes(buffers.starting_ids, (static_cast<std::size_t>(block_count) + 2u) * scalar) ||
                !has_bytes(buffers.nnz, per_group) || !has_bytes(buffers.chunks, buffers.chunk_size) ||
                !has_bytes(buffers.chunk_alloc, scalar) || !has_bytes(buffers.chunk_worst_case, scalar) ||
                !has_bytes(buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * sizeof(std::uint64_t)) ||
                !has_bytes(buffers.chunk_pointer_alloc, scalar) ||
                !has_bytes(buffers.output_row_count, static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !has_bytes(buffers.output_row_list_heads,
                           static_cast<std::size_t>(buffers.row_slots) * sizeof(std::uint64_t)) ||
                !has_bytes(buffers.output_row_chunk_count, static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !has_bytes(buffers.shared_rows_tracker,
                           static_cast<std::size_t>(buffers.shared_row_capacity) * scalar) ||
                !has_bytes(buffers.shared_rows_alloc, scalar) ||
                !has_bytes(buffers.expected_row_overlap, static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !has_bytes(buffers.expected_row_overlap_inv, static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !has_bytes(buffers.run_flags, per_group) || !has_bytes(buffers.completion_status, per_group) ||
                !has_bytes(buffers.chunk_counter, per_group) ||
                !has_bytes(buffers.chunk_pointer_position, scalar)) {
                return Status::InvalidArgument;
            }
            if (buffers.direct_indices_count != 0u &&
                !has_bytes(buffers.direct_indices_base,
                           static_cast<std::size_t>(buffers.direct_indices_count) * index_bytes)) {
                return Status::InvalidArgument;
            }
            if (buffers.direct_values_count != 0u &&
                !has_bytes(buffers.direct_values_base,
                           static_cast<std::size_t>(buffers.direct_values_count) *
                                   csp_type_bytes(config.right_type))) {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_compute_spgemm_part_builder(CLProgramBuilder&              builder,
                                                                          const ComputeSpgemmPartConfig& config,
                                                                          const ComputeSpgemmPartLimits& limits,
                                                                          uint                           rows,
                                                                          uint                           cols) {
            const auto mode     = compute_spgemm_part_sort_type_mode(config, rows, cols, csp_nnz_per_block(config));
            const auto row_bits = csp_row_bits(config, mode, rows, csp_nnz_per_block(config));
            const auto col_bits = csp_col_bits(cols);
            return builder.set_name("mxm_compute_spgemm_part")
                    .add_define("CSP_THREADS", std::to_string(config.threads) + "u")
                    .add_define("CSP_NNZ_PER_THREAD", std::to_string(config.nnz_per_thread) + "u")
                    .add_define("CSP_INPUT_ELEMENTS_PER_THREAD",
                                std::to_string(config.input_elements_per_thread) + "u")
                    .add_define("CSP_RETAIN_ELEMENTS_PER_THREAD",
                                std::to_string(config.retain_elements_per_thread) + "u")
                    .add_define("CSP_COMBINE_ELEMENTS_PER_THREAD",
                                std::to_string(csp_combine_elements_per_thread(config)) + "u")
                    .add_define("CSP_MERGE_MAX_PATH_OPTIONS",
                                std::to_string(config.merge_max_path_options) + "u")
                    .add_define("CSP_BLOCKS_PER_MP", std::to_string(config.blocks_per_mp) + "u")
                    .add_define("CSP_SORT_TYPE_MODE", static_cast<int>(mode))
                    .add_define("CSP_ROW_BITS", static_cast<int>(row_bits))
                    .add_define("CSP_COL_BITS", static_cast<int>(col_bits))
                    .add_define("CSP_INDEX_BITS", static_cast<int>(config.index_bits))
                    .add_define("CSP_ADDITIVE_IDENTITY", config.additive_identity)
                    .add_define("AROW_ENCODING", mode == 1u ? 1 : 0)
                    .add_define("AROW_REFERENCE_BITS",
                                static_cast<int>(std::max(16u, csp_bit_width(csp_nnz_per_block(config)))))
                    .add_define("WARP_SIZE", static_cast<int>(limits.wave_size))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(limits.mem_banks))
                    .add_type("CSP_LEFT_TYPE", config.left_type)
                    .add_type("CSP_RIGHT_TYPE", config.right_type)
                    .add_type("CSP_VALUE_TYPE", config.value_type)
                    .add_type("CSP_DIRECT_VALUE_TYPE", config.right_type)
                    .add_op("CSP_ADD_OP", config.add_op)
                    .add_op("CSP_MUL_OP", config.mul_op)
                    .add_define("CSP_ADD(a, b)", std::string("CSP_ADD_OP(a, b)"))
                    .add_define("CSP_MUL(a, b)", std::string("CSP_MUL_OP(a, b)"))
                    .set_source(source_mxm_compute_spgemm_part);
        }

        static inline Status compute_spgemm_part(cl::CommandQueue&               queue,
                                                 const ComputeSpgemmPartConfig&  config,
                                                 const ComputeSpgemmPartBuffers& buffers) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto limits = current_compute_spgemm_part_limits();
            if (validate_compute_spgemm_part_config(config, limits, buffers.rows, buffers.cols) != Status::Ok ||
                validate_compute_spgemm_part_buffers(config, buffers) != Status::Ok) {
                return Status::InvalidArgument;
            }
            const auto block_count = compute_spgemm_part_block_count(config, buffers.nnz_count);
            if (block_count > std::numeric_limits<uint>::max() / config.threads) {
                return Status::InvalidArgument;
            }

            CLProgramBuilder builder;
            setup_compute_spgemm_part_builder(builder, config, limits, buffers.rows, buffers.cols).acquire();
            auto kernel = builder.make_kernel("spla_mxm_compute_spgemm_part_kernel");
            kernel.setArg(0, buffers.values_a);
            kernel.setArg(1, buffers.indices_a);
            kernel.setArg(2, buffers.offsets_a);
            kernel.setArg(3, buffers.values_b);
            kernel.setArg(4, buffers.indices_b);
            kernel.setArg(5, buffers.offsets_b);
            kernel.setArg(6, buffers.starting_ids);
            kernel.setArg(7, buffers.nnz);
            kernel.setArg(8, buffers.rows);
            kernel.setArg(9, buffers.chunks);
            kernel.setArg(10, buffers.chunk_alloc);
            kernel.setArg(11, buffers.chunk_worst_case);
            kernel.setArg(12, buffers.chunk_size);
            kernel.setArg(13, buffers.chunks_pointers);
            kernel.setArg(14, buffers.chunk_pointer_alloc);
            kernel.setArg(15, buffers.chunk_pointer_capacity);
            kernel.setArg(16, buffers.output_row_count);
            kernel.setArg(17, buffers.output_row_list_heads);
            kernel.setArg(18, buffers.output_row_chunk_count);
            kernel.setArg(19, buffers.shared_rows_tracker);
            kernel.setArg(20, buffers.shared_rows_alloc);
            kernel.setArg(21, buffers.expected_row_overlap);
            kernel.setArg(22, buffers.expected_row_overlap_inv);
            kernel.setArg(23, buffers.run_flags);
            kernel.setArg(24, buffers.completion_status);
            kernel.setArg(25, buffers.chunk_counter);
            kernel.setArg(26, buffers.chunk_pointer_position);
            kernel.setArg(27, buffers.direct_indices_base);
            kernel.setArg(28, buffers.direct_values_base);
            kernel.setArg(29, csp_cut_off(config, buffers.cut_off));
            kernel.setArg(30, config.pointer_mask);
            kernel.setArg(31, config.status_mask);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(static_cast<std::size_t>(block_count) * config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_COMPUTE_SPGEMM_PART_HPP
