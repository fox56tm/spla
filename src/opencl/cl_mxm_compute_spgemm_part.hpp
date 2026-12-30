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
            uint       segment                = 0u;
        };

        static inline uint csp_bit_width(std::size_t value) {
            uint bits = 0u;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits;
        }

        // AROW_REFERENCE_TYPE stores local row IDs [0, block_size - 1] with a 16-bit minimum width (ushort/uint).
        static inline uint csp_arow_reference_bits(uint block_size) {
            return std::max(16u, csp_bit_width(block_size > 0u ? static_cast<std::size_t>(block_size - 1u) : 0u));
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
            return csp_combine_elements_per_thread(config);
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

        static inline uint csp_col_bits(uint cols) {
            return std::max(1u, csp_bit_width(cols));
        }

        static inline uint compute_spgemm_part_sort_type_mode(const ComputeSpgemmPartConfig& config,
                                                              uint                           rows,
                                                              uint                           cols,
                                                              uint                           block_size) {
            if (config.sort_type_mode >= 0) {
                return static_cast<uint>(config.sort_type_mode);
            }
            const auto col_bits = csp_col_bits(cols);
            if (rows < 0x10000u && csp_bit_width(rows) + col_bits <= 32u) {
                return 0u;
            }
            // Match kernel row_range = max_row - min_row + 1 <= block_size (and GALATIC 32-bit LZCNT bound).
            if (block_size != 0u && std::max(1u, csp_bit_width(static_cast<std::size_t>(block_size))) + col_bits <= 32u) {
                return 1u;
            }
            return 2u;
        }

        static inline uint csp_key_bits(uint sort_type_mode) {
            return sort_type_mode == 2u ? 64u : 32u;
        }

        // SORT_TYPE_MODE == 1 packs local row IDs whose dynamic kernel row_range = max_row - min_row + 1 <= block_size.
        static inline uint csp_row_bits(const ComputeSpgemmPartConfig& config,
                                        uint                           sort_type_mode,
                                        uint                           rows,
                                        uint                           block_size) {
            if (sort_type_mode == 1u) {
                return std::max(1u, csp_bit_width(static_cast<std::size_t>(block_size)));
            }
            static_cast<void>(config);
            return std::max(1u, csp_bit_width(rows));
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
                LOG_MSG(Status::InvalidArgument,
                        "csp_sort_config: row_bits(" << row_bits << ") + col_bits(" << col_bits << ") > key_bits(" << key_bits << ")");
                return Status::InvalidArgument;
            }
            result.key_bits            = key_bits;
            result.threads             = config.threads;
            result.elements_per_thread = csp_merge_elements_per_thread(config);
            result.sort_bits           = row_bits + col_bits;
            return Status::Ok;
        }

        /**
         * @brief Computes workgroup local-memory footprint for `CspCommon`, aliasing mutually exclusive setup,
         * work-distribution (`scan_max` sized to `threads + 1`), sort-and-combine, and streaming emit buffers,
         * with unpadded linear arrays for `a_col_ids`, `a_values`, `comb.current.*`, and `work_sum`.
         */
        static inline std::size_t compute_spgemm_part_local_memory_bytes(const ComputeSpgemmPartConfig& config,
                                                                         const ComputeSpgemmPartLimits& limits,
                                                                         uint                           rows,
                                                                         uint                           cols) {
            SortAndCombineConfig sort_config;
            if (csp_sort_config(config, rows, cols, sort_config) != Status::Ok) {
                return 0u;
            }

            const auto nnz_raw_slots = static_cast<std::size_t>(csp_nnz_per_block(config));
            const auto nnz_slots     = local_memory_slots(nnz_raw_slots, limits.mem_banks);
            const auto retain_raw_slots =
                    static_cast<std::size_t>(config.threads) * config.retain_elements_per_thread;
            const auto retain_slots = local_memory_slots(retain_raw_slots, limits.mem_banks);
            const auto stage_slots =
                    local_memory_slots(static_cast<std::size_t>(config.threads) *
                                               csp_combine_elements_per_thread(config),
                                       limits.mem_banks);
            const auto current_row_slots_raw =
                    std::max(retain_raw_slots, static_cast<std::size_t>(config.threads) + 1u);
            const auto current_row_slots =
                    std::max(retain_slots,
                             local_memory_slots(static_cast<std::size_t>(config.threads) + 1u,
                                                limits.mem_banks));
            const auto work_slots = stage_slots;
            const auto scan_slots =
                    local_memory_slots(static_cast<std::size_t>(config.threads) + 1u, limits.mem_banks);

            const auto mode           = compute_spgemm_part_sort_type_mode(config, rows, cols,
                                                                           csp_nnz_per_block(config));
            const auto index_bytes    = csp_index_bytes(config);
            const auto reference_bits = csp_arow_reference_bits(csp_nnz_per_block(config));
            const auto reference_bytes =
                    mode == 1u
                            ? (reference_bits <= 16u ? sizeof(std::uint16_t) : sizeof(std::uint32_t))
                            : index_bytes;
            const auto encoded_row_bytes = mode == 1u ? sizeof(std::uint32_t) : index_bytes;

            const auto flattened_a_bytes =
                    nnz_slots * (index_bytes + reference_bytes) +
                    nnz_raw_slots * (index_bytes + csp_type_bytes(config.left_type));

            const auto comb_current_bytes =
                    current_row_slots_raw * encoded_row_bytes +
                    retain_raw_slots * (index_bytes + csp_type_bytes(config.value_type));
            const auto comb_setup_bytes = nnz_slots * sizeof(std::uint32_t);
            const auto comb_bytes       = std::max(comb_current_bytes, comb_setup_bytes);

            const auto temp_setup_bytes =
                    nnz_slots * (sizeof(std::uint32_t) + index_bytes +
                                 csp_type_bytes(config.left_type) + encoded_row_bytes +
                                 sizeof(std::int32_t));
            const auto temp_work_dist_bytes =
                    (nnz_slots + work_slots + scan_slots) * sizeof(std::int32_t);
            const auto temp_sac_bytes  = sac_local_memory_bytes(sort_config, limits.mem_banks);
            const auto temp_emit_bytes = current_row_slots * sizeof(std::uint32_t);
            const auto temp_bytes      = std::max(
                    {temp_setup_bytes, temp_work_dist_bytes, temp_sac_bytes, temp_emit_bytes});

            const auto work_sum_slots = nnz_raw_slots + 1u;
            const auto work_sum_bytes = work_sum_slots * sizeof(std::int32_t);

            const auto scalar_bytes = 20u * sizeof(std::uint32_t) + 2u * encoded_row_bytes +
                                      sizeof(std::uint64_t) + 4u * index_bytes;

            std::size_t total_bytes = csp_align_up(scalar_bytes, sizeof(std::uint64_t));
            total_bytes += csp_align_up(flattened_a_bytes, sizeof(std::uint64_t));
            total_bytes += csp_align_up(comb_bytes, sizeof(std::uint64_t));
            total_bytes += csp_align_up(temp_bytes, sizeof(std::uint64_t));
            total_bytes += csp_align_up(work_sum_bytes, sizeof(std::uint64_t));

            return csp_align_up(total_bytes, sizeof(std::uint64_t));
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
                LOG_MSG(Status::InvalidArgument, "validate_compute_spgemm_part_config: null type/op or empty identity");
                return Status::InvalidArgument;
            }
            const auto left_bytes  = csp_type_bytes(config.left_type);
            const auto right_bytes = csp_type_bytes(config.right_type);
            const auto value_bytes = csp_type_bytes(config.value_type);
            if (left_bytes == 0u || left_bytes > sizeof(std::uint64_t) || right_bytes == 0u ||
                right_bytes > sizeof(std::uint64_t) || value_bytes == 0u ||
                value_bytes > sizeof(std::uint64_t)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_config: invalid type sizes left=" << left_bytes
                                                                                        << " right=" << right_bytes
                                                                                        << " value=" << value_bytes);
                return Status::InvalidArgument;
            }
            const auto cpp_value = config.value_type->get_cpp();
            if (config.add_op->get_type_res()->get_cpp() != cpp_value ||
                config.add_op->get_type_arg_0()->get_cpp() != cpp_value ||
                config.add_op->get_type_arg_1()->get_cpp() != cpp_value ||
                config.mul_op->get_type_res()->get_cpp() != cpp_value ||
                config.mul_op->get_type_arg_0()->get_cpp() != config.left_type->get_cpp() ||
                config.mul_op->get_type_arg_1()->get_cpp() != config.right_type->get_cpp()) {
                LOG_MSG(Status::InvalidArgument, "validate_compute_spgemm_part_config: op type mismatch with value_type=" << cpp_value);
                return Status::InvalidArgument;
            }
            if (!is_power_of_two(config.threads) || config.threads < limits.wave_size ||
                config.threads > limits.max_wgs ||
                config.nnz_per_thread == 0u || config.input_elements_per_thread == 0u ||
                config.retain_elements_per_thread == 0u || !is_power_of_two(config.merge_max_path_options) ||
                config.blocks_per_mp == 0u || (config.index_bits != 32u && config.index_bits != 64u)) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_config: invalid launch/tile params threads="
                                << config.threads << " wave=" << limits.wave_size << " max_wgs=" << limits.max_wgs
                                << " nnz_per_thread=" << config.nnz_per_thread
                                << " input_per_thread=" << config.input_elements_per_thread
                                << " retain=" << config.retain_elements_per_thread
                                << " path_opts=" << config.merge_max_path_options
                                << " blocks_per_mp=" << config.blocks_per_mp
                                << " index_bits=" << config.index_bits);
                return Status::InvalidArgument;
            }
            if (config.sort_type_mode >= 0 && config.sort_type_mode > 2) {
                LOG_MSG(Status::InvalidArgument, "validate_compute_spgemm_part_config: invalid sort_type_mode=" << config.sort_type_mode);
                return Status::InvalidArgument;
            }
            SortAndCombineConfig sort_config;
            if (csp_combine_elements_per_thread(config) > 32u ||
                csp_sort_config(config, rows, cols, sort_config) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_config: invalid sort/combine config combine_per_thread="
                                << csp_combine_elements_per_thread(config) << " rows=" << rows << " cols=" << cols);
                return Status::InvalidArgument;
            }
            const auto nnz_slots = static_cast<std::size_t>(csp_nnz_per_block(config));
            if (nnz_slots == 0u || nnz_slots > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                LOG_MSG(Status::InvalidArgument, "validate_compute_spgemm_part_config: invalid nnz_slots=" << nnz_slots);
                return Status::InvalidArgument;
            }
            if (csp_merge_elements_per_thread(config) == 0u || csp_cut_off(config, 0u) == 0u) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_config: zero merge_elements_per_thread or cut_off");
                return Status::InvalidArgument;
            }
            if (rows != 0u && cols != 0u &&
                compute_spgemm_part_local_memory_bytes(config, limits, rows, cols) > limits.max_local_mem) {
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_config: local memory exceeds limit ("
                                << compute_spgemm_part_local_memory_bytes(config, limits, rows, cols)
                                << " > " << limits.max_local_mem << ")");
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
                LOG_MSG(Status::InvalidArgument,
                        "validate_compute_spgemm_part_buffers: invalid scalar/dim params block_count="
                                << block_count << " rows=" << buffers.rows << " cols=" << buffers.cols
                                << " chunk_size=" << buffers.chunk_size
                                << " chunk_pointer_capacity=" << buffers.chunk_pointer_capacity);
                return Status::InvalidArgument;
            }

            auto check_buf = [](const char* name, const cl::Buffer& buffer, std::size_t bytes) {
                const auto* acc        = get_acc_cl();
                const uint  addr_align = acc != nullptr ? acc->get_addr_align() : 0u;
                if (buffer.get() == nullptr) {
                    LOG_MSG(Status::InvalidArgument,
                            "validate_compute_spgemm_part_buffers: buffer '" << name << "' is null (required=" << bytes
                                                                             << ", addr_align=" << addr_align << ")");
                    return false;
                }
                const auto actual = buffer.getInfo<CL_MEM_SIZE>();
                if (actual < bytes) {
                    cl_mem      parent_mem = nullptr;
                    std::size_t sub_offset = 0u;
                    const bool  is_sub =
                            (::clGetMemObjectInfo(buffer(), CL_MEM_ASSOCIATED_MEMOBJECT, sizeof(parent_mem), &parent_mem, nullptr) == CL_SUCCESS) &&
                            parent_mem != nullptr &&
                            (::clGetMemObjectInfo(buffer(), CL_MEM_OFFSET, sizeof(sub_offset), &sub_offset, nullptr) == CL_SUCCESS);
                    LOG_MSG(Status::InvalidArgument,
                            "validate_compute_spgemm_part_buffers: buffer '" << name << "' undersized (" << actual
                                                                             << " < " << bytes << ", is_sub=" << (is_sub ? 1 : 0)
                                                                             << ", offset=" << sub_offset
                                                                             << ", addr_align=" << addr_align << ")");
                    return false;
                }
                return true;
            };
            if (!check_buf("values_a", buffers.values_a,
                           static_cast<std::size_t>(buffers.nnz_count) * csp_type_bytes(config.left_type)) ||
                !check_buf("indices_a", buffers.indices_a, static_cast<std::size_t>(buffers.nnz_count) * index_bytes) ||
                !check_buf("offsets_a", buffers.offsets_a, (static_cast<std::size_t>(buffers.rows) + 1u) * sizeof(uint)) ||
                !check_buf("values_b", buffers.values_b,
                           static_cast<std::size_t>(buffers.nnz_b_count) * csp_type_bytes(config.right_type)) ||
                !check_buf("indices_b", buffers.indices_b, static_cast<std::size_t>(buffers.nnz_b_count) * index_bytes) ||
                !check_buf("offsets_b", buffers.offsets_b, (static_cast<std::size_t>(buffers.cols) + 1u) * sizeof(uint)) ||
                !check_buf("starting_ids", buffers.starting_ids, (static_cast<std::size_t>(block_count) + 2u) * scalar) ||
                !check_buf("chunks", buffers.chunks, buffers.chunk_size) ||
                !check_buf("chunk_alloc", buffers.chunk_alloc, scalar) ||
                !check_buf("chunk_worst_case", buffers.chunk_worst_case, scalar) ||
                !check_buf("chunks_pointers", buffers.chunks_pointers,
                           static_cast<std::size_t>(buffers.chunk_pointer_capacity) * sizeof(std::uint64_t)) ||
                !check_buf("chunk_pointer_alloc", buffers.chunk_pointer_alloc, scalar) ||
                !check_buf("output_row_count", buffers.output_row_count,
                           static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !check_buf("output_row_list_heads", buffers.output_row_list_heads,
                           static_cast<std::size_t>(buffers.row_slots) * sizeof(std::uint64_t)) ||
                !check_buf("output_row_chunk_count", buffers.output_row_chunk_count,
                           static_cast<std::size_t>(buffers.row_slots) * scalar) ||
                !check_buf("shared_rows_tracker", buffers.shared_rows_tracker,
                           static_cast<std::size_t>(buffers.shared_row_capacity) * scalar) ||
                !check_buf("shared_rows_alloc", buffers.shared_rows_alloc, scalar) ||
                !check_buf("run_flags", buffers.run_flags, scalar) ||
                !check_buf("completion_status", buffers.completion_status, per_group) ||
                !check_buf("chunk_counter", buffers.chunk_counter, per_group) ||
                !check_buf("chunk_pointer_position", buffers.chunk_pointer_position, scalar)) {
                return Status::InvalidArgument;
            }
            if (buffers.direct_indices_count != 0u &&
                !check_buf("direct_indices_base", buffers.direct_indices_base,
                           static_cast<std::size_t>(buffers.direct_indices_count) * index_bytes)) {
                return Status::InvalidArgument;
            }
            if (buffers.direct_values_count != 0u &&
                !check_buf("direct_values_base", buffers.direct_values_base,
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
                    .add_define("CHUNK_MULTI_SEGMENT", 1)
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
                                static_cast<int>(csp_arow_reference_bits(csp_nnz_per_block(config))))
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
#ifdef SPLA_REQD_SUBGROUP_SIZE
                    .add_define("SPLA_REQD_SUBGROUP_SIZE", static_cast<int>(SPLA_REQD_SUBGROUP_SIZE))
#endif
                    .set_source(source_mxm_compute_spgemm_part);
        }

        /**
         * @brief Dispatches `spla_mxm_compute_spgemm_part_kernel` with non-aliasing (`restrict`) read-only A/B inputs,
         * barrier-synchronized local scratch, chunk accumulation up to `CSP_TEMP_ITEMS_PER_BLOCK`, and direct
         * non-atomic `output_row_count` writes for strictly interior rows.
         */
        static inline Status compute_spgemm_part(cl::CommandQueue&               queue,
                                                 const ComputeSpgemmPartConfig&  config,
                                                 const ComputeSpgemmPartBuffers& buffers) {
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            const auto limits = current_compute_spgemm_part_limits();
            if (validate_compute_spgemm_part_config(config, limits, buffers.rows, buffers.cols) != Status::Ok ||
                validate_compute_spgemm_part_buffers(config, buffers) != Status::Ok) {
                LOG_MSG(Status::InvalidArgument, "compute_spgemm_part: config or buffer validation failed");
                return Status::InvalidArgument;
            }
            const auto block_count = compute_spgemm_part_block_count(config, buffers.nnz_count);
            if (block_count > std::numeric_limits<uint>::max() / config.threads) {
                LOG_MSG(Status::InvalidArgument,
                        "compute_spgemm_part: global work size overflow block_count=" << block_count
                                                                                     << " threads=" << config.threads);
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
            kernel.setArg(7, buffers.nnz_count);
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
            kernel.setArg(21, buffers.run_flags);
            kernel.setArg(22, buffers.completion_status);
            kernel.setArg(23, buffers.chunk_counter);
            kernel.setArg(24, buffers.chunk_pointer_position);
            kernel.setArg(25, buffers.direct_indices_base);
            kernel.setArg(26, buffers.direct_values_base);
            kernel.setArg(27, csp_cut_off(config, buffers.cut_off));
            kernel.setArg(28, config.status_mask);
            kernel.setArg(29, buffers.segment);

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(static_cast<std::size_t>(block_count) * config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_COMPUTE_SPGEMM_PART_HPP
