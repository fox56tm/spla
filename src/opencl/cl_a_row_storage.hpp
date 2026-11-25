/**********************************************************************************/
/* This file is part of spla project                                              */
/* https://github.com/SparseLinearAlgebra/spla                                    */
/**********************************************************************************/
/* MIT License                                                                    */
/*                                                                                */
/* Copyright (c) 2023 SparseLinearAlgebra                                         */
/*                                                                                */
/* Permission is hereby granted, free of charge, to any person obtaining a copy   */
/* of this software and associated documentation files (the "Software"), to deal  */
/* in the Software without restriction, including without limitation the rights   */
/* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell      */
/* copies of the Software, and to permit persons to whom the Software is          */
/* furnished to do so, subject to the following conditions:                       */
/*                                                                                */
/* The above copyright notice and this permission notice shall be included in all */
/* copies or substantial portions of the Software.                                */
/*                                                                                */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     */
/* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,       */
/* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE    */
/* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER         */
/* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,  */
/* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  */
/* SOFTWARE.                                                                      */
/**********************************************************************************/

#ifndef SPLA_CL_A_ROW_STORAGE_HPP
#define SPLA_CL_A_ROW_STORAGE_HPP

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_a_row_storage.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace spla {
    namespace cl_mxm {

        struct ARowStorageConfig {
            uint index_bits     = 32;
            uint nnz_per_block  = 256;
            uint threads        = 128;
            bool encoding       = false;
            uint reference_bits = 0;
        };

        enum class ARowTestOp : uint {
            Clear           = 0,
            StoreReference  = 1,
            StoreRow        = 2,
            StoreEncodedRow = 3,
            Restart         = 4
        };

        struct ARowStorageTestBuffers {
            cl::Buffer row_output;
            cl::Buffer ref_output;
            cl::Buffer encoded_output;
            cl::Buffer decoded_output;
            cl::Buffer restart_encoded_output;
            cl::Buffer restart_decoded_output;
            cl::Buffer rows_input;
            cl::Buffer refs_input;
            cl::Buffer restart_input;
            cl::Buffer first_row_input;
        };

        static inline uint arow_reference_bits(uint nnz_per_block) {
            std::uint32_t value = nnz_per_block == 0 ? 0u : nnz_per_block - 1u;
            uint          bits  = 0;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits > 16u ? 32u : 16u;
        }

        static inline uint arow_reference_bits(const ARowStorageConfig& config) {
            return config.reference_bits == 0u ? arow_reference_bits(config.nnz_per_block) : config.reference_bits;
        }

        static inline std::size_t arow_index_bytes(const ARowStorageConfig& config) {
            return config.index_bits == 64 ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
        }

        static inline std::size_t arow_reference_bytes(const ARowStorageConfig& config) {
            return arow_reference_bits(config) <= 16u ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
        }


        static inline std::size_t arow_encoded_row_bytes(const ARowStorageConfig& config) {
            return config.encoding ? sizeof(std::uint32_t) : arow_index_bytes(config);
        }

        static inline std::size_t arow_local_slots(std::size_t slots, uint mem_banks) {
            return mem_banks == 0 ? slots : slots + slots / mem_banks;
        }

        static inline std::size_t arow_local_memory_bytes(const ARowStorageConfig& config);

        static inline Status validate_arow_storage_config(const ARowStorageConfig& config) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            const int  max_int        = std::numeric_limits<int>::max();
            const uint reference_bits = arow_reference_bits(config);
            const uint derived_bits   = arow_reference_bits(config.nnz_per_block);
            if ((config.index_bits != 32 && config.index_bits != 64) || config.threads == 0 ||
                config.nnz_per_block == 0 || config.nnz_per_block % config.threads != 0 ||
                config.threads > accelerator->get_max_wgs() ||
                config.threads > static_cast<uint>(max_int) ||
                config.nnz_per_block > static_cast<uint>(max_int) ||
                config.reference_bits > 32u || (reference_bits != 16u && reference_bits != 32u) ||
                (reference_bits == 16u && derived_bits != 16u)) {
                return Status::InvalidArgument;
            }
            if (arow_local_memory_bytes(config) > accelerator->get_max_local_mem()) {
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline std::size_t arow_local_memory_bytes(const ARowStorageConfig& config) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return 0;
            }
            const auto slots     = arow_local_slots(config.nnz_per_block, accelerator->get_num_of_mem_banks());
            const auto row_bytes = slots * arow_index_bytes(config);
            if (!config.encoding) {
                return row_bytes;
            }
            return row_bytes + slots * arow_reference_bytes(config);
        }

        static inline Status run_a_row_storage_test(cl::CommandQueue&             queue,
                                                    const ARowStorageConfig&      config,
                                                    ARowTestOp                    op,
                                                    const ARowStorageTestBuffers& buffers) {
            const Status validation_status = validate_arow_storage_config(config);
            if (validation_status != Status::Ok) {
                return validation_status;
            }
            if (static_cast<uint>(op) > 4u) {
                return Status::InvalidArgument;
            }

            const auto slots           = static_cast<std::size_t>(config.nnz_per_block);
            const auto index_bytes     = arow_index_bytes(config);
            const auto reference_bytes = arow_reference_bytes(config);
            const auto encoded_bytes   = arow_encoded_row_bytes(config);

            auto has_slots = [slots](const cl::Buffer& buffer, std::size_t element_bytes) {
                return buffer.get() != nullptr && buffer.getInfo<CL_MEM_SIZE>() >= slots * element_bytes;
            };

            if (!has_slots(buffers.row_output, index_bytes) ||
                !has_slots(buffers.encoded_output, encoded_bytes) ||
                !has_slots(buffers.decoded_output, index_bytes) ||
                !has_slots(buffers.restart_encoded_output, sizeof(std::uint32_t)) ||
                !has_slots(buffers.restart_decoded_output, index_bytes) ||
                !has_slots(buffers.rows_input, index_bytes) ||
                !has_slots(buffers.refs_input, encoded_bytes) ||
                !has_slots(buffers.restart_input, sizeof(std::uint32_t)) ||
                !has_slots(buffers.first_row_input, index_bytes)) {
                return Status::InvalidArgument;
            }
            if (config.encoding && !has_slots(buffers.ref_output, reference_bytes)) {
                return Status::InvalidArgument;
            }

            cl::Buffer dummy_reference(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, reference_bytes);
            auto       reference_buffer = config.encoding ? buffers.ref_output : dummy_reference;

            CLProgramBuilder builder;
            builder.set_name("a_row_storage")
                    .add_define("AROW_INDEX_BITS", static_cast<int>(config.index_bits))
                    .add_define("AROW_ENCODING", config.encoding ? 1 : 0)
                    .add_define("AROW_REFERENCE_BITS", static_cast<int>(arow_reference_bits(config)))
                    .add_define("AROW_NNZ_PER_BLOCK", static_cast<int>(config.nnz_per_block))
                    .add_define("AROW_THREADS", static_cast<int>(config.threads))
                    .add_define("LM_NUM_MEM_BANKS", static_cast<int>(get_acc_cl()->get_num_of_mem_banks()))
                    .set_source(source_a_row_storage)
                    .acquire();

            auto kernel = builder.make_kernel("spla_arow_storage_test_kernel");
            kernel.setArg(0, buffers.row_output);
            kernel.setArg(1, reference_buffer);
            kernel.setArg(2, buffers.encoded_output);
            kernel.setArg(3, buffers.decoded_output);
            kernel.setArg(4, buffers.restart_encoded_output);
            kernel.setArg(5, buffers.restart_decoded_output);
            kernel.setArg(6, buffers.rows_input);
            kernel.setArg(7, buffers.refs_input);
            kernel.setArg(8, buffers.restart_input);
            kernel.setArg(9, buffers.first_row_input);
            kernel.setArg(10, static_cast<uint>(op));

            queue.enqueueNDRangeKernel(kernel,
                                       cl::NullRange,
                                       cl::NDRange(config.threads),
                                       cl::NDRange(config.threads));
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_A_ROW_STORAGE_HPP
