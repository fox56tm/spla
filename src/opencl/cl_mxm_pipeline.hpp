#ifndef SPLA_CL_MXM_PIPELINE_HPP
#define SPLA_CL_MXM_PIPELINE_HPP

#include <core/common.hpp>
#include <core/logger.hpp>
#include <core/tmatrix.hpp>
#include <core/top.hpp>
#include <core/tscalar.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_buffer_pool.hpp>
#include <opencl/cl_formats.hpp>
#include <opencl/cl_mxm_assign_combine_blocks.hpp>
#include <opencl/cl_mxm_chunk_estimate.hpp>
#include <opencl/cl_mxm_chunk_pool.hpp>
#include <opencl/cl_mxm_chunks_to_csr.hpp>
#include <opencl/cl_mxm_compute_spgemm_part.hpp>
#include <opencl/cl_mxm_merge_generalized.hpp>
#include <opencl/cl_mxm_merge_max_chunks.hpp>
#include <opencl/cl_mxm_merge_simple.hpp>
#include <opencl/cl_mxm_row_offsets.hpp>
#include <opencl/cl_mxm_temp_mem.hpp>
#include <opencl/cl_mxm_work_split.hpp>

#include <spla/config.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace spla {
    namespace cl_mxm {

        static constexpr uint CL_MXM_THREADS                    = 256u;
        static constexpr uint CL_MXM_BLOCKS_PER_MP              = 1u;
        static constexpr uint CL_MXM_NNZ_PER_THREAD             = 2u;
        static constexpr uint CL_MXM_INPUT_ELEMENTS_PER_THREAD  = 4u;
        static constexpr uint CL_MXM_RETAIN_ELEMENTS_PER_THREAD = 2u;
        static constexpr uint CL_MXM_MAX_CHUNKS                 = 16u;
        static constexpr uint CL_MXM_MAX_CHUNKS_GENERALIZED     = 256u;
        static constexpr uint CL_MXM_PATH_OPTIONS               = 8u;
        static constexpr uint CL_MXM_MERGE_QUEUE_COUNT          = 3u;
        static constexpr uint CL_MXM_RESTART_LIMIT              = 128u;

        static constexpr uint CL_MXM_POOL_FAIL    = 0x1u;
        static constexpr uint CL_MXM_POINTER_FAIL = 0x2u;
        static constexpr uint CL_MXM_CHUNK_FAIL   = 0x4u;

        static inline uint cl_mxm_env_uint(const char* name, uint default_val) {
            if (const char* v = std::getenv(name)) {
                char*         end    = nullptr;
                unsigned long parsed = std::strtoul(v, &end, 10);
                if (end != v && *end == '\0' && parsed > 0ul) {
                    return static_cast<uint>(parsed);
                }
            }
            return default_val;
        }

        static inline uint cl_mxm_bit_width(uint value) {
            uint bits = 0u;
            while (value != 0u) {
                ++bits;
                value >>= 1u;
            }
            return bits;
        }

        struct ClMxmConfigs {
            WorkSplitConfig         work_split;
            ChunkPoolTraits         pool_traits;
            ComputeSpgemmPartConfig compute;
            AssignCombineConfig     assign;
            MergeSimpleConfig       simple;
            MergeMaxChunksConfig    max_chunks;
            MergeGeneralizedConfig  generalized;
            ChunksToCsrConfig       to_csr;
        };

        struct ClMxmTempGuard {
            CLAlloc* alloc;

            explicit ClMxmTempGuard(CLAlloc* value) : alloc(value) {
            }

            ~ClMxmTempGuard() {
                if (alloc != nullptr) {
                    alloc->free_all();
                }
            }
        };

        template<typename T>
        static inline ClMxmConfigs cl_mxm_configs(uint                               cols,
                                                  const ref_ptr<TOpBinary<T, T, T>>& op_multiply,
                                                  const ref_ptr<TOpBinary<T, T, T>>& op_add,
                                                  const std::string&                 additive_identity) {
            ClMxmConfigs configs;

            const uint threads                    = cl_mxm_env_uint("SPLA_MXM_THREADS", CL_MXM_THREADS);
            const uint blocks_per_mp              = cl_mxm_env_uint("SPLA_MXM_BLOCKS_PER_MP", CL_MXM_BLOCKS_PER_MP);
            const uint nnz_per_thread             = cl_mxm_env_uint("SPLA_MXM_NNZ_PER_THREAD", CL_MXM_NNZ_PER_THREAD);
            const uint input_elements_per_thread  = cl_mxm_env_uint("SPLA_MXM_INPUT_ELEMENTS_PER_THREAD", CL_MXM_INPUT_ELEMENTS_PER_THREAD);
            const uint retain_elements_per_thread = cl_mxm_env_uint("SPLA_MXM_RETAIN_ELEMENTS_PER_THREAD", CL_MXM_RETAIN_ELEMENTS_PER_THREAD);
            const uint max_chunks                 = cl_mxm_env_uint("SPLA_MXM_MAX_CHUNKS", CL_MXM_MAX_CHUNKS);
            const uint max_chunks_generalized     = cl_mxm_env_uint("SPLA_MXM_MAX_CHUNKS_GENERALIZED", CL_MXM_MAX_CHUNKS_GENERALIZED);
            const uint path_options               = cl_mxm_env_uint("SPLA_MXM_PATH_OPTIONS", CL_MXM_PATH_OPTIONS);

            configs.work_split.threads                    = threads;
            configs.work_split.nnz_per_thread             = nnz_per_thread;
            configs.work_split.input_elements_per_thread  = input_elements_per_thread;
            configs.work_split.retain_elements_per_thread = retain_elements_per_thread;

            configs.pool_traits.threads                    = threads;
            configs.pool_traits.retain_elements_per_thread = retain_elements_per_thread;

            configs.compute.threads                    = threads;
            configs.compute.nnz_per_thread             = nnz_per_thread;
            configs.compute.input_elements_per_thread  = input_elements_per_thread;
            configs.compute.retain_elements_per_thread = retain_elements_per_thread;
            configs.compute.merge_max_path_options     = path_options;
            configs.compute.blocks_per_mp              = blocks_per_mp;
            configs.compute.sort_type_mode             = -1;
            configs.compute.index_bits                 = 32u;
            configs.compute.status_mask                = 0u;
            configs.compute.left_type                  = get_ttype<T>().template as<Type>();
            configs.compute.right_type                 = get_ttype<T>().template as<Type>();
            configs.compute.value_type                 = get_ttype<T>().template as<Type>();
            configs.compute.add_op                     = op_add.template as<OpBinary>();
            configs.compute.mul_op                     = op_multiply.template as<OpBinary>();
            configs.compute.additive_identity          = additive_identity;

            configs.assign.merge_max_chunks        = max_chunks;
            configs.assign.merge_max_elements      = input_elements_per_thread * 2u * threads;
            configs.assign.simple_merge_block_size = threads;

            configs.simple.threads                   = threads;
            configs.simple.input_elements_per_thread = input_elements_per_thread;
            configs.simple.key_bits                  = cols < (uint{1u} << (32u - cl_mxm_bit_width(threads - 1u)))
                                                               ? 32u
                                                               : 64u;
            configs.simple.value_type                = get_ttype<T>().template as<Type>();
            configs.simple.add_op                    = op_add.template as<OpBinary>();
            configs.simple.additive_identity         = additive_identity;

            configs.max_chunks.threads                   = threads;
            configs.max_chunks.input_elements_per_thread = input_elements_per_thread;
            configs.max_chunks.max_chunks                = max_chunks;
            configs.max_chunks.path_options              = path_options;
            configs.max_chunks.left_type                 = get_ttype<T>().template as<Type>();
            configs.max_chunks.right_type                = get_ttype<T>().template as<Type>();
            configs.max_chunks.value_type                = get_ttype<T>().template as<Type>();
            configs.max_chunks.add_op                    = op_add.template as<OpBinary>();
            configs.max_chunks.multiply_op               = op_multiply.template as<OpBinary>();
            configs.max_chunks.additive_identity         = additive_identity;

            configs.generalized.threads                   = threads;
            configs.generalized.input_elements_per_thread = input_elements_per_thread;
            configs.generalized.max_chunks                = max_chunks_generalized;
            configs.generalized.path_options              = path_options;
            configs.generalized.left_type                 = get_ttype<T>().template as<Type>();
            configs.generalized.right_type                = get_ttype<T>().template as<Type>();
            configs.generalized.value_type                = get_ttype<T>().template as<Type>();
            configs.generalized.add_op                    = op_add.template as<OpBinary>();
            configs.generalized.multiply_op               = op_multiply.template as<OpBinary>();
            configs.generalized.additive_identity         = additive_identity;

            configs.to_csr.threads           = 256u;
            configs.to_csr.index_bits        = 32u;
            configs.to_csr.value_type        = get_ttype<T>().template as<Type>();
            configs.to_csr.direct_value_type = get_ttype<T>().template as<Type>();

            return configs;
        }

        class ClMxmStaging {
        public:
            explicit ClMxmStaging(cl::Context context, CLBufferPool* pool = nullptr)
                : context(std::move(context)), pool(pool) {
            }

            template<typename T>
            std::vector<T> read(cl::CommandQueue& queue, const cl::Buffer& source, std::size_t count) {
                std::vector<T> result(count);
                if (count == 0u) {
                    return result;
                }
                const auto bytes = count * sizeof(T);
                reserve(bytes);
                queue.enqueueCopyBuffer(source, buffer, 0u, 0u, bytes);
                queue.enqueueReadBuffer(buffer, CL_TRUE, 0u, bytes, result.data());
                return result;
            }

            template<typename T>
            void write(cl::CommandQueue& queue, cl::Buffer& destination, const std::vector<T>& values) {
                if (values.empty()) {
                    return;
                }
                const auto bytes = values.size() * sizeof(T);
                reserve(bytes);
                queue.enqueueWriteBuffer(buffer, CL_TRUE, 0u, bytes, values.data());
                queue.enqueueCopyBuffer(buffer, destination, 0u, 0u, bytes);
            }

            const cl::Buffer& handle() const {
                return buffer;
            }

            std::size_t capacity() const {
                return bytes;
            }

        private:
            void reserve(std::size_t needed) {
                if (buffer.get() != nullptr && bytes >= needed) {
                    return;
                }
                if (pool != nullptr) {
                    if (buffer.get() != nullptr) {
                        pool->release(buffer);
                    }
                    buffer = pool->acquire(needed, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
                    bytes  = buffer.getInfo<CL_MEM_SIZE>();
                    return;
                }
                buffer = cl::Buffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, needed);
                bytes  = needed;
            }

            cl::Context   context;
            CLBufferPool* pool = nullptr;
            cl::Buffer    buffer;
            std::size_t   bytes = 0u;
        };

        class ClMxmMergeQueues {
        public:
            explicit ClMxmMergeQueues(cl::CommandQueue& source) {
                const auto context    = source.getInfo<CL_QUEUE_CONTEXT>();
                const auto device     = source.getInfo<CL_QUEUE_DEVICE>();
                const auto properties = source.getInfo<CL_QUEUE_PROPERTIES>();
                for (auto& queue : queues) {
                    queue = cl::CommandQueue(context, device, properties);
                }
            }

            ~ClMxmMergeQueues() noexcept {
                if (!synchronized) {
                    synchronize_all();
                }
            }

            ClMxmMergeQueues(const ClMxmMergeQueues&)            = delete;
            ClMxmMergeQueues& operator=(const ClMxmMergeQueues&) = delete;
            ClMxmMergeQueues(ClMxmMergeQueues&&)                 = delete;
            ClMxmMergeQueues& operator=(ClMxmMergeQueues&&)      = delete;

            cl::CommandQueue& simple() {
                return queues[0u];
            }

            cl::CommandQueue& max_chunks() {
                return queues[1u];
            }

            cl::CommandQueue& generalized() {
                return queues[2u];
            }

            void wait_for_source(cl::CommandQueue& source) {
                synchronized = false;
                cl::Event ready;
                source.enqueueMarkerWithWaitList(nullptr, &ready);
                const std::vector<cl::Event> wait_for{ready};
                for (auto& queue : queues) {
                    queue.enqueueBarrierWithWaitList(&wait_for, nullptr);
                }
            }

            void mark_done() {
                done.clear();
                done.reserve(queues.size());
                for (auto& queue : queues) {
                    cl::Event event;
                    queue.enqueueMarkerWithWaitList(nullptr, &event);
                    done.push_back(event);
                }
            }

            void make_source_wait(cl::CommandQueue& source) {
                source.enqueueBarrierWithWaitList(&done, nullptr);
                synchronized = true;
            }

            void synchronize_all() noexcept {
                for (auto& queue : queues) {
                    if (queue.get() != nullptr) {
#ifdef CL_HPP_ENABLE_EXCEPTIONS
                        try {
                            queue.finish();
                        } catch (...) {
                        }
#else
                        queue.finish();
#endif
                    }
                }
                synchronized = true;
            }

            std::size_t size() const {
                return queues.size();
            }

        private:
            std::array<cl::CommandQueue, CL_MXM_MERGE_QUEUE_COUNT> queues;
            std::vector<cl::Event>                                 done;
            bool                                                   synchronized = true;
        };

        template<typename T>
        static inline std::vector<T> cl_mxm_read(cl::CommandQueue& queue,
                                                 ClMxmStaging&     staging,
                                                 const cl::Buffer& buffer,
                                                 std::size_t       count) {
            return staging.read<T>(queue, buffer, count);
        }

        template<typename T>
        static inline void cl_mxm_write(cl::CommandQueue&     queue,
                                        ClMxmStaging&         staging,
                                        cl::Buffer&           buffer,
                                        const std::vector<T>& values) {
            staging.write<T>(queue, buffer, values);
        }

        template<typename T>
        static inline cl::Buffer cl_mxm_uninit_buffer(CLAlloc& allocator, std::size_t slots) {
            cl::Buffer buffer;
            if (slots == 0u) {
                return buffer;
            }
            return allocator.alloc(slots * sizeof(T));
        }

        template<typename T>
        static inline cl::Buffer cl_mxm_buffer(CLAlloc&          allocator,
                                               cl::CommandQueue& queue,
                                               std::size_t       slots,
                                               const T&          value = T{}) {
            cl::Buffer buffer;
            if (slots == 0u) {
                return buffer;
            }
            buffer = allocator.alloc(slots * sizeof(T));
            queue.enqueueFillBuffer(buffer, value, 0u, slots * sizeof(T));
            return buffer;
        }

        template<typename T>
        static inline void cl_mxm_resize_csr(uint        rows,
                                             std::size_t values,
                                             CLCsr<T>&   storage) {
            cl_csr_resize<T>(rows, std::max<std::size_t>(values, 1u), storage);
            storage.values = values;
        }

        static inline cl::Buffer cl_mxm_sub_buffer(cl::Buffer  parent,
                                                   std::size_t offset,
                                                   std::size_t bytes) {
            if (bytes == 0u) {
                return cl::Buffer();
            }
            const auto* acc        = get_acc_cl();
            const uint  addr_align = acc != nullptr ? acc->get_addr_align() : 0u;
            if (parent.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument,
                        "cl_mxm_sub_buffer: parent buffer is null (offset=" << offset << ", bytes=" << bytes
                                                                            << ", addr_align=" << addr_align << ")");
                return cl::Buffer();
            }
            const std::size_t parent_size = parent.getInfo<CL_MEM_SIZE>();
            cl_buffer_region  region{offset, bytes};
            cl_int            err = CL_SUCCESS;
#ifdef CL_HPP_ENABLE_EXCEPTIONS
            try {
#endif
                cl::Buffer sub = parent.createSubBuffer(CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
                if (err != CL_SUCCESS || sub.get() == nullptr || sub.getInfo<CL_MEM_SIZE>() < bytes) {
                    const std::size_t sub_size = sub.get() != nullptr ? sub.getInfo<CL_MEM_SIZE>() : 0u;
                    LOG_MSG(Status::Error,
                            "cl_mxm_sub_buffer: invalid sub-buffer err=" << err << " offset=" << offset
                                                                         << " bytes=" << bytes << " actual=" << sub_size
                                                                         << " parent_size=" << parent_size
                                                                         << " addr_align=" << addr_align);
                }
                return sub;
#ifdef CL_HPP_ENABLE_EXCEPTIONS
            } catch (const cl::Error& e) {
                LOG_MSG(Status::Error,
                        "cl_mxm_sub_buffer: createSubBuffer threw err=" << e.err() << " (" << e.what() << ")"
                                                                        << " offset=" << offset << " bytes=" << bytes
                                                                        << " parent_size=" << parent_size
                                                                        << " addr_align=" << addr_align);
                throw;
            }
#endif
        }

        struct ClMxmStatus {
            cl::Buffer storage;
            cl::Buffer flags;
            cl::Buffer chunk_alloc;
            cl::Buffer chunk_worst_case;
            cl::Buffer pointer_alloc;
            cl::Buffer pointer_position;
            cl::Buffer shared_rows_alloc;
            cl::Buffer output_count;

            std::size_t flag_slot() const {
                return 0u;
            }

            std::size_t total_slots() const {
                return output_count_slot() + 1u;
            }

            std::size_t chunk_alloc_slot() const {
                return flag_slot() + 1u;
            }

            std::size_t chunk_worst_case_slot() const {
                return chunk_alloc_slot() + 1u;
            }

            std::size_t pointer_alloc_slot() const {
                return chunk_worst_case_slot() + 1u;
            }

            std::size_t pointer_position_slot() const {
                return pointer_alloc_slot() + 1u;
            }

            std::size_t shared_rows_alloc_slot() const {
                return pointer_position_slot() + 1u;
            }

            std::size_t output_count_slot() const {
                return shared_rows_alloc_slot() + 1u;
            }

            std::vector<uint> snapshot(cl::CommandQueue& queue, ClMxmStaging& staging) const {
                return staging.read<uint>(queue, storage, total_slots());
            }

            void reset_flags(cl::CommandQueue& queue) const {
                const uint pattern = 0u;
                queue.enqueueFillBuffer(flags, pattern, 0u, sizeof(uint));
            }
        };

        static inline ClMxmStatus cl_mxm_alloc_status(CLAlloc& allocator, cl::CommandQueue& queue) {
            ClMxmStatus status_layout;
            status_layout.storage     = cl_mxm_buffer<uint>(allocator, queue, status_layout.total_slots(), 0u);
            status_layout.flags       = cl_mxm_sub_buffer(status_layout.storage, status_layout.flag_slot() * sizeof(uint), sizeof(uint));
            status_layout.chunk_alloc = cl_mxm_sub_buffer(status_layout.storage, status_layout.chunk_alloc_slot() * sizeof(uint), sizeof(uint));
            status_layout.chunk_worst_case =
                    cl_mxm_sub_buffer(status_layout.storage, status_layout.chunk_worst_case_slot() * sizeof(uint), sizeof(uint));
            status_layout.pointer_alloc =
                    cl_mxm_sub_buffer(status_layout.storage, status_layout.pointer_alloc_slot() * sizeof(uint), sizeof(uint));
            status_layout.pointer_position =
                    cl_mxm_sub_buffer(status_layout.storage, status_layout.pointer_position_slot() * sizeof(uint), sizeof(uint));
            status_layout.shared_rows_alloc =
                    cl_mxm_sub_buffer(status_layout.storage, status_layout.shared_rows_alloc_slot() * sizeof(uint), sizeof(uint));
            status_layout.output_count =
                    cl_mxm_sub_buffer(status_layout.storage, status_layout.output_count_slot() * sizeof(uint), sizeof(uint));
            return status_layout;
        }

        static inline cl::Buffer cl_mxm_grow(cl::CommandQueue& queue,
                                             CLAlloc&          allocator,
                                             const cl::Buffer& old,
                                             std::size_t       old_bytes,
                                             std::size_t       new_bytes) {
            auto fresh = allocator.alloc(new_bytes);
            if (old.get() != nullptr && old_bytes != 0u) {
                queue.enqueueCopyBuffer(old, fresh, 0u, 0u, old_bytes);
            }
            if (old.get() != nullptr && old.get() != fresh.get()) {
                allocator.free(old);
            }
            return fresh;
        }

        struct ClMxmRestartState {
            uint pool         = 0u;
            uint pointers     = 0u;
            uint chunk_bytes  = 0u;
            uint pointer_cap  = 0u;
            uint pointer_step = 0u;
        };

        static inline Status cl_mxm_handle_restart(cl::CommandQueue&        queue,
                                                   CLAlloc&                 chunk_allocator,
                                                   CLAlloc&                 pointer_allocator,
                                                   ChunkPool&               pool,
                                                   uint                     flags,
                                                   const std::vector<uint>& status_snapshot,
                                                   const ClMxmStatus&       status_layout,
                                                   ClMxmRestartState&       restart,
                                                   cl::Buffer&              chunks,
                                                   cl::Buffer&              pointers) {
            if ((flags & CL_MXM_POOL_FAIL) != 0u) {
                if (++restart.pool == CL_MXM_RESTART_LIMIT) {
                    return Status::Error;
                }
                const auto chunk_bytes = static_cast<std::size_t>(pool.estimate.chunk_pool_bytes);
                auto       fresh       = chunk_allocator.alloc(chunk_bytes);
                pool.chunk_storage.push_back(fresh);
                chunks                   = fresh;
                const uint chunk_pattern = 0u;
                queue.enqueueFillBuffer(status_layout.chunk_alloc, chunk_pattern, 0u, sizeof(uint));
            }
            if ((flags & CL_MXM_POINTER_FAIL) != 0u) {
                if (++restart.pointers == CL_MXM_RESTART_LIMIT) {
                    return Status::Error;
                }
                uint position      = status_snapshot[status_layout.pointer_position_slot()];
                position           = std::min(position, restart.pointer_cap);
                const auto old_cap = static_cast<std::size_t>(restart.pointer_cap);
                const auto new_cap = old_cap + static_cast<std::size_t>(restart.pointer_step);
                if (new_cap > static_cast<std::size_t>(std::numeric_limits<uint>::max())) {
                    return Status::Error;
                }
                pointers                   = cl_mxm_grow(queue,
                                                         pointer_allocator,
                                                         pointers,
                                                         old_cap * sizeof(std::uint64_t),
                                                         new_cap * sizeof(std::uint64_t));
                restart.pointer_cap        = static_cast<uint>(new_cap);
                restart.pointer_step       = std::min(restart.pointer_step * 2u,
                                                      static_cast<uint>(std::numeric_limits<uint>::max()));
                const uint pointer_pattern = position;
                queue.enqueueFillBuffer(status_layout.pointer_alloc, pointer_pattern, 0u, sizeof(uint));
            }
            return Status::Ok;
        }

        static inline Status cl_mxm_handle_restart(cl::CommandQueue&        queue,
                                                   CLAlloc&                 allocator,
                                                   ChunkPool&               pool,
                                                   uint                     flags,
                                                   const std::vector<uint>& status_snapshot,
                                                   const ClMxmStatus&       status_layout,
                                                   ClMxmRestartState&       restart,
                                                   cl::Buffer&              chunks,
                                                   cl::Buffer&              pointers) {
            return cl_mxm_handle_restart(queue,
                                         allocator,
                                         allocator,
                                         pool,
                                         flags,
                                         status_snapshot,
                                         status_layout,
                                         restart,
                                         chunks,
                                         pointers);
        }

        template<typename T>
        static inline Status cl_mxm_copy_row_counts(cl::CommandQueue& queue,
                                                    const cl::Buffer& source,
                                                    cl::Buffer&       target,
                                                    uint              rows) {
            if (rows == 0u) {
                return Status::Ok;
            }
            queue.enqueueCopyBuffer(source, target, 0u, 0u, static_cast<std::size_t>(rows) * sizeof(uint));
            auto       tail    = cl_mxm_sub_buffer(target, static_cast<std::size_t>(rows) * sizeof(uint), sizeof(uint));
            const uint pattern = 0u;
            queue.enqueueFillBuffer(tail, pattern, 0u, sizeof(uint));
            return Status::Ok;
        }

        template<typename T>
        static inline Status cl_mxm_prepare_empty(cl::CommandQueue& queue,
                                                  CLAlloc&          allocator,
                                                  CLCsr<T>&         result,
                                                  uint              rows) {
            const auto offsets = cl_mxm_buffer<uint>(allocator, queue, static_cast<std::size_t>(rows) + 1u, 0u);
            cl_mxm_resize_csr<T>(rows, 0u, result);
            if (rows != 0u) {
                queue.enqueueCopyBuffer(offsets, result.Ap, 0u, 0u, (static_cast<std::size_t>(rows) + 1u) * sizeof(uint));
            }
            return Status::Ok;
        }

        template<typename T>
        static inline Status multiply_unfiltered(cl::CommandQueue&                  queue,
                                                 ClMxmStaging&                      staging,
                                                 const CLCsr<T>&                    A,
                                                 const CLCsr<T>&                    B,
                                                 CLCsr<T>&                          R,
                                                 uint                               a_rows,
                                                 uint                               a_cols,
                                                 uint                               b_rows,
                                                 uint                               b_cols,
                                                 const ref_ptr<TOpBinary<T, T, T>>& op_multiply,
                                                 const ref_ptr<TOpBinary<T, T, T>>& op_add,
                                                 const std::string&                 additive_identity) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }
            if (a_cols != b_rows || a_rows >= static_cast<uint>(std::numeric_limits<int>::max())) {
                LOG_MSG(Status::InvalidArgument,
                        "cl_mxm_execute: invalid dimensions a_rows=" << a_rows << " a_cols=" << a_cols << " b_rows=" << b_rows);
                return Status::InvalidArgument;
            }

            auto* buffer_pool = accelerator->get_buffer_pool();
            auto* chunk_alloc = accelerator->get_alloc_general();
            if (buffer_pool == nullptr || chunk_alloc == nullptr) {
                return Status::NoAcceleration;
            }
            CLAlloc&                       allocator       = *buffer_pool;
            CLAlloc&                       chunk_allocator = *chunk_alloc;
            CLAlloc*                       tmp_alloc       = buffer_pool;
            const CLBufferPool::ScopeGuard temp_guard(buffer_pool);

            const uint nnz_a = A.values;
            const uint nnz_b = B.values;
            if (a_rows == 0u || nnz_a == 0u || nnz_b == 0u || b_cols == 0u) {
                return cl_mxm_prepare_empty<T>(queue, allocator, R, a_rows);
            }

            auto configs = cl_mxm_configs<T>(b_cols, op_multiply, op_add, additive_identity);

            ChunkPoolInput pool_input;
            pool_input.a_rows                  = a_rows;
            pool_input.a_cols                  = a_cols;
            pool_input.b_rows                  = b_rows;
            pool_input.b_cols                  = b_cols;
            pool_input.a_nnz                   = nnz_a;
            pool_input.b_nnz                   = nnz_b;
            pool_input.value_bytes             = sizeof(T);
            pool_input.index_bytes             = sizeof(uint);
            pool_input.device_global_mem_bytes = accelerator->get_device().getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();

            ChunkPoolEstimate estimate;
            Status            status = estimate_chunk_pool(pool_input, configs.pool_traits, estimate);
            if (status != Status::Ok) {
                return status;
            }
            const auto max_alloc_bytes =
                    static_cast<std::size_t>(accelerator->get_device().getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>());
            if (max_alloc_bytes != 0u && estimate.chunk_pool_bytes > max_alloc_bytes) {
                estimate.chunk_pool_bytes =
                        (max_alloc_bytes / configs.pool_traits.index_alignment) * configs.pool_traits.index_alignment;
            }

            ChunkPool            pool;
            const ChunkPoolGuard pool_guard(pool, chunk_allocator, allocator);
            status = allocate_chunk_pool(estimate, chunk_allocator, allocator, pool);
            if (status != Status::Ok) {
                return status;
            }

            const uint block_count = compute_spgemm_part_block_count(configs.compute, nnz_a);
            if (block_count == 0u) {
                return cl_mxm_prepare_empty<T>(queue, allocator, R, a_rows);
            }

            WorkSplitInput split_input;
            split_input.offsets_a = A.Ap;
            split_input.indices_a = A.Aj;
            split_input.values_a  = A.Ax;
            split_input.offsets_b = B.Ap;
            split_input.indices_b = B.Aj;
            split_input.values_b  = B.Ax;
            split_input.a_rows    = a_rows;
            split_input.a_cols    = a_cols;
            split_input.b_rows    = b_rows;
            split_input.b_cols    = b_cols;
            split_input.nnz_a     = nnz_a;

            const auto max_block_slots = static_cast<std::size_t>(std::max(block_count, a_rows)) + 2u;

            WorkSplitState split;
            split.output_row_list_head   = cl_mxm_uninit_buffer<std::uint64_t>(allocator, a_rows);
            split.output_row_chunk_count = cl_mxm_uninit_buffer<uint>(allocator, a_rows);
            split.output_row_offsets     = cl_mxm_uninit_buffer<uint>(allocator, static_cast<std::size_t>(a_rows) + 1u);
            split.completion_status      = cl_mxm_uninit_buffer<uint>(allocator, max_block_slots);
            split.chunk_alloc_flags      = cl_mxm_uninit_buffer<uint>(allocator, configs.work_split.chunk_alloc_budget());
            split.shared_rows_handled    = cl_mxm_uninit_buffer<uint>(allocator, configs.work_split.chunk_element_budget(0u));
            split.restart_completion     = cl::Buffer();
            split.chunk_counter          = cl_mxm_uninit_buffer<uint>(allocator, max_block_slots);
            split.chunk_element_info     = cl::Buffer();

            status = determine_block_starts(queue, split_input, configs.work_split, split, &allocator);
            if (status != Status::Ok) {
                return status;
            }

            auto status_layout       = cl_mxm_alloc_status(allocator, queue);
            auto output_row_count    = cl_mxm_buffer<uint>(allocator, queue, a_rows, 0u);
            auto shared_rows_tracker = cl_mxm_uninit_buffer<uint>(allocator, a_rows);

            ComputeSpgemmPartBuffers compute_buffers;
            compute_buffers.values_a               = A.Ax;
            compute_buffers.indices_a              = A.Aj;
            compute_buffers.offsets_a              = A.Ap;
            compute_buffers.values_b               = B.Ax;
            compute_buffers.indices_b              = B.Aj;
            compute_buffers.offsets_b              = B.Ap;
            compute_buffers.starting_ids           = split.block_starts;
            compute_buffers.chunks                 = pool.chunk_storage.empty() ? cl::Buffer() : pool.chunk_storage.front();
            compute_buffers.chunk_alloc            = status_layout.chunk_alloc;
            compute_buffers.chunk_worst_case       = status_layout.chunk_worst_case;
            compute_buffers.chunks_pointers        = pool.chunk_pointers;
            compute_buffers.chunk_pointer_alloc    = status_layout.pointer_alloc;
            compute_buffers.output_row_count       = output_row_count;
            compute_buffers.output_row_list_heads  = split.output_row_list_head;
            compute_buffers.output_row_chunk_count = split.output_row_chunk_count;
            compute_buffers.shared_rows_tracker    = shared_rows_tracker;
            compute_buffers.shared_rows_alloc      = status_layout.shared_rows_alloc;
            compute_buffers.run_flags              = status_layout.flags;
            compute_buffers.completion_status      = split.completion_status;
            compute_buffers.chunk_counter          = split.chunk_counter;
            compute_buffers.chunk_pointer_position = status_layout.pointer_position;
            compute_buffers.direct_indices_base    = B.Aj;
            compute_buffers.direct_values_base     = B.Ax;
            compute_buffers.nnz_count              = nnz_a;
            compute_buffers.nnz_b_count            = nnz_b;
            compute_buffers.rows                   = a_rows;
            compute_buffers.cols                   = b_cols;
            compute_buffers.row_slots              = a_rows;
            compute_buffers.shared_row_capacity    = a_rows;
            constexpr auto max_uint32              = static_cast<std::size_t>(std::numeric_limits<uint>::max());
            constexpr auto max_index               = static_cast<std::size_t>(0x7fffffffu);
            if (estimate.chunk_pool_bytes > max_uint32 || estimate.chunk_pointer_count > max_index) {
                LOG_MSG(Status::NotImplemented,
                        "cl_mxm fallback to CPU: estimate exceeds 32-bit limits (chunk_pool_bytes="
                            << estimate.chunk_pool_bytes << ", chunk_pointer_count=" << estimate.chunk_pointer_count << ")");
                return Status::NotImplemented;
            }

            compute_buffers.chunk_size             = static_cast<uint>(estimate.chunk_pool_bytes);
            compute_buffers.chunk_pointer_capacity = static_cast<uint>(estimate.chunk_pointer_count);
            compute_buffers.direct_indices_count   = nnz_b;
            compute_buffers.direct_values_count    = nnz_b;
            compute_buffers.cut_off                = 0u;

            ClMxmRestartState restart;
            restart.chunk_bytes  = compute_buffers.chunk_size;
            restart.pointer_cap  = compute_buffers.chunk_pointer_capacity;
            restart.pointer_step = std::max(1u, restart.pointer_cap);

            auto sync_restart_sizes = [&]() {
                compute_buffers.chunk_size             = restart.chunk_bytes;
                compute_buffers.chunk_pointer_capacity = restart.pointer_cap;
            };

            std::vector<uint> compute_snapshot;
            for (;;) {
                status = compute_spgemm_part(queue, configs.compute, compute_buffers);
                if (status != Status::Ok) {
                    return status;
                }
                compute_snapshot    = status_layout.snapshot(queue, staging);
                const uint combined = compute_snapshot[status_layout.flag_slot()];
                if (combined == 0u) {
                    break;
                }
                status = cl_mxm_handle_restart(queue,
                                               chunk_allocator,
                                               allocator,
                                               pool,
                                               combined,
                                               compute_snapshot,
                                               status_layout,
                                               restart,
                                               compute_buffers.chunks,
                                               compute_buffers.chunks_pointers);
                if (status != Status::Ok) {
                    return status;
                }
                compute_buffers.segment = restart.pool;
                sync_restart_sizes();
                status_layout.reset_flags(queue);
            }

            status = cl_mxm_copy_row_counts<T>(queue, output_row_count, split.output_row_offsets, a_rows);
            if (status != Status::Ok) {
                return status;
            }

            const uint num_shared_rows   = compute_snapshot[status_layout.shared_rows_alloc_slot()];
            auto       range_out         = cl_mxm_uninit_buffer<uint>(allocator, (static_cast<std::size_t>(num_shared_rows) + 1u) * 2u);
            auto       per_block_offsets = cl_mxm_uninit_buffer<uint>(allocator, static_cast<std::size_t>(num_shared_rows) * 4u + 2u);
            auto       num_merge_blocks  = buffer_pool->acquire(4u * sizeof(uint), CL_MEM_READ_WRITE);
            const uint zero_pattern      = 0u;
            queue.enqueueFillBuffer(num_merge_blocks, zero_pattern, 0u, 4u * sizeof(uint));
            auto             assign_dummy = cl_mxm_uninit_buffer<uint>(allocator, 1u);
            MergeCaseOffsets merge_offsets;
            status = assign_combine_blocks(queue,
                                           num_shared_rows,
                                           range_out,
                                           temp_mem_size_bytes(num_shared_rows),
                                           shared_rows_tracker,
                                           split.output_row_offsets,
                                           split.output_row_chunk_count,
                                           per_block_offsets,
                                           num_merge_blocks,
                                           tmp_alloc,
                                           configs.assign,
                                           merge_offsets,
                                           &assign_dummy);
            if (status != Status::Ok) {
                return status;
            }

            const uint restart_rows = merge_offsets.shared_rows_simple + merge_offsets.shared_rows_max_chunks +
                                      merge_offsets.shared_rows_generalized;

            if (restart_rows != 0u) {
                const uint max_blocks      = std::max(block_count, a_rows) + 2u;
                auto       dummy_offsets   = cl_mxm_uninit_buffer<uint>(allocator, max_blocks);
                auto       handled         = cl_mxm_buffer<uint>(allocator, queue, restart_rows, 0u);
                auto       restart_state   = cl_mxm_buffer<uint>(allocator, queue, restart_rows, 0u);
                auto       chunk_pre_alloc = cl_mxm_uninit_buffer<uint>(allocator, 1u);

                const std::size_t max_restart_slots = static_cast<std::size_t>(merge_offsets.shared_rows_max_chunks) *
                                                      configs.max_chunks.max_chunks;
                const std::size_t sample_slots = static_cast<std::size_t>(merge_offsets.shared_rows_generalized) *
                                                 configs.generalized.threads;
                const std::size_t path_slots = static_cast<std::size_t>(merge_offsets.shared_rows_generalized) *
                                               (configs.generalized.max_chunks + 4u);

                auto restart_indices      = cl_mxm_uninit_buffer<std::uint64_t>(allocator, max_restart_slots);
                auto restart_indices_kind = cl_mxm_uninit_buffer<uint>(allocator, max_restart_slots);
                auto restart_values       = cl_mxm_uninit_buffer<std::uint64_t>(allocator, max_restart_slots);
                auto restart_values_kind  = cl_mxm_uninit_buffer<uint>(allocator, max_restart_slots);
                auto restart_multiplier   = cl_mxm_uninit_buffer<T>(allocator, max_restart_slots);
                auto restart_counts       = cl_mxm_uninit_buffer<uint>(allocator, max_restart_slots);
                auto restart_num_chunks   = cl_mxm_uninit_buffer<uint>(allocator, merge_offsets.shared_rows_max_chunks);
                auto restart_samples      = cl_mxm_uninit_buffer<uint>(allocator, sample_slots);
                auto restart_paths        = cl_mxm_buffer<uint>(allocator, queue, path_slots, 0u);

                auto simple_block_offsets    = cl_mxm_sub_buffer(per_block_offsets,
                                                                 static_cast<std::size_t>(num_shared_rows) * 3u * sizeof(uint),
                                                                 (static_cast<std::size_t>(merge_offsets.shared_rows_simple) + 1u) * sizeof(uint));
                auto simple_shared_rows      = cl_mxm_sub_buffer(per_block_offsets,
                                                                 0u,
                                                                 static_cast<std::size_t>(merge_offsets.shared_rows_simple_rows) * sizeof(uint));
                auto max_shared_rows         = cl_mxm_sub_buffer(per_block_offsets,
                                                                 static_cast<std::size_t>(num_shared_rows) * sizeof(uint),
                                                                 static_cast<std::size_t>(merge_offsets.shared_rows_max_chunks) * sizeof(uint));
                auto generalized_shared_rows = cl_mxm_sub_buffer(per_block_offsets,
                                                                 static_cast<std::size_t>(num_shared_rows) * 2u * sizeof(uint),
                                                                 static_cast<std::size_t>(merge_offsets.shared_rows_generalized) * sizeof(uint));

                status_layout.reset_flags(queue);
                ClMxmMergeQueues merge_queues(queue);

                for (;;) {
                    merge_queues.wait_for_source(queue);
                    if (merge_offsets.shared_rows_simple != 0u) {
                        MergeSimpleBuffers buffers;
                        buffers.block_offsets         = simple_block_offsets;
                        buffers.shared_rows           = simple_shared_rows;
                        buffers.output_row_list_heads = split.output_row_list_head;
                        buffers.output_row_count      = output_row_count;
                        buffers.chunks                = compute_buffers.chunks;
                        if (pool.chunk_storage.size() > 1u) {
                            buffers.chunk_segments = pool.chunk_storage;
                        }
                        buffers.chunk_alloc            = compute_buffers.chunk_alloc;
                        buffers.chunks_pointers        = compute_buffers.chunks_pointers;
                        buffers.chunk_pointer_alloc    = compute_buffers.chunk_pointer_alloc;
                        buffers.run_flag               = status_layout.flags;
                        buffers.shared_rows_handled    = handled;
                        buffers.chunk_pointer_pos      = compute_buffers.chunk_pointer_position;
                        buffers.block_count            = merge_offsets.shared_rows_simple;
                        buffers.shared_row_count       = merge_offsets.shared_rows_simple_rows;
                        buffers.row_slots              = a_rows;
                        buffers.chunk_size             = restart.chunk_bytes;
                        buffers.chunk_pointer_capacity = restart.pointer_cap;
                        buffers.restart_offset         = 0u;
                        buffers.segment                = restart.pool;
                        status                         = merge_simple(merge_queues.simple(), configs.simple, buffers);
                        if (status != Status::Ok) {
                            return status;
                        }
                    }
                    if (merge_offsets.shared_rows_max_chunks != 0u) {
                        MergeMaxChunksBuffers buffers;
                        buffers.block_offsets         = dummy_offsets;
                        buffers.shared_rows           = max_shared_rows;
                        buffers.output_row_list_heads = split.output_row_list_head;
                        buffers.output_row_count      = output_row_count;
                        buffers.chunks                = compute_buffers.chunks;
                        if (pool.chunk_storage.size() > 1u) {
                            buffers.chunk_segments = pool.chunk_storage;
                        }
                        buffers.chunk_alloc                 = compute_buffers.chunk_alloc;
                        buffers.chunks_pointers             = compute_buffers.chunks_pointers;
                        buffers.chunk_pointer_alloc         = compute_buffers.chunk_pointer_alloc;
                        buffers.run_flag                    = status_layout.flags;
                        buffers.restart_completion          = restart_state;
                        buffers.shared_rows_handled         = handled;
                        buffers.direct_indices_base         = B.Aj;
                        buffers.direct_values_base          = B.Ax;
                        buffers.restart_chunk_indices       = restart_indices;
                        buffers.restart_chunk_indices_kind  = restart_indices_kind;
                        buffers.restart_chunk_values        = restart_values;
                        buffers.restart_chunk_values_kind   = restart_values_kind;
                        buffers.restart_multiplier          = restart_multiplier;
                        buffers.restart_chunk_element_count = restart_counts;
                        buffers.restart_num_chunks          = restart_num_chunks;
                        buffers.chunk_pointer_pos           = compute_buffers.chunk_pointer_position;
                        buffers.block_count                 = merge_offsets.shared_rows_max_chunks;
                        buffers.row_slots                   = a_rows;
                        buffers.chunk_size                  = restart.chunk_bytes;
                        buffers.chunk_pointer_capacity      = restart.pointer_cap;
                        buffers.restart_offset              = merge_offsets.shared_rows_simple;
                        buffers.direct_indices_count        = nnz_b;
                        buffers.direct_values_count         = nnz_b;
                        buffers.segment                     = restart.pool;
                        status                              = merge_max_chunks(merge_queues.max_chunks(), configs.max_chunks, buffers);
                        if (status != Status::Ok) {
                            return status;
                        }
                    }
                    if (merge_offsets.shared_rows_generalized != 0u) {
                        MergeGeneralizedBuffers buffers;
                        buffers.block_offsets         = dummy_offsets;
                        buffers.shared_rows           = generalized_shared_rows;
                        buffers.output_row_list_heads = split.output_row_list_head;
                        buffers.output_row_count      = output_row_count;
                        buffers.chunks                = compute_buffers.chunks;
                        if (pool.chunk_storage.size() > 1u) {
                            buffers.chunk_segments = pool.chunk_storage;
                        }
                        buffers.chunk_alloc                              = compute_buffers.chunk_alloc;
                        buffers.chunk_pre_alloc                          = chunk_pre_alloc;
                        buffers.direct_indices_base                      = B.Aj;
                        buffers.direct_values_base                       = B.Ax;
                        buffers.chunks_pointers                          = compute_buffers.chunks_pointers;
                        buffers.chunk_pointer_alloc                      = compute_buffers.chunk_pointer_alloc;
                        buffers.run_flag                                 = status_layout.flags;
                        buffers.restart_completion                       = restart_state;
                        buffers.shared_rows_handled                      = handled;
                        buffers.restart_sample_offsets                   = restart_samples;
                        buffers.restart_chunk_elements_consumed_and_path = restart_paths;
                        buffers.chunk_pointer_pos                        = compute_buffers.chunk_pointer_position;
                        buffers.block_count                              = merge_offsets.shared_rows_generalized;
                        buffers.row_slots                                = a_rows;
                        buffers.chunk_size                               = restart.chunk_bytes;
                        buffers.chunk_pointer_capacity                   = restart.pointer_cap;
                        buffers.restart_offset                           = merge_offsets.shared_rows_simple +
                                                 merge_offsets.shared_rows_max_chunks;
                        buffers.direct_indices_count         = nnz_b;
                        buffers.direct_values_count          = nnz_b;
                        buffers.restart_sample_offsets_count = static_cast<uint>(sample_slots);
                        buffers.restart_path_count           = static_cast<uint>(path_slots);
                        buffers.segment                      = restart.pool;
                        status                               = merge_generalized(merge_queues.generalized(), configs.generalized, buffers);
                        if (status != Status::Ok) {
                            return status;
                        }
                    }

                    merge_queues.mark_done();
                    merge_queues.make_source_wait(queue);
                    const auto merge_snapshot = status_layout.snapshot(queue, staging);
                    const uint merge_flags    = merge_snapshot[status_layout.flag_slot()];
                    if ((merge_flags & CL_MXM_CHUNK_FAIL) != 0u) {
                        LOG_MSG(Status::NotImplemented,
                                "cl_mxm fallback to CPU: CL_MXM_CHUNK_FAIL in merge stage (merge_flags="
                                    << merge_flags << ")");
                        return Status::NotImplemented;
                    }
                    if (merge_flags == 0u) {
                        break;
                    }
                    status = cl_mxm_handle_restart(queue,
                                                   chunk_allocator,
                                                   allocator,
                                                   pool,
                                                   merge_flags,
                                                   merge_snapshot,
                                                   status_layout,
                                                   restart,
                                                   compute_buffers.chunks,
                                                   compute_buffers.chunks_pointers);
                    if (status != Status::Ok) {
                        return status;
                    }
                    sync_restart_sizes();
                    status_layout.reset_flags(queue);
                }

                status = cl_mxm_copy_row_counts<T>(queue, output_row_count, split.output_row_offsets, a_rows);
                if (status != Status::Ok) {
                    return status;
                }
            }

            status = compute_row_offsets(queue, split.output_row_offsets, a_rows, tmp_alloc);
            if (status != Status::Ok) {
                return status;
            }
            queue.enqueueCopyBuffer(split.output_row_offsets,
                                    status_layout.output_count,
                                    static_cast<std::size_t>(a_rows) * sizeof(uint),
                                    0u,
                                    sizeof(uint));
            const uint output_count = staging.read<uint>(queue, status_layout.output_count, 1u)[0u];

            cl_mxm_resize_csr<T>(a_rows, output_count, R);
            if (a_rows != 0u) {
                queue.enqueueCopyBuffer(split.output_row_offsets,
                                        R.Ap,
                                        0u,
                                        0u,
                                        (static_cast<std::size_t>(a_rows) + 1u) * sizeof(uint));
            }
            if (output_count != 0u) {
                ChunksToCsrBuffers buffers;
                buffers.chunks_pointers        = compute_buffers.chunks_pointers;
                buffers.chunk_pointer_alloc    = compute_buffers.chunk_pointer_alloc;
                buffers.direct_indices_base    = B.Aj;
                buffers.direct_values_base     = B.Ax;
                buffers.value_out              = R.Ax;
                buffers.index_out              = R.Aj;
                buffers.result_offsets         = split.output_row_offsets;
                buffers.chunk_size             = restart.chunk_bytes;
                buffers.chunk_pointer_capacity = restart.pointer_cap;
                buffers.row_slots              = a_rows;
                buffers.output_count           = output_count;
                buffers.direct_indices_count   = nnz_b;
                buffers.direct_values_count    = nnz_b;
                buffers.chunk_segments         = pool.chunk_storage;
                status                         = chunks_to_csr(queue, configs.to_csr, buffers, current_chunks_to_csr_limits());
                if (status != Status::Ok) {
                    return status;
                }
            }

            return Status::Ok;
        }

        template<typename T>
        static inline Status multiply(cl::CommandQueue&                  queue,
                                      const CLCsr<T>&                    A,
                                      const CLCsr<T>&                    B,
                                      CLCsr<T>&                          R,
                                      uint                               a_rows,
                                      uint                               a_cols,
                                      uint                               b_rows,
                                      uint                               b_cols,
                                      const ref_ptr<TOpBinary<T, T, T>>& op_multiply,
                                      const ref_ptr<TOpBinary<T, T, T>>& op_add,
                                      const std::string&                 additive_identity) {
            auto* accelerator = get_acc_cl();
            if (accelerator == nullptr) {
                return Status::NoAcceleration;
            }

            auto staging = ClMxmStaging(accelerator->get_context(), accelerator->get_buffer_pool());
            return multiply_unfiltered(queue,
                                       staging,
                                       A,
                                       B,
                                       R,
                                       a_rows,
                                       a_cols,
                                       b_rows,
                                       b_cols,
                                       op_multiply,
                                       op_add,
                                       additive_identity);
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_PIPELINE_HPP
