#ifndef SPLA_CL_MXM_CHUNK_POOL_HPP
#define SPLA_CL_MXM_CHUNK_POOL_HPP

#include <opencl/cl_alloc.hpp>
#include <opencl/cl_mxm_chunk_estimate.hpp>

#include <vector>

namespace spla {
    namespace cl_mxm {

        struct ChunkPool {
            std::vector<cl::Buffer> chunk_storage;
            cl::Buffer              chunk_pointers;
            ChunkPoolEstimate       estimate;
        };

        static inline void free_chunk_pool(ChunkPool& pool, CLAlloc& allocator) {
            for (auto& buffer : pool.chunk_storage) {
                if (buffer.get() != nullptr) {
                    allocator.free(buffer);
                    buffer = cl::Buffer();
                }
            }
            pool.chunk_storage.clear();
            if (pool.chunk_pointers.get() != nullptr) {
                allocator.free(pool.chunk_pointers);
                pool.chunk_pointers = cl::Buffer();
            }
        }

        static inline Status allocate_chunk_pool(const ChunkPoolEstimate& estimate,
                                                 CLAlloc&                 allocator,
                                                 ChunkPool&               pool) {
            free_chunk_pool(pool, allocator);
            pool.estimate = estimate;

            if (estimate.is_zero || (estimate.chunk_pool_bytes == 0 && estimate.chunk_pointer_bytes == 0)) {
                return Status::Ok;
            }

#ifdef CL_HPP_ENABLE_EXCEPTIONS
            try {
#endif
                if (estimate.chunk_pool_bytes != 0) {
                    pool.chunk_storage.push_back(allocator.alloc(estimate.chunk_pool_bytes));
                }
                if (estimate.chunk_pointer_bytes != 0) {
                    pool.chunk_pointers = allocator.alloc(estimate.chunk_pointer_bytes);
                }
#ifdef CL_HPP_ENABLE_EXCEPTIONS
            } catch (const cl::Error&) {
                free_chunk_pool(pool, allocator);
                return Status::Error;
            }
#endif

            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_CHUNK_POOL_HPP
