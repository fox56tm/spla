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

#ifndef SPLA_CL_BUFFER_POOL_HPP
#define SPLA_CL_BUFFER_POOL_HPP

#include <opencl/cl_alloc.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace spla {

    /**
     * @addtogroup internal
     * @{
     */

    /**
     * @class CLBufferPool
     * @brief Reusable OpenCL top-level scratch buffer pool with best-fit matching
     *
     * Pools top-level `cl::Buffer` allocations by `cl_mem_flags` and capacity.
     * `acquire(bytes, flags)` returns a best-fit free buffer (`capacity >= bytes`) or
     * allocates a new top-level buffer on miss. Buffers are marked free via `release()`
     * or `release_all()` (typically via `ScopeGuard`) and `cl_mem` handles are released
     * only on pool destruction, `clear()`, or OOM/limit eviction.
     */
    class CLBufferPool final : public CLAlloc {
    public:
        /**
         * @class ScopeGuard
         * @brief RAII guard that marks all active pool buffers free on scope exit
         */
        class ScopeGuard {
        public:
            explicit ScopeGuard(CLBufferPool* pool) : m_pool(pool) {}
            ~ScopeGuard() {
                if (m_pool != nullptr) {
                    m_pool->release_all();
                }
            }

            ScopeGuard(const ScopeGuard&)            = delete;
            ScopeGuard& operator=(const ScopeGuard&) = delete;
            ScopeGuard(ScopeGuard&&)                 = delete;
            ScopeGuard& operator=(ScopeGuard&&)      = delete;

        private:
            CLBufferPool* m_pool = nullptr;
        };

        explicit CLBufferPool(cl::Context context, std::size_t max_bytes = 0);
        ~CLBufferPool() override;

        CLBufferPool(const CLBufferPool&)            = delete;
        CLBufferPool& operator=(const CLBufferPool&) = delete;
        CLBufferPool(CLBufferPool&&)                 = delete;
        CLBufferPool& operator=(CLBufferPool&&)      = delete;

        cl::Buffer acquire(std::size_t  bytes,
                           cl_mem_flags flags = CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS);
        void       release(const cl::Buffer& buffer);
        void       release_all();
        void       clear();

        cl::Buffer alloc(std::size_t size) override;
        void       free(cl::Buffer buffer) override;
        void       free_all() override;

        void        set_max_bytes(std::size_t max_bytes);
        std::size_t max_bytes() const;
        std::size_t total_bytes() const;
        std::size_t entry_count() const;
        std::size_t active_count() const;
        std::size_t free_count() const;

    private:
        struct Entry {
            cl::Buffer    buffer;
            std::size_t   capacity       = 0;
            cl_mem_flags  flags          = 0;
            bool          in_use         = false;
            std::uint64_t last_used_tick = 0;
        };

        void       evict_for_limit(std::size_t incoming_bytes);
        bool       evict_all_free();
        cl::Buffer create_buffer(std::size_t bytes, cl_mem_flags flags);

        cl::Context        m_context;
        std::size_t        m_max_bytes   = 0;
        std::size_t        m_total_bytes = 0;
        std::uint64_t      m_tick        = 0;
        std::vector<Entry> m_entries;
        mutable std::mutex m_mutex;
    };

    /**
     * @}
     */

}// namespace spla

#endif//SPLA_CL_BUFFER_POOL_HPP
