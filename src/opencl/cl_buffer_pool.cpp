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

#include "cl_buffer_pool.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace spla {

    CLBufferPool::CLBufferPool(cl::Context context, std::size_t max_bytes)
        : m_context(std::move(context)), m_max_bytes(max_bytes) {
    }

    CLBufferPool::~CLBufferPool() {
        clear();
    }

    cl::Buffer CLBufferPool::acquire(std::size_t bytes, cl_mem_flags flags) {
        if (bytes == 0) {
            return cl::Buffer();
        }

        std::lock_guard<std::mutex> lock(m_mutex);

        std::size_t best_idx      = m_entries.size();
        std::size_t best_capacity = std::numeric_limits<std::size_t>::max();
        for (std::size_t i = 0; i < m_entries.size(); ++i) {
            const auto& entry = m_entries[i];
            if (!entry.in_use && entry.flags == flags && entry.capacity >= bytes && entry.capacity < best_capacity) {
                best_idx      = i;
                best_capacity = entry.capacity;
                if (best_capacity == bytes) {
                    break;
                }
            }
        }

        if (best_idx < m_entries.size()) {
            auto& entry          = m_entries[best_idx];
            entry.in_use         = true;
            entry.last_used_tick = ++m_tick;
            return entry.buffer;
        }

        evict_for_limit(bytes);

        cl::Buffer buffer = create_buffer(bytes, flags);
        if (buffer.get() == nullptr) {
            return cl::Buffer();
        }

        std::size_t actual_capacity = bytes;
        const auto  reported_size   = buffer.getInfo<CL_MEM_SIZE>();
        if (reported_size > actual_capacity) {
            actual_capacity = reported_size;
        }

        m_entries.push_back(Entry{buffer, actual_capacity, flags, true, ++m_tick});
        m_total_bytes += actual_capacity;
        return buffer;
    }

    void CLBufferPool::release(const cl::Buffer& buffer) {
        if (buffer.get() == nullptr) {
            return;
        }

        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto& entry : m_entries) {
            if (entry.buffer.get() == buffer.get()) {
                if (entry.in_use) {
                    entry.in_use         = false;
                    entry.last_used_tick = ++m_tick;
                }
                return;
            }
        }
    }

    void CLBufferPool::release_all() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto& entry : m_entries) {
            if (entry.in_use) {
                entry.in_use         = false;
                entry.last_used_tick = ++m_tick;
            }
        }
    }

    void CLBufferPool::clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_entries.clear();
        m_total_bytes = 0;
        m_tick        = 0;
    }

    cl::Buffer CLBufferPool::alloc(std::size_t size) {
        return acquire(size);
    }

    void CLBufferPool::free(cl::Buffer buffer) {
        release(buffer);
    }

    void CLBufferPool::free_all() {
        release_all();
    }

    void CLBufferPool::set_max_bytes(std::size_t max_bytes) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_max_bytes = max_bytes;
        evict_for_limit(0);
    }

    std::size_t CLBufferPool::max_bytes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_max_bytes;
    }

    std::size_t CLBufferPool::total_bytes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_total_bytes;
    }

    std::size_t CLBufferPool::entry_count() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_entries.size();
    }

    std::size_t CLBufferPool::active_count() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return static_cast<std::size_t>(std::count_if(m_entries.begin(), m_entries.end(), [](const Entry& entry) {
            return entry.in_use;
        }));
    }

    std::size_t CLBufferPool::free_count() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return static_cast<std::size_t>(std::count_if(m_entries.begin(), m_entries.end(), [](const Entry& entry) {
            return !entry.in_use;
        }));
    }

    void CLBufferPool::evict_for_limit(std::size_t incoming_bytes) {
        if (m_max_bytes == 0) {
            return;
        }
        while (m_total_bytes + incoming_bytes > m_max_bytes) {
            std::size_t   oldest_idx  = m_entries.size();
            std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t i = 0; i < m_entries.size(); ++i) {
                const auto& entry = m_entries[i];
                if (!entry.in_use && entry.last_used_tick < oldest_tick) {
                    oldest_idx  = i;
                    oldest_tick = entry.last_used_tick;
                }
            }
            if (oldest_idx == m_entries.size()) {
                break;
            }
            m_total_bytes -= m_entries[oldest_idx].capacity;
            m_entries.erase(m_entries.begin() + static_cast<std::ptrdiff_t>(oldest_idx));
        }
    }

    bool CLBufferPool::evict_all_free() {
        bool evicted = false;
        for (std::size_t i = m_entries.size(); i > 0; --i) {
            const std::size_t idx = i - 1;
            if (!m_entries[idx].in_use) {
                m_total_bytes -= m_entries[idx].capacity;
                m_entries.erase(m_entries.begin() + static_cast<std::ptrdiff_t>(idx));
                evicted = true;
            }
        }
        return evicted;
    }

    cl::Buffer CLBufferPool::create_buffer(std::size_t bytes, cl_mem_flags flags) {
        for (int attempt = 0; attempt < 2; ++attempt) {
#ifdef CL_HPP_ENABLE_EXCEPTIONS
            try {
                cl_int     err = CL_SUCCESS;
                cl::Buffer buffer(m_context, flags, bytes, nullptr, &err);
                if (err == CL_SUCCESS && buffer.get() != nullptr) {
                    return buffer;
                }
                if (attempt == 0 && evict_all_free()) {
                    continue;
                }
                return cl::Buffer();
            } catch (const cl::Error&) {
                if (attempt == 0 && evict_all_free()) {
                    continue;
                }
                throw;
            }
#else
            cl_int     err = CL_SUCCESS;
            cl::Buffer buffer(m_context, flags, bytes, nullptr, &err);
            if (err == CL_SUCCESS && buffer.get() != nullptr) {
                return buffer;
            }
            if (attempt == 0 && evict_all_free()) {
                continue;
            }
            return cl::Buffer();
#endif
        }
        return cl::Buffer();
    }

}// namespace spla
