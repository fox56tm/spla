#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_buffer_pool.hpp>

#include <cstddef>

static bool ensure_opencl() {
    auto* lib = spla::Library::get();
    if (lib->get_accelerator() != nullptr) {
        return true;
    }
    return lib->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           lib->get_accelerator() != nullptr;
}

TEST(cl_buffer_pool, best_fit_and_raii_reuse) {
    ASSERT_TRUE(ensure_opencl());
    auto* acc = spla::get_acc_cl();
    ASSERT_NE(acc, nullptr);

    spla::CLBufferPool pool(acc->get_context());

    cl_mem raw_small = nullptr;
    cl_mem raw_large = nullptr;
    {
        spla::CLBufferPool::ScopeGuard guard(&pool);
        auto                           small = pool.acquire(256u);
        auto                           large = pool.acquire(4096u);
        ASSERT_NE(small.get(), nullptr);
        ASSERT_NE(large.get(), nullptr);
        raw_small = small.get();
        raw_large = large.get();
        EXPECT_EQ(pool.entry_count(), 2u);
        EXPECT_EQ(pool.active_count(), 2u);
        EXPECT_EQ(pool.free_count(), 0u);
    }

    EXPECT_EQ(pool.entry_count(), 2u);
    EXPECT_EQ(pool.active_count(), 0u);
    EXPECT_EQ(pool.free_count(), 2u);

    auto fit_small = pool.acquire(128u);
    EXPECT_EQ(fit_small.get(), raw_small);
    auto fit_large = pool.acquire(1024u);
    EXPECT_EQ(fit_large.get(), raw_large);
    EXPECT_EQ(pool.entry_count(), 2u);
    EXPECT_EQ(pool.active_count(), 2u);

    pool.release_all();
    EXPECT_EQ(pool.active_count(), 0u);
    EXPECT_EQ(pool.free_count(), 2u);

    pool.clear();
    EXPECT_EQ(pool.entry_count(), 0u);
    EXPECT_EQ(pool.total_bytes(), 0u);
}

TEST(cl_buffer_pool, separates_flags_and_supports_sub_buffers) {
    ASSERT_TRUE(ensure_opencl());
    auto* acc = spla::get_acc_cl();
    ASSERT_NE(acc, nullptr);

    spla::CLBufferPool pool(acc->get_context());

    const cl_mem_flags dev_flags  = CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS;
    const cl_mem_flags host_flags = CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR;

    auto dev_buf  = pool.acquire(1024u, dev_flags);
    auto host_buf = pool.acquire(1024u, host_flags);
    ASSERT_NE(dev_buf.get(), nullptr);
    ASSERT_NE(host_buf.get(), nullptr);
    EXPECT_NE(dev_buf.get(), host_buf.get());

    cl_buffer_region region{0u, 256u};
    auto             sub = dev_buf.createSubBuffer(CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region);
    EXPECT_NE(sub.get(), nullptr);
    EXPECT_EQ(sub.getInfo<CL_MEM_SIZE>(), 256u);

    pool.release(dev_buf);
    auto reused_host = pool.acquire(512u, host_flags);
    EXPECT_NE(reused_host.get(), dev_buf.get());
}

TEST(cl_buffer_pool, evicts_free_entries_on_limit_and_accelerator_owns_pool) {
    ASSERT_TRUE(ensure_opencl());
    auto* acc = spla::get_acc_cl();
    ASSERT_NE(acc, nullptr);
    ASSERT_NE(acc->get_buffer_pool(), nullptr);

    spla::CLBufferPool pool(acc->get_context(), 2048u);
    auto               first  = pool.acquire(1024u);
    auto               second = pool.acquire(1024u);
    ASSERT_NE(first.get(), nullptr);
    ASSERT_NE(second.get(), nullptr);
    EXPECT_EQ(pool.total_bytes(), 2048u);

    pool.release(first);
    auto third = pool.acquire(1536u);
    ASSERT_NE(third.get(), nullptr);
    EXPECT_EQ(pool.entry_count(), 2u);
    EXPECT_LE(pool.total_bytes(), 1024u + 1536u);
    EXPECT_EQ(pool.free_count(), 0u);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
