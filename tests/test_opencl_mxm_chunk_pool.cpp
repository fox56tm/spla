#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_mxm_chunk_pool.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

using namespace spla::cl_mxm;

static constexpr std::size_t GIB = 1024ull * 1024ull * 1024ull;

static bool ensure_opencl() {
    auto* lib = spla::Library::get();
    if (lib->get_accelerator() != nullptr) {
        return true;
    }
    return lib->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           lib->get_accelerator() != nullptr;
}

static ChunkPoolInput make_input(std::size_t a_rows, std::size_t a_cols,
                                 std::size_t b_rows, std::size_t b_cols,
                                 std::size_t a_nnz, std::size_t b_nnz,
                                 std::size_t value_bytes, std::size_t index_bytes,
                                 std::size_t global_bytes) {
    ChunkPoolInput input;
    input.a_rows                  = a_rows;
    input.a_cols                  = a_cols;
    input.b_rows                  = b_rows;
    input.b_cols                  = b_cols;
    input.a_nnz                   = a_nnz;
    input.b_nnz                   = b_nnz;
    input.value_bytes             = value_bytes;
    input.index_bytes             = index_bytes;
    input.device_global_mem_bytes = global_bytes;
    return input;
}

static std::size_t device_global_bytes(spla::CLAccelerator* acc) {
    return static_cast<std::size_t>(acc->get_device().getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>());
}

class RecordingAlloc final : public spla::CLAlloc {
public:
    explicit RecordingAlloc(cl::Context& context) : m_context(context) {}

    cl::Buffer alloc(std::size_t size) override {
        m_sizes.push_back(size);
        return cl::Buffer(m_context, CL_MEM_READ_WRITE, 1);
    }

    void free(cl::Buffer) override { ++m_free_calls; }

    void free_all() override { m_sizes.clear(); }

    const std::vector<std::size_t>& sizes() const { return m_sizes; }

    int free_calls() const { return m_free_calls; }

private:
    cl::Context&             m_context;
    std::vector<std::size_t> m_sizes;
    int                      m_free_calls = 0;
};

class CountingAlloc final : public spla::CLAlloc {
public:
    explicit CountingAlloc(spla::CLAlloc& impl) : m_impl(impl) {}

    cl::Buffer alloc(std::size_t size) override { return m_impl.alloc(size); }

    void free(cl::Buffer buffer) override {
        ++m_free_calls;
        m_impl.free(buffer);
    }

    void free_all() override { m_impl.free_all(); }

    int free_calls() const { return m_free_calls; }

private:
    spla::CLAlloc& m_impl;
    int            m_free_calls = 0;
};

TEST(pool, allocates_estimated_sizes) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc       = spla::get_acc_cl();
    auto* allocator = acc->get_alloc_tmp();
    auto  input     = make_input(3, 4, 4, 2, 6, 5, 4, 4, device_global_bytes(acc));

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);
    ASSERT_FALSE(estimate.is_zero);

    CountingAlloc counting(*allocator);
    ChunkPool     pool;
    ASSERT_EQ(allocate_chunk_pool(estimate, counting, pool), spla::Status::Ok);

    ASSERT_FALSE(pool.chunk_storage.empty());
    ASSERT_NE(pool.chunk_storage.front().get(), nullptr);
    ASSERT_NE(pool.chunk_pointers.get(), nullptr);
    EXPECT_EQ(pool.chunk_storage.front().getInfo<CL_MEM_SIZE>(), estimate.chunk_pool_bytes);
    EXPECT_EQ(pool.chunk_pointers.getInfo<CL_MEM_SIZE>(), estimate.chunk_pointer_bytes);
    EXPECT_EQ(pool.estimate.expected_nnz, 10000000u);

    free_chunk_pool(pool, counting);
    EXPECT_TRUE(pool.chunk_storage.empty());
    EXPECT_EQ(pool.chunk_pointers.get(), nullptr);
    EXPECT_EQ(counting.free_calls(), 2);
    free_chunk_pool(pool, counting);
    EXPECT_EQ(counting.free_calls(), 2);
    allocator->free_all();
}

TEST(pool, multi_segment_storage_and_free) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc       = spla::get_acc_cl();
    auto* allocator = acc->get_alloc_tmp();
    auto  input     = make_input(3, 4, 4, 2, 6, 5, 4, 4, device_global_bytes(acc));

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);
    ASSERT_FALSE(estimate.is_zero);

    CountingAlloc counting(*allocator);
    ChunkPool     pool;
    ASSERT_EQ(allocate_chunk_pool(estimate, counting, pool), spla::Status::Ok);
    ASSERT_EQ(pool.chunk_storage.size(), 1u);

    // Simulate appending two more segments on restart
    pool.chunk_storage.push_back(counting.alloc(estimate.chunk_pool_bytes));
    pool.chunk_storage.push_back(counting.alloc(estimate.chunk_pool_bytes));
    EXPECT_EQ(pool.chunk_storage.size(), 3u);

    free_chunk_pool(pool, counting);
    EXPECT_TRUE(pool.chunk_storage.empty());
    EXPECT_EQ(pool.chunk_pointers.get(), nullptr);
    // 3 chunk segments + 1 pointer buffer freed = 4 free calls
    EXPECT_EQ(counting.free_calls(), 4);
    allocator->free_all();
}

TEST(pool, zero_plan_allocates_nothing) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc       = spla::get_acc_cl();
    auto* allocator = acc->get_alloc_tmp();
    auto  input     = make_input(0, 4, 4, 2, 0, 5, 4, 4, device_global_bytes(acc));

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);
    ASSERT_TRUE(estimate.is_zero);

    ChunkPool pool;
    ASSERT_EQ(allocate_chunk_pool(estimate, *allocator, pool), spla::Status::Ok);
    EXPECT_TRUE(pool.chunk_storage.empty());
    EXPECT_EQ(pool.chunk_pointers.get(), nullptr);
    EXPECT_TRUE(pool.estimate.is_zero);

    free_chunk_pool(pool, *allocator);
    allocator->free_all();
}

TEST(pool, cap_applied_on_device) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto*      acc    = spla::get_acc_cl();
    const auto global = device_global_bytes(acc);
    auto       input  = make_input(100000, 100000, 100000, 100000,
                                   10000000, 100000000, 4, 4, global);
    const auto traits = ChunkPoolTraits{};
    const auto limit  = spla::aligns(std::min(traits.max_pool_bytes, global / 3), traits.index_alignment);

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, traits, estimate), spla::Status::Ok);
    ASSERT_FALSE(estimate.is_zero);
    EXPECT_EQ(estimate.chunk_pool_bytes, limit);
    EXPECT_EQ(estimate.chunk_pool_bytes % traits.index_alignment, 0u);

    RecordingAlloc allocator(acc->get_context());
    ChunkPool      pool;
    ASSERT_EQ(allocate_chunk_pool(estimate, allocator, pool), spla::Status::Ok);

    ASSERT_EQ(allocator.sizes().size(), 2u);
    EXPECT_EQ(allocator.sizes()[0], estimate.chunk_pool_bytes);
    EXPECT_EQ(allocator.sizes()[1], estimate.chunk_pointer_bytes);

    free_chunk_pool(pool, allocator);
    EXPECT_EQ(allocator.free_calls(), 2);
}

TEST(pool, separate_chunk_and_pointer_allocators) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc   = spla::get_acc_cl();
    auto  input = make_input(3, 4, 4, 2, 6, 5, 4, 4, device_global_bytes(acc));

    ChunkPoolEstimate estimate;
    ASSERT_EQ(estimate_chunk_pool(input, ChunkPoolTraits{}, estimate), spla::Status::Ok);
    ASSERT_FALSE(estimate.is_zero);

    RecordingAlloc chunk_alloc(acc->get_context());
    RecordingAlloc pointer_alloc(acc->get_context());
    ChunkPool      pool;
    ASSERT_EQ(allocate_chunk_pool(estimate, chunk_alloc, pointer_alloc, pool), spla::Status::Ok);

    ASSERT_EQ(chunk_alloc.sizes().size(), 1u);
    EXPECT_EQ(chunk_alloc.sizes()[0], estimate.chunk_pool_bytes);
    ASSERT_EQ(pointer_alloc.sizes().size(), 1u);
    EXPECT_EQ(pointer_alloc.sizes()[0], estimate.chunk_pointer_bytes);

    pool.chunk_storage.push_back(chunk_alloc.alloc(estimate.chunk_pool_bytes));
    EXPECT_EQ(chunk_alloc.sizes().size(), 2u);

    free_chunk_pool(pool, chunk_alloc, pointer_alloc);
    EXPECT_TRUE(pool.chunk_storage.empty());
    EXPECT_EQ(pool.chunk_pointers.get(), nullptr);
    EXPECT_EQ(chunk_alloc.free_calls(), 2);
    EXPECT_EQ(pointer_alloc.free_calls(), 1);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
