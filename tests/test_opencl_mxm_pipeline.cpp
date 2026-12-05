#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_alloc_general.hpp>
#include <opencl/cl_format_csr.hpp>
#include <opencl/cl_mxm_pipeline.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using uint = spla::uint;

namespace {

    bool ensure_opencl() {
        auto* library = spla::Library::get();
        if (library->get_accelerator() != nullptr) {
            return spla::get_acc_cl() != nullptr;
        }
        return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
               spla::get_acc_cl() != nullptr;
    }

    template<typename T>
    using RowEntries = std::vector<std::vector<std::pair<uint, T>>>;

    template<typename T>
    void make_csr(const RowEntries<T>& rows, spla::CLCsr<T>& csr) {
        std::vector<uint> Ap(rows.size() + 1u, 0u);
        std::vector<uint> Aj;
        std::vector<T>    Ax;
        for (std::size_t i = 0u; i < rows.size(); ++i) {
            auto entries = rows[i];
            std::sort(entries.begin(), entries.end());
            for (const auto& entry : entries) {
                Aj.push_back(entry.first);
                Ax.push_back(entry.second);
            }
            Ap[i + 1u] = static_cast<uint>(Aj.size());
        }

        const auto n_values = Aj.size();
        Aj.resize(std::max<std::size_t>(n_values, 1u), 0u);
        Ax.resize(std::max<std::size_t>(n_values, 1u), T{});
        spla::cl_csr_init<T>(rows.size(), std::max<std::size_t>(n_values, 1u), Ap.data(), Aj.data(), Ax.data(), csr);
        csr.values = n_values;
    }

    template<typename T>
    std::vector<T> read_dense(spla::CLCsr<T>&   csr,
                              uint              rows,
                              uint              cols,
                              cl::CommandQueue& queue,
                              const T&          identity) {
        std::vector<T> dense(static_cast<std::size_t>(rows) * cols, identity);
        if (csr.values == 0u) {
            return dense;
        }

        std::vector<uint> Ap(rows + 1u);
        std::vector<uint> Aj(csr.values);
        std::vector<T>    Ax(csr.values);
        spla::cl_csr_read(rows, csr.values, Ap.data(), Aj.data(), Ax.data(), csr, queue);
        for (uint row = 0u; row < rows; ++row) {
            for (uint slot = Ap[row]; slot < Ap[row + 1u]; ++slot) {
                dense[static_cast<std::size_t>(row) * cols + Aj[slot]] = Ax[slot];
            }
        }
        return dense;
    }

    template<typename T>
    std::vector<T> multiply_reference(const RowEntries<T>& A,
                                      const RowEntries<T>& B,
                                      uint                 cols,
                                      const T&             identity) {
        std::vector<T> result(A.size() * cols, identity);
        for (std::size_t i = 0u; i < A.size(); ++i) {
            for (const auto& a : A[i]) {
                for (const auto& b : B[a.first]) {
                    auto& value = result[i * cols + b.first];
                    value       = value + a.second * b.second;
                }
            }
        }
        return result;
    }

    template<typename T>
    void expect_dense_eq(const std::vector<T>& actual, const std::vector<T>& expected) {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0u; i < expected.size(); ++i) {
            if constexpr (std::is_same<T, float>::value) {
                EXPECT_NEAR(actual[i], expected[i], 0.0001f);
            } else {
                EXPECT_EQ(actual[i], expected[i]);
            }
        }
    }

    template<typename T>
    std::vector<T> read_csr_values(spla::CLCsr<T>& csr, cl::CommandQueue& queue) {
        if (csr.values == 0u) {
            return {};
        }
        std::vector<T> Ax(csr.values);
        cl::Buffer     staging(spla::get_acc_cl()->get_context(),
                               CL_MEM_READ_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               csr.values * sizeof(T));
        queue.enqueueCopyBuffer(csr.Ax, staging, 0u, 0u, csr.values * sizeof(T));
        queue.enqueueReadBuffer(staging, CL_TRUE, 0u, csr.values * sizeof(T), Ax.data());
        return Ax;
    }

    template<typename T>
    void expect_stored_identity(spla::CLCsr<T>& csr, cl::CommandQueue& queue, const T& identity) {
        const auto values = read_csr_values(csr, queue);
        ASSERT_FALSE(values.empty());
        EXPECT_TRUE(std::find(values.begin(), values.end(), identity) != values.end());
    }

    void run_product(const RowEntries<float>& A,
                     const RowEntries<float>& B,
                     uint                     a_rows,
                     uint                     a_cols,
                     uint                     b_cols,
                     const float&             identity,
                     bool                     expect_identity_value = false) {
        ASSERT_TRUE(ensure_opencl());

        auto& queue = spla::get_acc_cl()->get_queue_default();
        auto  csr_a = spla::CLCsr<float>();
        auto  csr_b = spla::CLCsr<float>();
        auto  csr_r = spla::CLCsr<float>();
        make_csr<float>(A, csr_a);
        make_csr<float>(B, csr_b);
        const auto expected = multiply_reference<float>(A, B, b_cols, identity);

        const auto status = spla::cl_mxm::multiply<float>(queue,
                                                          csr_a,
                                                          csr_b,
                                                          csr_r,
                                                          a_rows,
                                                          a_cols,
                                                          static_cast<uint>(B.size()),
                                                          b_cols,
                                                          spla::MULT_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                                          spla::PLUS_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                                          "0.0f");
        ASSERT_EQ(status, spla::Status::Ok);

        const auto actual = read_dense<float>(csr_r, a_rows, b_cols, queue, identity);
        expect_dense_eq(actual, expected);
        if (expect_identity_value) {
            expect_stored_identity(csr_r, queue, identity);
        }
    }

}// namespace

TEST(mxm_pipeline, preserves_galatic_configuration) {
    const auto configs = spla::cl_mxm::cl_mxm_configs<float>(
            2u,
            spla::MULT_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
            spla::PLUS_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
            "0.0f");

    EXPECT_EQ(spla::cl_mxm::CL_MXM_THREADS, 128u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_BLOCKS_PER_MP, 1u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_NNZ_PER_THREAD, 2u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_INPUT_ELEMENTS_PER_THREAD, 2u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_RETAIN_ELEMENTS_PER_THREAD, 1u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_MAX_CHUNKS, 16u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_MAX_CHUNKS_GENERALIZED, 256u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_PATH_OPTIONS, 8u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_RESTART_LIMIT, 128u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_POOL_FAIL, 1u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_POINTER_FAIL, 2u);
    EXPECT_EQ(spla::cl_mxm::CL_MXM_CHUNK_FAIL, 4u);

    EXPECT_EQ(configs.pool_traits.threads, spla::cl_mxm::CL_MXM_THREADS);
    EXPECT_EQ(configs.pool_traits.retain_elements_per_thread, spla::cl_mxm::CL_MXM_RETAIN_ELEMENTS_PER_THREAD);
    EXPECT_EQ(configs.compute.threads, spla::cl_mxm::CL_MXM_THREADS);
    EXPECT_EQ(configs.compute.sort_type_mode, -1);
    EXPECT_EQ(configs.compute.index_bits, 32u);
    EXPECT_EQ(spla::cl_mxm::csp_cut_off(configs.compute, 0u), 192u);
    EXPECT_EQ(spla::cl_mxm::compute_spgemm_part_block_count(configs.compute, 512u), 2u);
    EXPECT_EQ(configs.assign.merge_max_chunks, spla::cl_mxm::CL_MXM_MAX_CHUNKS);
    EXPECT_EQ(configs.max_chunks.path_options, spla::cl_mxm::CL_MXM_PATH_OPTIONS);
    EXPECT_EQ(configs.generalized.max_chunks, spla::cl_mxm::CL_MXM_MAX_CHUNKS_GENERALIZED);
}

TEST(mxm_pipeline, reuses_pinned_staging) {
    ASSERT_TRUE(ensure_opencl());
    auto& queue   = spla::get_acc_cl()->get_queue_default();
    auto  staging = spla::cl_mxm::ClMxmStaging(spla::get_acc_cl()->get_context());

    const auto small        = std::vector<uint>{1u, 2u, 3u};
    const auto large        = std::vector<uint>(8u, 7u);
    auto       source_small = cl::Buffer(spla::get_acc_cl()->get_context(),
                                         CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                         small.size() * sizeof(uint),
                                         const_cast<uint*>(small.data()));
    auto       source_large = cl::Buffer(spla::get_acc_cl()->get_context(),
                                         CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                         large.size() * sizeof(uint),
                                         const_cast<uint*>(large.data()));

    EXPECT_EQ(spla::cl_mxm::cl_mxm_read<uint>(queue, staging, source_small, small.size()), small);
    const auto first_capacity = staging.capacity();
    EXPECT_EQ(first_capacity, small.size() * sizeof(uint));
    EXPECT_EQ(staging.handle().getInfo<CL_MEM_FLAGS>() & CL_MEM_ALLOC_HOST_PTR, CL_MEM_ALLOC_HOST_PTR);

    EXPECT_EQ(spla::cl_mxm::cl_mxm_read<uint>(queue, staging, source_large, large.size()), large);
    const auto grown = staging.handle().get();
    EXPECT_EQ(staging.capacity(), large.size() * sizeof(uint));

    auto destination = cl::Buffer(spla::get_acc_cl()->get_context(), CL_MEM_READ_WRITE, large.size() * sizeof(uint));
    spla::cl_mxm::cl_mxm_write<uint>(queue, staging, destination, large);
    EXPECT_EQ(spla::cl_mxm::cl_mxm_read<uint>(queue, staging, destination, large.size()), large);
    EXPECT_EQ(staging.handle().get(), grown);
    EXPECT_EQ(staging.capacity(), large.size() * sizeof(uint));
}

TEST(mxm_pipeline, packs_status_slots) {
    ASSERT_TRUE(ensure_opencl());
    auto& queue     = spla::get_acc_cl()->get_queue_default();
    auto  staging   = spla::cl_mxm::ClMxmStaging(spla::get_acc_cl()->get_context());
    auto  allocator = spla::CLAllocGeneral();
    auto  status    = spla::cl_mxm::cl_mxm_alloc_status(allocator, queue);

    EXPECT_EQ(status.flag_slot(), 0u);
    EXPECT_EQ(status.total_slots(), 7u);
    EXPECT_EQ(status.chunk_alloc_slot(), 1u);
    EXPECT_EQ(status.chunk_worst_case_slot(), 2u);
    EXPECT_EQ(status.pointer_alloc_slot(), 3u);
    EXPECT_EQ(status.pointer_position_slot(), 4u);
    EXPECT_EQ(status.shared_rows_alloc_slot(), 5u);
    EXPECT_EQ(status.output_count_slot(), 6u);

    const auto fill_view = [&](const cl::Buffer& view, uint value, std::size_t slots) {
        queue.enqueueFillBuffer(view, value, 0u, slots * sizeof(uint));
    };
    fill_view(status.flags, 10u, 1u);
    fill_view(status.chunk_alloc, 103u, 1u);
    fill_view(status.chunk_worst_case, 104u, 1u);
    fill_view(status.pointer_alloc, 105u, 1u);
    fill_view(status.pointer_position, 106u, 1u);
    fill_view(status.shared_rows_alloc, 107u, 1u);
    fill_view(status.output_count, 108u, 1u);

    const std::vector<uint> expected{10u, 103u, 104u, 105u, 106u, 107u, 108u};
    EXPECT_EQ(status.snapshot(queue, staging), expected);
    EXPECT_EQ(staging.capacity(), expected.size() * sizeof(uint));

    const auto read_view = [&](const cl::Buffer& view) {
        return spla::cl_mxm::cl_mxm_read<uint>(queue, staging, view, 1u)[0u];
    };
    EXPECT_EQ(read_view(status.flags), expected[status.flag_slot()]);
    EXPECT_EQ(read_view(status.chunk_alloc), expected[status.chunk_alloc_slot()]);
    EXPECT_EQ(read_view(status.chunk_worst_case), expected[status.chunk_worst_case_slot()]);
    EXPECT_EQ(read_view(status.pointer_alloc), expected[status.pointer_alloc_slot()]);
    EXPECT_EQ(read_view(status.pointer_position), expected[status.pointer_position_slot()]);
    EXPECT_EQ(read_view(status.shared_rows_alloc), expected[status.shared_rows_alloc_slot()]);
    EXPECT_EQ(read_view(status.output_count), expected[status.output_count_slot()]);

    fill_view(status.flags, 0xA5A5A5A5u, 1u);
    status.reset_flags(queue);
    EXPECT_EQ(status.snapshot(queue, staging)[status.flag_slot()], 0u);
}

TEST(mxm_pipeline, overlaps_three_merge_queues) {
    ASSERT_TRUE(ensure_opencl());
    auto& queue = spla::get_acc_cl()->get_queue_default();
    auto  merge = spla::cl_mxm::ClMxmMergeQueues(queue);

    EXPECT_EQ(merge.size(), spla::cl_mxm::CL_MXM_MERGE_QUEUE_COUNT);
    EXPECT_NE(merge.simple().get(), merge.max_chunks().get());
    EXPECT_NE(merge.simple().get(), merge.generalized().get());
    EXPECT_NE(merge.max_chunks().get(), merge.generalized().get());

    auto       allocator = spla::CLAllocGeneral();
    auto       staging   = spla::cl_mxm::ClMxmStaging(spla::get_acc_cl()->get_context());
    const auto source    = spla::cl_mxm::cl_mxm_buffer<uint>(allocator, queue, 1u, 0u);
    queue.enqueueFillBuffer(source, 17u, 0u, sizeof(uint));
    merge.wait_for_source(queue);

    std::array<cl::CommandQueue*, 3u> merge_queues{&merge.simple(), &merge.max_chunks(), &merge.generalized()};
    for (auto* merge_queue : merge_queues) {
        EXPECT_EQ(spla::cl_mxm::cl_mxm_read<uint>(*merge_queue, staging, source, 1u),
                  std::vector<uint>{17u});
    }

    std::array<cl::Buffer, 3u> outputs;
    for (uint i = 0u; i < spla::cl_mxm::CL_MXM_MERGE_QUEUE_COUNT; ++i) {
        const uint pattern = 20u + i;
        outputs[i]         = spla::cl_mxm::cl_mxm_buffer<uint>(allocator, queue, 1u, 0u);
        merge_queues[i]->enqueueFillBuffer(outputs[i], pattern, 0u, sizeof(uint));
    }
    merge.mark_done();
    merge.make_source_wait(queue);

    for (uint i = 0u; i < spla::cl_mxm::CL_MXM_MERGE_QUEUE_COUNT; ++i) {
        EXPECT_EQ(spla::cl_mxm::cl_mxm_read<uint>(queue, staging, outputs[i], 1u),
                  std::vector<uint>{20u + i});
    }
}

TEST(mxm_pipeline, multiplies_small_matrices) {
    const RowEntries<float> A = {
            {{0u, 1.0f}, {2u, 2.0f}},
            {{1u, 3.0f}, {3u, 4.0f}},
            {{0u, 5.0f}, {2u, 6.0f}},
    };
    const RowEntries<float> B = {
            {{0u, 7.0f}, {1u, 1.0f}},
            {{1u, 1.0f}},
            {{1u, 1.0f}},
            {{1u, 1.0f}},
    };

    run_product(A, B, 3u, 4u, 2u, 0.0f);
}

TEST(mxm_pipeline, preserves_cancelled_identity_entry) {
    const RowEntries<float> A = {
            {{0u, 2.0f}, {1u, 3.0f}},
    };
    const RowEntries<float> B = {
            {{0u, 3.0f}},
            {{0u, -2.0f}, {1u, 5.0f}},
    };

    run_product(A, B, 1u, 2u, 2u, 0.0f, true);
}

TEST(mxm_pipeline, handles_empty_input) {
    const RowEntries<float> A = {{}, {}, {}};
    const RowEntries<float> B = {
            {{0u, 4.0f}},
            {{1u, 5.0f}},
    };

    run_product(A, B, 3u, 2u, 2u, 0.0f);
}

TEST(mxm_pipeline, multiplies_parity_pattern) {
    constexpr uint m = 100u;
    constexpr uint n = 1000u;
    constexpr uint k = 200u;

    RowEntries<float> A(m);
    for (uint i = 0u; i < m; ++i) {
        for (uint j = (i % 2u); j < n; j += 2u) {
            A[i].push_back({j, 1.0f});
        }
    }
    RowEntries<float> B(n);
    for (uint i = 0u; i < n; ++i) {
        for (uint j = 0u; j < k; ++j) {
            if ((i + j) % 2u != 0u) {
                B[i].push_back({j, 1.0f});
            }
        }
    }

    run_product(A, B, m, n, k, 0.0f);
}

TEST(mxm_pipeline, multiplies_small_explicit_zeros) {
    const RowEntries<float> A = {
            {{0u, 1.0f}, {1u, 0.0f}, {2u, 2.0f}},
            {{0u, 0.0f}, {1u, 3.0f}, {2u, 0.0f}},
    };
    const RowEntries<float> B = {
            {{0u, 1.0f}, {1u, 0.0f}},
            {{0u, 0.0f}, {1u, 2.0f}},
            {{0u, 3.0f}, {1u, 0.0f}},
    };

    run_product(A, B, 2u, 3u, 2u, 0.0f, true);
}

TEST(mxm_pipeline, reports_chunk_overflow_for_wide_explicit_zeros) {
    constexpr uint m = 100u;
    constexpr uint n = 1000u;
    constexpr uint k = 200u;

    RowEntries<float> A(m);
    RowEntries<float> B(n);
    for (uint i = 0u; i < m; ++i) {
        for (uint j = 0u; j < n; ++j) {
            A[i].push_back({j, (i + j) % 2u == 0u ? 1.0f : 0.0f});
        }
    }
    for (uint i = 0u; i < n; ++i) {
        for (uint j = 0u; j < k; ++j) {
            B[i].push_back({j, (i + j) % 2u != 0u ? 1.0f : 0.0f});
        }
    }

    ASSERT_TRUE(ensure_opencl());
    auto& queue = spla::get_acc_cl()->get_queue_default();
    auto  csr_a = spla::CLCsr<float>();
    auto  csr_b = spla::CLCsr<float>();
    auto  csr_r = spla::CLCsr<float>();
    make_csr<float>(A, csr_a);
    make_csr<float>(B, csr_b);
    const auto status = spla::cl_mxm::multiply<float>(queue,
                                                      csr_a,
                                                      csr_b,
                                                      csr_r,
                                                      m,
                                                      n,
                                                      n,
                                                      k,
                                                      spla::MULT_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                                      spla::PLUS_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                                      "0.0f");
    EXPECT_EQ(status, spla::Status::NotImplemented);
}

TEST(mxm_pipeline, handles_pool_restart_allocates_same_size_buffers) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator   = spla::get_acc_cl();
    auto& queue         = accelerator->get_queue_default();
    auto  staging       = spla::cl_mxm::ClMxmStaging(accelerator->get_context());
    auto  allocator     = spla::CLAllocGeneral();
    auto  status_layout = spla::cl_mxm::cl_mxm_alloc_status(allocator, queue);

    spla::cl_mxm::ChunkPool pool;
    pool.estimate.is_zero             = false;
    pool.estimate.chunk_pool_bytes    = 1024u;
    pool.estimate.chunk_pointer_count = 64u;
    pool.estimate.chunk_pointer_bytes = 64u * sizeof(std::uint64_t);
    EXPECT_EQ(spla::cl_mxm::allocate_chunk_pool(pool.estimate, allocator, pool), spla::Status::Ok);
    ASSERT_EQ(pool.chunk_storage.size(), 1u);
    const auto initial_buf = pool.chunk_storage[0];

    spla::cl_mxm::ClMxmRestartState restart;
    restart.chunk_bytes  = 1024u;
    restart.pointer_cap  = 64u;
    restart.pointer_step = 64u;

    cl::Buffer active_chunks   = initial_buf;
    cl::Buffer active_pointers = pool.chunk_pointers;

    // Simulate chunk alloc reaching 500 in segment 0
    queue.enqueueFillBuffer(status_layout.chunk_alloc, 500u, 0u, sizeof(uint));

    // Snapshot with pool fail flag
    std::vector<uint> snapshot          = status_layout.snapshot(queue, staging);
    snapshot[status_layout.flag_slot()] = spla::cl_mxm::CL_MXM_POOL_FAIL;

    // Trigger handle_restart
    EXPECT_EQ(spla::cl_mxm::cl_mxm_handle_restart(queue,
                                                  allocator,
                                                  pool,
                                                  spla::cl_mxm::CL_MXM_POOL_FAIL,
                                                  snapshot,
                                                  status_layout,
                                                  restart,
                                                  active_chunks,
                                                  active_pointers),
              spla::Status::Ok);

    // Verify:
    // 1. pool.chunk_storage now has 2 buffers
    EXPECT_EQ(pool.chunk_storage.size(), 2u);
    // 2. The first buffer is unchanged
    EXPECT_EQ(pool.chunk_storage[0](), initial_buf());
    // 3. The second buffer is active_chunks and has same size
    EXPECT_EQ(active_chunks(), pool.chunk_storage[1]());
    EXPECT_EQ(pool.chunk_storage[1].getInfo<CL_MEM_SIZE>(), 1024u);
    // 4. restart.pool is now 1
    EXPECT_EQ(restart.pool, 1u);
    // 5. chunk_alloc was reset to 0 in status_layout
    const auto updated_snapshot = status_layout.snapshot(queue, staging);
    EXPECT_EQ(updated_snapshot[status_layout.chunk_alloc_slot()], 0u);

    // Cleanup
    spla::cl_mxm::free_chunk_pool(pool, allocator);
    EXPECT_TRUE(pool.chunk_storage.empty());
}

TEST(mxm_pipeline, skips_merge_when_no_shared_rows) {
    ASSERT_TRUE(ensure_opencl());
    auto allocator = spla::CLAllocGeneral();
    EXPECT_EQ(spla::cl_mxm::cl_mxm_uninit_buffer<uint>(allocator, 0u).get(), nullptr);
    const auto non_empty = spla::cl_mxm::cl_mxm_uninit_buffer<uint>(allocator, 4u);
    EXPECT_NE(non_empty.get(), nullptr);
    EXPECT_GE(non_empty.getInfo<CL_MEM_SIZE>(), 4u * sizeof(uint));

    // Diagonal A * diagonal B: each row has at most one chunk and no DirectChunk, so restart_rows == 0.
    const RowEntries<float> A = {
            {{0u, 2.0f}},
            {{1u, 3.0f}},
            {{2u, 5.0f}},
    };
    const RowEntries<float> B = {
            {{0u, 4.0f}},
            {{1u, 6.0f}},
            {{2u, 7.0f}},
    };
    run_product(A, B, 3u, 3u, 3u, 0.0f);
}

TEST(mxm_pipeline, reuses_buffer_pool_and_keeps_output_unpooled) {
    ASSERT_TRUE(ensure_opencl());
    auto* acc = spla::get_acc_cl();
    ASSERT_NE(acc, nullptr);
    auto* pool = acc->get_buffer_pool();
    ASSERT_NE(pool, nullptr);

    pool->clear();

    auto&                   queue = acc->get_queue_default();
    const RowEntries<float> A     = {{{0u, 1.0f}, {2u, 2.0f}}, {{1u, 3.0f}}, {{0u, 4.0f}, {2u, 5.0f}}};
    const RowEntries<float> B     = {{{0u, 1.0f}, {1u, 2.0f}}, {{1u, 1.0f}, {2u, 3.0f}}, {{0u, 2.0f}, {2u, 1.0f}}};
    spla::CLCsr<float>      cl_a;
    spla::CLCsr<float>      cl_b;
    spla::CLCsr<float>      cl_r1;
    spla::CLCsr<float>      cl_r2;
    make_csr<float>(A, cl_a);
    make_csr<float>(B, cl_b);

    ASSERT_EQ(spla::cl_mxm::multiply<float>(queue,
                                            cl_a,
                                            cl_b,
                                            cl_r1,
                                            3u,
                                            3u,
                                            3u,
                                            3u,
                                            spla::MULT_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                            spla::PLUS_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                            "0.0f"),
              spla::Status::Ok);

    const auto entries_after_first = pool->entry_count();
    const auto bytes_after_first   = pool->total_bytes();
    EXPECT_GT(entries_after_first, 0u);
    EXPECT_LT(bytes_after_first, 1024ull * 1024ull);
    EXPECT_EQ(pool->active_count(), 0u);
    EXPECT_EQ(pool->free_count(), entries_after_first);

    ASSERT_EQ(spla::cl_mxm::multiply<float>(queue,
                                            cl_a,
                                            cl_b,
                                            cl_r2,
                                            3u,
                                            3u,
                                            3u,
                                            3u,
                                            spla::MULT_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                            spla::PLUS_FLOAT.template cast_safe<spla::TOpBinary<float, float, float>>(),
                                            "0.0f"),
              spla::Status::Ok);

    EXPECT_EQ(pool->entry_count(), entries_after_first);
    EXPECT_EQ(pool->total_bytes(), bytes_after_first);
    EXPECT_EQ(pool->active_count(), 0u);

    EXPECT_NE(cl_r1.Ap.get(), cl_r2.Ap.get());
    EXPECT_NE(cl_r1.Aj.get(), cl_r2.Aj.get());
    EXPECT_NE(cl_r1.Ax.get(), cl_r2.Ax.get());

    pool->clear();
    EXPECT_EQ(pool->entry_count(), 0u);
    EXPECT_NE(cl_r1.Ap.get(), nullptr);
    EXPECT_NE(cl_r1.Aj.get(), nullptr);
    EXPECT_NE(cl_r1.Ax.get(), nullptr);
    expect_dense_eq(read_dense<float>(cl_r1, 3u, 3u, queue, 0.0f),
                    read_dense<float>(cl_r2, 3u, 3u, queue, 0.0f));
}

TEST(mxm_pipeline, synchronizes_merge_queues_on_early_exit) {
    ASSERT_TRUE(ensure_opencl());
    auto* acc = spla::get_acc_cl();
    ASSERT_NE(acc, nullptr);
    auto& queue = acc->get_queue_default();

    const uint pattern = 0x12345678u;
    cl::Buffer buf(acc->get_context(), CL_MEM_READ_WRITE, sizeof(uint));
    queue.enqueueFillBuffer(buf, 0u, 0u, sizeof(uint));

    {
        spla::cl_mxm::ClMxmMergeQueues merge_queues(queue);
        merge_queues.wait_for_source(queue);
        merge_queues.simple().enqueueFillBuffer(buf, pattern, 0u, sizeof(uint));
    }

    uint observed = 0u;
    queue.enqueueReadBuffer(buf, CL_TRUE, 0u, sizeof(uint), &observed);
    EXPECT_EQ(observed, pattern);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
