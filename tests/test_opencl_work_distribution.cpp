#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_work_distribution.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using uint = spla::uint;

using namespace spla::cl_mxm;

static bool ensure_opencl() {
    auto* library = spla::Library::get();
    if (library->get_accelerator() != nullptr) {
        return true;
    }
    return library->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           library->get_accelerator() != nullptr;
}

struct ReferenceAssignment {
    int slot;
    int within;
};

struct ReferenceResult {
    std::vector<ReferenceAssignment> entries;
    std::vector<uint>                out_elements;
};

static WorkDistributionConfig make_config(uint threads, uint in, uint out, uint block_in = 0, uint block_out = 0) {
    WorkDistributionConfig config;
    config.threads                     = threads;
    config.elements_per_thread_in      = in;
    config.max_elements_per_thread_out = out;
    config.block_in                    = block_in;
    config.block_out                   = block_out;
    return config;
}

static std::vector<int> build_prefix(const std::vector<int>& counts) {
    std::vector<int> prefix(counts.size() + 1u, 0);
    for (std::size_t i = 0; i < counts.size(); ++i) {
        prefix[i + 1u] = prefix[i] + counts[i];
    }
    return prefix;
}

static std::vector<int> build_start_map(const WorkDistributionConfig& config, const std::vector<int>& prefix) {
    const int        capacity = static_cast<int>(work_offsets_slots(config));
    std::vector<int> starts(static_cast<std::size_t>(capacity), -1);
    for (std::size_t k = 0; k + 1u < prefix.size(); ++k) {
        const int v  = prefix[k];
        const int vn = prefix[k + 1u];
        if (v < capacity && v != vn) {
            starts[static_cast<std::size_t>(v)] = static_cast<int>(k);
        }
    }
    return starts;
}

static int prefix_max_owner(const std::vector<int>& starts, int q) {
    int owner = 0;
    for (std::size_t position = 0; position < starts.size(); ++position) {
        if (starts[position] >= 0 && static_cast<int>(position) <= q) {
            owner = starts[position];
        }
    }
    return owner;
}

static int owner_for(const WorkDistributionConfig& config, const std::vector<int>& prefix, int q) {
    const int capacity = static_cast<int>(work_offsets_slots(config));
    int       owner    = 0;
    for (std::size_t k = 0; k + 1u < prefix.size(); ++k) {
        const bool has_work = prefix[k] != prefix[k + 1u];
        if (has_work && prefix[k] < capacity && prefix[k] <= q) {
            owner = static_cast<int>(k);
        }
    }
    return owner;
}

static ReferenceResult assign_reference_from_prefix(const WorkDistributionConfig& config,
                                                    const std::vector<int>&       prefix,
                                                    int                           num_distribute,
                                                    bool                          blocked_out) {
    const int total = std::min<int>(num_distribute, prefix.back());

    ReferenceResult result;
    result.entries.resize(work_offsets_slots(config), ReferenceAssignment{-1, -1});
    result.out_elements.assign(config.threads, 0u);

    for (int q = 0; q < total; ++q) {
        const int         owner  = owner_for(config, prefix, q);
        const int         within = prefix[static_cast<std::size_t>(owner) + 1u] - q - 1;
        const uint        tid    = blocked_out ? static_cast<uint>(q / static_cast<int>(config.max_elements_per_thread_out))
                                               : static_cast<uint>(q % config.threads);
        const uint        j      = blocked_out ? static_cast<uint>(q % static_cast<int>(config.max_elements_per_thread_out))
                                               : static_cast<uint>(q / config.threads);
        const std::size_t index  = blocked_out ? static_cast<std::size_t>(q)
                                               : static_cast<std::size_t>(tid) * config.max_elements_per_thread_out + j;
        result.entries[index]    = ReferenceAssignment{owner, within};
        result.out_elements[tid] += 1u;
    }

    return result;
}

static ReferenceResult assign_reference(const WorkDistributionConfig& config,
                                        const std::vector<int>&       counts,
                                        int                           num_distribute,
                                        bool                          blocked_out) {
    return assign_reference_from_prefix(config, build_prefix(counts), num_distribute, blocked_out);
}

static std::vector<int> consume_prefix(const std::vector<int>& prefix, int amount) {
    std::vector<int> consumed = prefix;
    for (std::size_t i = 1; i < consumed.size(); ++i) {
        consumed[i] = std::max(0, consumed[i] - amount);
    }
    return consumed;
}

static WorkDistributionBuffers make_scan_buffers(spla::CLAlloc* allocator, const WorkDistributionConfig& config) {
    WorkDistributionBuffers buffers;
    buffers.allocator               = allocator;
    buffers.work_sum_bytes          = work_sum_slots(config) * sizeof(int);
    buffers.work_element_out_bytes  = work_offsets_slots(config) * sizeof(int);
    buffers.within_element_id_bytes = work_offsets_slots(config) * sizeof(int);
    buffers.num_distribute          = 0;
    return buffers;
}

struct ScanRunResult {
    spla::Status     status;
    std::vector<int> output;
};

static ScanRunResult run_scan_case(const WorkDistributionConfig&  config,
                                   const std::vector<int>&        counts,
                                   uint                           num_items,
                                   const WorkDistributionBuffers* override_buffers = nullptr) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t slots = work_sum_slots(config);
    const std::size_t bytes = slots * sizeof(int);

    std::vector<int>  host_values(slots, 0);
    const std::size_t copy_count = std::min<std::size_t>(counts.size(), num_items);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_values[i + 1u] = counts[i];
    }

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    if (override_buffers != nullptr) {
        buffers = *override_buffers;
    }

    cl::Buffer values(accelerator->get_context(),
                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                      bytes,
                      host_values.data());
    cl::Buffer result(accelerator->get_context(), CL_MEM_READ_WRITE, bytes);

    ScanRunResult run;
    run.status = run_scan_sum(queue, config, buffers, values, result, num_items);
    run.output.assign(slots, 0);
    if (run.status == spla::Status::Ok) {
        queue.enqueueReadBuffer(result, CL_TRUE, 0, bytes, run.output.data());
    }
    return run;
}

struct MaxScanRunResult {
    spla::Status     status;
    std::vector<int> output;
};

static std::vector<int> build_prefix_max(const std::vector<int>& values) {
    std::vector<int> result(values.size(), 0);
    int              current = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < values.size(); ++i) {
        current   = std::max(current, values[i]);
        result[i] = current;
    }
    return result;
}

static std::vector<int> make_start_markers(std::size_t                                     slots,
                                           const std::vector<std::pair<std::size_t, int>>& markers) {
    std::vector<int> values(slots, 0);
    for (const auto& marker : markers) {
        values[marker.first] = marker.second;
    }
    return values;
}

static MaxScanRunResult run_max_scan_case(const WorkDistributionConfig&  config,
                                          const std::vector<int>&        values,
                                          const WorkDistributionBuffers* override_buffers   = nullptr,
                                          std::size_t                    value_buffer_slots = 0) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t slots            = work_offsets_slots(config);
    const std::size_t allocation_slots = value_buffer_slots == 0 ? std::max(slots, values.size()) : value_buffer_slots;

    std::vector<int>  host_values(allocation_slots, 0);
    const std::size_t copy_count = std::min(values.size(), allocation_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_values[i] = values[i];
    }

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    if (override_buffers != nullptr) {
        buffers = *override_buffers;
    }

    cl::Buffer values_buffer(accelerator->get_context(),
                             CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                             allocation_slots * sizeof(int),
                             host_values.data());
    cl::Buffer result_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, slots * sizeof(int));

    MaxScanRunResult run;
    run.status = run_max_scan(queue, config, buffers, values_buffer, result_buffer);
    run.output.assign(slots, 0);
    if (run.status == spla::Status::Ok) {
        queue.enqueueReadBuffer(result_buffer, CL_TRUE, 0, slots * sizeof(int), run.output.data());
    }
    return run;
}

struct InitializeRunResult {
    spla::Status     status;
    std::vector<int> work_sum;
    std::vector<int> thread_counts;
};

static InitializeRunResult run_initialize_case(const WorkDistributionConfig&  config,
                                               const std::vector<int>&        counts,
                                               const WorkDistributionBuffers* override_buffers   = nullptr,
                                               std::size_t                    count_buffer_slots = 0) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t slots            = work_sum_slots(config);
    const std::size_t count_slots      = slots - 1u;
    const std::size_t allocation_slots = count_buffer_slots == 0 ? count_slots : count_buffer_slots;

    std::vector<int>  host_counts(allocation_slots, 0);
    const std::size_t copy_count = std::min(counts.size(), allocation_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_counts[i] = counts[i];
    }

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    if (override_buffers != nullptr) {
        buffers = *override_buffers;
    }

    cl::Buffer counts_buffer(accelerator->get_context(),
                             CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                             allocation_slots * sizeof(int),
                             host_counts.data());
    cl::Buffer work_sum_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, slots * sizeof(int));
    cl::Buffer thread_counts_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, count_slots * sizeof(int));

    InitializeRunResult run;
    run.status = run_initialize(queue, config, buffers, counts_buffer, work_sum_buffer, thread_counts_buffer);
    if (run.status == spla::Status::Ok) {
        run.work_sum.assign(slots, 0);
        run.thread_counts.assign(count_slots, 0);
        queue.enqueueReadBuffer(work_sum_buffer, CL_TRUE, 0, slots * sizeof(int), run.work_sum.data());
        queue.enqueueReadBuffer(thread_counts_buffer, CL_TRUE, 0, count_slots * sizeof(int), run.thread_counts.data());
    }
    return run;
}

struct AssignStripedRunResult {
    spla::Status                     status;
    std::vector<int>                 work_sum;
    std::vector<ReferenceAssignment> entries;
    std::vector<uint>                out_elements;
};

static AssignStripedRunResult run_assign_case(const WorkDistributionConfig&  config,
                                              const std::vector<int>&        initial_work_sum,
                                              int                            num_distribute,
                                              bool                           blocked_out,
                                              const WorkDistributionBuffers* override_buffers      = nullptr,
                                              std::size_t                    work_sum_buffer_slots = 0) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t sum_slots        = work_sum_slots(config);
    const std::size_t out_slots        = work_offsets_slots(config);
    const std::size_t allocation_slots = work_sum_buffer_slots == 0 ? sum_slots : work_sum_buffer_slots;

    std::vector<int>  host_work_sum(allocation_slots, 0);
    const std::size_t copy_count = std::min(initial_work_sum.size(), allocation_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_work_sum[i] = initial_work_sum[i];
    }

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    if (override_buffers != nullptr) {
        buffers = *override_buffers;
    }

    cl::Buffer work_sum_buffer(accelerator->get_context(),
                               CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                               allocation_slots * sizeof(int),
                               host_work_sum.data());
    cl::Buffer work_element_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, out_slots * sizeof(int));
    cl::Buffer within_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, out_slots * sizeof(int));
    cl::Buffer out_elements_buffer(accelerator->get_context(), CL_MEM_READ_WRITE,
                                   static_cast<std::size_t>(config.threads) * sizeof(uint));

    AssignStripedRunResult run;
    run.status = blocked_out ? run_assign_blocked(queue,
                                                  config,
                                                  buffers,
                                                  work_sum_buffer,
                                                  work_element_buffer,
                                                  within_buffer,
                                                  out_elements_buffer,
                                                  num_distribute)
                             : run_assign_striped(queue,
                                                  config,
                                                  buffers,
                                                  work_sum_buffer,
                                                  work_element_buffer,
                                                  within_buffer,
                                                  out_elements_buffer,
                                                  num_distribute);
    if (run.status == spla::Status::Ok) {
        run.work_sum.assign(sum_slots, 0);
        run.entries.assign(out_slots, ReferenceAssignment{-1, -1});
        run.out_elements.assign(config.threads, 0u);
        queue.enqueueReadBuffer(work_sum_buffer, CL_TRUE, 0, sum_slots * sizeof(int), run.work_sum.data());
        std::vector<int> slot_values(out_slots, 0);
        std::vector<int> within_values(out_slots, 0);
        queue.enqueueReadBuffer(work_element_buffer, CL_TRUE, 0, out_slots * sizeof(int), slot_values.data());
        queue.enqueueReadBuffer(within_buffer, CL_TRUE, 0, out_slots * sizeof(int), within_values.data());
        for (std::size_t i = 0; i < out_slots; ++i) {
            run.entries[i] = ReferenceAssignment{slot_values[i], within_values[i]};
        }
        queue.enqueueReadBuffer(out_elements_buffer, CL_TRUE, 0,
                                static_cast<std::size_t>(config.threads) * sizeof(uint), run.out_elements.data());
    }
    return run;
}

static AssignStripedRunResult run_assign_striped_case(const WorkDistributionConfig&  config,
                                                      const std::vector<int>&        initial_work_sum,
                                                      int                            num_distribute,
                                                      const WorkDistributionBuffers* override_buffers      = nullptr,
                                                      std::size_t                    work_sum_buffer_slots = 0) {
    return run_assign_case(config, initial_work_sum, num_distribute, false, override_buffers,
                           work_sum_buffer_slots);
}

static AssignStripedRunResult run_assign_blocked_case(const WorkDistributionConfig&  config,
                                                      const std::vector<int>&        initial_work_sum,
                                                      int                            num_distribute,
                                                      const WorkDistributionBuffers* override_buffers      = nullptr,
                                                      std::size_t                    work_sum_buffer_slots = 0) {
    return run_assign_case(config, initial_work_sum, num_distribute, true, override_buffers,
                           work_sum_buffer_slots);
}

struct StateRunResult {
    spla::Status     status;
    std::vector<int> work_sum;
    int              available;
};

static StateRunResult run_state_case(const WorkDistributionConfig&  config,
                                     const std::vector<int>&        initial_work_sum,
                                     int                            op,
                                     int                            amount,
                                     const WorkDistributionBuffers* override_buffers      = nullptr,
                                     std::size_t                    work_sum_buffer_slots = 0) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t sum_slots        = work_sum_slots(config);
    const std::size_t allocation_slots = work_sum_buffer_slots == 0 ? sum_slots : work_sum_buffer_slots;

    std::vector<int>  host_work_sum(allocation_slots, 0);
    const std::size_t copy_count = std::min(initial_work_sum.size(), allocation_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        host_work_sum[i] = initial_work_sum[i];
    }

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    if (override_buffers != nullptr) {
        buffers = *override_buffers;
    }

    cl::Buffer work_sum_buffer(accelerator->get_context(),
                               CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                               allocation_slots * sizeof(int),
                               host_work_sum.data());
    cl::Buffer result_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, sizeof(int));

    StateRunResult run;
    run.available = -1;
    run.status    = run_state(queue, config, buffers, work_sum_buffer, result_buffer, op, amount);
    if (run.status == spla::Status::Ok) {
        run.work_sum.assign(sum_slots, 0);
        queue.enqueueReadBuffer(work_sum_buffer, CL_TRUE, 0, sum_slots * sizeof(int), run.work_sum.data());
        queue.enqueueReadBuffer(result_buffer, CL_TRUE, 0, sizeof(int), &run.available);
    }
    return run;
}

static std::vector<int> make_counts_for_layout(const WorkDistributionConfig& config,
                                               const std::vector<int>&       logical_counts) {
    const std::size_t count_slots = work_sum_slots(config) - 1u;
    std::vector<int>  result(count_slots, 0);
    const std::size_t copy_count = std::min(logical_counts.size(), count_slots);
    for (std::size_t i = 0; i < copy_count; ++i) {
        result[i] = logical_counts[i];
    }
    return result;
}

struct ConsumerRunResult {
    spla::Status                     status;
    std::vector<ReferenceAssignment> entries;
    int                              remaining;
};

static ConsumerRunResult run_consumer_case(const WorkDistributionConfig& config,
                                           const std::vector<int>&       logical_counts,
                                           int                           num_distribute) {
    auto* accelerator = spla::get_acc_cl();
    auto* allocator   = accelerator->get_alloc_tmp();
    auto& queue       = accelerator->get_queue_default();

    const std::size_t count_slots  = work_sum_slots(config) - 1u;
    const std::size_t stream_slots = work_offsets_slots(config);
    std::vector<int>  host_counts  = make_counts_for_layout(config, logical_counts);

    std::vector<int> host_slots(stream_slots, -1);
    std::vector<int> host_within(stream_slots, -1);
    int              host_remaining = -1;

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);

    cl::Buffer counts_buffer(accelerator->get_context(),
                             CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                             count_slots * sizeof(int),
                             host_counts.data());
    cl::Buffer slots_buffer(accelerator->get_context(),
                            CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                            stream_slots * sizeof(int),
                            host_slots.data());
    cl::Buffer within_buffer(accelerator->get_context(),
                             CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                             stream_slots * sizeof(int),
                             host_within.data());
    cl::Buffer result_buffer(accelerator->get_context(), CL_MEM_READ_WRITE, sizeof(int));

    ConsumerRunResult run;
    run.remaining = -1;
    run.status    = run_consumer_smoke(queue,
                                       config,
                                       buffers,
                                       counts_buffer,
                                       slots_buffer,
                                       within_buffer,
                                       result_buffer,
                                       num_distribute);
    if (run.status == spla::Status::Ok) {
        queue.enqueueReadBuffer(slots_buffer, CL_TRUE, 0, stream_slots * sizeof(int), host_slots.data());
        queue.enqueueReadBuffer(within_buffer, CL_TRUE, 0, stream_slots * sizeof(int), host_within.data());
        queue.enqueueReadBuffer(result_buffer, CL_TRUE, 0, sizeof(int), &host_remaining);
        run.entries.resize(stream_slots);
        for (std::size_t i = 0; i < stream_slots; ++i) {
            run.entries[i] = ReferenceAssignment{host_slots[i], host_within[i]};
        }
        run.remaining = host_remaining;
    }
    return run;
}

static std::vector<ReferenceAssignment> compact_reference(const WorkDistributionConfig& config,
                                                          const std::vector<int>&       logical_counts,
                                                          int                           num_distribute) {
    const std::vector<int> prefix = build_prefix(logical_counts);
    const int              limit  = std::min<int>(num_distribute, prefix.back());

    std::vector<ReferenceAssignment> result(work_offsets_slots(config), ReferenceAssignment{-1, -1});
    for (int q = 0; q < limit; ++q) {
        const int owner                     = owner_for(config, prefix, q);
        const int within                    = prefix[static_cast<std::size_t>(owner) + 1u] - q - 1;
        result[static_cast<std::size_t>(q)] = ReferenceAssignment{owner, within};
    }
    return result;
}

TEST(config, default_matches_galatic) {
    const WorkDistributionConfig config = from_work_split(WorkSplitConfig{});

    EXPECT_EQ(config.threads, 128u);
    EXPECT_EQ(config.elements_per_thread_in, 2u);
    EXPECT_EQ(config.max_elements_per_thread_out, 3u);
    EXPECT_EQ(config.block_in, 0u);
    EXPECT_EQ(config.block_out, 0u);
    EXPECT_EQ(work_sum_slots(config), 257u);
    EXPECT_EQ(work_offsets_slots(config), 384u);
    EXPECT_EQ(scan_sum_pow2(config), 256u);
    EXPECT_EQ(scan_max_pow2(config), 512u);
    EXPECT_EQ(local_memory_bytes(config), 5812u);
    EXPECT_EQ(validate_config(config), spla::Status::Ok);
}

TEST(config, merge_variants) {
    const WorkDistributionConfig simple = make_config(128u, 2u, 4u);
    EXPECT_EQ(work_sum_slots(simple), 257u);
    EXPECT_EQ(work_offsets_slots(simple), 512u);
    EXPECT_EQ(scan_sum_pow2(simple), 256u);
    EXPECT_EQ(scan_max_pow2(simple), 512u);

    const WorkDistributionConfig max_chunks = make_config(128u, 1u, 4u);
    EXPECT_EQ(work_sum_slots(max_chunks), 129u);
    EXPECT_EQ(work_offsets_slots(max_chunks), 512u);
    EXPECT_EQ(scan_sum_pow2(max_chunks), 128u);
    EXPECT_EQ(scan_max_pow2(max_chunks), 512u);

    const WorkDistributionConfig generalized = make_config(128u, 2u, 4u);
    EXPECT_EQ(work_sum_slots(generalized), work_sum_slots(simple));
    EXPECT_EQ(work_offsets_slots(generalized), work_offsets_slots(simple));
    EXPECT_EQ(scan_sum_pow2(generalized), scan_sum_pow2(simple));
    EXPECT_EQ(scan_max_pow2(generalized), scan_max_pow2(simple));
}

TEST(config, rejects_invalid) {
    const WorkDistributionConfig base = make_config(4u, 2u, 3u);
    const WorkDistributionLimits default_limits{};
    ASSERT_EQ(validate_config(base, default_limits), spla::Status::Ok);

    EXPECT_EQ(validate_config(make_config(0u, 2u, 3u), default_limits), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(make_config(3u, 2u, 3u), default_limits), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(make_config(4u, 0u, 3u), default_limits), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(make_config(4u, 2u, 0u), default_limits), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(make_config(4u, 2u, 3u, 2u, 0u), default_limits), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(base, WorkDistributionLimits{2u, std::numeric_limits<std::size_t>::max(), 32u}),
              spla::Status::InvalidArgument);
    EXPECT_EQ(validate_config(base, WorkDistributionLimits{4u, 1u, 32u}), spla::Status::InvalidArgument);

    WorkSplitConfig inconsistent;
    inconsistent.threads        = 3u;
    inconsistent.nnz_per_thread = 0u;
    EXPECT_EQ(validate_config(from_work_split(inconsistent), default_limits), spla::Status::InvalidArgument);

    WorkDistributionBuffers buffers;
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::InvalidArgument);

    int fake_allocator     = 0;
    buffers.allocator      = reinterpret_cast<spla::CLAlloc*>(&fake_allocator);
    buffers.num_distribute = -1;
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::InvalidArgument);

    buffers.num_distribute          = 0;
    buffers.work_sum_bytes          = work_sum_slots(base) * sizeof(int) - 1u;
    buffers.work_element_out_bytes  = work_offsets_slots(base) * sizeof(int);
    buffers.within_element_id_bytes = work_offsets_slots(base) * sizeof(int);
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::InvalidArgument);

    buffers.work_sum_bytes         = work_sum_slots(base) * sizeof(int);
    buffers.work_element_out_bytes = work_offsets_slots(base) * sizeof(int) - 1u;
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::InvalidArgument);

    buffers.work_element_out_bytes  = work_offsets_slots(base) * sizeof(int);
    buffers.within_element_id_bytes = work_offsets_slots(base) * sizeof(int) - 1u;
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::InvalidArgument);

    buffers.within_element_id_bytes = work_offsets_slots(base) * sizeof(int);
    EXPECT_EQ(validate_buffers(base, buffers), spla::Status::Ok);
}

TEST(reference, initialize_prefix) {
    const WorkDistributionConfig config = make_config(4u, 2u, 3u);

    EXPECT_EQ(build_prefix({}), std::vector<int>({0}));
    EXPECT_EQ(build_prefix({0, 0, 0}), std::vector<int>({0, 0, 0, 0}));
    EXPECT_EQ(build_prefix({5}), std::vector<int>({0, 5}));
    EXPECT_EQ(build_prefix({2, 0, 3, 1}), std::vector<int>({0, 2, 2, 5, 6}));

    const std::vector<int> counts = {2, 0, 3, 1, 2, 2, 2, 1};
    const std::vector<int> prefix = build_prefix(counts);
    for (std::size_t i = 0; i < counts.size(); ++i) {
        EXPECT_EQ(prefix[i + 1u] - prefix[i], counts[i]);
    }
    EXPECT_EQ(static_cast<std::size_t>(prefix.size()), work_sum_slots(config));
}

TEST(reference, owner_mapping) {
    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       counts = {0, 2, 0, 3, 0, 1, 0, 0};
    const std::vector<int>       prefix = build_prefix(counts);
    const std::vector<int>       starts = build_start_map(config, prefix);

    ASSERT_EQ(prefix, std::vector<int>({0, 0, 2, 2, 5, 5, 6, 6, 6}));
    EXPECT_EQ(starts,
              std::vector<int>({1, -1, 3, -1, -1, 5, -1, -1, -1, -1, -1, -1}));

    for (int q = 0; q < 12; ++q) {
        EXPECT_EQ(prefix_max_owner(starts, q), owner_for(config, prefix, q));
    }
    EXPECT_EQ(prefix_max_owner(starts, 0), 1);
    EXPECT_EQ(prefix_max_owner(starts, 2), 3);
    EXPECT_EQ(prefix_max_owner(starts, 5), 5);
    EXPECT_EQ(prefix_max_owner(starts, 11), 5);

    const std::vector<int> empty = build_prefix(std::vector<int>(8, 0));
    for (int q = 0; q < 12; ++q) {
        EXPECT_EQ(owner_for(config, empty, q), 0);
    }

    const std::vector<int> excluded        = build_prefix({4, 4, 4, 4, 0, 0, 0, 4});
    const std::vector<int> excluded_starts = build_start_map(config, excluded);
    EXPECT_EQ(excluded[3], 12);
    EXPECT_EQ(excluded.back(), 20);
    EXPECT_EQ(excluded_starts[8], 2);
    EXPECT_EQ(excluded_starts[11], -1);
    EXPECT_EQ(prefix_max_owner(excluded_starts, 11), 2);

    for (uint tid = 0; tid < config.threads; ++tid) {
        for (uint j = 0; j < config.max_elements_per_thread_out; ++j) {
            const int q_striped = static_cast<int>(tid + j * config.threads);
            const int q_blocked = static_cast<int>(config.max_elements_per_thread_out * tid + j);
            EXPECT_EQ(prefix_max_owner(starts, q_striped), owner_for(config, prefix, q_striped));
            EXPECT_EQ(prefix_max_owner(starts, q_blocked), owner_for(config, prefix, q_blocked));
        }
    }
}

TEST(reference, consume_prefix) {
    const std::vector<int> prefix = {0, 2, 2, 5, 7, 9, 11, 12};

    EXPECT_EQ(consume_prefix(prefix, 0), prefix);
    EXPECT_EQ(consume_prefix(prefix, 5), std::vector<int>({0, 0, 0, 0, 2, 4, 6, 7}));
    EXPECT_EQ(consume_prefix(prefix, 12), std::vector<int>(8, 0));
    EXPECT_EQ(consume_prefix(prefix, 20), std::vector<int>(8, 0));
    EXPECT_EQ(consume_prefix(consume_prefix(prefix, 7), 5), consume_prefix(prefix, 12));

    const ReferenceResult striped = assign_reference(make_config(4u, 2u, 3u), {2, 0, 3, 1, 2, 2, 2, 1}, 7, false);
    EXPECT_EQ(striped.out_elements, std::vector<uint>({2, 2, 2, 1}));
    EXPECT_EQ(striped.entries[0].slot, 0);
    EXPECT_EQ(striped.entries[0].within, 1);
    EXPECT_EQ(striped.entries[1].slot, 2);
    EXPECT_EQ(striped.entries[1].within, 0);
    EXPECT_EQ(striped.entries[10].slot, -1);
    EXPECT_EQ(striped.entries[10].within, -1);
}

TEST(scan_sum, all_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       counts(8, 0);
    const ScanRunResult          run = run_scan_case(config, counts, 8u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, build_prefix(counts));
}

TEST(scan_sum, single_one) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    std::vector<int>             counts(8, 0);
    counts.back()           = 1;
    const ScanRunResult run = run_scan_case(config, counts, 8u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>({0, 0, 0, 0, 0, 0, 0, 0, 1}));
}

TEST(scan_sum, blocked_example) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       counts = {1, 0, 2, 1, 0, 3, 4, 0};
    const ScanRunResult          run    = run_scan_case(config, counts, 8u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>({0, 1, 1, 3, 4, 4, 7, 11, 11}));
}

TEST(scan_sum, e1) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(8u, 1u, 3u);
    const std::vector<int>       counts = {0, 2, 0, 1, 3, 0, 1, 2};
    const ScanRunResult          run    = run_scan_case(config, counts, 8u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>({0, 0, 2, 2, 3, 6, 6, 7, 9}));
}

TEST(scan_sum, non_power_of_two) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 3u, 3u);
    const std::vector<int>       counts = {1, 0, 2, 0, 3, 1, 0, 2, 0, 1, 1, 0};
    ASSERT_EQ(scan_sum_pow2(config), 16u);

    const ScanRunResult run = run_scan_case(config, counts, 12u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    ASSERT_EQ(run.output.size(), 13u);
    EXPECT_EQ(run.output, build_prefix(counts));
}

TEST(scan_sum, production) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = from_work_split(WorkSplitConfig{});
    std::vector<int>             counts;
    uint                         state = 12345u;
    for (uint i = 0; i < 256u; ++i) {
        state = state * 1664525u + 1013904223u;
        counts.push_back(static_cast<int>(state % 7u));
    }

    const ScanRunResult run = run_scan_case(config, counts, 256u);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, build_prefix(counts));
}

TEST(scan_sum, argument_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config  = make_config(4u, 2u, 3u);
    WorkDistributionBuffers      buffers = make_scan_buffers(spla::get_acc_cl()->get_alloc_tmp(), config);
    buffers.work_sum_bytes -= sizeof(int);
    EXPECT_EQ(run_scan_case(config, std::vector<int>(8, 1), 8u, &buffers).status, spla::Status::InvalidArgument);
    EXPECT_EQ(run_scan_case(config, std::vector<int>(8, 1), 9u).status, spla::Status::InvalidArgument);
    EXPECT_EQ(run_scan_case(make_config(3u, 2u, 3u), std::vector<int>(8, 1), 8u).status,
              spla::Status::InvalidArgument);
}

TEST(initialize, blockin_true) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 1u);
    const std::vector<int>       counts = {1, 0, 2, 1, 0, 3, 4, 0};
    const InitializeRunResult    run    = run_initialize_case(config, counts);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.work_sum, std::vector<int>({0, 1, 1, 3, 4, 4, 7, 11, 11}));
    EXPECT_EQ(run.thread_counts, std::vector<int>({1, 1, 3, 4, 4, 7, 11, 11}));
}

TEST(initialize, blockin_false_transpose) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 0u);
    const std::vector<int>       counts = {1, 0, 2, 1, 0, 3, 4, 0};
    const InitializeRunResult    run    = run_initialize_case(config, counts);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.work_sum, std::vector<int>({0, 1, 1, 3, 4, 4, 7, 11, 11}));
    EXPECT_EQ(run.thread_counts, std::vector<int>({1, 1, 3, 4, 4, 7, 11, 11}));
}

TEST(initialize, e1_layouts_identical) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<int>    counts  = {0, 2, 0, 1, 3, 0, 1, 2};
    const InitializeRunResult blocked = run_initialize_case(make_config(8u, 1u, 3u, 1u), counts);
    const InitializeRunResult striped = run_initialize_case(make_config(8u, 1u, 3u, 0u), counts);
    ASSERT_EQ(blocked.status, spla::Status::Ok);
    ASSERT_EQ(striped.status, spla::Status::Ok);
    EXPECT_EQ(blocked.work_sum, striped.work_sum);
    EXPECT_EQ(blocked.thread_counts, striped.thread_counts);
    EXPECT_EQ(blocked.work_sum, build_prefix(counts));
}

TEST(initialize, zero_counts) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 1u);
    const InitializeRunResult    run    = run_initialize_case(config, std::vector<int>(8, 0));
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.work_sum, std::vector<int>(9, 0));
    EXPECT_EQ(run.thread_counts, std::vector<int>(8, 0));
}

TEST(initialize, non_power_of_two_slots) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 3u, 3u, 1u);
    const std::vector<int>       counts = {1, 0, 2, 0, 3, 1, 0, 2, 0, 1, 1, 0};
    ASSERT_EQ(scan_sum_pow2(config), 16u);

    const InitializeRunResult run = run_initialize_case(config, counts);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.work_sum, build_prefix(counts));
    EXPECT_EQ(run.thread_counts, std::vector<int>({1, 1, 3, 3, 6, 7, 7, 9, 9, 10, 11, 11}));
}

TEST(initialize, buffer_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config  = make_config(4u, 2u, 3u, 1u);
    WorkDistributionBuffers      buffers = make_scan_buffers(spla::get_acc_cl()->get_alloc_tmp(), config);
    buffers.work_sum_bytes -= sizeof(int);

    EXPECT_EQ(run_initialize_case(config, std::vector<int>(8, 1), &buffers).status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_initialize_case(config, std::vector<int>(8, 1), nullptr, 7u).status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_initialize_case(make_config(4u, 2u, 3u, 2u), std::vector<int>(8, 1)).status,
              spla::Status::InvalidArgument);
}

TEST(max_scan, blocked_example) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       values = make_start_markers(
            work_offsets_slots(config), {{0u, 0}, {2u, 2}, {5u, 3}, {7u, 4}, {9u, 5}, {11u, 6}});
    const MaxScanRunResult run = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>({0, 0, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6}));
}

TEST(max_scan, all_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       values(work_offsets_slots(config), 0);
    const MaxScanRunResult       run = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>(work_offsets_slots(config), 0));
}

TEST(max_scan, single_start_at_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       values = make_start_markers(work_offsets_slots(config), {{0u, 0}});
    const MaxScanRunResult       run    = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, std::vector<int>(work_offsets_slots(config), 0));
}

TEST(max_scan, boundary_excluded) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::size_t            slots  = work_offsets_slots(config);
    const std::vector<int>       values = make_start_markers(slots + 1u, {{1u, 0}, {4u, 1}, {8u, 2}, {11u, 3}, {slots, 99}});
    const MaxScanRunResult       run    = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, build_prefix_max(std::vector<int>(values.begin(), values.begin() + slots)));
}

TEST(max_scan, m1) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(8u, 1u, 3u);
    const std::vector<int>       values = make_start_markers(work_offsets_slots(config), {{1u, 0}, {4u, 1}, {6u, 2}});
    const MaxScanRunResult       run    = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, build_prefix_max(values));
}

TEST(max_scan, non_power_of_two) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig small_config = make_config(4u, 2u, 3u);
    ASSERT_EQ(scan_max_pow2(small_config), 16u);
    const std::size_t small_slots = work_offsets_slots(small_config);
    std::vector<int>  small_values(scan_max_pow2(small_config), 1000000);
    small_values[0]                  = 0;
    small_values[2]                  = 1;
    small_values[5]                  = 2;
    small_values[9]                  = 3;
    small_values[11]                 = 4;
    const MaxScanRunResult small_run = run_max_scan_case(small_config, small_values);
    ASSERT_EQ(small_run.status, spla::Status::Ok);
    EXPECT_EQ(small_run.output, build_prefix_max(std::vector<int>(small_values.begin(),
                                                                  small_values.begin() + small_slots)));

    const WorkDistributionConfig large_config = make_config(128u, 2u, 3u);
    ASSERT_EQ(scan_max_pow2(large_config), 512u);
    const std::size_t large_slots = work_offsets_slots(large_config);
    std::vector<int>  large_values(scan_max_pow2(large_config), 1000000);
    for (std::size_t i = 0; i < large_slots; i += 5u) {
        large_values[i] = static_cast<int>(i / 5u);
    }
    const MaxScanRunResult large_run = run_max_scan_case(large_config, large_values);
    ASSERT_EQ(large_run.status, spla::Status::Ok);
    EXPECT_EQ(large_run.output, build_prefix_max(std::vector<int>(large_values.begin(),
                                                                  large_values.begin() + large_slots)));
}

TEST(max_scan, production_m4) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(128u, 2u, 4u);
    const std::size_t            slots  = work_offsets_slots(config);
    std::vector<int>             values(slots, 0);
    for (std::size_t i = 0; i < slots; ++i) {
        if (i % 17u == 0u) {
            values[i] = static_cast<int>(i / 17u);
        }
    }

    const MaxScanRunResult run = run_max_scan_case(config, values);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.output, build_prefix_max(values));
}

TEST(max_scan, buffer_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config  = make_config(4u, 2u, 3u);
    WorkDistributionBuffers      buffers = make_scan_buffers(spla::get_acc_cl()->get_alloc_tmp(), config);
    buffers.work_element_out_bytes -= sizeof(int);

    EXPECT_EQ(run_max_scan_case(config, std::vector<int>(work_offsets_slots(config), 1), &buffers).status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_max_scan_case(config, std::vector<int>(work_offsets_slots(config), 1), nullptr,
                                work_offsets_slots(config) - 1u)
                      .status,
              spla::Status::InvalidArgument);
    EXPECT_EQ(run_max_scan_case(make_config(4u, 2u, 3u, 2u), std::vector<int>(work_offsets_slots(config), 1)).status,
              spla::Status::InvalidArgument);
}

static void expect_assignments_equal(const std::vector<ReferenceAssignment>& actual,
                                     const std::vector<ReferenceAssignment>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i].slot, expected[i].slot) << "index " << i;
        EXPECT_EQ(actual[i].within, expected[i].within) << "index " << i;
    }
}

static std::vector<ReferenceAssignment> striped_stream(const std::vector<ReferenceAssignment>& entries,
                                                       uint                                    threads,
                                                       uint                                    elements,
                                                       uint                                    from,
                                                       uint                                    count) {
    std::vector<ReferenceAssignment> result;
    for (uint q = from; q < from + count; ++q) {
        const uint tid = q % threads;
        const uint j   = q / threads;
        result.push_back(entries[static_cast<std::size_t>(tid) * elements + j]);
    }
    return result;
}

static uint sum_out_elements(const std::vector<uint>& out_elements) {
    uint result = 0;
    for (uint value : out_elements) {
        result += value;
    }
    return result;
}

TEST(assign_striped, full_distribution) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    ASSERT_EQ(prefix, std::vector<int>({0, 2, 2, 5, 7, 9, 11, 12, 12}));

    const AssignStripedRunResult run = run_assign_striped_case(config, prefix, 12);
    const ReferenceResult        ref = assign_reference_from_prefix(config, prefix, 12, false);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, ref.entries);
    EXPECT_EQ(run.out_elements, std::vector<uint>({3u, 3u, 3u, 3u}));
    EXPECT_EQ(run.work_sum, std::vector<int>(work_sum_slots(config), 0));
}

TEST(assign_striped, partial_distribution) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const AssignStripedRunResult run    = run_assign_striped_case(config, prefix, 7);
    const ReferenceResult        ref    = assign_reference_from_prefix(config, prefix, 7, false);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, ref.entries);
    EXPECT_EQ(run.out_elements, std::vector<uint>({2u, 2u, 2u, 1u}));
    EXPECT_EQ(run.work_sum, std::vector<int>({0, 0, 0, 0, 0, 2, 4, 5, 5}));
}

TEST(assign_striped, zero_total) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix(std::vector<int>(8, 0));
    const AssignStripedRunResult run    = run_assign_striped_case(config, prefix, 12);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries,
                             std::vector<ReferenceAssignment>(work_offsets_slots(config), {-1, -1}));
    EXPECT_EQ(run.out_elements, std::vector<uint>(4u, 0u));
    EXPECT_EQ(sum_out_elements(run.out_elements), 0u);
    EXPECT_EQ(run.work_sum, prefix);
}

TEST(assign_striped, total_below_capacity) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({1, 0, 2, 0, 1, 0, 1, 0});
    ASSERT_EQ(prefix.back(), 5);

    const AssignStripedRunResult run = run_assign_striped_case(config, prefix, 99);
    const ReferenceResult        ref = assign_reference_from_prefix(config, prefix, 99, false);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, ref.entries);
    EXPECT_EQ(run.out_elements, std::vector<uint>({2u, 1u, 1u, 1u}));
    EXPECT_EQ(run.work_sum, std::vector<int>(work_sum_slots(config), 0));
}

TEST(assign_striped, total_above_capacity_two_calls) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({3, 2, 2, 2, 2, 2, 2, 2});
    ASSERT_EQ(prefix.back(), 17);

    const AssignStripedRunResult first     = run_assign_striped_case(config, prefix, 12);
    const ReferenceResult        ref_first = assign_reference_from_prefix(config, prefix, 12, false);
    ASSERT_EQ(first.status, spla::Status::Ok);
    expect_assignments_equal(first.entries, ref_first.entries);
    EXPECT_EQ(first.work_sum, consume_prefix(prefix, 12));

    const AssignStripedRunResult second     = run_assign_striped_case(config, first.work_sum, 12);
    const ReferenceResult        ref_second = assign_reference_from_prefix(config, first.work_sum, 12, false);
    ASSERT_EQ(second.status, spla::Status::Ok);
    expect_assignments_equal(second.entries, ref_second.entries);
    EXPECT_EQ(second.work_sum, consume_prefix(first.work_sum, 12));

    std::vector<ReferenceAssignment> expected      = striped_stream(ref_first.entries, config.threads,
                                                                    config.max_elements_per_thread_out, 0u, 12u);
    std::vector<ReferenceAssignment> expected_tail = striped_stream(ref_second.entries, config.threads,
                                                                    config.max_elements_per_thread_out, 0u, 5u);
    expected.insert(expected.end(), expected_tail.begin(), expected_tail.end());

    std::vector<ReferenceAssignment> actual      = striped_stream(first.entries, config.threads,
                                                                  config.max_elements_per_thread_out, 0u, 12u);
    std::vector<ReferenceAssignment> actual_tail = striped_stream(second.entries, config.threads,
                                                                  config.max_elements_per_thread_out, 0u, 5u);
    actual.insert(actual.end(), actual_tail.begin(), actual_tail.end());
    expect_assignments_equal(actual, expected);
}

TEST(assign_striped, reverse_within) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({4, 0, 0, 0, 0, 0, 0, 0});
    const AssignStripedRunResult run    = run_assign_striped_case(config, prefix, 4);
    ASSERT_EQ(run.status, spla::Status::Ok);
    for (uint q = 0; q < 4u; ++q) {
        EXPECT_EQ(run.entries[static_cast<std::size_t>(q % config.threads) * config.max_elements_per_thread_out]
                          .within,
                  3 - static_cast<int>(q));
    }
}

TEST(assign_striped, zero_num_distribute) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const AssignStripedRunResult run    = run_assign_striped_case(config, prefix, 0);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries,
                             std::vector<ReferenceAssignment>(work_offsets_slots(config), {-1, -1}));
    EXPECT_EQ(run.out_elements, std::vector<uint>(4u, 0u));
    EXPECT_EQ(run.work_sum, prefix);
}

TEST(assign_striped, buffer_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config    = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix    = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    auto*                        allocator = spla::get_acc_cl()->get_alloc_tmp();

    WorkDistributionBuffers buffers = make_scan_buffers(allocator, config);
    buffers.work_element_out_bytes -= sizeof(int);
    EXPECT_EQ(run_assign_striped_case(config, prefix, 7, &buffers).status, spla::Status::InvalidArgument);

    buffers = make_scan_buffers(allocator, config);
    buffers.within_element_id_bytes -= sizeof(int);
    EXPECT_EQ(run_assign_striped_case(config, prefix, 7, &buffers).status, spla::Status::InvalidArgument);

    EXPECT_EQ(run_assign_striped_case(config, prefix, -1).status, spla::Status::InvalidArgument);
    EXPECT_EQ(run_assign_striped_case(config, prefix, 7, nullptr, work_sum_slots(config) - 1u).status,
              spla::Status::InvalidArgument);
}

TEST(assign_blocked, full_distribution) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 0u, 1u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const AssignStripedRunResult run    = run_assign_blocked_case(config, prefix, 12);
    const ReferenceResult        ref    = assign_reference_from_prefix(config, prefix, 12, true);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, ref.entries);
    EXPECT_EQ(run.out_elements, std::vector<uint>({3u, 3u, 3u, 3u}));
    EXPECT_EQ(run.work_sum, std::vector<int>(work_sum_slots(config), 0));
}

TEST(assign_blocked, partial_distribution) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 0u, 1u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const AssignStripedRunResult run    = run_assign_blocked_case(config, prefix, 7);
    const ReferenceResult        ref    = assign_reference_from_prefix(config, prefix, 7, true);
    const ReferenceResult        full   = assign_reference_from_prefix(config, prefix, 12, true);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, full.entries);
    EXPECT_EQ(run.out_elements, ref.out_elements);
    EXPECT_EQ(run.work_sum, consume_prefix(prefix, 7));
}

TEST(assign_blocked, zero_total) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig     config = make_config(4u, 2u, 3u, 0u, 1u);
    const std::vector<int>           prefix = build_prefix(std::vector<int>(8, 0));
    const AssignStripedRunResult     run    = run_assign_blocked_case(config, prefix, 12);
    std::vector<ReferenceAssignment> expected;
    for (int q = 0; q < static_cast<int>(work_offsets_slots(config)); ++q) {
        expected.push_back({0, -q - 1});
    }
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, expected);
    EXPECT_EQ(run.out_elements, std::vector<uint>(4u, 0u));
    EXPECT_EQ(run.work_sum, prefix);
}

TEST(assign_blocked, reverse_within) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u, 0u, 1u);
    const std::vector<int>       prefix = build_prefix({4, 0, 0, 0, 0, 0, 0, 0});
    const AssignStripedRunResult run    = run_assign_blocked_case(config, prefix, 4);
    ASSERT_EQ(run.status, spla::Status::Ok);
    for (int q = 0; q < 4; ++q) {
        EXPECT_EQ(run.entries[static_cast<std::size_t>(q)].within, 3 - q);
    }
}

TEST(assign_blocked, equivalence_with_striped) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig striped_config = make_config(4u, 2u, 3u, 0u, 0u);
    const WorkDistributionConfig blocked_config = make_config(4u, 2u, 3u, 0u, 1u);
    const std::vector<int>       prefix         = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const AssignStripedRunResult striped        = run_assign_striped_case(striped_config, prefix, 7);
    const AssignStripedRunResult blocked        = run_assign_blocked_case(blocked_config, prefix, 7);
    ASSERT_EQ(striped.status, spla::Status::Ok);
    ASSERT_EQ(blocked.status, spla::Status::Ok);

    const std::vector<ReferenceAssignment> striped_stream_values =
            striped_stream(striped.entries, striped_config.threads, striped_config.max_elements_per_thread_out, 0u,
                           7u);
    for (int q = 0; q < 7; ++q) {
        EXPECT_EQ(blocked.entries[static_cast<std::size_t>(q)].slot, striped_stream_values[static_cast<std::size_t>(q)].slot);
        EXPECT_EQ(blocked.entries[static_cast<std::size_t>(q)].within,
                  striped_stream_values[static_cast<std::size_t>(q)].within);
    }
    EXPECT_EQ(blocked.work_sum, striped.work_sum);
}

TEST(state, available_after_initialize) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const InitializeRunResult    init   = run_initialize_case(config, {2, 0, 3, 2, 2, 2, 1, 0});
    ASSERT_EQ(init.status, spla::Status::Ok);

    const StateRunResult available = run_state_case(config, init.work_sum, WORK_STATE_AVAILABLE, 0);
    ASSERT_EQ(available.status, spla::Status::Ok);
    EXPECT_EQ(available.available, 12);
    EXPECT_EQ(available.work_sum, init.work_sum);
}

TEST(state, remove_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const StateRunResult         run    = run_state_case(config, prefix, WORK_STATE_REMOVE, 0);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.work_sum, prefix);
}

TEST(state, remove_exact_and_above_total) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const StateRunResult         exact  = run_state_case(config, prefix, WORK_STATE_REMOVE, 5);
    ASSERT_EQ(exact.status, spla::Status::Ok);
    EXPECT_EQ(exact.work_sum, std::vector<int>({0, 0, 0, 0, 2, 4, 6, 7, 7}));

    const StateRunResult above = run_state_case(config, exact.work_sum, WORK_STATE_REMOVE, 20);
    ASSERT_EQ(above.status, spla::Status::Ok);
    EXPECT_EQ(above.work_sum, std::vector<int>(work_sum_slots(config), 0));

    const StateRunResult idempotent = run_state_case(config, above.work_sum, WORK_STATE_REMOVE, 20);
    ASSERT_EQ(idempotent.status, spla::Status::Ok);
    EXPECT_EQ(idempotent.work_sum, above.work_sum);
}

TEST(state, remove_before_assign) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config  = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix  = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const StateRunResult         removed = run_state_case(config, prefix, WORK_STATE_REMOVE, 5);
    ASSERT_EQ(removed.status, spla::Status::Ok);

    const AssignStripedRunResult run = run_assign_case(config, removed.work_sum, 12, false);
    const ReferenceResult        ref = assign_reference_from_prefix(config, removed.work_sum, 12, false);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, ref.entries);
    EXPECT_EQ(run.work_sum, consume_prefix(removed.work_sum, 12));
}

TEST(state, repeated_assign_until_empty) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config  = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix  = build_prefix({3, 2, 2, 2, 2, 2, 2, 2});
    const StateRunResult         initial = run_state_case(config, prefix, WORK_STATE_AVAILABLE, 0);
    ASSERT_EQ(initial.status, spla::Status::Ok);
    EXPECT_EQ(initial.available, 17);

    const AssignStripedRunResult first       = run_assign_case(config, prefix, 12, false);
    const StateRunResult         after_first = run_state_case(config, first.work_sum, WORK_STATE_AVAILABLE, 0);
    ASSERT_EQ(first.status, spla::Status::Ok);
    ASSERT_EQ(after_first.status, spla::Status::Ok);
    EXPECT_EQ(after_first.available, 5);

    const AssignStripedRunResult second       = run_assign_case(config, first.work_sum, 12, false);
    const StateRunResult         after_second = run_state_case(config, second.work_sum, WORK_STATE_AVAILABLE, 0);
    ASSERT_EQ(second.status, spla::Status::Ok);
    ASSERT_EQ(after_second.status, spla::Status::Ok);
    EXPECT_EQ(after_second.available, 0);

    const ReferenceResult            ref_first  = assign_reference_from_prefix(config, prefix, 12, false);
    const ReferenceResult            ref_second = assign_reference_from_prefix(config, first.work_sum, 12, false);
    std::vector<ReferenceAssignment> expected =
            striped_stream(ref_first.entries, config.threads, config.max_elements_per_thread_out, 0u, 12u);
    std::vector<ReferenceAssignment> expected_tail =
            striped_stream(ref_second.entries, config.threads, config.max_elements_per_thread_out, 0u, 5u);
    expected.insert(expected.end(), expected_tail.begin(), expected_tail.end());

    std::vector<ReferenceAssignment> actual =
            striped_stream(first.entries, config.threads, config.max_elements_per_thread_out, 0u, 12u);
    std::vector<ReferenceAssignment> actual_tail =
            striped_stream(second.entries, config.threads, config.max_elements_per_thread_out, 0u, 5u);
    actual.insert(actual.end(), actual_tail.begin(), actual_tail.end());
    expect_assignments_equal(actual, expected);
}

TEST(state, explicit_barrier_contract) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const std::vector<int>       prefix = build_prefix({2, 0, 3, 2, 2, 2, 1, 0});
    const StateRunResult         run    = run_state_case(config, prefix, WORK_STATE_REMOVE_AND_AVAILABLE, 5);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.available, 7);
    EXPECT_EQ(run.work_sum, std::vector<int>({0, 0, 0, 0, 2, 4, 6, 7, 7}));
    EXPECT_EQ(run_state_case(config, prefix, WORK_STATE_REMOVE, -1).status, spla::Status::InvalidArgument);
}

TEST(consumer, smoke_production_config) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const WorkDistributionConfig config = make_config(128u, 2u, 3u);
    const std::vector<int>       above  = std::vector<int>(256u, 2);
    const ConsumerRunResult      run    = run_consumer_case(config, above, 384);
    ASSERT_EQ(run.status, spla::Status::Ok);
    expect_assignments_equal(run.entries, compact_reference(config, above, 384));
    EXPECT_EQ(run.remaining, 128);

    std::vector<int> below(256u, 0);
    for (std::size_t i = 0; i < below.size(); i += 3u) {
        below[i] = 1;
    }
    const ConsumerRunResult partial = run_consumer_case(config, below, 384);
    ASSERT_EQ(partial.status, spla::Status::Ok);
    expect_assignments_equal(partial.entries, compact_reference(config, below, 384));
    EXPECT_EQ(partial.remaining, 0);
}

TEST(consumer, smoke_layout_variants) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<int> logical_counts = {2, 0, 3, 2, 2, 2, 1, 0};
    ConsumerRunResult      baseline{spla::Status::InvalidArgument, {}, -1};
    for (uint block_in = 0; block_in <= 1u; ++block_in) {
        for (uint block_out = 0; block_out <= 1u; ++block_out) {
            const WorkDistributionConfig config = make_config(4u, 2u, 3u, block_in, block_out);
            const ConsumerRunResult      run    = run_consumer_case(config, logical_counts, 7);
            ASSERT_EQ(run.status, spla::Status::Ok) << block_in << " " << block_out;
            expect_assignments_equal(run.entries, compact_reference(config, logical_counts, 7));
            EXPECT_EQ(run.remaining, 5) << block_in << " " << block_out;

            if (baseline.status == spla::Status::Ok) {
                expect_assignments_equal(run.entries, baseline.entries);
                EXPECT_EQ(run.remaining, baseline.remaining);
            } else {
                baseline = run;
            }
        }
    }
}

TEST(consumer, include_reuse) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::string source = source_work_distribution;
    EXPECT_EQ(source.find("void wd_scan_sum("), source.rfind("void wd_scan_sum("));
    EXPECT_EQ(source.find("void wd_scan_max("), source.rfind("void wd_scan_max("));

    const WorkDistributionConfig config = make_config(4u, 2u, 3u);
    const ConsumerRunResult      run    = run_consumer_case(config, {2, 0, 3, 2, 2, 2, 1, 0}, 12);
    ASSERT_EQ(run.status, spla::Status::Ok);
    EXPECT_EQ(run.remaining, 0);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
