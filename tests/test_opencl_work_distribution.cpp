#include "test_common.hpp"

#include <opencl/cl_work_distribution.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using uint = spla::uint;

using namespace spla::cl_mxm;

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

static ReferenceResult assign_reference(const WorkDistributionConfig& config,
                                        const std::vector<int>&       counts,
                                        int                           num_distribute,
                                        bool                          blocked_out) {
    const std::vector<int> prefix = build_prefix(counts);
    const int              total  = std::min<int>(num_distribute, prefix.back());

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

static std::vector<int> consume_prefix(const std::vector<int>& prefix, int amount) {
    std::vector<int> consumed = prefix;
    for (std::size_t i = 1; i < consumed.size(); ++i) {
        consumed[i] = std::max(0, consumed[i] - amount);
    }
    return consumed;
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

SPLA_GTEST_MAIN
