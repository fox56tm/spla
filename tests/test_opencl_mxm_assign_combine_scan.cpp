#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_alloc_linear.hpp>
#include <opencl/cl_mxm_assign_combine_scan.hpp>

#include <algorithm>
#include <cstdint>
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

template<typename T>
static cl::Buffer make_buffer(const cl::Context& context, const std::vector<T>& values, std::size_t slots = 0) {
    const std::size_t count = slots == 0 ? values.size() : slots;
    std::vector<T>    host(count, T{});
    std::copy(values.begin(), values.end(), host.begin());
    return cl::Buffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, count * sizeof(T), host.data());
}

static uint case_type(uint chunks,
                      uint max_rows,
                      uint config_max_elements,
                      uint config_max_chunks) {
    if ((chunks == 2u) && (max_rows < config_max_elements)) {
        return 0u;
    }
    if (((chunks & 0x7fffffffu) < config_max_chunks) && ((chunks & 0x40000000u) == 0u)) {
        return 1u;
    }
    return 2u;
}

static std::uint64_t case_field(uint bits) {
    return (std::uint64_t{1} << (bits - 1u)) - 1u;
}

static std::uint64_t case_add_mask(uint bits, uint num) {
    std::uint64_t mask = 0u;
    for (uint i = 0u; i < num; ++i) {
        mask |= case_field(bits) << (bits * i);
    }
    return mask;
}

static std::uint64_t case_generator(uint                     id,
                                    const std::vector<uint>& rows,
                                    const std::vector<uint>& max_per_row,
                                    const std::vector<uint>& chunk_counter,
                                    uint                     bits,
                                    uint                     num,
                                    uint                     offset,
                                    const AssignScanConfig&  config) {
    const uint row    = rows[id];
    const uint chunks = chunk_counter[row];
    const uint type   = case_type(chunks, max_per_row[row], config.merge_max_elements, config.max_merge_chunks);
    if ((type < offset) || (type >= offset + num)) {
        return 0u;
    }
    const std::uint64_t marker = (std::uint64_t{1} << (bits - 1u)) | 1u;
    return marker << (bits * (type - offset));
}

struct CaseReference {
    std::vector<uint> offsets;
    std::vector<uint> counters;
};

static CaseReference case_reference(const std::vector<uint>& rows,
                                    const std::vector<uint>& max_per_row,
                                    const std::vector<uint>& chunk_counter,
                                    uint                     bits,
                                    uint                     num,
                                    uint                     offset,
                                    const AssignScanConfig&  config) {
    CaseReference reference;
    reference.offsets.assign(static_cast<std::size_t>(3u) * rows.size() + 1u, 0xffffffffu);
    reference.counters.assign(4u, 0xffffffffu);

    const std::uint64_t add_mask = case_add_mask(bits, num);
    const std::uint64_t field    = case_field(bits);
    std::uint64_t       sum      = 0u;
    for (std::size_t id = 0u; id < rows.size(); ++id) {
        sum = (sum & add_mask) + case_generator(static_cast<uint>(id), rows, max_per_row, chunk_counter, bits, num,
                                                offset, config);
        if (id == rows.size() - 1u) {
            for (uint i = 0u; i < num; ++i) {
                if ((i + offset) < 3u) {
                    reference.counters[offset + i] = static_cast<uint>((sum >> (bits * i)) & field);
                }
            }
            reference.counters[3u]                                        = 0u;
            reference.offsets[static_cast<std::size_t>(3u) * rows.size()] = 0u;
        }

        uint type     = 0xffffffffu;
        uint position = 0u;
        for (uint i = 0u; i < num; ++i) {
            const std::uint64_t marker = std::uint64_t{1} << ((bits - 1u) + (bits * i));
            if ((sum & marker) != 0u) {
                type     = i;
                position = static_cast<uint>((sum >> (bits * i)) & field);
            }
        }
        if (type != 0xffffffffu) {
            reference.offsets[static_cast<std::size_t>(rows.size()) * (type + offset) + position - 1u] = rows[id];
        }
    }
    return reference;
}

static AssignRange combine_ranges(AssignRange a, AssignRange b, const AssignScanConfig& config) {
    if (a.begin == 0xffffffffu && a.count == 0u) {
        return b;
    }
    if (b.begin == 0xffffffffu && b.count == 0u) {
        return a;
    }
    if (a.end == b.begin && a.count + b.count < config.merge_max_elements &&
        b.end - a.begin < config.simple_merge_block_size) {
        return {a.begin, b.end, a.count + b.count};
    }
    return b;
}
static std::vector<AssignRange> cub_range_exclusive_scan(const std::vector<AssignRange>& input,
                                                         const AssignScanConfig&         config);

static std::vector<AssignRange> cub_range_scan(const std::vector<AssignRange>& input,
                                               const AssignScanConfig&         config) {
    const uint        n        = static_cast<uint>(input.size());
    const uint        threads  = 128u;
    const uint        items    = 15u;
    const uint        warps    = threads / 32u;
    const uint        tile     = threads * items;
    const uint        tiles    = (n + tile - 1u) / tile;
    const AssignRange identity = {0xffffffffu, 0xffffffffu, 0u};

    std::vector<AssignRange> tile_aggregates(tiles, identity);
    for (uint tile_id = 0u; tile_id < tiles; ++tile_id) {
        std::vector<AssignRange> aggregates(threads, identity);
        for (uint t = 0u; t < threads; ++t) {
            for (uint j = 0u; j < items; ++j) {
                const uint        id   = tile_id * tile + t * items + j;
                const AssignRange item = id < n ? input[id] : identity;
                aggregates[t]          = combine_ranges(aggregates[t], item, config);
            }
        }
        for (uint offset : {1u, 2u, 4u, 8u, 16u}) {
            std::vector<AssignRange> next = aggregates;
            for (uint t = 0u; t < threads; ++t) {
                if (t % 32u >= offset) {
                    next[t] = combine_ranges(aggregates[t - offset], aggregates[t], config);
                }
            }
            aggregates = std::move(next);
        }
        AssignRange aggregate = aggregates[31u];
        for (uint w = 1u; w < warps; ++w) {
            aggregate = combine_ranges(aggregate, aggregates[w * 32u + 31u], config);
        }
        tile_aggregates[tile_id] = aggregate;
    }

    const std::vector<AssignRange> tile_prefix =
            tiles == 1u ? std::vector<AssignRange>(1u, identity) : cub_range_exclusive_scan(tile_aggregates, config);
    std::vector<AssignRange> result(n, identity);
    for (uint tile_id = 0u; tile_id < tiles; ++tile_id) {
        std::vector<AssignRange> aggregates(threads, identity);
        for (uint t = 0u; t < threads; ++t) {
            for (uint j = 0u; j < items; ++j) {
                const uint        id   = tile_id * tile + t * items + j;
                const AssignRange item = id < n ? input[id] : identity;
                aggregates[t]          = combine_ranges(aggregates[t], item, config);
            }
        }
        for (uint offset : {1u, 2u, 4u, 8u, 16u}) {
            std::vector<AssignRange> next = aggregates;
            for (uint t = 0u; t < threads; ++t) {
                if (t % 32u >= offset) {
                    next[t] = combine_ranges(aggregates[t - offset], aggregates[t], config);
                }
            }
            aggregates = std::move(next);
        }

        std::vector<AssignRange> warp_prefix(warps, identity);
        AssignRange              aggregate = aggregates[31u];
        for (uint w = 1u; w < warps; ++w) {
            warp_prefix[w] = aggregate;
            aggregate      = combine_ranges(aggregate, aggregates[w * 32u + 31u], config);
        }

        for (uint t = 0u; t < threads; ++t) {
            const uint        lane   = t % 32u;
            const uint        warp   = t / 32u;
            const AssignRange local  = lane == 0u ? identity : aggregates[t - 1u];
            AssignRange       prefix = tile_prefix[tile_id];
            if (lane == 0u) {
                prefix = combine_ranges(prefix, warp_prefix[warp], config);
            } else {
                prefix = combine_ranges(prefix, combine_ranges(warp_prefix[warp], local, config), config);
            }
            for (uint j = 0u; j < items; ++j) {
                const uint id = tile_id * tile + t * items + j;
                if (id < n) {
                    prefix     = combine_ranges(prefix, input[id], config);
                    result[id] = prefix;
                }
            }
        }
    }
    return result;
}

static std::vector<AssignRange> cub_range_exclusive_scan(const std::vector<AssignRange>& input,
                                                         const AssignScanConfig&         config) {
    const std::vector<AssignRange> inclusive = cub_range_scan(input, config);
    std::vector<AssignRange>       result(input.size(), {0xffffffffu, 0xffffffffu, 0u});
    for (std::size_t i = 1u; i < input.size(); ++i) {
        result[i] = inclusive[i - 1u];
    }
    return result;
}

static std::vector<AssignRange> range_reference(const std::vector<uint>& row_ids,
                                                const std::vector<uint>& max_per_row,
                                                const AssignScanConfig&  config) {
    std::vector<AssignRange> input(row_ids.size());
    for (std::size_t i = 0u; i < row_ids.size(); ++i) {
        input[i] = {static_cast<uint>(i), static_cast<uint>(i) + 1u, max_per_row[row_ids[i]]};
    }
    return cub_range_scan(input, config);
}


TEST(OpenClAssignCombineScan, CaseOffsetsAllWidths) {
    ASSERT_TRUE(ensure_opencl());
    auto*               accelerator = spla::get_acc_cl();
    auto&               queue       = accelerator->get_queue_default();
    spla::CLAllocLinear allocator(8u * 1024u * 1024u);

    const uint             n = 400u;
    const AssignScanConfig config;
    std::vector<uint>      rows(n);
    std::vector<uint>      max_per_row(n);
    std::vector<uint>      chunk_counter(n);
    for (uint i = 0u; i < n; ++i) {
        rows[i]          = (i * 37u) % n;
        max_per_row[i]   = 1u + (i * 11u) % 63u;
        chunk_counter[i] = (i % 3u == 0u) ? 2u : (1u + (i % config.max_merge_chunks));
    }

    auto shared      = make_buffer(accelerator->get_context(), rows);
    auto max_rows    = make_buffer(accelerator->get_context(), max_per_row);
    auto counters_in = make_buffer(accelerator->get_context(), chunk_counter);

    const std::vector<std::tuple<uint, uint, uint>> variants = {{10u, 3u, 0u},
                                                                {21u, 3u, 0u},
                                                                {32u, 1u, 0u},
                                                                {32u, 1u, 1u},
                                                                {32u, 1u, 2u}};

    for (const auto& variant : variants) {
        const uint bits   = std::get<0>(variant);
        const uint num    = std::get<1>(variant);
        const uint offset = std::get<2>(variant);

        cl::Buffer offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                           (static_cast<std::size_t>(3u) * n + 1u) * sizeof(uint));
        cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));

        ASSERT_EQ(scan_case_offsets(queue, n, shared, max_rows, counters_in, offsets, counters, bits, num, offset,
                                    config, &allocator),
                  spla::Status::Ok);

        const CaseReference reference = case_reference(rows, max_per_row, chunk_counter, bits, num, offset, config);
        std::vector<uint>   device_offsets(reference.offsets.size());
        std::vector<uint>   device_counters(4u);
        queue.enqueueReadBuffer(offsets, CL_TRUE, 0, device_offsets.size() * sizeof(uint), device_offsets.data());
        queue.enqueueReadBuffer(counters, CL_TRUE, 0, device_counters.size() * sizeof(uint), device_counters.data());

        for (std::size_t i = 0u; i < reference.offsets.size(); ++i) {
            if (reference.offsets[i] != 0xffffffffu) {
                EXPECT_EQ(device_offsets[i], reference.offsets[i]) << "offset slot " << i << " bits " << bits << " offset " << offset;
            }
        }
        for (std::size_t i = 0u; i < reference.counters.size(); ++i) {
            if (reference.counters[i] != 0xffffffffu) {
                EXPECT_EQ(device_counters[i], reference.counters[i]) << "counter " << i << " bits " << bits
                                                                     << " offset " << offset;
            }
        }
        allocator.free_all();
    }
}

static void verify_assign_ranges(const std::vector<AssignRange>& ranges,
                                 const std::vector<uint>&        row_ids,
                                 const std::vector<uint>&        counts,
                                 const AssignScanConfig&         config) {
    const uint        n = static_cast<uint>(ranges.size());
    std::vector<uint> prefix(n + 1u, 0u);
    for (uint i = 0u; i < n; ++i) {
        prefix[i + 1u] = prefix[i] + counts[row_ids[i]];
    }
    for (uint i = 0u; i < n; ++i) {
        EXPECT_LE(ranges[i].begin, i) << " at " << i;
        EXPECT_EQ(ranges[i].end, i + 1u) << " at " << i;
        EXPECT_LT(ranges[i].end - ranges[i].begin, config.simple_merge_block_size) << " at " << i;
        EXPECT_LT(ranges[i].count, config.merge_max_elements) << " at " << i;
        EXPECT_EQ(ranges[i].count, prefix[i + 1u] - prefix[ranges[i].begin]) << " at " << i;
    }
}

TEST(OpenClAssignCombineScan, RangeAndMarkerScans) {
    ASSERT_TRUE(ensure_opencl());
    auto*               accelerator = spla::get_acc_cl();
    auto&               queue       = accelerator->get_queue_default();
    spla::CLAllocLinear allocator(8u * 1024u * 1024u);

    const uint             n = 700u;
    const AssignScanConfig config;
    std::vector<uint>      row_ids(n);
    std::vector<uint>      counts(n);
    for (uint i = 0u; i < n; ++i) {
        row_ids[i] = (i * 17u) % n;
        counts[i]  = 1u + (i % 7u);
    }

    auto       rows          = make_buffer(accelerator->get_context(), row_ids);
    auto       counts_buffer = make_buffer(accelerator->get_context(), counts);
    cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE,
                      (static_cast<std::size_t>(n) + 1u) * sizeof(AssignRange));

    ASSERT_EQ(scan_block_ranges(queue, n, rows, counts_buffer, rows, ranges, config, &allocator), spla::Status::Ok);

    std::vector<AssignRange> device_ranges(n);
    queue.enqueueReadBuffer(ranges, CL_TRUE, 0, n * sizeof(AssignRange), device_ranges.data());
    verify_assign_ranges(device_ranges, row_ids, counts, config);

    cl::Buffer block_offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                             (static_cast<std::size_t>(n) + 1u) * sizeof(uint));
    cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    ASSERT_EQ(scan_block_markers(queue, n, rows, rows, ranges, block_offsets, counters, config, &allocator),
              spla::Status::Ok);

    std::vector<uint> expected_block_offsets(n + 1u, 0u);
    uint              blocks = 0u;
    for (uint i = 0u; i < n; ++i) {
        if ((i == n - 1u) || (device_ranges[i].begin != device_ranges[i + 1u].begin)) {
            expected_block_offsets[++blocks] = i + 1u;
        }
    }
    std::vector<uint> device_block_offsets(n + 1u);
    std::vector<uint> device_counters(4u);
    queue.enqueueReadBuffer(block_offsets, CL_TRUE, 0, device_block_offsets.size() * sizeof(uint),
                            device_block_offsets.data());
    queue.enqueueReadBuffer(counters, CL_TRUE, 0, device_counters.size() * sizeof(uint), device_counters.data());
    EXPECT_EQ(device_block_offsets, expected_block_offsets);
    EXPECT_EQ(device_counters[3u], blocks);
}

TEST(OpenClAssignCombineScan, RangeScanAcrossTiles) {
    ASSERT_TRUE(ensure_opencl());
    auto*               accelerator = spla::get_acc_cl();
    auto&               queue       = accelerator->get_queue_default();
    spla::CLAllocLinear allocator(8u * 1024u * 1024u);

    const uint             n = 4000u;
    const AssignScanConfig config;
    std::vector<uint>      row_ids(n);
    std::vector<uint>      counts(n);
    for (uint i = 0u; i < n; ++i) {
        row_ids[i] = (i * 17u) % n;
        counts[i]  = 1u + (i % 7u);
    }

    auto       rows          = make_buffer(accelerator->get_context(), row_ids);
    auto       counts_buffer = make_buffer(accelerator->get_context(), counts);
    cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE,
                      (static_cast<std::size_t>(n) + 1u) * sizeof(AssignRange));

    ASSERT_EQ(scan_block_ranges(queue, n, rows, counts_buffer, rows, ranges, config, &allocator), spla::Status::Ok);

    std::vector<AssignRange> device_ranges(n);
    queue.enqueueReadBuffer(ranges, CL_TRUE, 0, n * sizeof(AssignRange), device_ranges.data());
    verify_assign_ranges(device_ranges, row_ids, counts, config);
}

TEST(OpenClAssignCombineScan, CarryAcrossWorkgroups) {
    ASSERT_TRUE(ensure_opencl());
    auto*               accelerator = spla::get_acc_cl();
    auto&               queue       = accelerator->get_queue_default();
    spla::CLAllocLinear allocator(8u * 1024u * 1024u);

    const uint        n = 1000u;
    std::vector<uint> values(n);
    for (uint i = 0u; i < n; ++i) {
        values[i] = (i * 13u) % 512u;
    }

    AssignScanPlan plan;
    plan.value   = AssignScanValue::UInt;
    plan.op_kind = 0;
    plan.mask    = "0xffffffffu";

    auto buffer = make_buffer(accelerator->get_context(), values);
    ASSERT_EQ(detail::assign_scan_inplace(queue, buffer, n, plan, &allocator), spla::Status::Ok);

    std::vector<uint> device_values(n);
    queue.enqueueReadBuffer(buffer, CL_TRUE, 0, n * sizeof(uint), device_values.data());
    std::vector<uint> expected(n);
    uint              sum  = 0u;
    uint              mask = 0xffffffffu;
    for (uint i = 0u; i < n; ++i) {
        expected[i] = sum;
        sum         = (sum & mask) + values[i];
    }
    EXPECT_EQ(device_values, expected);
}

TEST(OpenClAssignCombineScan, ExactSizeRangesBuffer) {
    ASSERT_TRUE(ensure_opencl());
    auto*               accelerator = spla::get_acc_cl();
    auto&               queue       = accelerator->get_queue_default();
    spla::CLAllocLinear allocator(8u * 1024u * 1024u);

    const uint             n = 256u;
    const AssignScanConfig config;
    std::vector<uint>      row_ids(n);
    std::vector<uint>      counts(n);
    for (uint i = 0u; i < n; ++i) {
        row_ids[i] = (i * 17u) % n;
        counts[i]  = 1u + (i % 7u);
    }

    auto rows          = make_buffer(accelerator->get_context(), row_ids);
    auto counts_buffer = make_buffer(accelerator->get_context(), counts);

    // Exact size n without + 1u padding
    cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE,
                      static_cast<std::size_t>(n) * sizeof(AssignRange));
    ASSERT_EQ(scan_block_ranges(queue, n, rows, counts_buffer, rows, ranges, config, &allocator), spla::Status::Ok);

    cl::Buffer block_offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                             (static_cast<std::size_t>(n) + 1u) * sizeof(uint));
    cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    ASSERT_EQ(scan_block_markers(queue, n, rows, rows, ranges, block_offsets, counters, config, &allocator),
              spla::Status::Ok);

    // Exact size n without + 1u padding for range_pairs (2u * sizeof(uint))
    cl::Buffer range_pairs(accelerator->get_context(), CL_MEM_READ_WRITE,
                           static_cast<std::size_t>(n) * 2u * sizeof(uint));
    ASSERT_EQ(scan_block_range_pairs(queue, n, rows, counts_buffer, rows, range_pairs, config, &allocator),
              spla::Status::Ok);
    ASSERT_EQ(scan_block_marker_pairs(queue, n, rows, rows, range_pairs, block_offsets, counters, config, &allocator),
              spla::Status::Ok);
}

TEST(OpenClAssignCombineScan, SingleWorkgroupFastPathZeroCarryAlloc) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();

    struct CountingAlloc final : public spla::CLAlloc {
        std::size_t alloc_calls = 0u;
        cl::Buffer  alloc(std::size_t) override {
            ++alloc_calls;
            return cl::Buffer();
        }
        void free(cl::Buffer) override {}
        void free_all() override {}
    };

    CountingAlloc          allocator;
    const AssignScanConfig config;

    // 1. In-place UInt & ULong single-workgroup scans (n = 1 and n = 256)
    for (const uint n : {1u, 256u}) {
        std::vector<uint> values(n);
        for (uint i = 0u; i < n; ++i) {
            values[i] = (i * 13u + 7u) % 512u;
        }
        AssignScanPlan plan;
        plan.value   = AssignScanValue::UInt;
        plan.op_kind = 0;
        plan.mask    = "0xffffffffu";

        auto buffer = make_buffer(accelerator->get_context(), values);
        ASSERT_EQ(detail::assign_scan_inplace(queue, buffer, n, plan, &allocator), spla::Status::Ok);
        EXPECT_EQ(allocator.alloc_calls, 0u);

        std::vector<uint> device_values(n);
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, n * sizeof(uint), device_values.data());
        uint sum = 0u;
        for (uint i = 0u; i < n; ++i) {
            EXPECT_EQ(device_values[i], sum) << "n=" << n << " i=" << i;
            sum += values[i];
        }
    }

    // 2. scan_case_offsets (n = 256, single workgroup)
    {
        const uint        n = 256u;
        std::vector<uint> shared_ids(n);
        std::vector<uint> max_per_row(n);
        std::vector<uint> chunk_counts(n);
        for (uint i = 0u; i < n; ++i) {
            shared_ids[i]   = i;
            max_per_row[i]  = (i % 3u == 0u) ? 64u : 512u;
            chunk_counts[i] = (i % 3u == 0u) ? 2u : 4u;
        }
        auto       shared      = make_buffer(accelerator->get_context(), shared_ids);
        auto       max_rows    = make_buffer(accelerator->get_context(), max_per_row);
        auto       counters_in = make_buffer(accelerator->get_context(), chunk_counts);
        cl::Buffer offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                           (static_cast<std::size_t>(3u) * n + 1u) * sizeof(uint));
        cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));

        ASSERT_EQ(scan_case_offsets(queue, n, shared, max_rows, counters_in, offsets, counters, 10u, 3u, 0u, config,
                                    &allocator),
                  spla::Status::Ok);
        EXPECT_EQ(allocator.alloc_calls, 0u);

        const CaseReference expected = case_reference(shared_ids, max_per_row, chunk_counts, 10u, 3u, 0u, config);
        std::vector<uint>   device_counters(4u);
        queue.enqueueReadBuffer(counters, CL_TRUE, 0, 4u * sizeof(uint), device_counters.data());
        EXPECT_EQ(device_counters, expected.counters);
    }

    // 3. scan_block_ranges / scan_block_range_pairs (n = 1920 = 128 * 15, single workgroup)
    //    and scan_block_markers / scan_block_marker_pairs (n = 256, single workgroup)
    {
        const uint        n = 1920u;
        std::vector<uint> row_ids(n);
        std::vector<uint> counts(n);
        for (uint i = 0u; i < n; ++i) {
            row_ids[i] = (i * 17u) % n;
            counts[i]  = 1u + (i % 7u);
        }
        auto       rows          = make_buffer(accelerator->get_context(), row_ids);
        auto       counts_buffer = make_buffer(accelerator->get_context(), counts);
        cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE,
                          static_cast<std::size_t>(n) * sizeof(AssignRange));
        cl::Buffer range_pairs(accelerator->get_context(), CL_MEM_READ_WRITE,
                               static_cast<std::size_t>(n) * 2u * sizeof(uint));

        ASSERT_EQ(scan_block_ranges(queue, n, rows, counts_buffer, rows, ranges, config, &allocator), spla::Status::Ok);
        ASSERT_EQ(scan_block_range_pairs(queue, n, rows, counts_buffer, rows, range_pairs, config, &allocator),
                  spla::Status::Ok);
        EXPECT_EQ(allocator.alloc_calls, 0u);

        std::vector<AssignRange> device_ranges(n);
        queue.enqueueReadBuffer(ranges, CL_TRUE, 0, n * sizeof(AssignRange), device_ranges.data());
        verify_assign_ranges(device_ranges, row_ids, counts, config);

        const uint m = 256u;
        cl::Buffer block_offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                                 (static_cast<std::size_t>(m) + 1u) * sizeof(uint));
        cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
        ASSERT_EQ(scan_block_markers(queue, m, rows, rows, ranges, block_offsets, counters, config, &allocator),
                  spla::Status::Ok);
        ASSERT_EQ(scan_block_marker_pairs(queue, m, rows, rows, range_pairs, block_offsets, counters, config,
                                          &allocator),
                  spla::Status::Ok);
        EXPECT_EQ(allocator.alloc_calls, 0u);
    }
}

SPLA_GTEST_MAIN_WITH_FINALIZE
