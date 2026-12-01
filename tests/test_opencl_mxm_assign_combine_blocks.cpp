#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_alloc_linear.hpp>
#include <opencl/cl_mxm_assign_combine_blocks.hpp>
#include <opencl/cl_mxm_assign_combine_scan.hpp>
#include <opencl/cl_mxm_temp_mem.hpp>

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

static AssignScanConfig to_scan_config(const AssignCombineConfig& config) {
    AssignScanConfig scan_config;
    scan_config.max_merge_chunks        = config.merge_max_chunks;
    scan_config.merge_max_elements      = config.merge_max_elements;
    scan_config.simple_merge_block_size = config.simple_merge_block_size;
    return scan_config;
}

struct FullReference {
    CaseReference            cases;
    std::vector<AssignRange> ranges;
    std::vector<uint>        offsets;
    std::vector<uint>        counters;
    uint                     combined_rows = 0u;
    uint                     blocks        = 0u;
};

static FullReference full_reference(const std::vector<uint>&   row_ids,
                                    const std::vector<uint>&   max_per_row,
                                    const std::vector<uint>&   chunk_counter,
                                    const AssignCombineConfig& config) {
    const AssignScanConfig scan_config = to_scan_config(config);
    FullReference          reference;
    const uint             n    = static_cast<uint>(row_ids.size());
    const uint             bits = n < (1u << 9u) - 1u ? 10u : (n < (1u << 20u) - 1u ? 21u : 32u);
    const uint             num  = bits == 32u ? 1u : 3u;
    reference.cases.offsets.assign(static_cast<std::size_t>(3u) * n + 1u, 0xffffffffu);
    reference.cases.counters.assign(4u, 0xffffffffu);

    for (uint offset = 0u; offset < (bits == 32u ? 3u : 1u); ++offset) {
        const CaseReference pass = case_reference(row_ids, max_per_row, chunk_counter, bits, num, offset, scan_config);
        for (std::size_t i = 0u; i < pass.offsets.size(); ++i) {
            if (pass.offsets[i] != 0xffffffffu) {
                reference.cases.offsets[i] = pass.offsets[i];
            }
        }
        for (uint i = 0u; i < 4u; ++i) {
            if (pass.counters[i] != 0xffffffffu) {
                reference.cases.counters[i] = pass.counters[i];
            }
        }
    }

    reference.combined_rows = reference.cases.counters[0u];
    std::vector<AssignRange> range_input(reference.combined_rows);
    for (uint i = 0u; i < reference.combined_rows; ++i) {
        const uint row = reference.cases.offsets[i];
        range_input[i] = {i, i + 1u, max_per_row[row]};
    }
    reference.ranges = cub_range_scan(range_input, scan_config);

    reference.offsets.assign(static_cast<std::size_t>(4u) * n + 2u, 0xffffffffu);
    std::copy(reference.cases.offsets.begin(), reference.cases.offsets.end(), reference.offsets.begin());
    for (uint i = 0u; i < reference.combined_rows; ++i) {
        if ((i == reference.combined_rows - 1u) ||
            (reference.ranges[i].begin != reference.ranges[i + 1u].begin)) {
            reference.offsets[static_cast<std::size_t>(3u) * n + 1u + reference.blocks] = i + 1u;
            ++reference.blocks;
        }
    }
    reference.counters     = reference.cases.counters;
    reference.counters[3u] = reference.blocks;
    return reference;
}

static void run_case(uint n, std::size_t arena_bytes, bool expect_zero_alloc = false) {
    ASSERT_TRUE(ensure_opencl());
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();

    struct CountingAlloc final : public spla::CLAlloc {
        explicit CountingAlloc(std::size_t bytes) : inner(bytes) {}
        spla::CLAllocLinear inner;
        std::size_t         alloc_calls = 0u;
        cl::Buffer          alloc(std::size_t size) override {
            ++alloc_calls;
            return inner.alloc(size);
        }
        void free(cl::Buffer buffer) override { inner.free(buffer); }
        void free_all() override { inner.free_all(); }
    };

    CountingAlloc             allocator(arena_bytes);
    const AssignCombineConfig config;
    const std::size_t         range_bytes = temp_mem_size_bytes(n);

    std::vector<uint> row_ids(n);
    std::vector<uint> max_per_row(n);
    std::vector<uint> chunk_counter(n);
    for (uint i = 0u; i < n; ++i) {
        row_ids[i]       = (i * 37u) % n;
        max_per_row[i]   = 1u + (i * 11u) % 63u;
        chunk_counter[i] = (i % 3u == 0u) ? 2u : (1u + (i % config.merge_max_chunks));
    }

    auto       rows         = make_buffer(accelerator->get_context(), row_ids);
    auto       max_rows     = make_buffer(accelerator->get_context(), max_per_row);
    auto       chunk_buffer = make_buffer(accelerator->get_context(), chunk_counter);
    cl::Buffer offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                       (static_cast<std::size_t>(3u) * n + 1u + n + 1u) * sizeof(uint));
    cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE, range_bytes);
    const uint fill = 0xffffffffu;
    queue.enqueueFillBuffer(offsets, fill, 0u, (static_cast<std::size_t>(3u) * n + 2u + n) * sizeof(uint));

    MergeCaseOffsets result;
    ASSERT_EQ(assign_combine_blocks(queue,
                                    n,
                                    ranges,
                                    range_bytes,
                                    rows,
                                    max_rows,
                                    chunk_buffer,
                                    offsets,
                                    counters,
                                    &allocator,
                                    config,
                                    result),
              spla::Status::Ok);

    const FullReference expected = full_reference(row_ids, max_per_row, chunk_counter, config);
    std::vector<uint>   device_offsets(expected.offsets.size());
    std::vector<uint>   device_counters(4u);
    queue.enqueueReadBuffer(offsets, CL_TRUE, 0, device_offsets.size() * sizeof(uint), device_offsets.data());
    queue.enqueueReadBuffer(counters, CL_TRUE, 0, device_counters.size() * sizeof(uint), device_counters.data());
    EXPECT_EQ(device_offsets, expected.offsets);
    EXPECT_EQ(device_counters, expected.counters);

    std::vector<uint> device_pairs(static_cast<std::size_t>(2u) * expected.combined_rows);
    queue.enqueueReadBuffer(ranges, CL_TRUE, 0, device_pairs.size() * sizeof(uint), device_pairs.data());
    for (uint i = 0u; i < expected.combined_rows; ++i) {
        EXPECT_EQ(device_pairs[2u * i], expected.ranges[i].begin) << "pair " << i;
        EXPECT_EQ(device_pairs[2u * i + 1u], expected.ranges[i].end) << "pair " << i;
    }

    EXPECT_EQ(result.shared_rows_simple, expected.counters[3u]);
    EXPECT_EQ(result.shared_rows_max_chunks, expected.counters[1u]);
    EXPECT_EQ(result.shared_rows_generalized, expected.counters[2u]);
    EXPECT_EQ(result.shared_rows_simple_rows, expected.counters[0u]);
    if (expect_zero_alloc) {
        EXPECT_EQ(allocator.alloc_calls, 0u);
    }
}

TEST(OpenClAssignCombineBlocks, SingleWorkgroupFastPathZeroCarryAlloc) {
    run_case(1u, 1024u, true);
    run_case(256u, 1024u, true);
}

TEST(OpenClAssignCombineBlocks, SmallWidth) {
    run_case(400u, 32u * 1024u * 1024u);
}

TEST(OpenClAssignCombineBlocks, MediumWidth) {
    run_case(1000u, 32u * 1024u * 1024u);
}

TEST(OpenClAssignCombineBlocks, LargeWidth) {
    run_case((1u << 20u), 256u * 1024u * 1024u);
}

TEST(OpenClAssignCombineBlocks, ZeroRows) {
    ASSERT_TRUE(ensure_opencl());
    auto*                     accelerator = spla::get_acc_cl();
    auto&                     queue       = accelerator->get_queue_default();
    spla::CLAllocLinear       allocator(1024u);
    const AssignCombineConfig config;
    cl::Buffer                rows(accelerator->get_context(), CL_MEM_READ_WRITE, sizeof(uint));
    cl::Buffer                counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer                offsets(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer                ranges(accelerator->get_context(), CL_MEM_READ_WRITE, 16u);
    MergeCaseOffsets          result{1u, 2u, 3u, 4u};
    ASSERT_EQ(assign_combine_blocks(queue, 0u, ranges, 0u, rows, rows, rows, offsets, counters, &allocator, config,
                                    result),
              spla::Status::Ok);
    EXPECT_EQ(result.shared_rows_simple, 0u);
    EXPECT_EQ(result.shared_rows_max_chunks, 0u);
    EXPECT_EQ(result.shared_rows_generalized, 0u);
    EXPECT_EQ(result.shared_rows_simple_rows, 0u);
}

TEST(OpenClAssignCombineBlocks, InvalidArguments) {
    ASSERT_TRUE(ensure_opencl());
    auto*                     accelerator = spla::get_acc_cl();
    auto&                     queue       = accelerator->get_queue_default();
    spla::CLAllocLinear       allocator(1024u);
    const AssignCombineConfig config;
    cl::Buffer                rows(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer                counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer                offsets(accelerator->get_context(), CL_MEM_READ_WRITE, 16u * sizeof(uint));
    cl::Buffer                ranges(accelerator->get_context(), CL_MEM_READ_WRITE, 16u);
    MergeCaseOffsets          result;

    EXPECT_EQ(assign_combine_blocks(queue, 4u, ranges, 0u, rows, rows, rows, offsets, counters, nullptr, config, result),
              spla::Status::InvalidArgument);
    AssignCombineConfig bad_config = config;
    bad_config.merge_max_chunks    = 0u;
    EXPECT_EQ(assign_combine_blocks(queue, 4u, ranges, 0u, rows, rows, rows, offsets, counters, &allocator, bad_config,
                                    result),
              spla::Status::InvalidArgument);
    cl::Buffer small(accelerator->get_context(), CL_MEM_READ_WRITE, sizeof(uint));
    EXPECT_EQ(assign_combine_blocks(queue, 4u, ranges, 0u, small, rows, rows, offsets, counters, &allocator, config,
                                    result),
              spla::Status::InvalidArgument);
}

TEST(OpenClAssignCombineBlocks, ExactNRangeBufferEvenN) {
    ASSERT_TRUE(ensure_opencl());
    auto*                     accelerator = spla::get_acc_cl();
    auto&                     queue       = accelerator->get_queue_default();
    spla::CLAllocLinear       allocator(32u * 1024u * 1024u);
    const AssignCombineConfig config;

    const uint        n           = 200u;// even n
    const std::size_t exact_bytes = static_cast<std::size_t>(n) * 2u * sizeof(uint);
    const std::size_t range_bytes = temp_mem_size_bytes(n);
    EXPECT_EQ(exact_bytes, range_bytes);

    std::vector<uint> row_ids(n);
    std::vector<uint> max_per_row(n);
    std::vector<uint> chunk_counter(n);
    for (uint i = 0u; i < n; ++i) {
        row_ids[i]       = (i * 37u) % n;
        max_per_row[i]   = 1u + (i * 11u) % 63u;
        chunk_counter[i] = (i % 3u == 0u) ? 2u : (1u + (i % config.merge_max_chunks));
    }

    auto       rows         = make_buffer(accelerator->get_context(), row_ids);
    auto       max_rows     = make_buffer(accelerator->get_context(), max_per_row);
    auto       chunk_buffer = make_buffer(accelerator->get_context(), chunk_counter);
    cl::Buffer offsets(accelerator->get_context(), CL_MEM_READ_WRITE,
                       (static_cast<std::size_t>(3u) * n + 1u + n + 1u) * sizeof(uint));
    cl::Buffer counters(accelerator->get_context(), CL_MEM_READ_WRITE, 4u * sizeof(uint));
    cl::Buffer ranges(accelerator->get_context(), CL_MEM_READ_WRITE, exact_bytes);
    const uint fill = 0xffffffffu;
    queue.enqueueFillBuffer(offsets, fill, 0u, (static_cast<std::size_t>(3u) * n + 2u + n) * sizeof(uint));

    MergeCaseOffsets result;
    ASSERT_EQ(assign_combine_blocks(queue,
                                    n,
                                    ranges,
                                    range_bytes,
                                    rows,
                                    max_rows,
                                    chunk_buffer,
                                    offsets,
                                    counters,
                                    &allocator,
                                    config,
                                    result),
              spla::Status::Ok);
    EXPECT_GT(result.shared_rows_simple + result.shared_rows_max_chunks + result.shared_rows_generalized, 0u);
}

SPLA_GTEST_MAIN_WITH_FINALIZE
