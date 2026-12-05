#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_sort_and_combine.hpp>
#include <opencl/generated/auto_sort_and_combine_device.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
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
static cl::Buffer make_sort_input(cl::CommandQueue& queue, const std::vector<T>& values) {
    return cl::Buffer(queue.getInfo<CL_QUEUE_CONTEXT>(),
                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                      values.size() * sizeof(T),
                      const_cast<T*>(values.data()));
}

template<typename T>
static std::vector<T> read_sort_buffer(cl::CommandQueue& queue, cl::Buffer& buffer, std::size_t count) {
    std::vector<T> result(count);
    queue.enqueueReadBuffer(buffer, CL_TRUE, 0, count * sizeof(T), result.data());
    return result;
}

static const char kDeviceHelperKernelSource[] = R"(
__kernel void spla_sac_device_helper_test_kernel(__global const SacKey* g_keys_input,
                                                 __global const SAC_VALUE_TYPE* g_values_input,
                                                 __global SacKey* g_keys_output,
                                                 __global SAC_VALUE_TYPE* g_values_output,
                                                 __global uint* g_states_output,
                                                 __global uint* g_count_output,
                                                 const uint sort_bits) {
    const uint lid = get_local_id(0);
    SacKey     keys[SAC_ELEMENTS_PER_THREAD];
    SAC_VALUE_TYPE values[SAC_ELEMENTS_PER_THREAD];
    SacEntry   entries[SAC_ELEMENTS_PER_THREAD];

    for (uint i = 0u; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot = lid * SAC_ELEMENTS_PER_THREAD + i;
        keys[i]         = g_keys_input[slot];
        values[i]       = g_values_input[slot];
    }

    __local SacScratch scratch_storage;
    const uint count = spla_sac_sort_and_combine_entries(&scratch_storage, keys, values, entries, sort_bits, lid);
    if (lid == 0u) {
        g_count_output[0] = count;
    }
    for (uint i = 0u; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot  = lid * SAC_ELEMENTS_PER_THREAD + i;
        g_keys_output[slot]   = entries[i].index;
        g_values_output[slot] = entries[i].value;
        g_states_output[slot] = entries[i].state;
    }
}
)";

static SortAndCombineConfig make_sort_config(uint                    key_bits            = 32,
                                             uint                    threads             = 4,
                                             uint                    elements_per_thread = 4,
                                             uint                    sort_bits           = 0,
                                             SortAndCombineValueType value_type          = SortAndCombineValueType::Int) {
    SortAndCombineConfig config;
    config.key_bits            = key_bits;
    config.threads             = threads;
    config.elements_per_thread = elements_per_thread;
    config.sort_bits           = sort_bits == 0 && key_bits != 0 ? key_bits : sort_bits;
    config.value_type          = value_type;
    return config;
}

struct SortAndCombineFixture {
    std::vector<std::uint32_t> keys;
    std::vector<std::int32_t>  values;
};

static SortAndCombineFixture make_duplicate_boundary_fixture() {
    SortAndCombineFixture fixture;
    fixture.keys = {0x01u, 0x00u, 0x01u, 0x01u,
                    0x10u, 0x10u, 0x13u, 0x10u,
                    0x10u, 0x20u, 0x20u, 0x20u,
                    0x22u, 0x30u, ~std::uint32_t(0), 0x10u};
    fixture.values.resize(fixture.keys.size());
    for (std::size_t i = 0; i < fixture.values.size(); ++i) {
        fixture.values[i] = static_cast<std::int32_t>(i + 1u);
    }
    fixture.values[14] = 0;
    return fixture;
}

template<typename Key, typename Value>
struct SortRunResult {
    spla::Status       status;
    std::vector<Key>   keys;
    std::vector<Value> values;
};

template<typename Key, typename Value>
static SortRunResult<Key, Value> run_sort_case(const SortAndCombineConfig& config,
                                               const std::vector<Key>&     keys,
                                               const std::vector<Value>&   values) {
    auto* accelerator = spla::get_acc_cl();
    auto& queue       = accelerator->get_queue_default();

    const auto slots = sac_tile_slots(config);
    cl::Buffer keys_output(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, slots * sizeof(Key));
    cl::Buffer values_output(queue.getInfo<CL_QUEUE_CONTEXT>(), CL_MEM_READ_WRITE, slots * sizeof(Value));

    SortAndCombineSortBuffers buffers;
    buffers.keys_input    = make_sort_input(queue, keys);
    buffers.values_input  = make_sort_input(queue, values);
    buffers.keys_output   = keys_output;
    buffers.values_output = values_output;

    SortRunResult<Key, Value> result;
    result.status = sort_and_combine_sort(queue, config, buffers);
    if (result.status != spla::Status::Ok) {
        return result;
    }
    result.keys   = read_sort_buffer<Key>(queue, keys_output, slots);
    result.values = read_sort_buffer<Value>(queue, values_output, slots);
    return result;
}

template<typename Key>
static std::vector<std::size_t> stable_radix_indices(const std::vector<Key>& keys, uint sort_bits) {
    const auto               mask = sort_bits >= std::numeric_limits<Key>::digits
                                            ? static_cast<Key>(~Key(0))
                                            : static_cast<Key>((Key(1) << sort_bits) - Key(1));
    std::vector<std::size_t> indices(keys.size());
    std::iota(indices.begin(), indices.end(), 0u);
    std::stable_sort(indices.begin(), indices.end(), [&keys, mask](std::size_t a, std::size_t b) {
        return (keys[a] & mask) < (keys[b] & mask);
    });
    return indices;
}

template<typename Key, typename Value>
static void expect_sort_result(const SortAndCombineConfig&      config,
                               const std::vector<Key>&          keys,
                               const std::vector<Value>&        values,
                               const SortRunResult<Key, Value>& result) {
    ASSERT_EQ(result.status, spla::Status::Ok);

    const auto         indices = stable_radix_indices(keys, config.sort_bits);
    std::vector<Key>   expected_keys(keys.size());
    std::vector<Value> expected_values(values.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        expected_keys[i]   = keys[indices[i]];
        expected_values[i] = values[indices[i]];
    }
    EXPECT_EQ(result.keys, expected_keys);
    EXPECT_EQ(result.values, expected_values);
}

template<typename Key, typename Value>
struct CombineRunResult {
    spla::Status       status;
    std::vector<Key>   keys;
    std::vector<Value> values;
    std::vector<uint>  states;
    uint               count;
};

template<typename Key, typename Value>
struct CpuSacEntry {
    uint  state;
    Key   index;
    Value value;
};

template<typename Key, typename Value, typename Add>
static CpuSacEntry<Key, Value> cpu_combine_entries(const CpuSacEntry<Key, Value>& a,
                                                   const CpuSacEntry<Key, Value>& b,
                                                   uint                           col_bits,
                                                   Add                            add,
                                                   Value                          identity) {
    const bool  same_row     = (a.index >> col_bits) == (b.index >> col_bits);
    const bool  same_element = a.index == b.index;
    const uint  state        = (same_row ? (a.state & 0xfffefffeu) : (a.state & 0xfffeu)) + b.state;
    const Value value        = add(same_element ? a.value : identity, b.value);
    return {state, b.index, value};
}

template<typename Key, typename Value, typename Add>
static CombineRunResult<Key, Value> run_combine_case(const SortAndCombineConfig&          config,
                                                     const SortAndCombineCombineConfig&   combine_config,
                                                     const spla::ref_ptr<spla::OpBinary>& add_op,
                                                     const std::vector<Key>&              keys,
                                                     const std::vector<Value>&            values,
                                                     Add                                  add,
                                                     Value                                identity) {
    auto*      accelerator = spla::get_acc_cl();
    auto&      queue       = accelerator->get_queue_default();
    auto       context     = queue.getInfo<CL_QUEUE_CONTEXT>();
    const auto slots       = sac_tile_slots(config);

    cl::Buffer sorted_keys(context, CL_MEM_READ_WRITE, slots * sizeof(Key));
    cl::Buffer sorted_values(context, CL_MEM_READ_WRITE, slots * sizeof(Value));
    cl::Buffer combined_keys(context, CL_MEM_READ_WRITE, slots * sizeof(Key));
    cl::Buffer combined_values(context, CL_MEM_READ_WRITE, slots * sizeof(Value));
    cl::Buffer combined_states(context, CL_MEM_READ_WRITE, slots * sizeof(uint));
    cl::Buffer combined_count(context, CL_MEM_READ_WRITE, sizeof(uint));

    SortAndCombineSortBuffers sort_buffers;
    sort_buffers.keys_input    = make_sort_input(queue, keys);
    sort_buffers.values_input  = make_sort_input(queue, values);
    sort_buffers.keys_output   = sorted_keys;
    sort_buffers.values_output = sorted_values;

    SortAndCombineCombineBuffers combine_buffers;
    combine_buffers.keys_input    = sorted_keys;
    combine_buffers.values_input  = sorted_values;
    combine_buffers.keys_output   = combined_keys;
    combine_buffers.values_output = combined_values;
    combine_buffers.states_output = combined_states;
    combine_buffers.count_output  = combined_count;

    CombineRunResult<Key, Value> result;
    result.status = sort_and_combine_sort(queue, config, sort_buffers);
    if (result.status != spla::Status::Ok) {
        return result;
    }
    result.status = sort_and_combine_combine(queue, config, combine_config, add_op, combine_buffers);
    if (result.status != spla::Status::Ok) {
        return result;
    }
    result.keys   = read_sort_buffer<Key>(queue, combined_keys, slots);
    result.values = read_sort_buffer<Value>(queue, combined_values, slots);
    result.states = read_sort_buffer<uint>(queue, combined_states, slots);
    queue.enqueueReadBuffer(combined_count, CL_TRUE, 0, sizeof(uint), &result.count);
    return result;
}

template<typename Key, typename Value>
static CombineRunResult<Key, Value> run_device_helper_case(const SortAndCombineConfig&        config,
                                                           const SortAndCombineCombineConfig& combine_config,
                                                           const std::vector<Key>&            keys,
                                                           const std::vector<Value>&          values,
                                                           int                                force_has_subgroups        = -1,
                                                           int                                force_has_shuffle_relative = -1) {
    auto*      accelerator = spla::get_acc_cl();
    auto&      queue       = accelerator->get_queue_default();
    auto       context     = queue.getInfo<CL_QUEUE_CONTEXT>();
    const auto slots       = sac_tile_slots(config);

    cl::Buffer keys_input   = make_sort_input(queue, keys);
    cl::Buffer values_input = make_sort_input(queue, values);
    cl::Buffer keys_output(context, CL_MEM_READ_WRITE, slots * sizeof(Key));
    cl::Buffer values_output(context, CL_MEM_READ_WRITE, slots * sizeof(Value));
    cl::Buffer states_output(context, CL_MEM_READ_WRITE, slots * sizeof(uint));
    cl::Buffer count_output(context, CL_MEM_READ_WRITE, sizeof(uint));

    std::string            source = std::string(source_sort_and_combine_device) + kDeviceHelperKernelSource;
    spla::CLProgramBuilder builder;
    if (force_has_subgroups >= 0) {
        builder.add_define("SPLA_HAS_SUBGROUPS", force_has_subgroups);
    }
    if (force_has_shuffle_relative >= 0) {
        builder.add_define("SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE", force_has_shuffle_relative);
    }
    builder.set_name("sort_and_combine_device_helper_test")
            .add_define("SAC_KEY_BITS", static_cast<int>(config.key_bits))
            .add_define("SAC_THREADS", static_cast<int>(config.threads))
            .add_define("SAC_ELEMENTS_PER_THREAD", static_cast<int>(config.elements_per_thread))
            .add_define("SAC_COL_BITS", static_cast<int>(combine_config.col_bits))
            .add_define("LM_NUM_MEM_BANKS", static_cast<int>(accelerator->get_num_of_mem_banks()))
            .add_type("SAC_VALUE_TYPE", sac_resolve_value_type(config))
            .set_source(source.c_str())
            .acquire();

    auto kernel = builder.make_kernel("spla_sac_device_helper_test_kernel");
    kernel.setArg(0, keys_input);
    kernel.setArg(1, values_input);
    kernel.setArg(2, keys_output);
    kernel.setArg(3, values_output);
    kernel.setArg(4, states_output);
    kernel.setArg(5, count_output);
    kernel.setArg(6, config.sort_bits);

    queue.enqueueNDRangeKernel(kernel,
                               cl::NullRange,
                               cl::NDRange(config.threads),
                               cl::NDRange(config.threads));

    CombineRunResult<Key, Value> result;
    result.status = spla::Status::Ok;
    result.keys   = read_sort_buffer<Key>(queue, keys_output, slots);
    result.values = read_sort_buffer<Value>(queue, values_output, slots);
    result.states = read_sort_buffer<uint>(queue, states_output, slots);
    queue.enqueueReadBuffer(count_output, CL_TRUE, 0, sizeof(uint), &result.count);
    return result;
}

template<typename Key, typename Value, typename Add>
static void expect_combine_result(const SortAndCombineConfig&         config,
                                  const SortAndCombineCombineConfig&  combine_config,
                                  const std::vector<Key>&             keys,
                                  const std::vector<Value>&           values,
                                  Add                                 add,
                                  Value                               identity,
                                  const CombineRunResult<Key, Value>& result) {
    ASSERT_EQ(result.status, spla::Status::Ok);

    const auto                           indices = stable_radix_indices(keys, config.sort_bits);
    std::vector<CpuSacEntry<Key, Value>> entries;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const Key  current      = keys[indices[i]];
        const Key  next         = i + 1u < indices.size() ? keys[indices[i + 1u]] : static_cast<Key>(~Key(0));
        const bool same_row     = (current >> combine_config.col_bits) == (next >> combine_config.col_bits);
        const bool same_element = current == next;
        const uint state        = (same_row ? 0u : 0x10000u) | (same_element ? 0u : 0x20003u);
        entries.push_back({state, current, values[indices[i]]});
    }

    std::vector<Key>        expected_keys(entries.size());
    std::vector<Value>      expected_values(entries.size());
    std::vector<uint>       expected_states(entries.size());
    CpuSacEntry<Key, Value> running = entries.front();
    expected_keys.front()           = running.index;
    expected_values.front()         = running.value;
    expected_states.front()         = running.state;
    for (std::size_t i = 1; i < entries.size(); ++i) {
        running            = cpu_combine_entries(running, entries[i], combine_config.col_bits, add, identity);
        expected_keys[i]   = running.index;
        expected_values[i] = running.value;
        expected_states[i] = running.state;
    }
    const uint expected_count = ((running.state >> 1) & 0x7fffu) - 1u + 1u;

    EXPECT_EQ(result.keys, expected_keys);
    EXPECT_EQ(result.values, expected_values);
    EXPECT_EQ(result.states, expected_states);
    EXPECT_EQ(result.count, expected_count);
}

TEST(sort_and_combine, config_and_local_memory) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config         = make_sort_config();
    const auto wide           = make_sort_config(64);
    const auto padded4        = make_sort_config(32, 32u, 4u);
    const auto padded         = make_sort_config(32, 4u, 8u);
    const auto wide_padded    = make_sort_config(64, 4u, 8u);
    const auto banks          = spla::get_acc_cl()->get_num_of_mem_banks();
    const auto slots          = sac_tile_slots(config);
    const auto padded4_slots  = sac_exchange_slots(padded4, banks);
    const auto padded_slots   = sac_exchange_slots(padded, banks);
    const auto wide_pad_slots = sac_exchange_slots(wide_padded, banks);

    EXPECT_EQ(validate_sort_and_combine_config(config), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_config(wide), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_config(padded4), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_config(padded), spla::Status::Ok);
    EXPECT_EQ(slots, 16u);
    EXPECT_EQ(sac_key_bytes(wide), sizeof(std::uint64_t));
    EXPECT_EQ(sac_value_bytes(config), sizeof(std::int32_t));
    EXPECT_EQ(sac_exchange_slots(config, banks), slots + slots / banks);
    EXPECT_EQ(padded4_slots, 128u + 128u / banks);
    EXPECT_EQ(padded_slots, 32u + 32u / banks);
    const auto radix_bytes = 16u * config.threads * sizeof(std::uint32_t);
    const auto scan_bytes  = (2u * std::size_t(config.threads) + 1u) *
                            (sizeof(std::uint32_t) + sizeof(std::uint32_t) + sizeof(std::int32_t));
    const auto alignment = sizeof(std::uint32_t);
    const auto max_bytes = std::max(std::max(slots * (sizeof(std::uint32_t) + sizeof(std::int32_t)), radix_bytes),
                                    std::max(std::size_t(config.threads + 1u) * sizeof(std::uint32_t), scan_bytes));
    EXPECT_EQ(sac_radix_local_bytes(config, banks), radix_bytes);
    EXPECT_EQ(sac_local_memory_bytes(config, banks), ((max_bytes + alignment - 1u) / alignment) * alignment);

    const auto wide_exchange_bytes = wide_pad_slots * (sizeof(std::uint64_t) + sizeof(std::int32_t));
    const auto wide_radix_bytes    = 16u * wide_padded.threads * sizeof(std::uint32_t);
    const auto wide_first_bytes    = std::size_t(wide_padded.threads + 1u) * sizeof(std::uint64_t);
    const auto wide_scan_bytes     = (2u * std::size_t(wide_padded.threads) + 1u) *
                                 (sizeof(std::uint32_t) + sizeof(std::uint64_t) + sizeof(std::int32_t));
    const auto wide_max_bytes = std::max(std::max(wide_exchange_bytes, wide_radix_bytes),
                                         std::max(wide_first_bytes, wide_scan_bytes));
    const auto wide_alignment = sizeof(std::uint64_t);
    EXPECT_EQ(wide_pad_slots, 32u + 32u / banks);
    EXPECT_EQ(sac_local_memory_bytes(wide_padded, banks),
              ((wide_max_bytes + wide_alignment - 1u) / wide_alignment) * wide_alignment);
}

TEST(sort_and_combine, config_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const uint max_wgs = spla::get_acc_cl()->get_max_wgs();
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(16)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 0u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 4u, 0u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 3u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 4u, 6u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 4u, 4u, 33u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, max_wgs + 1u)), spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_config(make_sort_config(32, 4u, 4u, 32u, static_cast<SortAndCombineValueType>(99u))),
              spla::Status::InvalidArgument);
    EXPECT_EQ(validate_sort_and_combine_count(make_sort_config(32, 4u, 8191u)), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_count(make_sort_config(32, 4u, 8192u)), spla::Status::InvalidArgument);
}

TEST(sort_and_combine, sort_32bit_full_width) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                       config = make_sort_config();
    const std::vector<std::uint32_t> keys{
            9u, 1u, std::numeric_limits<std::uint32_t>::max(), 5u,
            1u, 8u, 0u, 9u,
            5u, 2u, 7u, 3u,
            6u, 4u, 3u, 1u};
    std::vector<std::int32_t> values(keys.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int32_t>(i + 1);
    }

    expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, sort_64bit_full_width) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                       config = make_sort_config(64);
    const std::vector<std::uint64_t> keys{
            0x100000009ull, 0x1ull, ~std::uint64_t(0), 0x100000005ull,
            0x1ull, 0x100000008ull, 0ull, 0x100000009ull,
            0x100000005ull, 0x2ull, 0x100000007ull, 0x3ull,
            0x100000006ull, 0x4ull, 0x3ull, 0x1ull};
    std::vector<std::int32_t> values(keys.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int32_t>(i + 1);
    }

    expect_sort_result(config, keys, values, run_sort_case<std::uint64_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, sort_reduced_bits_preserves_tie_order) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                       config = make_sort_config(32, 4u, 4u, 4u);
    const std::vector<std::uint32_t> keys{
            0x900u, 0x101u, ~std::uint32_t(0), 0x505u,
            0x1u, 0x808u, 0x0u, 0x909u,
            0x502u, 0x202u, 0x707u, 0x303u,
            0x606u, 0x404u, 0x301u, 0x10u};
    const std::vector<float> values{
            1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
            9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f};

    expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, float>(config, keys, values));
}

TEST(sort_and_combine, sort_zero_bits_is_noop) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    SortAndCombineConfig config;
    config.key_bits            = 32;
    config.threads             = 4;
    config.elements_per_thread = 4;
    config.sort_bits           = 0;
    config.value_type          = SortAndCombineValueType::UInt;

    const std::vector<std::uint32_t> keys{
            9u, 1u, 8u, 5u, 1u, 7u, 0u, 9u,
            5u, 2u, 6u, 3u, 4u, 3u, 1u, 8u};
    std::vector<std::uint32_t> values(keys.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::uint32_t>(i);
    }

    expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::uint32_t>(config, keys, values));
}

TEST(sort_and_combine, sort_padded_exchange_64bit) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_sort_config(64, 4u, 8u, 12u);
    std::vector<std::uint64_t> keys(sac_tile_slots(config));
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<std::uint64_t>((i * 37u + 11u) % 41u);
    }
    keys[5]  = ~std::uint64_t(0);
    keys[19] = ~std::uint64_t(0);
    std::vector<std::int32_t> values(keys.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int32_t>(i);
    }

    expect_sort_result(config, keys, values, run_sort_case<std::uint64_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, combine_32bit_plus_duplicates_and_row_boundaries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                  config = make_sort_config(32, 4u, 4u, 8u);
    SortAndCombineCombineConfig combine_config;
    combine_config.col_bits          = 4u;
    combine_config.additive_identity = "0";
    const auto  fixture              = make_duplicate_boundary_fixture();
    const auto& keys                 = fixture.keys;
    const auto& values               = fixture.values;

    const auto result = run_combine_case(config, combine_config, spla::PLUS_INT, keys, values, [](std::int32_t a, std::int32_t b) { return a + b; }, std::int32_t(0));
    expect_combine_result(config, combine_config, keys, values, [](std::int32_t a, std::int32_t b) { return a + b; }, std::int32_t(0), result);
}

TEST(sort_and_combine, device_helper_sort_and_combine_entries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                  config = make_sort_config(32, 4u, 4u, 8u);
    SortAndCombineCombineConfig combine_config;
    combine_config.col_bits          = 4u;
    combine_config.additive_identity = "0";
    const auto  fixture              = make_duplicate_boundary_fixture();
    const auto& keys                 = fixture.keys;
    const auto& values               = fixture.values;

    const auto split  = run_combine_case(config, combine_config, spla::PLUS_INT, keys, values, [](std::int32_t a, std::int32_t b) { return a + b; }, std::int32_t(0));
    const auto helper = run_device_helper_case<std::uint32_t, std::int32_t>(config, combine_config, keys, values);
    ASSERT_EQ(split.status, spla::Status::Ok);
    ASSERT_EQ(helper.status, spla::Status::Ok);
    EXPECT_EQ(helper.count, split.count);
    EXPECT_EQ(helper.keys, split.keys);
    EXPECT_EQ(helper.values, split.values);
    EXPECT_EQ(helper.states, split.states);
}

TEST(sort_and_combine, combine_min_plus_semiring) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                  config = make_sort_config(32, 4u, 4u, 8u);
    SortAndCombineCombineConfig combine_config;
    combine_config.col_bits          = 4u;
    combine_config.additive_identity = "2147483647";
    auto min_op                      = spla::OpBinary::make_int(
            "sac_min",
            "(int a, int b) { return a < b ? a : b; }",
            [](int a, int b) { return std::min(a, b); });
    const std::vector<std::uint32_t> keys{
            0x01u, 0x00u, 0x01u, 0x01u,
            0x10u, 0x10u, 0x13u, 0x10u,
            0x10u, 0x20u, 0x20u, 0x20u,
            0x22u, 0x30u, ~std::uint32_t(0), 0x10u};
    const std::vector<std::int32_t> values{
            12, 3, 7, 19,
            5, 8, 2, 6,
            4, 11, 9, 13,
            17, 21, std::numeric_limits<std::int32_t>::max(), 10};
    const auto min_cpu  = [](std::int32_t a, std::int32_t b) { return std::min(a, b); };
    const auto identity = std::numeric_limits<std::int32_t>::max();

    const auto result = run_combine_case(config, combine_config, min_op, keys, values, min_cpu, identity);
    expect_combine_result(config, combine_config, keys, values, min_cpu, identity, result);
}

TEST(sort_and_combine, combine_64bit_reduced_bits) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                  config = make_sort_config(64, 4u, 4u, 10u);
    SortAndCombineCombineConfig combine_config;
    combine_config.col_bits          = 5u;
    combine_config.additive_identity = "0";
    const std::vector<std::uint64_t> keys{
            0x01ull, 0x00ull, 0x01ull, 0x01ull,
            0x20ull, 0x20ull, 0x23ull, 0x20ull,
            0x20ull, 0x40ull, 0x40ull, 0x40ull,
            0x42ull, 0x60ull, ~std::uint64_t(0), 0x20ull};
    std::vector<std::int32_t> values(keys.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int32_t>(i + 1u);
    }
    values[14]          = 0;
    const auto plus_cpu = [](std::int32_t a, std::int32_t b) { return a + b; };

    const auto result = run_combine_case(config, combine_config, spla::PLUS_INT, keys, values, plus_cpu, std::int32_t(0));
    expect_combine_result(config, combine_config, keys, values, plus_cpu, std::int32_t(0), result);
}

TEST(sort_and_combine, combine_config_validation) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config  = make_sort_config(32, 4u, 4u, 8u);
    auto&      queue   = spla::get_acc_cl()->get_queue_default();
    auto       context = queue.getInfo<CL_QUEUE_CONTEXT>();
    const auto slots   = sac_tile_slots(config);

    cl::Buffer keys(context, CL_MEM_READ_WRITE, slots * sizeof(std::uint32_t));
    cl::Buffer values(context, CL_MEM_READ_WRITE, slots * sizeof(std::int32_t));
    cl::Buffer count(context, CL_MEM_READ_WRITE, sizeof(uint));

    SortAndCombineCombineBuffers buffers;
    buffers.keys_input    = keys;
    buffers.values_input  = values;
    buffers.keys_output   = keys;
    buffers.values_output = values;
    buffers.states_output = keys;
    buffers.count_output  = count;

    SortAndCombineCombineConfig config_ok;
    config_ok.col_bits = 4u;
    EXPECT_EQ(sort_and_combine_combine(queue, config, config_ok, spla::PLUS_INT, buffers), spla::Status::Ok);

    SortAndCombineCombineConfig bad_col_bits;
    bad_col_bits.col_bits = 9u;
    EXPECT_EQ(sort_and_combine_combine(queue, config, bad_col_bits, spla::PLUS_INT, buffers),
              spla::Status::InvalidArgument);

    SortAndCombineCombineConfig bad_identity;
    bad_identity.col_bits = 4u;
    bad_identity.additive_identity.clear();
    EXPECT_EQ(sort_and_combine_combine(queue, config, bad_identity, spla::PLUS_INT, buffers),
              spla::Status::InvalidArgument);

    EXPECT_EQ(sort_and_combine_combine(queue, config, config_ok, spla::ref_ptr<spla::OpBinary>(), buffers),
              spla::Status::InvalidArgument);
    EXPECT_EQ(sort_and_combine_combine(queue, config, config_ok, spla::PLUS_FLOAT, buffers),
              spla::Status::InvalidArgument);

    SortAndCombineCombineBuffers bad_buffers = buffers;
    bad_buffers.count_output                 = cl::Buffer();
    EXPECT_EQ(sort_and_combine_combine(queue, config, config_ok, spla::PLUS_INT, bad_buffers),
              spla::Status::InvalidArgument);
}

TEST(sort_and_combine, sort_large_tiles_preserve_radix_exchange) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<SortAndCombineConfig> configs{
            make_sort_config(32, 128u, 4u, 10u),
            make_sort_config(32, 32u, 8u, 10u)};

    for (const auto& config : configs) {
        const auto                 slots = sac_tile_slots(config);
        std::vector<std::uint32_t> keys(slots);
        std::vector<std::int32_t>  values(slots);
        std::iota(keys.begin(), keys.end(), 0u);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<std::int32_t>(i + 1u);
        }
        expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::int32_t>(config, keys, values));
    }
}

TEST(sort_and_combine, radix_sort_scancounters_various_thread_counts) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const std::vector<SortAndCombineConfig> configs{
            make_sort_config(32, 4u, 4u, 16u),
            make_sort_config(32, 16u, 4u, 16u),
            make_sort_config(32, 32u, 4u, 16u),
            make_sort_config(32, 64u, 4u, 16u),
            make_sort_config(32, 128u, 4u, 16u),
            make_sort_config(32, 16u, 8u, 16u),
            make_sort_config(32, 64u, 8u, 16u)};

    for (const auto& config : configs) {
        const auto                 slots = sac_tile_slots(config);
        std::vector<std::uint32_t> keys(slots);
        std::vector<std::int32_t>  values(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            keys[i]   = static_cast<std::uint32_t>((slots - i) * 31u + 7u);
            values[i] = static_cast<std::int32_t>(i);
        }
        expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::int32_t>(config, keys, values));
    }
}

TEST(sort_and_combine, radix_sort_scancounters_all_identical_digits) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_sort_config(32, 64u, 4u, 16u);
    const auto                 slots  = sac_tile_slots(config);
    std::vector<std::uint32_t> keys(slots, 0xaaaa0000u);
    std::vector<std::int32_t>  values(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        values[i] = static_cast<std::int32_t>(i + 1u);
    }
    expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, radix_sort_scancounters_full_16_digits_distribution) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_sort_config(32, 32u, 4u, 8u);
    const auto                 slots  = sac_tile_slots(config);
    std::vector<std::uint32_t> keys(slots);
    std::vector<std::int32_t>  values(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        keys[i]   = static_cast<std::uint32_t>((i % 16u) | ((15u - (i % 16u)) << 4u));
        values[i] = static_cast<std::int32_t>(i);
    }
    expect_sort_result(config, keys, values, run_sort_case<std::uint32_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, radix_sort_scancounters_64bit_keys) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto                 config = make_sort_config(64, 32u, 4u, 32u);
    const auto                 slots  = sac_tile_slots(config);
    std::vector<std::uint64_t> keys(slots);
    std::vector<std::int32_t>  values(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        keys[i]   = (static_cast<std::uint64_t>(slots - i) << 16u) ^ static_cast<std::uint64_t>(i * 13u);
        values[i] = static_cast<std::int32_t>(i);
    }
    expect_sort_result(config, keys, values, run_sort_case<std::uint64_t, std::int32_t>(config, keys, values));
}

TEST(sort_and_combine, no_hillis_steele_scan_loops) {
    const std::string sac_src = source_sort_and_combine_device;

    EXPECT_NE(sac_src.find("spla_block_scan_sum_uint_scalar"), std::string::npos);
    EXPECT_EQ(sac_src.find("offset <<= 1u"), std::string::npos);
    EXPECT_EQ(sac_src.find("states[2]"), std::string::npos);
}

TEST(sort_and_combine, combine_entries_uses_subgroups_warp_scan_smem) {
    const std::string sac_src = source_sort_and_combine_device;

    EXPECT_NE(sac_src.find("cl_khr_subgroups"), std::string::npos);
    EXPECT_NE(sac_src.find("#ifdef cl_khr_subgroups"), std::string::npos);
    EXPECT_NE(sac_src.find("sub_group_barrier(CLK_LOCAL_MEM_FENCE)"), std::string::npos);
    EXPECT_NE(sac_src.find("scratch->scan.part_states[sg_id]"), std::string::npos);
    EXPECT_NE(sac_src.find("SPLA_HAS_SUBGROUPS"), std::string::npos);
    EXPECT_NE(sac_src.find("SAC_SCAN_PART_SLOTS"), std::string::npos);
    EXPECT_NE(sac_src.find("SAC_ELEMENTS_PER_THREAD >= 4"), std::string::npos);
    EXPECT_NE(sac_src.find("_Pragma(\"unroll\")"), std::string::npos);
    EXPECT_NE(sac_src.find("SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE"), std::string::npos);
    EXPECT_NE(sac_src.find("cl_khr_subgroup_shuffle_relative"), std::string::npos);
    EXPECT_NE(sac_src.find("sub_group_shuffle_up"), std::string::npos);
}

TEST(sort_and_combine, combine_multi_subgroup_and_fallback_equivalence) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto* accelerator = spla::get_acc_cl();
    ASSERT_NE(accelerator, nullptr);

    const auto plus_cpu = [](std::int32_t a, std::int32_t b) { return a + b; };
    for (const uint threads : {32u, 64u, 128u, 256u}) {
        const auto config = make_sort_config(32, threads, 4u, 14u);
        if (validate_sort_and_combine_config(config) != spla::Status::Ok) {
            continue;
        }
        SortAndCombineCombineConfig combine_config;
        combine_config.col_bits          = 5u;
        combine_config.additive_identity = "0";

        const auto                 slots = sac_tile_slots(config);
        std::vector<std::uint32_t> keys(slots);
        std::vector<std::int32_t>  values(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            const uint row = static_cast<uint>(i / 7u);
            const uint col = static_cast<uint>((i * 5u) % 11u);
            keys[i]        = (row << combine_config.col_bits) | col;
            values[i]      = static_cast<std::int32_t>((i % 19u) + 1u);
        }
        keys[slots - 1u]   = ~std::uint32_t(0);
        values[slots - 1u] = 0;

        const auto default_res  = run_device_helper_case<std::uint32_t, std::int32_t>(config, combine_config, keys, values);
        const auto fallback_res = run_device_helper_case<std::uint32_t, std::int32_t>(config, combine_config, keys, values, 0);
        expect_combine_result(config, combine_config, keys, values, plus_cpu, std::int32_t(0), default_res);
        expect_combine_result(config, combine_config, keys, values, plus_cpu, std::int32_t(0), fallback_res);
        EXPECT_EQ(default_res.count, fallback_res.count);
        EXPECT_EQ(default_res.keys, fallback_res.keys);
        EXPECT_EQ(default_res.values, fallback_res.values);
        EXPECT_EQ(default_res.states, fallback_res.states);

        if (accelerator->has_subgroups()) {
            const auto subgroup_slm_res = run_device_helper_case<std::uint32_t, std::int32_t>(
                    config, combine_config, keys, values, 1, 0);
            EXPECT_EQ(subgroup_slm_res.count, default_res.count);
            EXPECT_EQ(subgroup_slm_res.keys, default_res.keys);
            EXPECT_EQ(subgroup_slm_res.values, default_res.values);
            EXPECT_EQ(subgroup_slm_res.states, default_res.states);

            if (accelerator->has_subgroup_shuffle_relative()) {
                const auto subgroup_shfl_res = run_device_helper_case<std::uint32_t, std::int32_t>(
                        config, combine_config, keys, values, 1, 1);
                EXPECT_EQ(subgroup_shfl_res.count, default_res.count);
                EXPECT_EQ(subgroup_shfl_res.keys, default_res.keys);
                EXPECT_EQ(subgroup_shfl_res.values, default_res.values);
                EXPECT_EQ(subgroup_shfl_res.states, default_res.states);
            }
        }
    }

    const auto                  config64 = make_sort_config(64, 64u, 4u, 14u);
    SortAndCombineCombineConfig combine64;
    combine64.col_bits                 = 5u;
    combine64.additive_identity        = "0";
    const auto                 slots64 = sac_tile_slots(config64);
    std::vector<std::uint64_t> keys64(slots64);
    std::vector<std::int32_t>  values64(slots64);
    for (std::size_t i = 0; i < slots64; ++i) {
        const std::uint64_t row = static_cast<std::uint64_t>(i / 6u);
        const std::uint64_t col = static_cast<std::uint64_t>((i * 3u) % 9u);
        keys64[i]               = (row << combine64.col_bits) | col;
        values64[i]             = static_cast<std::int32_t>((i % 13u) + 1u);
    }
    const auto split64    = run_combine_case(config64, combine64, spla::PLUS_INT, keys64, values64, plus_cpu, std::int32_t(0));
    const auto default64  = run_device_helper_case<std::uint64_t, std::int32_t>(config64, combine64, keys64, values64);
    const auto fallback64 = run_device_helper_case<std::uint64_t, std::int32_t>(config64, combine64, keys64, values64, 0, 0);
    expect_combine_result(config64, combine64, keys64, values64, plus_cpu, std::int32_t(0), split64);
    EXPECT_EQ(default64.count, split64.count);
    EXPECT_EQ(default64.keys, split64.keys);
    EXPECT_EQ(default64.values, split64.values);
    EXPECT_EQ(default64.states, split64.states);
    EXPECT_EQ(fallback64.count, split64.count);
    EXPECT_EQ(fallback64.keys, split64.keys);
    EXPECT_EQ(fallback64.values, split64.values);
    EXPECT_EQ(fallback64.states, split64.states);

    if (accelerator->has_subgroups()) {
        const auto slm64 = run_device_helper_case<std::uint64_t, std::int32_t>(config64, combine64, keys64, values64, 1, 0);
        EXPECT_EQ(slm64.count, split64.count);
        EXPECT_EQ(slm64.keys, split64.keys);
        EXPECT_EQ(slm64.values, split64.values);
        EXPECT_EQ(slm64.states, split64.states);
        if (accelerator->has_subgroup_shuffle_relative()) {
            const auto shfl64 = run_device_helper_case<std::uint64_t, std::int32_t>(config64, combine64, keys64, values64, 1, 1);
            EXPECT_EQ(shfl64.count, split64.count);
            EXPECT_EQ(shfl64.keys, split64.keys);
            EXPECT_EQ(shfl64.values, split64.values);
            EXPECT_EQ(shfl64.states, split64.states);
        }
    }

    // Verify 64-bit ulong and 32-bit float values under subgroup shuffle-up scan
    if (accelerator->has_subgroups() && accelerator->has_subgroup_shuffle_relative()) {
        const auto                 config_ulong = make_sort_config(32, 32u, 4u, 14u, SortAndCombineValueType::ULong);
        const auto                 slots_u      = sac_tile_slots(config_ulong);
        std::vector<std::uint32_t> keys_u(slots_u);
        std::vector<std::uint64_t> vals_u(slots_u);
        for (std::size_t i = 0; i < slots_u; ++i) {
            keys_u[i] = static_cast<std::uint32_t>(((i / 5u) << combine64.col_bits) | ((i * 3u) % 7u));
            vals_u[i] = (1ULL << 40u) + static_cast<std::uint64_t>(i + 1u);
        }
        const auto shfl_u = run_device_helper_case<std::uint32_t, std::uint64_t>(config_ulong, combine64, keys_u, vals_u, 1, 1);
        const auto slm_u  = run_device_helper_case<std::uint32_t, std::uint64_t>(config_ulong, combine64, keys_u, vals_u, 1, 0);
        EXPECT_EQ(shfl_u.count, slm_u.count);
        EXPECT_EQ(shfl_u.keys, slm_u.keys);
        EXPECT_EQ(shfl_u.values, slm_u.values);
        EXPECT_EQ(shfl_u.states, slm_u.states);

        const auto         config_flt = make_sort_config(32, 32u, 4u, 14u, SortAndCombineValueType::Float);
        std::vector<float> vals_f(slots_u);
        for (std::size_t i = 0; i < slots_u; ++i) {
            vals_f[i] = static_cast<float>(i + 1u) * 0.5f;
        }
        const auto shfl_f = run_device_helper_case<std::uint32_t, float>(config_flt, combine64, keys_u, vals_f, 1, 1);
        const auto slm_f  = run_device_helper_case<std::uint32_t, float>(config_flt, combine64, keys_u, vals_f, 1, 0);
        EXPECT_EQ(shfl_f.count, slm_f.count);
        EXPECT_EQ(shfl_f.keys, slm_f.keys);
        EXPECT_EQ(shfl_f.values, slm_f.values);
        EXPECT_EQ(shfl_f.states, slm_f.states);
    }
}

SPLA_GTEST_MAIN_WITH_FINALIZE
