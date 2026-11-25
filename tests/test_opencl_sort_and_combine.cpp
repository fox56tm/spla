#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_sort_and_combine.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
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

    SortAndCombineTestBuffers buffers;
    buffers.keys_input    = make_sort_input(queue, keys);
    buffers.values_input  = make_sort_input(queue, values);
    buffers.keys_output   = keys_output;
    buffers.values_output = values_output;

    SortRunResult<Key, Value> result;
    result.status = run_sort_and_combine_test(queue, config, SortAndCombineTestOp::Sort, buffers);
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

TEST(sort_and_combine, config_and_local_memory) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    const auto config       = make_sort_config();
    const auto wide         = make_sort_config(64);
    const auto padded       = make_sort_config(32, 4u, 8u);
    const auto banks        = spla::get_acc_cl()->get_num_of_mem_banks();
    const auto slots        = sac_tile_slots(config);
    const auto padded_slots = sac_exchange_slots(padded, banks);

    EXPECT_EQ(validate_sort_and_combine_config(config), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_config(wide), spla::Status::Ok);
    EXPECT_EQ(validate_sort_and_combine_config(padded), spla::Status::Ok);
    EXPECT_EQ(slots, 16u);
    EXPECT_EQ(sac_key_bytes(wide), sizeof(std::uint64_t));
    EXPECT_EQ(sac_value_bytes(config), sizeof(std::int32_t));
    EXPECT_EQ(sac_exchange_slots(config, banks), slots);
    EXPECT_EQ(padded_slots, 32u + 32u / banks);
    const auto radix_bytes = 16u * config.threads * sizeof(std::uint32_t);
    EXPECT_EQ(sac_radix_local_bytes(config, banks), radix_bytes);
    EXPECT_EQ(sac_local_memory_bytes(config, banks),
              std::max(std::max(slots * (sizeof(std::uint32_t) + sizeof(std::int32_t)), radix_bytes),
                       std::size_t(config.threads + 1u) * sizeof(std::uint32_t)));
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

SPLA_GTEST_MAIN_WITH_FINALIZE
