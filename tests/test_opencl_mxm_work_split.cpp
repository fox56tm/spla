#include "test_common.hpp"

#include <spla.hpp>

#include <opencl/cl_mxm_work_split.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

using uint = spla::uint;

using namespace spla::cl_mxm;

static constexpr uint          PATTERN   = 0xABu;
static constexpr std::uint64_t PATTERN64 = 0xABABABABABABABABull;

static bool ensure_opencl() {
    auto* lib = spla::Library::get();
    if (lib->get_accelerator() != nullptr) {
        return true;
    }
    return lib->set_accelerator(spla::AcceleratorType::OpenCL) == spla::Status::Ok &&
           lib->get_accelerator() != nullptr;
}

struct BlockCase {
    std::vector<uint> offsets;
    uint              a_rows         = 0;
    uint              nnz            = 0;
    uint              nnz_per_block  = 8;
    uint              extra_padding  = 0;
    bool              provide_buffer = true;
};

struct RunResult {
    spla::Status      status;
    std::vector<uint> values;
};

struct StateCase {
    uint a_rows           = 4;
    uint nnz              = 14;
    uint nnz_per_block    = 8;
    uint last_shared_rows = 2;

    uint chunk_allocations_size             = 256;
    uint num_flags                          = 128;
    uint num_counters                       = 3;
    uint merge_type_counters                = 4;
    uint generalized_merge_max_path_options = 256;
    uint helper_overhead                    = 4;

    bool provide_head        = true;
    bool provide_chunk_count = true;
    bool provide_offsets     = true;
    bool provide_completion  = true;
    bool provide_alloc       = true;
    bool provide_handled     = true;
    bool provide_restart     = true;
    bool provide_counter     = true;
    bool provide_element     = true;

    std::size_t head_slots        = 0;
    std::size_t chunk_count_slots = 0;
    std::size_t offsets_slots     = 0;
    std::size_t completion_slots  = 0;
    std::size_t alloc_slots       = 0;
    std::size_t handled_slots     = 0;
    std::size_t restart_slots     = 0;
    std::size_t counter_slots     = 0;
    std::size_t element_slots     = 0;
};

struct StateResult {
    spla::Status               status;
    std::vector<std::uint64_t> head;
    std::vector<uint>          chunk_count;
    std::vector<uint>          offsets;
    std::vector<uint>          completion;
    std::vector<uint>          alloc;
    std::vector<uint>          handled;
    std::vector<uint>          restart;
    std::vector<uint>          counter;
    std::vector<uint>          element;
};

struct StateReference {
    std::vector<std::uint64_t> head;
    std::vector<uint>          chunk_count;
    std::vector<uint>          offsets;
    std::vector<uint>          completion;
    std::vector<uint>          alloc;
    std::vector<uint>          handled;
    std::vector<uint>          restart;
    std::vector<uint>          counter;
    std::vector<uint>          element;
};

static uint required_blocks(const BlockCase& test_case) {
    const uint blocks = test_case.nnz / test_case.nnz_per_block;
    return test_case.nnz % test_case.nnz_per_block ? blocks + 1 : blocks;
}

static std::size_t state_slots(std::size_t specified, std::size_t default_value) {
    return specified == 0 ? default_value : specified;
}

static uint state_required_blocks(const StateCase& test_case) {
    const uint blocks = test_case.nnz / test_case.nnz_per_block;
    return test_case.nnz % test_case.nnz_per_block ? blocks + 1 : blocks;
}

static uint state_chunk_alloc_budget(const StateCase& test_case) {
    return test_case.chunk_allocations_size + test_case.num_flags + test_case.num_counters +
           test_case.merge_type_counters;
}

static uint state_chunk_element_budget(const StateCase& test_case) {
    return test_case.last_shared_rows *
           (test_case.generalized_merge_max_path_options + test_case.helper_overhead);
}

static std::vector<uint> state_offsets(const StateCase& test_case) {
    std::vector<uint> offsets(static_cast<std::size_t>(test_case.a_rows) + 1, 0);
    for (uint row = 1; row <= test_case.a_rows; ++row) {
        offsets[row] = test_case.nnz * row / test_case.a_rows;
    }
    offsets[test_case.a_rows] = test_case.nnz;
    return offsets;
}

template<typename T>
static cl::Buffer make_state_buffer(cl::Context& ctx, const std::vector<T>& initial) {
    return cl::Buffer(ctx,
                      CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                      sizeof(T) * initial.size(),
                      const_cast<T*>(initial.data()));
}

template<typename T>
static std::vector<T> read_state_buffer(cl::CommandQueue& queue, const cl::Buffer& buffer) {
    std::vector<T> values;
    if (buffer.get() == nullptr) {
        return values;
    }
    const auto bytes = buffer.getInfo<CL_MEM_SIZE>();
    values.resize(bytes / sizeof(T));
    if (!values.empty()) {
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, bytes, values.data());
    }
    return values;
}

static StateReference reference_state(const StateCase& test_case) {
    const auto rows           = static_cast<std::size_t>(test_case.a_rows);
    const auto blocks         = state_required_blocks(test_case);
    const auto alloc_budget   = state_chunk_alloc_budget(test_case);
    const auto element_budget = state_chunk_element_budget(test_case);

    StateReference expected;
    expected.head.assign(state_slots(test_case.head_slots, rows), PATTERN64);
    expected.chunk_count.assign(state_slots(test_case.chunk_count_slots, rows), PATTERN);
    expected.offsets.assign(state_slots(test_case.offsets_slots, rows + 1), PATTERN);
    expected.completion.assign(state_slots(test_case.completion_slots, static_cast<std::size_t>(blocks) + 2), PATTERN);
    expected.alloc.assign(state_slots(test_case.alloc_slots, alloc_budget), PATTERN);
    expected.handled.assign(state_slots(test_case.handled_slots, test_case.last_shared_rows), PATTERN);
    expected.restart.assign(state_slots(test_case.restart_slots, test_case.last_shared_rows), PATTERN);
    expected.counter.assign(state_slots(test_case.counter_slots, static_cast<std::size_t>(blocks) + 2), PATTERN);
    expected.element.assign(state_slots(test_case.element_slots, element_budget), PATTERN);

    const int step = static_cast<int>(test_case.a_rows);
    for (uint id = 0; id <= test_case.a_rows; ++id) {
        if (id < test_case.a_rows) {
            expected.head[id]        = 0;
            expected.chunk_count[id] = 0;
        }
        expected.offsets[id] = 0;
        for (int i = static_cast<int>(id); i < static_cast<int>(blocks); i += step) {
            expected.completion[i] = 0;
        }
        for (int i = static_cast<int>(id); i < static_cast<int>(alloc_budget); i += step) {
            expected.alloc[i] = 0;
        }
        for (int i = static_cast<int>(id); i < static_cast<int>(test_case.last_shared_rows); i += step) {
            expected.handled[i] = 0;
            expected.restart[i] = 0;
            expected.counter[i] = 0;
        }
        for (int i = static_cast<int>(id); i < static_cast<int>(element_budget); i += step) {
            expected.element[i] = 0;
        }
    }

    return expected;
}

static StateResult run_state(const StateCase& test_case) {
    auto* acc       = spla::get_acc_cl();
    auto& ctx       = acc->get_context();
    auto& queue     = acc->get_queue_default();
    auto* allocator = acc->get_alloc_tmp();

    const auto rows             = static_cast<std::size_t>(test_case.a_rows);
    const auto blocks           = state_required_blocks(test_case);
    const auto alloc_budget     = state_chunk_alloc_budget(test_case);
    const auto element_budget   = state_chunk_element_budget(test_case);
    const auto head_slots       = state_slots(test_case.head_slots, rows);
    const auto chunk_slots      = state_slots(test_case.chunk_count_slots, rows);
    const auto offset_slots     = state_slots(test_case.offsets_slots, rows + 1);
    const auto completion_slots = state_slots(test_case.completion_slots, static_cast<std::size_t>(blocks) + 2);
    const auto alloc_slots      = state_slots(test_case.alloc_slots, alloc_budget);
    const auto handled_slots    = state_slots(test_case.handled_slots, test_case.last_shared_rows);
    const auto restart_slots    = state_slots(test_case.restart_slots, test_case.last_shared_rows);
    const auto counter_slots    = state_slots(test_case.counter_slots, static_cast<std::size_t>(blocks) + 2);
    const auto element_slots    = state_slots(test_case.element_slots, element_budget);

    auto           offsets_values = state_offsets(test_case);
    WorkSplitInput input;
    input.offsets_a = make_state_buffer(ctx, offsets_values);
    input.a_rows    = test_case.a_rows;
    input.a_cols    = 4;
    input.b_rows    = 4;
    input.b_cols    = 2;
    input.nnz_a     = test_case.nnz;

    WorkSplitConfig config;
    config.threads                            = 4;
    config.nnz_per_thread                     = 2;
    config.input_elements_per_thread          = 2;
    config.retain_elements_per_thread         = 1;
    config.chunk_allocations_size             = test_case.chunk_allocations_size;
    config.num_flags                          = test_case.num_flags;
    config.num_counters                       = test_case.num_counters;
    config.merge_type_counters                = test_case.merge_type_counters;
    config.generalized_merge_max_path_options = test_case.generalized_merge_max_path_options;
    config.helper_overhead                    = test_case.helper_overhead;
    EXPECT_EQ(config.nnz_per_block(), test_case.nnz_per_block);

    WorkSplitState state;
    state.last_shared_rows = test_case.last_shared_rows;
    const auto block_init  = std::vector<uint>(static_cast<std::size_t>(blocks) + 2, PATTERN);
    state.block_starts     = make_state_buffer(ctx, block_init);

    std::vector<std::uint64_t> head_init;
    std::vector<uint>          chunk_init;
    std::vector<uint>          offsets_init;
    std::vector<uint>          completion_init;
    std::vector<uint>          alloc_init;
    std::vector<uint>          handled_init;
    std::vector<uint>          restart_init;
    std::vector<uint>          counter_init;
    std::vector<uint>          element_init;

    if (test_case.provide_head && head_slots > 0) {
        head_init.assign(head_slots, PATTERN64);
        state.output_row_list_head = make_state_buffer(ctx, head_init);
    }
    if (test_case.provide_chunk_count && chunk_slots > 0) {
        chunk_init.assign(chunk_slots, PATTERN);
        state.output_row_chunk_count = make_state_buffer(ctx, chunk_init);
    }
    if (test_case.provide_offsets && offset_slots > 0) {
        offsets_init.assign(offset_slots, PATTERN);
        state.output_row_offsets = make_state_buffer(ctx, offsets_init);
    }
    if (test_case.provide_completion && completion_slots > 0) {
        completion_init.assign(completion_slots, PATTERN);
        state.completion_status = make_state_buffer(ctx, completion_init);
    }
    if (test_case.provide_alloc && alloc_slots > 0) {
        alloc_init.assign(alloc_slots, PATTERN);
        state.chunk_alloc_flags = make_state_buffer(ctx, alloc_init);
    }
    if (test_case.provide_handled && handled_slots > 0) {
        handled_init.assign(handled_slots, PATTERN);
        state.shared_rows_handled = make_state_buffer(ctx, handled_init);
    }
    if (test_case.provide_restart && restart_slots > 0) {
        restart_init.assign(restart_slots, PATTERN);
        state.restart_completion = make_state_buffer(ctx, restart_init);
    }
    if (test_case.provide_counter && counter_slots > 0) {
        counter_init.assign(counter_slots, PATTERN);
        state.chunk_counter = make_state_buffer(ctx, counter_init);
    }
    if (test_case.provide_element && element_slots > 0) {
        element_init.assign(element_slots, PATTERN);
        state.chunk_element_info = make_state_buffer(ctx, element_init);
    }

    StateResult result;
    result.status = determine_block_starts(queue, input, config, state, allocator);
    queue.finish();
    result.head        = read_state_buffer<std::uint64_t>(queue, state.output_row_list_head);
    result.chunk_count = read_state_buffer<uint>(queue, state.output_row_chunk_count);
    result.offsets     = read_state_buffer<uint>(queue, state.output_row_offsets);
    result.completion  = read_state_buffer<uint>(queue, state.completion_status);
    result.alloc       = read_state_buffer<uint>(queue, state.chunk_alloc_flags);
    result.handled     = read_state_buffer<uint>(queue, state.shared_rows_handled);
    result.restart     = read_state_buffer<uint>(queue, state.restart_completion);
    result.counter     = read_state_buffer<uint>(queue, state.chunk_counter);
    result.element     = read_state_buffer<uint>(queue, state.chunk_element_info);
    allocator->free_all();

    return result;
}

static void expect_state(const StateResult& result, const StateCase& test_case) {
    ASSERT_EQ(result.status, spla::Status::Ok);
    const auto expected = reference_state(test_case);
    EXPECT_EQ(result.head, expected.head);
    EXPECT_EQ(result.chunk_count, expected.chunk_count);
    EXPECT_EQ(result.offsets, expected.offsets);
    EXPECT_EQ(result.completion, expected.completion);
    EXPECT_EQ(result.alloc, expected.alloc);
    EXPECT_EQ(result.handled, expected.handled);
    EXPECT_EQ(result.restart, expected.restart);
    EXPECT_EQ(result.counter, expected.counter);
    EXPECT_EQ(result.element, expected.element);
}

static std::vector<std::vector<uint>> allowed_writers(const BlockCase& test_case) {
    std::vector<std::vector<uint>> allowed(required_blocks(test_case) + 1);
    const int                      n = static_cast<int>(test_case.nnz_per_block);

    for (uint id = 0; id <= test_case.a_rows; ++id) {
        const int next = id < test_case.a_rows ? static_cast<int>(id + 1) : static_cast<int>(test_case.a_rows);
        const int a    = static_cast<int>(test_case.offsets[id]);
        const int b    = static_cast<int>(test_case.offsets[next]);

        int begin = a > 0 ? (a + n - 1) / n : 0;
        int end   = b > 0 ? (b - 1) / n : 0;
        for (; begin <= end; ++begin) {
            allowed[begin].push_back(id);
        }

        if (id == test_case.a_rows) {
            const int sentinel = b > 0 ? (b + n - 1) / n : 0;
            allowed[sentinel].push_back(test_case.a_rows - 1);
        }
    }

    return allowed;
}

static RunResult run_block_starts(const BlockCase& test_case) {
    auto* acc       = spla::get_acc_cl();
    auto& ctx       = acc->get_context();
    auto& queue     = acc->get_queue_default();
    auto* allocator = acc->get_alloc_tmp();

    cl::Buffer offsets(ctx,
                       CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                       sizeof(uint) * test_case.offsets.size(),
                       const_cast<uint*>(test_case.offsets.data()));

    WorkSplitInput input;
    input.offsets_a = offsets;
    input.a_rows    = test_case.a_rows;
    input.a_cols    = 4;
    input.b_rows    = 4;
    input.b_cols    = 2;
    input.nnz_a     = test_case.nnz;

    WorkSplitConfig config;
    config.threads        = 4;
    config.nnz_per_thread = 2;
    EXPECT_EQ(config.nnz_per_block(), test_case.nnz_per_block);

    WorkSplitState state;
    const auto     capacity = static_cast<std::size_t>(required_blocks(test_case)) + 2 + test_case.extra_padding;
    if (test_case.provide_buffer) {
        std::vector<uint> initial(capacity, PATTERN);
        state.block_starts = cl::Buffer(ctx,
                                        CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                        sizeof(uint) * capacity,
                                        initial.data());
    }

    const auto blocks            = static_cast<std::size_t>(required_blocks(test_case));
    const auto row_head_init     = std::vector<std::uint64_t>(test_case.a_rows, PATTERN64);
    const auto row_chunk_init    = std::vector<uint>(test_case.a_rows, PATTERN);
    const auto row_offsets_init  = std::vector<uint>(static_cast<std::size_t>(test_case.a_rows) + 1, PATTERN);
    const auto completion_init   = std::vector<uint>(blocks + 2, PATTERN);
    const auto alloc_init        = std::vector<uint>(config.chunk_alloc_budget(), PATTERN);
    const auto counter_init      = std::vector<uint>(blocks + 2, PATTERN);
    state.output_row_list_head   = make_state_buffer(ctx, row_head_init);
    state.output_row_chunk_count = make_state_buffer(ctx, row_chunk_init);
    state.output_row_offsets     = make_state_buffer(ctx, row_offsets_init);
    state.completion_status      = make_state_buffer(ctx, completion_init);
    state.chunk_alloc_flags      = make_state_buffer(ctx, alloc_init);
    state.chunk_counter          = make_state_buffer(ctx, counter_init);

    const auto status = determine_block_starts(queue, input, config, state, allocator);
    queue.finish();

    std::vector<uint> values;
    if (status == spla::Status::Ok && state.block_starts.get() != nullptr) {
        const auto byte_size = state.block_starts.getInfo<CL_MEM_SIZE>();
        values.resize(byte_size / sizeof(uint));
        queue.enqueueReadBuffer(state.block_starts, CL_TRUE, 0, byte_size, values.data());
    }
    allocator->free_all();

    return {status, values};
}

static void expect_block_starts(const RunResult& result, const BlockCase& test_case) {
    ASSERT_EQ(result.status, spla::Status::Ok);

    const auto allowed = allowed_writers(test_case);
    ASSERT_GE(result.values.size(), allowed.size() + 1);
    for (std::size_t block = 0; block < allowed.size(); ++block) {
        EXPECT_NE(std::find(allowed[block].begin(), allowed[block].end(), result.values[block]),
                  allowed[block].end())
                << "block " << block;
    }
    for (std::size_t i = allowed.size() + 1; i < result.values.size(); ++i) {
        EXPECT_EQ(result.values[i], PATTERN) << "padding " << i;
    }
}

TEST(block_starts, spans_and_sentinel) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 3, 3, 9, 14};
    test_case.a_rows  = 4;
    test_case.nnz     = 14;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, single_long_row) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 20};
    test_case.a_rows  = 1;
    test_case.nnz     = 20;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, exact_boundaries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 8, 16};
    test_case.a_rows  = 2;
    test_case.nnz     = 16;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, empty_first_row_signed_zero) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 5};
    test_case.a_rows  = 2;
    test_case.nnz     = 5;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, concurrent_writers_membership) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 0, 5};
    test_case.a_rows  = 3;
    test_case.nnz     = 5;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, zero_nnz_still_launches) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0};
    test_case.a_rows  = 1;
    test_case.nnz     = 0;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, zero_nnz_many_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets = {0, 0, 0};
    test_case.a_rows  = 2;
    test_case.nnz     = 0;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, extra_work_items_ignored) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets       = {0, 3};
    test_case.a_rows        = 1;
    test_case.nnz           = 3;
    test_case.extra_padding = 64;

    expect_block_starts(run_block_starts(test_case), test_case);
}

TEST(block_starts, allocates_when_missing) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    BlockCase test_case;
    test_case.offsets        = {0, 3};
    test_case.a_rows         = 1;
    test_case.nnz            = 3;
    test_case.provide_buffer = false;

    const auto result = run_block_starts(test_case);
    ASSERT_EQ(result.status, spla::Status::Ok);
    ASSERT_GE(result.values.size(), 3u);
    EXPECT_EQ(result.values[0], 0u);
    EXPECT_EQ(result.values[1], 0u);
}

TEST(block_starts, invalid_dimensions_and_zero_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    auto* acc = spla::get_acc_cl();

    WorkSplitInput input;
    input.offsets_a = cl::Buffer(acc->get_context(), CL_MEM_READ_ONLY, sizeof(uint) * 2);
    input.a_rows    = 1;
    input.a_cols    = 5;
    input.b_rows    = 4;
    input.b_cols    = 2;
    input.nnz_a     = 3;

    WorkSplitConfig config;
    config.threads        = 4;
    config.nnz_per_thread = 2;

    WorkSplitState state;
    EXPECT_EQ(determine_block_starts(acc->get_queue_default(), input, config, state, acc->get_alloc_tmp()),
              spla::Status::InvalidArgument);
    EXPECT_EQ(state.block_starts.get(), nullptr);

    input.a_rows    = 0;
    input.a_cols    = 4;
    input.offsets_a = cl::Buffer();
    EXPECT_EQ(determine_block_starts(acc->get_queue_default(), input, config, state, acc->get_alloc_tmp()),
              spla::Status::InvalidArgument);
    EXPECT_EQ(state.block_starts.get(), nullptr);
    acc->get_alloc_tmp()->free_all();
}

TEST(state, clears_all_ranges) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    expect_state(run_state(test_case), test_case);
}

TEST(state, sentinel_scope) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    test_case.head_slots        = test_case.a_rows + 1;
    test_case.chunk_count_slots = test_case.a_rows + 1;
    expect_state(run_state(test_case), test_case);
}

TEST(state, stride_is_a_rows) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    test_case.a_rows = 3;
    test_case.nnz    = 56;
    expect_state(run_state(test_case), test_case);
}

TEST(state, budget_defaults) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    WorkSplitConfig config;
    EXPECT_EQ(config.chunk_alloc_budget(), 391u);
    EXPECT_EQ(config.chunk_element_budget(2), 520u);

    StateCase test_case;
    expect_state(run_state(test_case), test_case);
}

TEST(state, budget_boundaries) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase alloc_case;
    alloc_case.alloc_slots  = state_chunk_alloc_budget(alloc_case) - 1;
    const auto alloc_result = run_state(alloc_case);
    EXPECT_EQ(alloc_result.status, spla::Status::InvalidArgument);
    EXPECT_EQ(alloc_result.alloc, std::vector<uint>(alloc_case.alloc_slots, PATTERN));

    StateCase element_case;
    element_case.element_slots = state_chunk_element_budget(element_case) - 1;
    const auto element_result  = run_state(element_case);
    EXPECT_EQ(element_result.status, spla::Status::InvalidArgument);
    EXPECT_EQ(element_result.element, std::vector<uint>(element_case.element_slots, PATTERN));
}

TEST(state, empty_merge_buffers_ok) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    test_case.last_shared_rows = 0;
    test_case.provide_handled  = false;
    test_case.provide_restart  = false;
    test_case.provide_element  = false;
    expect_state(run_state(test_case), test_case);
}

TEST(state, empty_required_rejected) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    for (uint which = 0; which < 6; ++which) {
        StateCase test_case;
        switch (which) {
            case 0:
                test_case.provide_head = false;
                break;
            case 1:
                test_case.provide_chunk_count = false;
                break;
            case 2:
                test_case.provide_offsets = false;
                break;
            case 3:
                test_case.provide_completion = false;
                break;
            case 4:
                test_case.provide_alloc = false;
                break;
            default:
                test_case.provide_counter = false;
                break;
        }
        EXPECT_EQ(run_state(test_case).status, spla::Status::InvalidArgument) << "buffer " << which;
    }
}

TEST(state, custom_generalized_budget) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    test_case.generalized_merge_max_path_options = 8;
    test_case.helper_overhead                    = 4;
    test_case.last_shared_rows                   = 3;
    EXPECT_EQ(state_chunk_element_budget(test_case), 36u);
    expect_state(run_state(test_case), test_case);
}

TEST(state, chunk_counter_boundary) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase test_case;
    test_case.last_shared_rows = state_required_blocks(test_case) + 3;
    EXPECT_EQ(run_state(test_case).status, spla::Status::InvalidArgument);
}

TEST(state, invalid_buffer_sizes) {
    if (!ensure_opencl()) {
        GTEST_SKIP() << "OpenCL accelerator is not available";
    }

    StateCase completion_case;
    completion_case.completion_slots = state_required_blocks(completion_case) + 1;
    const auto completion_result     = run_state(completion_case);
    EXPECT_EQ(completion_result.status, spla::Status::InvalidArgument);
    EXPECT_EQ(completion_result.completion, std::vector<uint>(completion_case.completion_slots, PATTERN));

    StateCase element_case;
    element_case.element_slots = state_chunk_element_budget(element_case) - 1;
    const auto element_result  = run_state(element_case);
    EXPECT_EQ(element_result.status, spla::Status::InvalidArgument);
    EXPECT_EQ(element_result.element, std::vector<uint>(element_case.element_slots, PATTERN));
}

SPLA_GTEST_MAIN_WITH_FINALIZE
