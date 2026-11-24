# Detailed plan: OpenCL mxm (SpGEMM) kernel (task #252)

Integration branch: `gsv/agentify` (stacked mode). Feature branch: `mxm-opencl`.

Scope of this plan is the GALATIC step-1 preparation only: pool-size estimation
and allocation of the two GPU buffers. The work-distribution step already
planned in `/home/dmitry-sergeev/SPLA/impl_plan.md` is explicitly out of scope.

### S1: Add chunk pool size estimator [done 10b92c67]

**Code:** `src/opencl/cl_mxm_chunk_estimate.hpp` — internal `spla::cl_mxm`
module with `ChunkPoolTraits`, `ChunkPoolInput`, `ChunkPoolEstimate` and
`estimate_chunk_pool(...)`; header registered in `SRC_OPENCL` in
`CMakeLists.txt`. Reuses `spla::Status` from `include/spla/config.hpp` and
`aligns()` from `src/core/common.hpp`.

**Tests:** `tests/test_mxm_chunk_estimate.cpp` — 15 GoogleTest cases registered
as `test_mxm_chunk_estimate` in `tests/CMakeLists.txt`. Covers all zero inputs,
invalid dimensions, invalid device memory, zero value/index width, reference
values, dense overlap, early break, both memory caps and non-default value
width. No OpenCL context is created.

**Docs:** this file is the record of the internal contract; no public API is
introduced, so no `include/` API reference or README navigation change is
required.

**Spec:**
- `ChunkPoolTraits`: `overallocation_factor=1.1f`,
  `chunk_pointer_overestimation_factor=4`, `chunk_overallocation_factor=1.0f`,
  `min_expected_nnz=10'000'000`, `max_expected_nnz=500'000'000`,
  `last_chunk_buffer_requirement_ratio=1.0f`, `threads=256`,
  `retain_elements_per_thread=4`, `merge_pointer_reserve=16*1024`,
  `max_pool_bytes=3ull*1024*1024*1024`, `index_alignment=16`.
- `ChunkPoolInput` carries `a_rows`, `a_cols`, `b_rows`, `b_cols`, `a_nnz`,
  `b_nnz`, `value_bytes`, `index_bytes`, `device_global_mem_bytes` as
  `std::size_t`.
- Zero inputs (`a_rows`, `b_rows`, `b_cols`, `a_nnz` or `b_nnz` equal to zero)
  return `Status::Ok` with a value-initialized `ChunkPoolEstimate`.
- For a non-zero plan, invalid dimensions (`a_cols != b_rows`), zero device
  memory, zero value width or zero index width return
  `Status::InvalidArgument`.
- Formulas follow `GALATIC/source/device/Multiply.cuh:167-188`: row averages,
  geometric overlap, output/intermediate estimates, merge loop bounded by
  `retain_elements_per_thread * threads`, merge-pointer estimate, expected NNZ,
  raw pool bytes, cap and 16-byte alignment.
- `raw_pool_bytes` keeps the GALATIC shape
  `(max(value_bytes, value_bytes) + index_bytes) * expected_nnz *
  chunk_overallocation_factor`; the duplicated `max` operand is intentional for
  a future split of semiring input/output value widths.
- The intended deviation from GALATIC is to clamp in `double` before casting
  to `std::size_t`, avoiding overflow UB for pathological estimates.
- Key fixed expectations: small reference `chunk_pool_bytes=80'000'000`,
  `chunk_pointer_bytes=524'288`; early break `chunk_pool_bytes=1'760'000'032`;
  8 GiB device cap `2'863'311'536`; 32 GiB device cap `3'221'225'472`.

### S2: Allocate mxm chunk pool buffers [done bf7210c0]

**Code:** `src/opencl/cl_mxm_chunk_pool.hpp` — internal `ChunkPool` with two
`cl::Buffer` members plus `allocate_chunk_pool(...)` and
`free_chunk_pool(...)`; header registered in `SRC_OPENCL` in `CMakeLists.txt`.
Reuses `CLAlloc` from `src/opencl/cl_alloc.hpp` and the S1 estimate type.

**Tests:** `tests/test_opencl_mxm_chunk_pool.cpp` — three tests registered as
`test_opencl_mxm_chunk_pool` in `tests/CMakeLists.txt`. Verifies both requested
buffer sizes, zero-plan no-op, aligned real device cap and idempotent cleanup;
`RecordingAlloc` records sizes without reserving multi-gigabyte buffers and
`CountingAlloc` asserts that repeated cleanup does not free twice.

**Docs:** this file records the buffer-ownership contract; the module stays
internal, so no public documentation is added.

**Spec:**
- `allocate_chunk_pool` frees any previous buffers, stores the estimate and
  returns `Status::Ok` without allocations for `estimate.is_zero` or for a plan
  with both byte sizes equal to zero.
- Non-zero sizes are allocated as two independent `CLAlloc::alloc` calls:
  `chunk_storage` first, `chunk_pointers` second. This mirrors GALATIC's arena
  and chunk-pointer table while respecting spla's shared GPU resource model.
- When `CL_HPP_ENABLE_EXCEPTIONS` is defined, `cl::Error` is caught, already
  allocated buffers are released and `Status::Error` is returned.
- `free_chunk_pool` releases each non-null buffer through the same allocator,
  resets both handles and is safe to call repeatedly.
- The last subtask commit carries `Closes #252` as a standalone line.

## Design Notes (discovered during implementation)

### Authoritative user guidance

The following guidance was given during the task and is preserved here in
English translation, as requested, as the authoritative design record. The
earlier working-tree-only and no-issues instruction was later superseded by the
explicit request to install graphviz, finish the documented gate, update this
plan, commit per subtask, mark subtasks done and update issue #252.

- Internal module (recommended)
- By per-row I simply meant estimating the pool as in GALATIC. This is an imprecise wording of Algorithm Semantics
- Through CLAlloc (recommended)
- Working tree only (recommended)
- Explicit zero plan (recommended)
- 3 GiB and global mem size / 3 (recommended)
- Yes, both buffers (recommended)
- but it can be changed at any time, right? If so, leave it
- Yes, record everything in detail in impl_plan.md; the skills in spla describe HOW to plan. The task is to implement the work distribution 1:1 as in GALATIC. This is a concrete task that is split into Si subtasks, each with documentation and detailed tests.
- Yes, install it, finish the work. Then reflect in detailed_plan.md, as required, what you did; commit according to the rule of one commit per subtask; mark it as done; reflect it in issue #252; in short, as in the skills. The next step is already planned in impl_plan.md — this is not your area of responsibility, finish only what you were doing.
- Stop, you are currently on the mxm-opencl branch. It is already branched from gsv/agentify. Work in it.

### Corrected expectation

In `estimate.early_chunk_break`, the initial expected value
`chunk_pool_bytes=2'640'000'048` was wrong. With `value_bytes=4`,
`index_bytes=4` and `expected_nnz=220'000'004`, the GALATIC formula gives
`8 * 220'000'004 = 1'760'000'032`. The implementation was already correct; the
test and the external implementation plan were corrected to the computed value.

### Review fixes

Code review found three test-side issues, fixed in follow-up commits:
- `c8430374` — compare the capped pool size against the 16-byte-aligned limit,
  matching the estimator and avoiding failures on devices with unaligned
  `global / 3`.
- `1659ff4f` — cover zero `value_bytes` and zero `index_bytes` InvalidArgument
  branches.
- `67e7a6e2` — count allocator frees through `CountingAlloc` and assert that a
  repeated `free_chunk_pool` call is a no-op.

### Verification

- Build: `python3 ./build.py --build-dir=build --build-type=Release --nt=4 --tests=YES` — passed.
- Tests: `python3 ./run_tests.py --build-dir=build` — 0 failures, 0 skipped.
- Style: `clang-format --dry-run -Werror` across `include/`, `src/`, `tests/`, `examples/` — passed.
- Docs: `doxygen Doxyfile && SPLA_DOCS=true python3 -m pdoc -o pydocs python/pyspla` — exit 0 after installing graphviz locally under `~/.local/share/graphviz` and generating the plugin config with `dot -c`.
- Blocked subtasks: none. Skipped tests: none.
