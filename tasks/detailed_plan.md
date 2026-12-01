# Detailed plan: Optimize cl_mxm_pipeline.hpp allocations, merge skip, and staging (task #301)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/301-optimize-pipeline-allocs-and-staging`, created from `mxm-opencl`.

Task: "In cl_mxm_pipeline.hpp, eliminate redundant enqueueFillBuffer calls via uninitialized buffer allocation for arrays already cleared by kernels or overwritten before reading, and skip the merge loop/queue barriers when restart_rows == 0 (also replace enqueueMapBuffer/Unmap in ClMxmStaging with direct enqueueReadBuffer/enqueueWriteBuffer). Refs: cl_mxm_pipeline.hpp:175-195, 569-598, 714-755; GALATIC Multiply.cuh:298-307, 613."

### Analysis & Architectural Decisions

1. **Uninitialized Buffer Allocation (`cl_mxm_pipeline.hpp:287-299, 569-598, 688-689, 714-734`)**:
   In `GALATIC/source/device/Multiply.cuh:298-307`, device buffers are allocated from the pool without host-side `memset` when they are either cleared by `determine_block_starts` or overwritten before being read.
   We introduce `cl_mxm_uninit_buffer<T>(CLAlloc& allocator, std::size_t slots)` which calls `allocator.alloc(slots * sizeof(T))` without `enqueueFillBuffer`:
   - `determine_block_starts` (`mxm_work_split.cl`) already zeroes `output_row_list_head`, `output_row_chunk_count`, `output_row_offsets`, `completion_status`, `chunk_alloc_flags`, `shared_rows_handled`, and `chunk_counter`.
   - `compute_spgemm_part` writes `shared_rows_tracker` before `assign_combine_blocks` reads it (`0..num_shared_rows - 1`), whereas `output_row_count` uses `atomic_add` and must stay zero-filled.
   - `expected_overlap`, `expected_overlap_inv`, and `nnz_buffer` are initialized to non-zero values (`overlap_bits`, `overlap_inv_bits`, `nnz_a`) and keep `cl_mxm_buffer`.
   - `range_out` and `per_block_offsets` are overwritten by `assign_combine_blocks` before reading.
   - Inside the merge path (`restart_rows != 0u`), `dummy_offsets`, `chunk_pre_alloc`, and all `restart_*` arrays (`restart_indices`, `restart_indices_kind`, `restart_values`, `restart_values_kind`, `restart_multiplier`, `restart_counts`, `restart_num_chunks`, `restart_samples`, `restart_paths`) are either unused or only written on restart before being read on a subsequent restart. `handled` and `restart_state` are read on the first merge iteration and must stay zero-filled.

2. **Skip Merge Loop & Queue Barriers when `restart_rows == 0` (`cl_mxm_pipeline.hpp:711-891`, `Multiply.cuh:613`)**:
   When `restart_rows == 0u`, no rows require merging (`simple`, `max_chunks`, `generalized` are all 0). `cl_mxm_copy_row_counts` was already invoked at line 682, so when `restart_rows == 0u` we skip allocating merge buffers, resetting flags, creating `ClMxmMergeQueues`, and running the merge loop/queue barriers; instead we directly run `compute_row_offsets` and read `output_count` from `split.output_row_offsets[a_rows]`.

3. **Direct `enqueueReadBuffer` / `enqueueWriteBuffer` in `ClMxmStaging` (`cl_mxm_pipeline.hpp:161-214`)**:
   Replace `enqueueCopyBuffer` + `enqueueMapBuffer` + `std::memcpy` + `enqueueUnmapMemObject` in `ClMxmStaging::read` and `ClMxmStaging::write` with direct blocking `queue.enqueueReadBuffer` and `queue.enqueueWriteBuffer`. Remove the unused pinned staging buffer and `reserve()`/`handle()`/`capacity()` helpers, and update `tests/test_opencl_mxm_pipeline.cpp` accordingly.

---

### S1: Implement uninitialized buffer helper, restart_rows == 0 fast path, and direct ClMxmStaging I/O [done]

**Code:**
- In `spla/src/opencl/cl_mxm_pipeline.hpp`:
  - Replace `enqueueMapBuffer`/`enqueueUnmapMemObject` in `ClMxmStaging::read` and `ClMxmStaging::write` with direct `enqueueReadBuffer`/`enqueueWriteBuffer`.
  - Add `cl_mxm_uninit_buffer<T>(CLAlloc& allocator, std::size_t slots)`.
  - Switch kernel-cleared / overwritten-before-read buffers in `multiply_unfiltered` to `cl_mxm_uninit_buffer`.
  - When `restart_rows == 0u`, skip merge buffer allocations, `ClMxmMergeQueues`, barriers, and the merge loop; directly run `compute_row_offsets` and read `output_count`.

**Tests:**
- Build Release with unit tests enabled.

**Docs:**
- Update `tasks/detailed_plan.md`.

**Spec:**
- No redundant `enqueueFillBuffer` for kernel-cleared or overwritten-before-read buffers.
- No merge queue creation, barriers, or merge loop when `restart_rows == 0u`.
- `ClMxmStaging` uses direct `enqueueReadBuffer`/`enqueueWriteBuffer`.

---

### S2: Update ClMxmStaging unit tests and verify pipeline tests [pending]

**Code:**
- In `spla/tests/test_opencl_mxm_pipeline.cpp`:
  - Update `TEST(mxm_pipeline, reuses_pinned_staging)` (rename to `reads_and_writes_buffers` or update assertions) to test `cl_mxm_read` and `cl_mxm_write` without removed `staging.handle()`/`staging.capacity()`.
  - Remove `staging.capacity()` check in `TEST(mxm_pipeline, packs_status_slots)`.

**Tests:**
- Run `test_opencl_mxm_pipeline` and `test_opencl_mxm`.

**Docs:**
- Update `tasks/detailed_plan.md`.

**Spec:**
- All pipeline and mxm tests pass.

---

### S3: Final quality checks, review, and integration [pending]

**Code:**
- Run `clang-format` v21 check over all C/C++ sources.
- Verify Doxygen and Python documentation generation.
- Build Release with unit tests enabled.

**Tests:**
- Run full unit-test suite via `python ./run_tests.py --build-dir=build`.

**Docs:**
- Mark all subtasks `[done]` in `tasks/detailed_plan.md` and `[done #301]` in `tasks/global_plan.md`.
- Mirror updated plan to issue #301 and hub #251.

**Spec:**
- Full quality gate passes.
- Feature branch rebased and fast-forward merged into `mxm-opencl` with `Closes #301` on S3 commit.
