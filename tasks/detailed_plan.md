# Detailed plan: Fix range_out buffer off-by-one failure in assign_combine_blocks (task #299)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/299-fix-range-out-buffer-assign-combine`, created from `mxm-opencl`.

Task: "Fix range_out buffer off-by-one failure in assign_combine_blocks:
• Allocate range_out with + 1u slot and validate against n instead of n + 1u in scan checks.
• Refs: Multiply.cuh:618-628, cl_mxm_pipeline.hpp:688, cl_mxm_assign_combine_scan.hpp:259."

### Analysis & Architectural Decisions

1. **GALATIC Reference (`Multiply.cuh:618-628`)**:
   In GALATIC, `combineBlockOffsets` (used for merge block assignments) is allocated with `numSharedRows + 1` headroom:
   `if (combineBlockOffsetsSize < 4 * (numSharedRows + 1)) ... combineBlockOffsetsSize = 4 * (numSharedRows + 1024);`.
   In SPLA's OpenCL pipeline (`cl_mxm_pipeline.hpp:688`), `range_out` was allocated as:
   `auto range_out = cl_mxm_buffer<uint>(allocator, queue, static_cast<std::size_t>(num_shared_rows) * 2u, 0u);`
   Allocating with `+ 1u` slot requires:
   `auto range_out = cl_mxm_buffer<uint>(allocator, queue, (static_cast<std::size_t>(num_shared_rows) + 1u) * 2u, 0u);`

2. **Scan Range Validation Bug (`cl_mxm_assign_combine_scan.hpp:257-260`)**:
   In `detail::assign_scan_run`, buffer validation for `load_kind == 2` and `load_kind == 4` checked:
   ```cpp
   (load_kind == 2 && !assign_scan_buffer_ok(ranges, static_cast<std::size_t>(n) + 1u, sizeof(AssignRange))) ||
   (load_kind == 4 && !assign_scan_buffer_ok(ranges, static_cast<std::size_t>(n) + 1u, 2u * sizeof(uint)))
   ```
   However, in `mxm_assign_combine_blocks.cl:163-178` (`load_value`):
   When `id >= active_rows - 1u`, the kernel returns `(SCAN_TYPE) 0x80000001u` without reading `id + 1u`.
   Therefore, elements at index `>= n` are NEVER read; the buffer only needs `n` entries.
   Checking against `static_cast<std::size_t>(n) + 1u` caused spurious `InvalidArgument` failures whenever a buffer with exactly `n` slots (such as even `n` where `temp_mem_size_bytes(n)` aligns to `n * 8` bytes) was passed.
   Validating against `static_cast<std::size_t>(n)` resolves the off-by-one check failure.

---

### S1: Fix range_out allocation in pipeline and validate against n in scan checks [done]

**Code:**
- In `spla/src/opencl/cl_mxm_pipeline.hpp`:
  - Allocate `range_out` with `(static_cast<std::size_t>(num_shared_rows) + 1u) * 2u` slots (+1u slot).
- In `spla/src/opencl/cl_mxm_assign_combine_scan.hpp`:
  - Validate `ranges` against `static_cast<std::size_t>(n)` instead of `static_cast<std::size_t>(n) + 1u` for `load_kind == 2` and `load_kind == 4`.

**Tests:**
- Built and ran existing tests:
  `test_opencl_mxm_assign_combine_blocks`
  `test_opencl_mxm_assign_combine_scan`
  `test_opencl_mxm_pipeline`

**Docs:**
- Updated `tasks/detailed_plan.md` and `tasks/global_plan.md`.

**Spec:**
- `range_out` allocated with `+ 1u` slot headroom matching GALATIC.
- `assign_scan_run` validates `ranges` buffer against `n` rather than `n + 1u`.
- No regressions in pipeline or assign-combine tests.

---

### S2: Add unit tests for exact-n ranges buffer in scan and pipeline assign_combine_blocks [done]

**Code:**
- In `spla/tests/test_opencl_mxm_assign_combine_scan.cpp`:
  - Added unit test `OpenClAssignCombineScan.ExactSizeRangesBuffer` verifying `scan_block_marker_pairs` and `scan_block_markers` with a `ranges` buffer of exact size `n` (without `+ 1u` padding).
- In `spla/tests/test_opencl_mxm_assign_combine_blocks.cpp`:
  - Added unit test `OpenClAssignCombineBlocks.ExactNRangeBufferEvenN` verifying `assign_combine_blocks` with exact size buffer and even `n`.

**Tests:**
- Ran `test_opencl_mxm_assign_combine_scan` and `test_opencl_mxm_assign_combine_blocks` (all tests passed).

**Docs:**
- Updated `tasks/detailed_plan.md`.

**Spec:**
- Unit tests verify that scan and assign-combine operations succeed when `ranges` buffer is sized to exactly `n` slots.

---

### S3: Final quality checks, review, and integration [done]

**Code:**
- Ran clang-format v21 check over all C/C++ sources (`find include src tests examples ... -print0 | xargs -0 clang-format --dry-run -Werror`).
- Verified Doxygen and Python documentation generation (`doxygen Doxyfile && SPLA_DOCS=true pdoc -o pydocs python/pyspla`).
- Built Release with unit tests enabled.

**Tests:**
- Ran full unit-test suite via `python ./run_tests.py --build-dir=build` (all 35 test suites passed).

**Docs:**
- Marked all subtasks `[done]` in `tasks/detailed_plan.md` and `tasks/global_plan.md`.
- Mirrored updated plan to issue #299 and hub #251.

**Spec:**
- Full quality gate passes.
- Feature branch rebased and fast-forward merged into `mxm-opencl`.
