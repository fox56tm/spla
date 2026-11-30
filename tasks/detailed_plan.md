# Detailed plan: Fix chunk_counter clearing & remove bogus last_shared_rows check (task #300)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/300-fix-chunk-counter-clearing`, created from `mxm-opencl`.

Task: "Fix chunk_counter clearing & remove bogus last_shared_rows check:
• Zero chunk_counter across completion_count (blocks) instead of shared_rows, and drop last_shared_rows > required_blocks + 2 guard.
• Refs: Multiply.cuh:320-323, acSpGEMM_DetermineBlockStarts.cuh:86-91, cl_mxm_work_split.hpp:106, mxm_work_split.cl:78."

### Analysis & Architectural Decisions

1. **GALATIC Reference (`Multiply.cuh:320-323`, `acSpGEMM_DetermineBlockStarts.cuh:86-91`)**:
   In GALATIC, `chunk_counter` is allocated with `(requiredBlocks + 2) * sizeof(uint32_t)` (per-block allocation, sized to completion blocks):
   ```cpp
   chunk_counter_cptr.assure((requiredBlocks + 2) * sizeof(uint32_t));
   chunk_counter = chunk_counter_cptr.get<uint32_t>();
   ```
   In `cl_mxm_work_split.hpp:138`, `state.chunk_counter` is checked against `block_slots` (`required_blocks + 2`).
   However, in `mxm_work_split.cl:75-79`, `g_chunk_counter` was previously zeroed inside the `shared_rows` loop:
   ```c
   for (int i = id; i < shared_rows; i += num_other) {
       g_shared_rows_handled[i] = 0;
       g_restart_completion[i] = 0;
       g_chunk_counter[i] = 0;
   }
   ```
   Because `g_chunk_counter` is indexed per-block (by `block_idx`), zeroing it across `shared_rows` failed to clear block slots when `shared_rows < completion_count`, or caused out-of-bounds writes when `shared_rows > completion_count`.
   Zeroing `g_chunk_counter` must occur across `completion_count` (blocks):
   ```c
   for (int i = id; i < completion_count; i += num_other) {
       g_completion_status[i] = 0;
       g_chunk_counter[i] = 0;
   }
   ```

2. **Bogus `last_shared_rows` Guard Removal (`cl_mxm_work_split.hpp:106`)**:
   In `cl_mxm_work_split.hpp:106`:
   ```cpp
   if (state.last_shared_rows > required_blocks + 2 || ...) return Status::InvalidArgument;
   ```
   `last_shared_rows` is the number of shared rows from the previous iteration (bounded by matrix rows, not compute blocks). Tying `last_shared_rows` to `required_blocks + 2` is bogus and caused premature `InvalidArgument` failures whenever `last_shared_rows > required_blocks + 2`.
   Dropping `state.last_shared_rows > required_blocks + 2` restores proper GALATIC work split semantics.

---

### S1: Zero chunk_counter across completion_count and drop bogus last_shared_rows check [done]

**Code:**
- In `spla/src/opencl/kernels/mxm_work_split.cl`:
  - Zeroed `g_chunk_counter[i] = 0;` in the `completion_count` loop instead of `shared_rows` loop.
- In `spla/src/opencl/cl_mxm_work_split.hpp`:
  - Dropped `state.last_shared_rows > required_blocks + 2` guard.
- Ran `python generate.py` to regenerate `spla/src/opencl/generated/auto_mxm_work_split.hpp`.

**Tests:**
- Built Release with unit tests enabled.

**Docs:**
- Updated `tasks/detailed_plan.md` and `tasks/global_plan.md`.

**Spec:**
- `chunk_counter` zeroed across `completion_count` blocks.
- `last_shared_rows` guard `> required_blocks + 2` removed.
- Generated OpenCL headers in sync.

---

### S2: Update work-split reference and unit tests for completion_count chunk_counter clearing and unconstrained last_shared_rows [done]

**Code:**
- In `spla/tests/test_opencl_mxm_work_split.cpp`:
  - In `reference_state`, zeroed `expected.counter` in the `blocks` loop (`completion_count`) instead of `last_shared_rows`.
  - Updated `TEST(state, chunk_counter_boundary)` to verify that `last_shared_rows > required_blocks + 2` succeeds with `Status::Ok` and clears `chunk_counter` across `blocks`.

**Tests:**
- Ran `test_opencl_mxm_work_split` (all 20 tests passed).

**Docs:**
- Updated `tasks/detailed_plan.md`.

**Spec:**
- Work-split test suite verifies per-block zeroing of `chunk_counter` and successful execution when `last_shared_rows > required_blocks + 2`.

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
- Mirrored updated plan to issue #300 and hub #251.

**Spec:**
- Full quality gate passes.
- Feature branch rebased and fast-forward merged into `mxm-opencl`.
