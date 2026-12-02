# Detailed plan: #314 Fix intra-workgroup `counts`/`scan_sum` race in `spla_mxm_merge_simple_kernel`

## Subtasks

### S1: Add `barrier(CLK_LOCAL_MEM_FENCE)` before `wd_initialize` in `spla_mxm_merge_simple_kernel`, regenerate header, document, and add multi-subgroup stress test [done]

**Code:**
- `src/opencl/kernels/mxm_merge_simple.cl`:
  - Add `barrier(CLK_LOCAL_MEM_FENCE);` after reading `scratch.load.counts[LM_ADDR(lid * 2u)]` and `scratch.load.counts[LM_ADDR(lid * 2u + 1u)]` (line 223) and before `wd_initialize(scratch.work.work_sum, scratch.work.scan_sum, thread_counts, lid);`.
- `src/opencl/generated/auto_mxm_merge_simple.hpp`:
  - Regenerate via `python3 generate.py`.
- Reuse existing `CLProgramBuilder`, `generate.py`, `cl_mxm::merge_simple`, and `RunCase`/`run_case`/`expect_output` in `tests/test_opencl_mxm_merge_simple.cpp`.

**Tests:**
- `tests/test_opencl_mxm_merge_simple.cpp`:
  - Extend `MergeConfig` with configurable `threads` (default `kThreads`) and `input_elements_per_thread` (default `kInputElements`).
  - Add `TEST(mxm_merge_simple, preserves_counts_across_subgroups_on_work_union_overlap)` running `threads = 256u`, `input_elements_per_thread = 4u` over 256 shared rows in one block across multiple iterations, specifically exercising tail rows (`lid = 249..255`) whose `scratch.load.counts[LM_ADDR(lid * 2u + i)]` overlap `scratch.work.scan_sum` inside `union MxMMergeSimpleScratch` after `c2e3187c` unpadded `work_sum`.
  - Verify `test_opencl_mxm_merge_simple`, `test_opencl_mxm_pipeline`, `test_opencl_mxm`, and full CPU/GPU suite pass with 0 failures and 0 skipped.

**Docs:**
- `src/opencl/cl_mxm_merge_simple.hpp`:
  - Add Doxygen comment on `merge_simple_work_local_bytes` / `merge_simple` documenting the `MxMMergeSimpleScratch` union aliasing between `load.counts` and `work.scan_sum` (due to unpadded `work_sum`) and the required `barrier(CLK_LOCAL_MEM_FENCE)` before `wd_initialize`.
- `tasks/global_plan.md`:
  - Add T42 / `#314` and mark `[done #314]` upon integration (`Closes #314` in S1 commit).

**Spec:**
- Do not re-pad `work_sum` (keep `MS_THREADS * 2u + 1u` unpadded layout from `313-S2`).
- Keep all other merge kernels (`mxm_merge_max_chunks.cl`, `mxm_merge_generalized.cl`) unchanged (both already synchronize with `barrier(CLK_LOCAL_MEM_FENCE)` before `wd_initialize`).
