# Detailed Plan: #341 — OpenCL mxm: reduce register pressure and spills in mxm_merge_generalized.cl

## Subtasks

### S1: Narrow load/combine scope, hoist write-loop chunk pointers, simplify `anti_licm_zero` addressing, add `restrict`, and move `sort_keys` into `MggScratch` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_generalized.cl`:
  - Move `sort_keys[MGG_MAX_CHUNKS]` from `MxMMergeGeneralizedCommon` into the `MggScratch` union (with `barrier(CLK_LOCAL_MEM_FENCE)` between reading `scratch.sort_keys` into private `keys` and calling `spla_mgg_sort_index` on `scratch.index_sort`).
  - Add `restrict` to non-aliasing `__global` pointer parameters of `spla_mxm_merge_generalized_kernel`.
  - Simplify redundant `lid_s`, `lid_w`, `lid_sac`, `lid_out` reads of `anti_licm_zero` to a single `lid_loop = lid + anti_licm_zero` at the top of the `while (true)` loop, and factor repeated `start + (uint) work_element[i]` / `(uint) work_chunk[i]` addressing in the load loop.
  - Narrow the scope of `work_chunk`, `work_element`, `keys`, and `values` to a `{ ... }` block enclosing `wd_assign_striped`, the load loop, and `spla_sac_sort_and_combine_entries` (matching `GALATIC/include/device/acSpGEMM_MergeGeneralized.cuh:541-593`).
  - Hoist invariant `out_header`, `out_values`, and `out_indices` lookups out of the `written` write loop.
- `src/opencl/cl_mxm_merge_generalized.hpp`:
  - Update `mgg_common_local_bytes` from `5u * chunks` to `4u * chunks` (since `sort_keys` moved into `MggScratch`) and include `MGG_MAX_CHUNKS * sizeof(uint32_t)` in `mgg_index_sort_local_bytes` / `merge_generalized_local_memory_bytes`.
- Regenerate `src/opencl/generated/auto_mxm_merge_generalized.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_merge_generalized` and full `run_tests.py` (37 test suites).
- Measure register spill (`//.spill size`, `//.spill flag`, `*_simd*_entry_*.asm` via `IGC_ShaderDumpEnable=1`) and `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` with `LWS=256`.
- Verify correctness against SuiteSparse:GraphBLAS on all 7 graphs × 5 semirings for 3 iterations.

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (with `Closes #341` on the S1 commit).

**Spec:**
- `sort_keys` is written in `if (lid == 0u)` before any `MggScratch` member is used, and read into private `keys` right before `spla_mgg_sort_index`; a `barrier(CLK_LOCAL_MEM_FENCE)` after loading `keys` ensures `scratch.index_sort` does not overwrite `scratch.sort_keys` prematurely.
- `common.chunk_offset` and `num_out` are invariant across the `written` loop, so hoisting `spla_chunk_header`, `spla_chunk_values`, and `spla_chunk_indices` out of the loop eliminates repeated address calculations per iteration.
