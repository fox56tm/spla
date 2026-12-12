# Detailed Plan: #342 — OpenCL mxm: further reduce register pressure and spills in mxm_merge_simple.cl

## Subtasks

### S1: Narrow `work_element`, `within_element`, `thread_counts`, and `column_mask` lifetimes and remove `access`/`count`/`value_offset`/`index_offset` private arrays in `mxm_merge_simple.cl` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_simple.cl`:
  - Scope `thread_counts` to `wd_initialize` so it dies before `wd_assign_striped`.
  - Scope `work_element` and `within_element` to an inner `{ ... }` block enclosing `wd_assign_striped` and the `keys`/`values` load loop so both 8-element `int` arrays die before `spla_sac_sort_and_combine_entries` is called.
  - Scope `column_mask` locally to the load loop and the `written` output loop instead of holding it live across `spla_sac_sort_and_combine_entries`, `spla_chunk_alloc`, and `spla_chunk_place`.
- Regenerate `src/opencl/generated/auto_mxm_merge_simple.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_merge_simple` and `IGC_ShaderDumpEnable=1` + `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` (`LWS=256`).

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #342`).

**Spec:**
- `work_element` and `within_element` are only consumed by the `keys`/`values` load loop; narrowing them into an inner block frees 16 `int` registers per thread before `spla_sac_sort_and_combine_entries`.
