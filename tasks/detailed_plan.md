# Detailed Plan: #343 — OpenCL mxm: further reduce register pressure and spills in mxm_merge_generalized.cl

## Subtasks

### S1: Narrow `chunk_work_elements` and `wd_initialize` scope and factor `sample_offsets` difference in `mxm_merge_generalized.cl` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_generalized.cl`:
  - Wrap `chunk_work_elements` and `wd_initialize` in an inner `{ ... }` block so `chunk_work_elements` and `look_for` die before `wd_assign_striped` and `spla_sac_sort_and_combine_entries`.
  - Factor repeated `common.elements_handled` and `common.sample_offsets[lid_s] - handled` computations in the path-boundary check.
- Regenerate `src/opencl/generated/auto_mxm_merge_generalized.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_merge_generalized` and `IGC_ShaderDumpEnable=1` + `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` (`LWS=256`).

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #343`).

**Spec:**
- `chunk_work_elements` and `look_for` are only used to populate `scratch.work` via `wd_initialize`, so scoping them to an inner block prevents them from overlapping with `wd_assign_striped` and `spla_sac_sort_and_combine_entries`.
