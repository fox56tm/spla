# Detailed Plan: #329 — OpenCL primitives: optimize block_scan and spla_block_scan_sum_uint in prefix_sum.cl

## Subtasks

### S1: Optimize `SPLA_DEFINE_BLOCK_SCAN_SCALAR`, `SPLA_DEFINE_BLOCK_SCAN_SUBGROUP`, `SPLA_DEFINE_BLOCK_SCAN`, add `SPLA_DEFINE_BLOCK_SCAN_REG`, and use it in `mxm_compute_spgemm_part.cl`

**Code:**
- `src/opencl/kernels/prefix_sum.cl`:
  - `SPLA_DEFINE_BLOCK_SCAN_SCALAR` (`SPLA_HAS_SUBGROUPS == 1`): remove unused `sub_group_broadcast(lane_inclusive, sg_size - 1u)` (`sg_lid == sg_size - 1u` already holds `lane_inclusive`).
  - `SPLA_DEFINE_BLOCK_SCAN_SUBGROUP` (`SPLA_HAS_SUBGROUPS == 1`): use separate `__local type sg_agg[32]` instead of aliasing `values[...]`, dropping 2 barriers (4 -> 2), and remove dead `last_item`.
  - `SPLA_DEFINE_BLOCK_SCAN` (`SPLA_HAS_SUBGROUPS == 1`): use separate `__local type sg_agg[32]` instead of aliasing `values[...]`, dropping 2 barriers (4 -> 2).
  - `SPLA_HAS_SUBGROUPS == 0` fallback (`SPLA_DEFINE_BLOCK_SCAN_SCALAR` and `SPLA_DEFINE_BLOCK_SCAN_RAKING`): remove dead `last_val`, `last_item`, and `r_last`.
  - Add `SPLA_DEFINE_BLOCK_SCAN_REG(name, scalar_name, type, op, identity, items)` for register-array exclusive block scan.
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Instantiate `SPLA_DEFINE_BLOCK_SCAN_REG` for `spla_csp_direct_scan_reg` and use it in the direct-row compaction path instead of copying `direct_flags` to `direct_scan` + `barrier` + `spla_block_scan_sum_uint`.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python3 ./generate.py`.

**Tests:**
- Run `test_opencl_block_scan`, `test_opencl_mxm_merge_max_chunks`, `test_opencl_mxm_merge_generalized`, `test_opencl_compute_spgemm_part`, `test_opencl_mxm_pipeline`, and `check_gb_35.sh` (35/35 against GraphBLAS).

**Docs:**
- Update comments in `src/opencl/kernels/prefix_sum.cl` and `tasks/global_plan.md`.

**Spec:**
- Preserve all existing `spla_block_scan_*` and `SPLA_DEFINE_BLOCK_SCAN*` signatures and exclusive scan semantics.
