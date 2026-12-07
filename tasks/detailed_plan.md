# Detailed Plan: #327 — OpenCL primitives: extend reduce.cl with subgroup/barrier-safe warp reduction and share with mxm_helper_functions

## Subtasks

### S1: Extend `reduce.cl` with `SPLA_HAS_SUBGROUPS` + barrier-safe SLM warp reduction and share with `mxm_helper_functions.cl` [done ce9a4b3a]

**Code:**
- `src/opencl/kernels/reduce.cl`:
  - Add `#ifndef SPLA_REDUCE_CL` / `#define SPLA_REDUCE_CL` include guard and `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)` extension pragmas (`cl_khr_subgroups`).
  - Fix `reduction_group` barrier-elision UB (always `barrier(CLK_LOCAL_MEM_FENCE)` when `BLOCK_SIZE >= block_size`, removing `if (block_size > WARP_SIZE)`).
  - Add `SPLA_DEFINE_WARP_REDUCE(name, type, op, sg_reduce, warp_size)` with `SPLA_HAS_SUBGROUPS == 1` (`sg_reduce` + subgroup-leader SLM combine when `sg_size < warp_size`) and `SPLA_HAS_SUBGROUPS == 0` barrier-safe SLM butterfly fallback.
  - Guard `__kernel reduce` with `#if defined(SPLA_REDUCE_ENABLE_KERNELS) && (SPLA_REDUCE_ENABLE_KERNELS == 1)`.
- `src/opencl/cl_reduce.hpp`: add `.add_define("SPLA_REDUCE_ENABLE_KERNELS", 1)` in both `reduce_small` and `reduce_wide`.
- `src/opencl/kernels/mxm_helper_functions.cl`: `#include "reduce.cl"` and instantiate `SPLA_DEFINE_WARP_REDUCE` for `spla_mxm_warp_reduce_min` (`sub_group_reduce_min`) and `spla_mxm_warp_reduce_max` (`sub_group_reduce_max`).
- Regenerate `src/opencl/generated/auto_*.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_helper_functions`, `test_vector`, `test_opencl_compute_spgemm_part`, `test_opencl_mxm_pipeline`, and `bench/` 7 graphs x 5 semirings (3 iters) correctness check.

**Docs:**
- Update comments in `src/opencl/kernels/reduce.cl` and `src/opencl/kernels/mxm_helper_functions.cl`.

**Spec:**
- Preserve `__kernel reduce` signature and `spla_mxm_warp_reduce_min` / `spla_mxm_warp_reduce_max` signatures and 32-lane warp semantics (even when `get_sub_group_size() < 32`).
