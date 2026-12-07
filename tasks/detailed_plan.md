# Detailed Plan: #325 — OpenCL primitives: consolidate block_scan into prefix_sum and refactor mxm_assign_combine_blocks

## Subtasks

### S1: Consolidate `block_scan.cl` into `prefix_sum.cl` and add `num_groups == 1` fast path in `cl_prefix_sum.hpp` [done a88d6ceb]

**Code:**
- `src/opencl/kernels/prefix_sum.cl`:
  - Merge all device-callable block scan macros and instantiations from `block_scan.cl` (`SPLA_DEFINE_BLOCK_SCAN_SCALAR`, `SPLA_BLOCK_SCAN_INTRA_SUBGROUP`, `SPLA_DEFINE_BLOCK_SCAN`, `SPLA_DEFINE_BLOCK_SCAN_SUBGROUP`, `SPLA_DEFINE_BLOCK_SCAN_RAKING`, `spla_block_scan_sum_*`, `spla_block_scan_max_*`, and `BS_SIZE`/`BS_THREADS`-guarded `__kernel spla_block_scan_*_kernel`).
  - Add `SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP(name, type, op, identity)` for arbitrary associative operators + custom types (returning exclusive prefix and optional `*block_aggregate`, using `SPLA_BLOCK_SCAN_INTRA_SUBGROUP` under `SPLA_HAS_SUBGROUPS == 1` and 2-level raking under `SPLA_HAS_SUBGROUPS == 0`).
  - Guard `__kernel prefix_sum_prescan_unroll`, `__kernel prefix_sum_prescan`, and `__kernel prefix_sum_propagate` with `#if defined(TYPE) && defined(OP_BINARY) && defined(BLOCK_SIZE)` so `prefix_sum.cl` can be `#include`d cleanly by kernels that do not define `TYPE`/`OP_BINARY`.
  - Upgrade `prefix_sum_prescan_unroll` / `prefix_sum_prescan` to use the subgroup/raking block scan (removing `WARP_SIZE` barrier-elision UB) and skip `g_carry` write when `get_num_groups(0) == 1u`.
- `src/opencl/kernels/block_scan.cl` and `src/opencl/generated/auto_block_scan.hpp`: remove.
- `src/opencl/cl_block_scan.hpp`: include `auto_prefix_sum.hpp` and use `source_prefix_sum`.
- `src/opencl/cl_prefix_sum.hpp`: add `n == 0` early return and `n_groups_to_run == 1` fast path (skip `tmp_alloc` for `cl_carry`).
- `src/opencl/kernels/work_distribution.cl`, `src/opencl/kernels/mxm_compute_spgemm_part.cl`, `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/kernels/mxm_merge_generalized.cl`, `src/opencl/kernels/block_radix_sort.cl`: update `#include "block_scan.cl"` -> `#include "prefix_sum.cl"`.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python ./generate.py`.

**Tests:**
- `tests/test_opencl_block_scan.cpp`: update to use `auto_prefix_sum.hpp` / `source_prefix_sum`.
- Run `test_opencl_block_scan`, `test_opencl`, `test_opencl_mxm_row_offsets`, `test_opencl_mxm_pipeline`, and `bench/` 7 graphs x 5 semirings (3 iters) correctness check.

**Docs:**
- Update kernel comments in `src/opencl/kernels/prefix_sum.cl`, `src/opencl/cl_prefix_sum.hpp`, and `src/opencl/cl_block_scan.hpp`.

**Spec:**
- Preserve all existing `__kernel` names and signatures (`prefix_sum_prescan_unroll`, `prefix_sum_prescan`, `prefix_sum_propagate`, `spla_block_scan_*_kernel`).
- Ensure `SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP` handles both `SPLA_HAS_SUBGROUPS == 1` (with and without `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE`) and `SPLA_HAS_SUBGROUPS == 0` (2-level raking) with zero barrier-elision UB.

### S2: Replace `spla_assign_exclusive_scan` in `mxm_assign_combine_blocks.cl` with `prefix_sum.cl` block scan [done 8cc17ad6]

**Code:**
- `src/opencl/kernels/mxm_assign_combine_blocks.cl`: `#include "prefix_sum.cl"`, instantiate `SPLA_DEFINE_BLOCK_SCAN_SCALAR_OP(spla_assign_block_scan_scalar, SCAN_TYPE, scan_op, scan_identity())`, replace `spla_assign_exclusive_scan` in `assign_combine_blocks_prescan` and `assign_combine_blocks_propagate` (applying `carry` to `thread_prefix` and `block_aggregate`), and remove unused `SCAN_WARP_SIZE` / `SCAN_WARPS` / `warp_aggregates` SLM array.
- `src/opencl/generated/auto_mxm_assign_combine_blocks.hpp`: regenerate via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_assign_combine_blocks`, `test_opencl_mxm_assign_combine_scan`, `test_opencl_mxm_pipeline`, and `bench/` 7 graphs x 5 semirings (3 iters) correctness check.

**Docs:**
- Update kernel comments in `src/opencl/kernels/mxm_assign_combine_blocks.cl` and `src/opencl/cl_mxm_assign_combine_scan.hpp` if applicable.

**Spec:**
- Keep `LOAD_KIND`/`STORE_KIND` and `AssignRange` fusion intact.
- Verify `carry` propagation in `assign_combine_blocks_propagate`: `thread_prefix = (tid == 0u) ? carry : scan_op(carry, local_exclusive)` when `get_num_groups(0) > 1u`.
