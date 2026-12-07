# Detailed Plan: #326 — OpenCL primitives: consolidate block_radix_sort into sort_radix and reuse in cl_sort_by_key

## Subtasks

### S1: Consolidate `block_radix_sort.cl` into `sort_radix.cl` [done 48000420]

**Code:**
- `src/opencl/kernels/sort_radix.cl`:
  - Add `#ifndef SPLA_SORT_RADIX_CL` / `#define SPLA_SORT_RADIX_CL` include guard and `#include "prefix_sum.cl"`.
  - Move `SPLA_BLOCK_RADIX_*` constants, `SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH`, and `SPLA_DEFINE_BLOCK_RADIX_SORT` from `block_radix_sort.cl` into `sort_radix.cl`.
  - Guard `__kernel radix_sort_local` and `__kernel radix_sort_scatter` with `#if defined(SPLA_SORT_RADIX_ENABLE_KERNELS) && (SPLA_SORT_RADIX_ENABLE_KERNELS == 1)`.
- `src/opencl/cl_sort_by_key.hpp`: add `.add_define("SPLA_SORT_RADIX_ENABLE_KERNELS", 1)` to `cl_sort_by_key_radix`.
- `src/opencl/kernels/sort_and_combine_device.cl`, `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/kernels/mxm_merge_generalized.cl`: update `#include "block_radix_sort.cl"` -> `#include "sort_radix.cl"`.
- Remove `src/opencl/kernels/block_radix_sort.cl` and `src/opencl/generated/auto_block_radix_sort.hpp`.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_sort_and_combine`, `test_opencl_mxm_merge_max_chunks`, `test_opencl_mxm_merge_generalized`, `test_opencl_mxm_pipeline`, `test_opencl`, `test_vxm`, and `bench/` 7 graphs x 5 semirings (3 iters) correctness check.

**Docs:**
- Update kernel comments in `src/opencl/kernels/sort_radix.cl`.

**Spec:**
- Preserve all existing `SPLA_DEFINE_BLOCK_RADIX_SORT*` macro signatures and `mxm` caller behavior.

### S2: Refactor `radix_sort_local` and `cl_sort_by_key_radix` to use 4-bit `ScanCounters` [done 7d5c1dd8]

**Code:**
- `src/opencl/kernels/sort_radix.cl`:
  - Replace the 16-pass Hillis-Steele loop in `radix_sort_local` with a single 4-bit `ScanCounters` pass (using `spla_block_scan_sum_uint_scalar` from `prefix_sum.cl` and the `digit_counters`/`raking_grid` packed layout) to compute both per-block digit counts (`g_blocks_size`) and per-element in-block digit offsets (`g_offsets`) in 3 barriers instead of 256.
  - Ensure `BITS_MASK` is `(1u << 4u) - 1u = 0xfu` when `BITS_VALS == 16`.
- `src/opencl/cl_sort_by_key.hpp`:
  - Ensure `LM_NUM_MEM_BANKS` and `WARP_SIZE` are passed to `CLProgramBuilder` for `sort_radix.cl` (needed by `LM_ADDR` / `prefix_sum.cl`).
- Regenerate `src/opencl/generated/auto_sort_radix.hpp` via `python ./generate.py`.

**Tests:**
- `tests/test_opencl.cpp`: add a test exercising `cl_sort_by_key_radix` on non-power-of-two and multi-block inputs.
- Run `test_opencl`, `test_vxm`, `test_vector`, `test_opencl_mxm_pipeline`, and `bench/` 7 graphs x 5 semirings (3 iters) correctness check.

**Docs:**
- Update kernel comments in `src/opencl/kernels/sort_radix.cl` and `src/opencl/cl_sort_by_key.hpp`.

**Spec:**
- Keep `radix_sort_local` and `radix_sort_scatter` signatures identical.
- Handle partial final workgroup (`n - gpid * BLOCK_SIZE < BLOCK_SIZE`) accurately when computing `g_blocks_size[15 * ngroups + gpid]`.
