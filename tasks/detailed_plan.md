# Detailed Plan: #328 — OpenCL primitives: optimize SPLA_DEFINE_BLOCK_RADIX_SORT in sort_radix.cl

## Subtasks

### S1: Remove redundant ResetCounters barrier, add MEMOIZE_OUTER_SCAN, and cache `counter_ptrs` in `SPLA_DEFINE_BLOCK_RADIX_SORT`

**Code:**
- `src/opencl/kernels/sort_radix.cl`:
  - In `SPLA_DEFINE_BLOCK_RADIX_SORT`:
    - Reset `scratch->radix.aliasable.digit_counters[lane][thread_id][0..1]` directly (matching CUB `ResetCounters`) instead of `raking_grid[thread_id][lane]`, and remove the now-redundant `barrier(CLK_LOCAL_MEM_FENCE)` before the counting loop (reduces barriers per 4-bit pass from 7 to 6; note that barriers before `Upsweep` and after `ExclusiveDownsweep` must remain because `digit_counters` and `raking_grid` are transposed in the union, matching CUB `RankKeys`).
    - Cache `__local ushort* counter_ptrs[items]` in the counting loop and reuse them in the rank-update loop instead of recomputing `digit`, `lane`, `sub`, and 3D offsets.
    - Memoize `raking_grid[thread_id][0..8]` into `uint cached[SPLA_BLOCK_RADIX_RAKING_SEGMENT]` during upsweep, scan `cached` in registers during downsweep, and write back to SLM once (`MEMOIZE_OUTER_SCAN`).
  - Leave `radix_sort_local` and `radix_sort_scatter` untouched.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python3 ./generate.py`.

**Tests:**
- Run `test_opencl_sort_and_combine`, `test_opencl_mxm_merge_max_chunks`, `test_opencl_compute_spgemm_part`, `test_opencl_mxm_pipeline`, full `run_tests.py`, and `bench/run_mxm_bench.sh` (5 semirings, 7 graphs, 3 iters) against GraphBLAS.

**Docs:**
- Update `tasks/global_plan.md` with T51–T53 and add brief comments in `src/opencl/kernels/sort_radix.cl` explaining `ResetCounters` / `MEMOIZE_OUTER_SCAN` / `counter_ptrs`.

**Spec:**
- Preserve `SPLA_DEFINE_BLOCK_RADIX_SORT` signature and exact ascending 4-bit radix sort semantics.
