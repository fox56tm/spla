# Detailed plan: #311 Replace `spla_sac_combine_entries` raking scan with `WarpScanSmem` + `BlockScanWarpScans` under `SPLA_HAS_SUBGROUPS`

## Subtasks

### S1: Replace `spla_sac_combine_entries` raking scan under `SPLA_HAS_SUBGROUPS == 1`, regenerate headers, add tests, and finalize `#311` [done]

**Code:**
- `src/opencl/kernels/sort_and_combine_device.cl`:
  - Explicitly guard `#pragma OPENCL EXTENSION cl_khr_subgroups : enable` under `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)`.
  - Define `SAC_SCAN_PART_SLOTS` as `(SAC_THREADS > 32u ? SAC_THREADS : 32u)` for `SacScratch::scan::part_*` so `num_sg > 32` (e.g., large `SAC_THREADS` with small subgroups) cannot overflow `part_*` while preserving the 32-slot minimum for raking.
  - Under `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)` in `spla_sac_combine_entries`:
    - Perform the intra-subgroup inclusive scan of `SacEntry` in `scratch->scan.{states,indices,values}` using `sub_group_barrier(CLK_LOCAL_MEM_FENCE)` (CUB `WarpScanSmem` `HasIdentity = false` pattern).
    - Write each lane's subgroup-inclusive scan result to `scratch->scan.{states,indices,values}[thread_id]` and each subgroup's aggregate (`sg_lid == sg_size - 1u`) to `scratch->scan.part_{states,indices,values}[sg_id]` across a single workgroup `barrier(CLK_LOCAL_MEM_FENCE)`.
    - Compute `sg_prefix` and `accumulate` (`block_aggregate`) from `scratch->scan.part_*` in registers (CUB `BlockScanWarpScans::ComputeWarpPrefix` pattern), seed `entries[0..SAC_ELEMENTS_PER_THREAD-1]` using `sg_prefix` and `lane_exclusive` (`scratch->scan.*[thread_id - 1u]` when `sg_lid > 0u`), and retain the trailing `barrier(CLK_LOCAL_MEM_FENCE)` before returning `spla_sac_memoffset(accumulate.state) + 1u`.
  - Keep the existing 2-level local-memory raking scan as the `#else` (`SPLA_HAS_SUBGROUPS == 0`) fallback.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py` (`auto_sort_and_combine_device.hpp`, `auto_sort_and_combine.hpp`, `auto_mxm_compute_spgemm_part.hpp`, `auto_mxm_merge_simple.hpp`, `auto_mxm_merge_max_chunks.hpp`, `auto_mxm_merge_generalized.hpp`).
- Reuse `CLProgramBuilder` (`SPLA_HAS_SUBGROUPS` injection), `SacScratch`, `spla_sac_combine_op`, `spla_sac_make_entry`, `spla_sac_memoffset`, and `generate.py`.

**Tests:**
- `tests/test_opencl_sort_and_combine.cpp`:
  - Add source-contract test (`combine_entries_uses_subgroups_warp_scan_smem`) asserting `cl_khr_subgroups`, `sub_group_barrier(CLK_LOCAL_MEM_FENCE)`, `scratch->scan.part_states`, and the `SPLA_HAS_SUBGROUPS` fallback guard in `source_sort_and_combine_device`.
  - Add `combine_multi_subgroup_and_fallback_equivalence` exercising `threads` in `{32, 64, 128, 256}` across duplicate keys, row boundaries, and 64-bit keys, verifying both default build and forced `SPLA_HAS_SUBGROUPS=0` build match the CPU reference and each other.
- Run full `python ./build.py --build-dir=build --build-type=Release --tests=YES`, `python ./run_tests.py --build-dir=build`, `clang-format --dry-run -Werror`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`.

**Docs:**
- Update inline comments in `src/opencl/kernels/sort_and_combine_device.cl` and Doxygen comments in `src/opencl/cl_sort_and_combine.hpp` documenting the `SPLA_HAS_SUBGROUPS == 1` (`WarpScanSmem` + `BlockScanWarpScans`) scan, `SAC_SCAN_PART_SLOTS` invariant, and `SPLA_HAS_SUBGROUPS == 0` fallback.
- Update `tasks/global_plan.md` with T39 / `#311` (`Closes #311` in the S1 commit).

**Spec:**
- Follows CUB `WarpScanSmem` (`cub/cub/warp/specializations/warp_scan_smem.cuh`) and `BlockScanWarpScans` (`cub/cub/block/specializations/block_scan_warp_scans.cuh`) using portable `cl_khr_subgroups` only (no vendor-specific extensions).
- Preserves exact `SacEntry` combine semantics, `spla_sac_memoffset(accumulate.state) + 1u` count return, and `SacScratch` union aliasing safety across both `SPLA_HAS_SUBGROUPS == 1` and `SPLA_HAS_SUBGROUPS == 0`.
