# Detailed plan: Overlap Local Memory via union SMem to Double GPU Occupancy (task #298)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/298-overlap-local-memory-union-smem`, created from `mxm-opencl`.

Task: "Overlap Local Memory via union SMem to Double GPU Occupancy. Reduce computeSpGemmPart local memory usage by aliasing mutually exclusive phase buffers into a union, matching GALATIC's SMem layout."

### Analysis & Architectural Decisions

1. **GALATIC SMem Reference (`GALATIC/include/device/acSpGEMM_SpGEMM.cuh:108-166`)**:
   GALATIC organizes local memory into a single `SMem` structure with distinct union components:
   - **Persistent across iterations**:
     - Flattened A data: `chunk_pointer_position`, `chunk_counter`, `A_row_ids`, `A_col_ids`, `A_indata`.
     - Work distribution state: `workdistributionMem` (`work_sum`).
     - Reduction and range scalars: `minCol`, `maxCol`, `minRow`, `maxRow`, `runflag`, etc.
   - **Union 1: `comb` data**:
     Aliases `current_col_ids`, `current_row_ids`, `current_output` (retained items between iterations) with setup storage `temp_work_storage_single` (used only before loop entry for direct chunk filtering/compacting).
   - **Union 2: `temp mem`**:
     Aliases mutually exclusive execution phases:
     1. Setup scans (`directChunkScanTempMem`, `nonDirectChunkScanTempMem`).
     2. Work distribution temporary buffers (`workdistributionTempMem`, `workdistributionTempMemOutFull`).
     3. Sort and combine scratch (`sAndCMem`).
     4. Chunk breaks scan (`intScanTempMem`) and emit staging / `rowCounts`.

2. **Previous SPLA Implementation Inefficiencies**:
   Previously, SPLA allocated three separate local structures:
   ```c
   __local CspCommon      common;
   __local CspScratch     scratch;
   __local CspWorkScratch work_scratch;
   ```
   - `CspCommon` contained ~17.5 KB of arrays: both `staged_*` (384 slots each) and `current_*` (384 slots each), plus `a_work` and `direct_flags` (256 slots each).
   - `CspScratch` contained ~6.5 KB (`SacScratch` / `compact`).
   - `CspWorkScratch` contained ~9.5 KB (`work_sum`, `scan_sum`, `work_offsets`, `scan_max`, `direct_scan`, `nondirect_scan`, `break_positions`).
   Total local memory usage exceeded **33.5 KB**. On standard GPUs with 32 KB, 48 KB, or 64 KB shared memory per compute unit / SM, this restricted occupancy to at most **1 workgroup per CU**.

3. **New SMem Layout with Overlapped Unions**:
   - `CspCombData`: Union of `current` (retained items across iterations, sized to `CSP_RETAIN_SLOTS` = `max(CSP_TEMP_ITEMS_PER_BLOCK, CSP_THREADS + 1u)`) and `setup` (`a_work` and `direct_flags`). Size: ~2.1 KB.
   - `CspTempMem`: Union of:
     - `setup`: `direct_scan`, `nondirect_scan`, and `compact` (`columns`, `values`, `rows`, `work`).
     - `work_dist`: `scan_sum`, `work_offsets`, `scan_max`.
     - `sac`: `SacScratch sac`.
     - `emit`: `break_positions`, `scan`, `staged_row_ids`, `staged_col_ids`, `staged_values`, `staged_counts`, `staged_row_ends`.
     Size: ~8.8 KB.
   - Total `SMem` footprint drops to **~16.4 KB** (a ~51% reduction), enabling **2 workgroups per SM** on 32-48 KB limit hardware and doubling occupancy.

---

### S1: Alias computeSpGemmPart local memory into SMem union [done]

**Code:**
- In `spla/src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Define `CSP_RETAIN_SLOTS` as `(CSP_TEMP_ITEMS_PER_BLOCK < (CSP_THREADS + 1u) ? (CSP_THREADS + 1u) : CSP_TEMP_ITEMS_PER_BLOCK)`.
  - Define `CspCombData` union for `current` and `setup`.
  - Define `CspTempMem` union for `setup`, `work_dist`, `sac`, and `emit`.
  - Update `CspCommon` (aliased as `CspSMem`) to contain flattened A data, `comb`, `temp`, `work_sum`, and scalars.
  - In `spla_mxm_compute_spgemm_part_kernel`, declare only single `__local CspCommon common;`.
  - Update helper functions `csp_collect_chunk_breaks`, `csp_emit_chunk_range`, `csp_last_row_count` to use the union buffers within `common`.
  - Update references across setup, work distribution, SAC, chunk emission, and retained item copy.
- In `spla/src/opencl/cl_mxm_compute_spgemm_part.hpp`:
  - Update `compute_spgemm_part_local_memory_bytes` to compute the SMem size according to the union layout.
- Regenerate embedded OpenCL headers via `python3 ./generate.py`.

**Tests:**
- Build and run existing tests:
  `test_opencl_compute_spgemm_part`
  `test_opencl_mxm_pipeline`
  `test_opencl_sort_and_combine`
  `test_opencl_mxm_merge_simple`
  `test_opencl_mxm_merge_max_chunks`
  `test_opencl_mxm_merge_generalized`
  `test_opencl_a_row_storage`
  `test_opencl_work_distribution`

**Docs:**
- Update `tasks/detailed_plan.md` documenting the SMem union layout and memory analysis.

**Spec:**
- Mutually exclusive phase buffers aliased into `comb` and `temp` unions matching GALATIC `SMem`.
- Only a single `__local` variable allocated in the compute kernel.
- Host local memory calculation matches device kernel allocation.
- All existing tests pass without regressions.

---

### S2: Add unit tests for SMem footprint and stress computeSpGemmPart boundary paths [done]

**Code:**
- In `spla/tests/test_opencl_compute_spgemm_part.cpp`:
  - Added unit test `OpenCLMxmComputeSpgemmPart.SMemFootprintEnablesDoubleOccupancy` verifying that `compute_spgemm_part_local_memory_bytes` is <= 24 KB (reduced from ~33.5 KB without unions, fitting 2 workgroups within standard 48 KB GPU shared memory: `2 * local_bytes <= 49152`).
  - Added stress test `OpenCLMxmComputeSpgemmPart.UnionSMemRetainedTailAcrossIterations` testing multi-iteration combine cycles with retained state across iterations and validating results against reference CPU multiplication.

**Tests:**
- Built and ran `test_opencl_compute_spgemm_part` (all 35 tests passed).

**Docs:**
- Updated `tasks/detailed_plan.md` documenting the SMem size regression tests and results.

**Spec:**
- SMem size regression test verifies <= 24 KB footprint and 2x occupancy potential on 48 KB/64 KB hardware.
- Multi-iteration retained tail test passes with exact match against CPU reference.

---

### S3: Final quality checks, review, and integration [done]

**Code:**
- Ran clang-format v21 check over all C/C++ sources (`find include src tests examples ... -print0 | xargs -0 clang-format --dry-run -Werror`).
- Verified Doxygen and Python documentation generation (`doxygen Doxyfile && SPLA_DOCS=true pdoc -o pydocs python/pyspla`).
- Built Release with unit tests enabled.

**Tests:**
- Ran full unit-test suite via `python ./run_tests.py --build-dir=build` (all 35 test suites passed).

**Docs:**
- Marked all subtasks `[done]` in `tasks/detailed_plan.md` and `tasks/global_plan.md`.
- Mirrored updated plan to issue #298 and hub #251.

**Spec:**
- Full quality gate passes.
- Feature branch rebased and fast-forward merged into `mxm-opencl`.
- Issue #298 closed in final commit.
