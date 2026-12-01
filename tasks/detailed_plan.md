# Detailed plan: Fix intra-workgroup data races in spla_mxm_compute_spgemm_part_kernel (task #302)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/302-fix-compute-spgemm-part-data-race`, created from `mxm-opencl`.

Task: "On amazon-2008, spla_mxm_compute_spgemm_part_kernel has a non-deterministic intra-workgroup data race that drops ~13–224 output elements and reduces chunk_alloc before any merge stage runs (even with all temporary global buffers zero-filled and no OOM restarts)."

### Analysis & Root Causes

Three intra-workgroup data races were identified in `spla_mxm_compute_spgemm_part_kernel` and its included OpenCL primitives:

1. **Missing barrier after `spla_sac_combine_entries` before union reuse (`sort_and_combine_device.cl:154-171`, `mxm_compute_spgemm_part.cl:833-863`)**:
   In T29 (`c35cb510`), `common.temp.sac` (`SacScratch`) and `common.temp.emit` (`staged_*`) were aliased into `union CspTempMem`. `spla_sac_combine_entries` reads `scratch->scan.block_*` and `scratch->scan.states/indices/values` after its last `barrier(CLK_LOCAL_MEM_FENCE)` and returns without a trailing barrier. Fast threads in `spla_mxm_compute_spgemm_part_kernel` immediately overwrite `common.temp.emit.staged_*` while slower threads in the same workgroup are still reading `common.temp.sac.scan.*`.
   **Fix:** Add `barrier(CLK_LOCAL_MEM_FENCE);` at the end of `spla_sac_combine_entries` before returning.

2. **Read/write race on `common.temp_data` in the retain path (`mxm_compute_spgemm_part.cl:990-1012`)**:
   Every thread reads `common.temp_data` at line 990 (`retained = common.temp_data - emitted_total;`) and then every thread writes `common.temp_data = retained;` at line 1006 with no barrier in between. Threads in faster subgroups can overwrite `common.temp_data` before slower subgroups read it, causing `retained` to underflow or `common.temp_data` to be corrupted.
   **Fix:** Add `barrier(CLK_LOCAL_MEM_FENCE);` after the retain copy loop and update `common.temp_data = retained;` only on `lid == 0u` alongside `common.runflag` (before the existing loop-tail `barrier(CLK_LOCAL_MEM_FENCE)`).

3. **`WARP_SIZE` override and omitted barriers in `block_scan.cl` (`common_def.cl:34`, `block_scan.cl:38,54`)**:
   `common_def.cl` defines `#define WARP_SIZE 32` unconditionally without `#ifndef WARP_SIZE`, overriding `-DWARP_SIZE=8` passed by `cl_mxm_compute_spgemm_part.hpp` on Intel UHD Graphics (`wave: 8`). Additionally, `SPLA_BLOCK_SCAN_TREE` in `block_scan.cl` skips `barrier(CLK_LOCAL_MEM_FENCE)` whenever `d * 2u <= WARP_SIZE` (up-sweep) or `d <= WARP_SIZE` (down-sweep, including after `local_id == 0` writes `values[size - 1] = identity`). On `wave: 8` hardware (and in general OpenCL C where subgroup lockstep is not guaranteed), `d = 16` and `d = 32` span multiple independent subgroups without synchronization.
   **Fix:** Guard `WARP_SIZE` with `#ifndef WARP_SIZE` in `common_def.cl` and always execute `barrier(CLK_LOCAL_MEM_FENCE)` at every tree level of `SPLA_BLOCK_SCAN_TREE` in `block_scan.cl`.

---

### S1: Fix intra-workgroup data races in OpenCL kernels and regenerate headers [done]

**Code:**
- `src/opencl/kernels/common_def.cl`: guard `#define WARP_SIZE 32` with `#ifndef WARP_SIZE`.
- `src/opencl/kernels/block_scan.cl`: remove `WARP_SIZE` barrier-skipping conditions in `SPLA_BLOCK_SCAN_TREE` so every up-sweep and down-sweep level synchronizes with `barrier(CLK_LOCAL_MEM_FENCE)`.
- `src/opencl/kernels/sort_and_combine_device.cl`: add `barrier(CLK_LOCAL_MEM_FENCE)` at the end of `spla_sac_combine_entries` before returning.
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`: add `barrier(CLK_LOCAL_MEM_FENCE)` after the retain copy loop and assign `common.temp_data = retained` under `if (lid == 0u)`.
- Run `python3 generate.py` to regenerate `src/opencl/generated/auto_*.hpp`.

**Tests:**
- Build `build` (Release) and `build-debug` (Debug) and run existing `test_opencl_compute_spgemm_part`, `test_opencl_block_scan`, `test_opencl_mxm_pipeline`, and `mxm_spla` on `amazon-2008`.

**Docs:**
- Update `tasks/detailed_plan.md`.

**Spec:**
- No intra-workgroup data race in `spla_sac_combine_entries`, `SPLA_BLOCK_SCAN_TREE`, or the `common.temp_data` retain path.

---

### S2: Add regression tests for retain-path synchronization and multi-iteration stability [done]

**Code:**
- `tests/test_opencl_compute_spgemm_part.cpp`: add a stress/regression test exercising repeated iterations of `spla_mxm_compute_spgemm_part_kernel` with retain-path `temp_data` updates, `SacScratch`/`emit` union reuse, and `block_scan` reductions, verifying deterministic `chunk_alloc` and exact output elements.

**Tests:**
- Run `test_opencl_compute_spgemm_part`, `test_opencl_block_scan`, and `test_opencl_mxm_pipeline`.

**Docs:**
- Update `tasks/detailed_plan.md`.

**Spec:**
- Regression tests pass deterministically on OpenCL GPU.

---

### S3: Final quality checks, review, and integration [done]

**Code:**
- Run `clang-format` v21 check over all C/C++ sources.
- Verify Doxygen and Python documentation generation.
- Build Release with unit tests enabled.

**Tests:**
- Run full unit-test suite via `python ./run_tests.py --build-dir=build`.

**Docs:**
- Mark all subtasks `[done]` in `tasks/detailed_plan.md` and `[done #302]` in `tasks/global_plan.md`.
- Mirror updated plan to issue #302 and hub #251.

**Spec:**
- Quality gate passes and `feature/302-fix-compute-spgemm-part-data-race` is fast-forward merged into `mxm-opencl`.
