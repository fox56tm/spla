# Detailed plan: #306 Replace OpenCL block-level scans with CUB BlockScanWarpScans / BlockScanRaking

## Subtasks

### S1: Detect `cl_khr_subgroups` in `CLAccelerator` and `CLProgramBuilder` [done 1477831b]

**Code:**
- `src/opencl/cl_accelerator.hpp`, `src/opencl/cl_accelerator.cpp`: query `CL_DEVICE_EXTENSIONS` for `cl_khr_subgroups` and `CL_DEVICE_OPENCL_C_VERSION` for OpenCL C >= 2.0; expose `has_subgroups()` and `get_opencl_c_major()` / `get_opencl_c_minor()`.
- `src/opencl/cl_program_builder.cpp`: inject `SPLA_HAS_SUBGROUPS` (`1` or `0`) into `m_defines` (so it participates in `cache_key` and generated kernel defines) and pass `-cl-std=CL2.0` when `has_subgroups()` is true (otherwise `-cl-std=CL1.2`).
**Tests:**
- `tests/test_opencl_block_scan.cpp`: add a test verifying `has_subgroups()` / `SPLA_HAS_SUBGROUPS` macro injection and program compilation.
**Docs:**
- Update Doxygen comments on new `CLAccelerator` methods in `src/opencl/cl_accelerator.hpp`.

**Spec:**
- Query `CL_DEVICE_EXTENSIONS` for token `cl_khr_subgroups` and parse `CL_DEVICE_OPENCL_C_VERSION` ("OpenCL C X.Y").
- `m_has_subgroups` is true only when `cl_khr_subgroups` is present AND OpenCL C version >= 2.0.
- `CLProgramBuilder::acquire()` automatically adds `SPLA_HAS_SUBGROUPS` (`1` or `0`) if not already defined in `m_defines`, and selects `-cl-std=CL2.0` when `SPLA_HAS_SUBGROUPS=1` (or `-cl-std=CL1.2` otherwise).

### S2: Replace `spla_block_scan_*` in `block_scan.cl` with CUB `BlockScanWarpScans` + 2-level `BlockScanRaking` fallback [done c86a0082]

**Code:**
- `src/opencl/kernels/block_scan.cl`: implement CUB `BlockScanWarpScans` (`cub/cub/block/specializations/block_scan_warp_scans.cuh`) when `SPLA_HAS_SUBGROUPS == 1` and 2-level `BlockScanRaking` (`cub/cub/block/specializations/block_scan_raking.cuh`) fallback when `SPLA_HAS_SUBGROUPS == 0`. Add scalar per-thread block scan helpers (`spla_block_scan_sum_uint_scalar`, `spla_block_scan_max_int_scalar`) returning `(exclusive_out, block_aggregate)`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_block_scan.cpp`: run existing tests and add coverage for both `SPLA_HAS_SUBGROUPS=0` (raking) and default path, plus scalar scan helper verification.
**Docs:**
- Update `src/opencl/cl_block_scan.hpp` / `src/opencl/kernels/block_scan.cl` comments describing the `BlockScanWarpScans` and `BlockScanRaking` implementations.

**Spec:**
- Preserve `spla_block_scan_{sum,max}_{int,uint}(volatile __local type* values, uint size, uint threads, uint local_id)` signatures and exclusive-scan semantics.
- For `size > threads`, each thread performs a thread-local sequential scan in registers, runs a `threads`-wide block scan on the per-thread aggregates (1–2 barriers with `cl_khr_subgroups`, 3–4 barriers with 2-level raking), and adds the thread prefix back when writing `values`.

### S3: Replace Hillis-Steele counter scan in `block_radix_sort.cl` and `SacEntry` scan in `sort_and_combine_device.cl` [done 0c37cbc3]

**Code:**
- `src/opencl/kernels/block_radix_sort.cl`: include `block_scan.cl` and replace the Hillis-Steele `scan_storage` loop with `spla_block_scan_sum_uint_scalar`.
- `src/opencl/kernels/sort_and_combine_device.cl`: replace the double-buffered Hillis-Steele `SacEntry` scan with a 2-level raking scan (`BlockScanRaking`) for `SacEntry` using `spla_sac_combine_op`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_sort_and_combine.cpp`: run all sort-and-combine tests (and `test_opencl_compute_spgemm_part`, `test_opencl_mxm_merge_*`) and add a regression check verifying no Hillis-Steele loop remains.
**Docs:**
- Document the raking scan replacement in `src/opencl/kernels/block_radix_sort.cl` and `src/opencl/kernels/sort_and_combine_device.cl`.

**Spec:**
- `block_radix_sort.cl` computes `exclusive_partial` and `block_aggregate` from `raking_partial` via `spla_block_scan_sum_uint_scalar` without the `for (offset = 1; offset < threads; offset <<= 1)` loop.
- `sort_and_combine_device.cl` replaces `states[2]`/`indices[2]`/`values[2]` double-buffering with single-buffered raking grid + partials for `SacEntry`, reducing barriers from `2 * log2(SAC_THREADS)` to 4 barriers.

### S4: Thread-local register prefix max in `wd_assign_prepare` (`work_distribution.cl`) and final verification [done]

**Code:**
- `src/opencl/kernels/work_distribution.cl`: in `wd_assign_prepare`, compute thread-local register inclusive prefix max over `work_element_out[0..WD_MAX_ELEMENTS_PER_THREAD_OUT-1]`, run scalar block-wide max scan over `WD_THREADS` per-thread aggregates instead of `WD_SCAN_MAX_SIZE` padded slots, and apply `thread_prefix` to `work_element_out[i]`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_work_distribution.cpp`, `tests/test_opencl_mxm_pipeline.cpp`: run work distribution and full mxm pipeline tests, plus full `run_tests.py` and quality gates.
**Docs:**
- Update comments in `src/opencl/kernels/work_distribution.cl` and `tasks/global_plan.md` (with `Closes #306` in the final commit).

**Spec:**
- `wd_assign_prepare` performs thread-local register prefix max and scans only `WD_THREADS` scalars via `spla_block_scan_max_int_scalar`, avoiding the 512-slot `WD_SCAN_MAX_SIZE` scan.
