# Detailed Plan: #330 — OpenCL primitives: optimize DeviceScan coalesced loads/stores and items_per_thread

## Subtasks

### S1: Add coalesced striped load/store + SLM transpose in `mxm_assign_combine_blocks.cl` and increase `items_per_thread` for `UInt`/`ULong` in `cl_mxm_assign_combine_scan.hpp`

**Code:**
- `src/opencl/kernels/mxm_assign_combine_blocks.cl`:
  - In `assign_combine_blocks_prescan` and `assign_combine_blocks_propagate`:
    - Load `SCAN_ITEMS_PER_THREAD` items per thread in coalesced striped order (`gid = tile_base + tid + i * SCAN_BLOCK_SIZE`).
    - When `SCAN_ITEMS_PER_THREAD > 1u`, transpose loaded items through `__local SCAN_TYPE s_exchange[LM_SIZE(SCAN_BLOCK_SIZE * SCAN_ITEMS_PER_THREAD)]` into blocked order for block scan, and in `assign_combine_blocks_propagate` transpose scanned outputs back to striped order for coalesced global stores.
- `src/opencl/cl_mxm_assign_combine_scan.hpp`:
  - Add `assign_scan_items_per_thread(AssignScanValue)` (`Range -> 15u`, `UInt -> 15u`, `ULong -> 8u`), pass it to `assign_scan_program`, and update `local_bytes` SLM budget check to include `s_exchange`.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python3 ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_assign_combine_blocks`, `test_opencl_mxm_assign_combine_scan`, `test_opencl_mxm_pipeline`, full `run_tests.py`, and `check_gb_35.sh` (35/35 against GraphBLAS).

**Docs:**
- Update `tasks/global_plan.md` and add brief comments in `mxm_assign_combine_blocks.cl`.

**Spec:**
- Preserve kernel signatures and exact exclusive/inclusive scan semantics across all `LOAD_KIND` and `STORE_KIND` modes.
