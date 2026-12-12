# Detailed Plan: #344 — OpenCL mxm: reduce register pressure and spills in mxm_merge_max_chunks.cl

## Subtasks

### S1: Narrow lifetimes, hoist write-loop pointers, add `restrict`, and move `sort_keys` into `MxMMergeMaxChunksScratch` in `mxm_merge_max_chunks.cl` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_max_chunks.cl`:
  - Move `sort_keys[MMC_MAX_CHUNKS]` from `MxMMergeMaxChunksCommon` into the `MxMMergeMaxChunksScratch` union (with `barrier(CLK_LOCAL_MEM_FENCE)` after loading `keys[0]` before `spla_mmc_sort_index`).
  - Add `restrict` to non-aliasing `__global` pointer parameters of `spla_mxm_merge_max_chunks_kernel`.
  - Narrow `ids` and `payloads` to an inner block enclosing `spla_mmc_sort_samples` and `path_input`/`paths`/`sample_ids` setup so `payloads` dies before `spla_mmc_scan_path` and downstream propagation.
  - Scope `thread_counts` to `wd_initialize`, and narrow `work_element`, `within_element`, `keys`, and `values` to the load/combine block (with `work_element` and `within_element` in an inner block before `spla_sac_sort_and_combine_entries`).
  - Hoist invariant `out_header`, `out_values`, and `out_indices` lookups out of the `written` write loop.
- `src/opencl/cl_mxm_merge_max_chunks.hpp`:
  - Update `mmc_common_local_bytes` from `4u * chunks` to `3u * chunks` to reflect `sort_keys` moving into `MxMMergeMaxChunksScratch`.
- Regenerate `src/opencl/generated/auto_mxm_merge_max_chunks.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_merge_max_chunks` and full `run_tests.py` (37 test suites).
- Measure register spill (`//.spill size`, `//.spill flag`, `//.private memory size`, `*_simd*_entry_*.asm` via `IGC_ShaderDumpEnable=1`) and `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` with `LWS=256`.
- Run 7 graphs × 5 semirings correctness check against SuiteSparse:GraphBLAS for 3 iterations.

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #344`).

**Spec:**
- Aligns `mxm_merge_max_chunks.cl` with the register-pressure reductions in `mxm_merge_simple.cl` and `mxm_merge_generalized.cl` and `GALATIC/include/device/acSpGEMM_MergeMaxChunks.cuh`.
