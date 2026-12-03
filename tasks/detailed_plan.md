# Detailed plan: #318 Fix nested conditional barriers and SLM OOB write in spla_mxm_merge_max_chunks_kernel

## Subtasks

### S1: Fix nested conditional barriers in `spla_mmc_load_restart` and OOB SLM write to `common.indexing` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_max_chunks.cl`:
  - Load `common.num_chunks = (int) restart_num_chunks[block];` and `common.completed = 0u;` for `lid == 0u` in the `else if (lid == 0u)` branch of the initial metadata setup before `barrier(CLK_LOCAL_MEM_FENCE);` (matching `GALATIC/include/device/acSpGEMM_MergeMaxChunks.cuh` L293-298).
  - Remove the `lid == 0u` load of `common->num_chunks`/`common->completed`, the `restart_num_chunks` parameter, and both `barrier(CLK_LOCAL_MEM_FENCE)` calls from `spla_mmc_load_restart`, so no barriers remain inside the nested `if (!common.completed) { if (common.restart >= MMC_RESTART_FIRST_ITERATION) { ... } }` branch; the existing `barrier(CLK_LOCAL_MEM_FENCE)` after the `if/else` synchronizes `common` before `spla_mmc_load_samples`.
  - Guard `common.indexing[i] = payload[0];` with `for (uint i = lid; i < MMC_MAX_CHUNKS; i += MMC_THREADS)` (matching `GALATIC/include/device/acSpGEMM_MergeMaxChunks.cuh` L319-322) so threads `lid = 16..127` do not write out of bounds past `common.indexing` into `scratch`.
- Regenerate `src/opencl/generated/auto_mxm_merge_max_chunks.hpp` via `python3 generate.py`.
- `tests/test_opencl_mxm_merge_max_chunks.cpp`:
  - Verify existing tests pass on Intel OpenCL Graphics; add/verify a restart + multi-chunk regression test if not already covered.
- Update `tasks/global_plan.md` (`[done #318]` and `Closes #318` in S1 commit).
