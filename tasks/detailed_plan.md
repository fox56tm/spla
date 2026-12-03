# Detailed plan: #316 OpenCL mxm: move output_count and sample_ids to private memory in MergeMaxChunks

## Subtasks

### S1: Move `output_count` and `sample_ids` to `__private` per-thread arrays in `mxm_merge_max_chunks.cl` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_max_chunks.cl`:
  - Remove `output_count` and `sample_ids` from `MxMMergeMaxChunksSample`.
  - Declare `uint output_count[MMC_LENGTH_SAMPLES_PER_THREAD];` and `uint sample_ids[MMC_LENGTH_SAMPLES_PER_THREAD];` as `__private` per-thread arrays inside `if (!common.completed)` in `spla_mxm_merge_max_chunks_kernel`.
  - Update all references in `spla_mxm_merge_max_chunks_kernel` from `scratch.sample.output_count[LM_ADDR(...)]` and `scratch.sample.sample_ids[LM_ADDR(...)]` to `output_count[...]` and `sample_ids[...]`.
  - Add barrier between reading `down_stream_count[lid + 1]` and writing `down_stream_count[lid]` in the propagation loop.
  - Fix `scratch.sample.paths` / `path_input` indexing to match `spla_mmc_scan_path` blocked layout (`lid * path_items + i`, `path_items = MMC_PATH_SCAN_SIZE / MMC_THREADS`).
  - Replace `spla_mmc_local_atomic_add` CAS loop (which had `|| previous == updated` and dropped simultaneous equal additions) with `atomic_add(target, value)`.
- Regenerate `src/opencl/generated/auto_mxm_merge_max_chunks.hpp` via `python3 generate.py`.
- `tests/test_opencl_mxm_merge_max_chunks.cpp`:
  - Add a regression test with larger chunks so sample propagation across workgroup threads exercises `output_count` and `sample_ids` without hanging or corrupting results.
- Update `tasks/global_plan.md` (`Closes #316` in S1 commit).
