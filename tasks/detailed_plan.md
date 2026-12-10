# Detailed Plan: #336 — OpenCL mxm: fix mgg_common_local_bytes and investigate MergeGeneralized SLM occupancy

## Subtasks

### S1: Fix `mgg_common_local_bytes` single-segment offset sizing in `cl_mxm_merge_generalized.hpp` and document `< 16 KB` SLM hang on Intel UHD Graphics

**Code:**
- `src/opencl/cl_mxm_merge_generalized.hpp`:
  - Update `mgg_common_local_bytes(config, multi_segment = false)` to account for `sizeof(std::uint32_t)` offsets when `!multi_segment` (`CHUNK_MULTI_SEGMENT == 0`) and `sizeof(std::uint64_t)` when `multi_segment` is true, matching `MxMMergeGeneralizedCommon` in `mxm_merge_generalized.cl` (plus `chunk_offset` + `segment`).
  - Thread `multi_segment` through `merge_generalized_local_memory_bytes` and `validate_merge_generalized_config`, passing `buffers.chunk_segments.size() > 1u` in `merge_generalized`.

**Tests:**
- `tests/test_opencl_mxm_merge_generalized.cpp`:
  - Verify `mgg_common_local_bytes(config, false) < mgg_common_local_bytes(config, true)` and `merge_generalized_local_memory_bytes(config, limits, false) < merge_generalized_local_memory_bytes(config, limits, true)` and `mgg_common_local_bytes(full_chunks_config, false) < 11264u`.
  - Run full `run_tests.py` (37 test suites) and 35-case GraphBLAS comparison (7 graphs × 5 semirings).

**Docs:**
- Update `tasks/global_plan.md` and record the Intel UHD Graphics `< 16 KB` SLM occupancy hang finding in `tasks/detailed_plan.md`.

**Spec & Investigation Notes:**
- Keep `MGG_MAX_CHUNKS = 256`, `MGG_THREADS = 128`, `MGG_INPUT_ELEMENTS_PER_THREAD = 2`, and `mxm_merge_generalized.cl` at its stable ~16.9 KB SLM layout (3 WGs/subslice on Intel UHD Graphics).
- Investigation on `coPapersDBLP` (`plus_times`, Intel UHD Graphics, `48` EUs, `64 KB` SLM/subslice, `intel_reqd_sub_group_size(16)`):
  - Shrinking `MxMMergeGeneralizedCommon` below `16 KB` (via `is_direct`, `MggIndexSortStage`, or `uchar` compaction) reduces `coPapersDBLP` runtime from `~8.5s` to `~6.6s` when it completes, but causes intermittent GPU hangs in `libigdrcl.so` (~2/3 runs), even on a single OpenCL queue.
  - Restoring 1 KB padding (`_slm_pad[256]`) with `is_direct` active makes `coPapersDBLP` pass 3/3 times (`~8.5s`), proving the hang is triggered by crossing the `< 16 KB` SLM threshold (4 WGs/subslice = 512 threads/subslice), not by `is_direct` logic.
