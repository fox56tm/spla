# Detailed plan: #319 — OpenCL mxm: fix MergeGeneralized blocked indexing and cap initial chunk pool

## Subtasks

### S1: Fix blocked-order `common.indexing` write in `mxm_merge_generalized.cl` [done] 9d459cc8
- **Code**: Update `src/opencl/kernels/mxm_merge_generalized.cl` around line 436 so `common.indexing` is written in blocked order (`const uint slot = lid * MGG_LENGTH_SAMPLES_PER_THREAD + i;`), matching `spla_mgg_sort_index` output and `GALATIC/include/device/acSpGEMM_MergeGeneralized.cuh:373`. Regenerate `src/opencl/generated/auto_mxm_merge_generalized.hpp` via `python3 generate.py`.
- **Tests**: Run `test_opencl_mxm*` and `test_mxm*` tests (and full test suite on CPU/GPU if available).

### S2: Cap initial chunk pool size at `<= 0x7fffffffu` in `cl_mxm_chunk_estimate.hpp` [done]
- **Code**: Cap `ChunkPoolTraits::max_pool_bytes` at `0x70000000ull` (`1792 MiB`, `<= 0x7fffffffu`, 16-byte aligned) in `src/opencl/cl_mxm_chunk_estimate.hpp` so `cl_mxm_pipeline.hpp` does not reject large matrices (e.g. `coPapersDBLP`) with `Status::NotImplemented` and instead grows via `CHUNK_MULTI_SEGMENT` restarts.
- **Tests**: Update `tests/test_mxm_chunk_estimate.cpp` (`max_clamp_and_pool_cap`) and run `test_mxm_chunk_estimate` and `test_opencl_mxm_chunk_pool`.
