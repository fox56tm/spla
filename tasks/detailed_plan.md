<!-- detailed-plan -->
# Detailed Plan: #321 — OpenCL mxm: Register relief (SIMD 8 to SIMD 16+) and chunk size

## Subtasks

- [x] **S1**: Reduce registers in `src/opencl/kernels/block_radix_sort.cl` (remove `digits[items]` and reuse `ranks[items]` for `prefixes[items]`).
- [x] **S2**: Remove duplicated private arrays in `src/opencl/kernels/mxm_compute_spgemm_part.cl` and `src/opencl/kernels/sort_and_combine_device.cl` (restrict `direct_offsets`, `direct_slots`, `thread_work` lifetime; eliminate `row[]`/`col[]`/`val[]` by computing `keys[]`/`values[]` directly; replace `SacEntry entries[]` with `keys[]`/`values[]`/`uint states[]`).
- [x] **S3**: Expose optional disabled-by-default `SPLA_REQD_SUBGROUP_SIZE` macro in `src/opencl/cl_mxm_compute_spgemm_part.hpp` (without hardcoding subgroup size in the default kernel), verify compiled SIMD width via `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` and VTune (`SIMD: 8 -> 16+, Spill = 0` — note: default compiles to SIMD 8 with Spill 0, `SPLA_REQD_SUBGROUP_SIZE=16` compiles to SIMD 16 with Spill 1024 and 1.42x faster kernel time, so `input_elements_per_thread=2u` / `retain_elements_per_thread=1u` are kept).
- [x] **S4**: Verify correctness against SuiteSparse:GraphBLAS (`bench/compare_mxm.sh`: 35/35 passed) and pass quality gates (build, OpenCL unit tests, clang-format on modified files).
