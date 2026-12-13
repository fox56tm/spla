# Detailed Plan: #346 — OpenCL mxm: remove expected_overlap, expected_overlap_inv, and nnz_buffer

## Subtasks

### S1: Remove `expected_overlap`, `expected_overlap_inv`, and `nnz_buffer` and pass scalar `nnz_count` directly [done]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Change `__global const uint* nnz` to `const uint nnz` and replace `nnz[group]` with `nnz`.
  - Remove `__global const uint* expected_row_overlap` and `__global const uint* expected_row_overlap_inv` parameters and their `(void)` casts.
- `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`:
  - Regenerate via `python ./generate.py`.
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`:
  - Remove `nnz`, `expected_row_overlap`, and `expected_row_overlap_inv` from `ComputeSpgemmPartBuffers` and `validate_compute_spgemm_part_buffers`.
  - Pass `buffers.nnz_count` as kernel arg 7 and shift subsequent `kernel.setArg` indices down by 2.
- `src/opencl/cl_mxm_pipeline.hpp`:
  - Remove `overlap`, `overlap_inv`, `overlap_bits`, `overlap_inv_bits`, `expected_overlap`, `expected_overlap_inv`, `nnz_buffer`, and the unused `cl_mxm_float_bits` helper.
  - Remove `compute_buffers.nnz`, `compute_buffers.expected_row_overlap`, and `compute_buffers.expected_row_overlap_inv`.

**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`:
  - Remove `nnz`, `expected_row_overlap`, and `expected_row_overlap_inv` buffer setup/validation and update the direct `kernel.setArg` call to pass `buffers.nnz_count` and shifted indices.
- Run `python ./build.py --build-dir=build --build-type=Release --tests=YES` and `python ./run_tests.py --build-dir=build`.

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #346`).

**Spec:**
- Eliminates three unnecessary host-side buffer allocations and `clEnqueueFillBuffer` calls per `mxm` execution, matching `GALATIC/include/device/acSpGEMM_SpGEMM.cuh#L62,L66` and `GALATIC/source/device/Multiply.cuh#L402,L406`.
