# Detailed Plan: #347 — OpenCL mxm: move compute_row_offsets out of the merge loop

## Subtasks

### S1: Move `cl_mxm_copy_row_counts`, `compute_row_offsets`, and `output_count` readout out of the merge loop [done]

**Code:**
- `src/opencl/cl_mxm_pipeline.hpp`:
  - Inside `for (;;)` of the merge loop, remove `cl_mxm_copy_row_counts`, `compute_row_offsets`, and the `output_count` copy/readout; only call `status_layout.snapshot(queue, staging)`, check `(merge_flags & CL_MXM_CHUNK_FAIL) != 0u`, and `break` when `merge_flags == 0u`.
  - After exiting the merge loop, run `cl_mxm_copy_row_counts<T>(queue, output_row_count, split.output_row_offsets, a_rows)`.
  - Unify the post-merge `compute_row_offsets` and `output_count` readout across `restart_rows == 0u` and `restart_rows > 0u`.

**Tests:**
- Run `python ./build.py --build-dir=build --build-type=Release --tests=YES` and `python ./run_tests.py --build-dir=build` (covers `test_opencl_mxm_pipeline` including restart/overflow cases).

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #347`).

**Spec:**
- Eliminates redundant `cl_mxm_copy_row_counts`, `compute_row_offsets`, and `output_count` copy work on every merge restart iteration, matching `GALATIC/source/device/Multiply.cuh#L570-L609,L712,L726`.
