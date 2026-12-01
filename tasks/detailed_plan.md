# Detailed plan: Optimize chunks_to_csr thread count and multi-segment launch (#304)

### S1: Reduce ChunksToCsrConfig::threads to 64 and handle multi-segment chunk_storage in a single launch [done 774a5292]

**Code:**
- `src/opencl/kernels/mxm_chunks_to_csr.cl`: parameterize `spla_mxm_chunks_to_csr_kernel` with `CTC_NUM_SEGMENTS` (1, 8, or 16) and `(segment_base, active_segments)` so a single kernel launch resolves pointers across multiple `chunk_storage` buffers without re-scanning `chunks_pointers` per segment.
- `src/opencl/generated/auto_mxm_chunks_to_csr.hpp`: regenerate via `generate.py`.
- `src/opencl/cl_mxm_chunks_to_csr.hpp`:
  - Reduce `ChunksToCsrConfig::threads` default from `256u` to `64u`.
  - Add `std::vector<cl::Buffer> chunk_segments` to `ChunksToCsrBuffers` (retaining `chunks`/`segment` fallback when `chunk_segments` is empty) and validate all segment buffers in `validate_chunks_to_csr_buffers`.
  - Update `setup_chunks_to_csr_builder` and `chunks_to_csr` to select `CTC_NUM_SEGMENTS` (`1` for 1 segment, `8` for 2–8, `16` for 9–16, batching only above 16) and bind all segment buffers in one launch.
- `src/opencl/cl_mxm_pipeline.hpp`: pass `pool.chunk_storage` via `buffers.chunk_segments` in a single `chunks_to_csr` call instead of looping per segment.

**Tests:** Run `test_opencl_mxm_chunks_to_csr` and `test_opencl_mxm_pipeline` to verify existing behavior and correctness.

**Docs:** Add concise comments/docstrings in `src/opencl/cl_mxm_chunks_to_csr.hpp` documenting the 64-thread workgroup default and multi-segment batching.

**Spec:**
- Ensure `CTC_NUM_SEGMENTS=1` uses a single `chunks_0` buffer argument with no switch overhead.
- Ensure `chunk_segments` with 2–16 segments executes in a single kernel launch.
- Ensure backwards compatibility when callers populate `buffers.chunks` and `buffers.segment` with `chunk_segments` empty.

### S2: Add unit tests for multi-segment launch and thread default, update global plan [done]

**Code:** No production code changes (test-only subtask).

**Tests:**
- `tests/test_opencl_mxm_chunks_to_csr.cpp`: add unit tests covering default `ChunksToCsrConfig::threads == 64u`, multi-segment `chunk_segments` (2, 3, and 9 segments across a single launch), out-of-range segment filtering, and `validate_chunks_to_csr_buffers` checks for `chunk_segments`.

**Docs:** Update `tasks/global_plan.md` with T35 (`#304`) entry and mark it `[done #304]` upon integration.

**Spec:**
- Run the full quality gate (build, unit tests, clang-format v21, doxygen, pdoc) before integrating into `mxm-opencl`.
