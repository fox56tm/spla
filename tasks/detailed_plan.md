# Detailed plan: stop copying chunks on restart and store (segment, offset) pointers (task #295)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/295-multi-segment-chunk-pool`, created from `mxm-opencl`.

Task: "in cl_mxm_handle_restart (spla/src/opencl/cl_mxm_pipeline.hpp:364-378), stop allocating a larger chunk buffer and copying all old chunk data; allocate another same-size buffer instead, keep old chunks in place, and store each chunk pointer as (segment, offset)."

Currently, when the chunk pool overflows (`CL_MXM_POOL_FAIL`), `cl_mxm_handle_restart` calls `cl_mxm_grow` which reallocates a larger buffer and copies all old chunk data. GALATIC does not copy chunks or reallocate larger memory (`Multiply.cuh:587-594,374-376`); instead, it keeps old chunks in their original buffer and allocates a new same-size buffer (`tempChunkBuffers[run+1]`) for subsequent attempts, with `currentChunckAllocation` reset to 0. Pointers in GALATIC refer to chunks across buffers (`Chunk.cuh:82-85,213, ChunksToCSR.cuh:68`). In OpenCL, we represent chunk pointers as `(segment, offset)`: `(((ulong) segment) << 32) | (ulong) offset`.

### S1: Update ChunkPool to multi-buffer storage and encode chunk pointers as (segment, offset) [done 43456d91]

**Code:**
In `src/opencl/cl_mxm_chunk_pool.hpp`, change `ChunkPool::chunk_storage` from `cl::Buffer` to `std::vector<cl::Buffer>`. Update `free_chunk_pool()` to free every buffer in `chunk_storage` and clear the vector. Update `allocate_chunk_pool()` to allocate the initial buffer of `estimate.chunk_pool_bytes` and push it into `chunk_storage`.
In `src/opencl/kernels/chunk.cl`, add inline helpers `spla_chunk_pack_pointer(segment, offset)`, `spla_chunk_pointer_segment(ptr)`, `spla_chunk_pointer_offset(ptr)`. Update `spla_chunk_complete_alloc()` to accept `const uint segment` and store `spla_chunk_pack_pointer(segment, offset)` in `chunk_pointers[position]`. Regenerate OpenCL embedded headers via `python3 ./generate.py`.

**Tests:**
In `tests/test_opencl_mxm_chunk_pool.cpp`, update assertions for `pool.chunk_storage` as a vector of buffers, and verify allocation, deallocation, and multi-segment freeing. In `tests/test_opencl_mxm_chunk.cpp`, verify that chunk pointers encode and decode the segment and offset correctly.

**Docs:**
Record in this plan the `(segment, offset)` packing scheme and `std::vector<cl::Buffer>` pool representation.

**Spec:**
- `ChunkPool::chunk_storage` is a `std::vector<cl::Buffer>`.
- `allocate_chunk_pool()` allocates 1 buffer when `estimate.chunk_pool_bytes != 0`.
- `free_chunk_pool()` safely frees every allocated buffer in `chunk_storage`.
- `spla_chunk_pack_pointer()` packs `segment` into bits [63:32] and `offset` into bits [31:0].
- No regression in existing single-segment chunk allocation tests.

### S2: Thread segment through compute and merge kernels, and update cl_mxm_handle_restart [done c063731e]

**Code:**
In `src/opencl/kernels/mxm_compute_spgemm_part.cl` and `src/opencl/cl_mxm_compute_spgemm_part.hpp`, pass `segment` as a kernel argument, pass it to `spla_chunk_complete_alloc()`, and encode direct chunks using `spla_chunk_pack_pointer(common.segment, direct_offsets[i])`.
In `src/opencl/kernels/mxm_merge_simple.cl`, `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/kernels/mxm_merge_generalized.cl` and their host headers, pass `segment` as a kernel argument and write merged chunk pointers with `spla_chunk_pack_pointer(common.segment, (uint)(header - chunks))`.
In `src/opencl/cl_mxm_pipeline.hpp`:
Update `cl_mxm_handle_restart()`: on `CL_MXM_POOL_FAIL`, allocate a new buffer of `estimate.chunk_pool_bytes` without copying old chunks, append it to `pool.chunk_storage`, reset `status_layout.chunk_alloc` to 0 (matching GALATIC's `chunckAllocations + 2*run`), and set active segment to `restart.pool`.
Regenerate embedded OpenCL headers via `python3 ./generate.py`.

**Tests:**
Run focused tests: `test_opencl_compute_spgemm_part`, `test_opencl_mxm_merge_simple`, `test_opencl_mxm_merge_max_chunks`, `test_opencl_mxm_merge_generalized`.

**Docs:**
Record in this plan that `cl_mxm_handle_restart` no longer reallocates a larger buffer or copies old chunk data, matching GALATIC `Multiply.cuh:587-594,374-376`.

**Spec:**
- On pool restart, old chunks are untouched and remain in their original `cl::Buffer`.
- `status_layout.chunk_alloc` is reset to 0 for the newly allocated same-size segment.
- `cl_mxm_grow()` is never called for chunk memory.
- All emitted chunk pointers carry the active segment index in the upper 32 bits.

### S3: Update ChunksToCSR for multi-segment gather and wire in pipeline [done d6294cee]

**Code:**
In `src/opencl/kernels/mxm_chunks_to_csr.cl` and `src/opencl/cl_mxm_chunks_to_csr.hpp`, accept `const uint target_segment`. Filter entries in `chunks_pointers[counter]`: if `spla_chunk_pointer_segment(ptr) == target_segment`, read chunk from `chunks` at `spla_chunk_pointer_offset(ptr)` and write entries into `value_out` / `index_out`.
In `src/opencl/cl_mxm_pipeline.hpp`, invoke `chunks_to_csr` in a loop over all allocated segments `0 <= seg < pool.chunk_storage.size()`, passing `pool.chunk_storage[seg]` and `target_segment = seg`.
Regenerate embedded OpenCL headers via `python3 ./generate.py`.

**Tests:**
In `tests/test_opencl_mxm_chunks_to_csr.cpp`, add tests verifying multi-segment gather across distinct chunk buffers.
In `tests/test_opencl_mxm_pipeline.cpp`, verify that end-to-end multiplication passes with single and multiple segments.

**Docs:**
Record in this plan that `chunks_to_csr` gathers chunks segment by segment into independent CSR slices without copying chunk buffers.

**Spec:**
- `chunks_to_csr` correctly filters and unpacks chunks for the specified segment.
- Chunks across multiple segments are assembled into the exact CSR output.
- When only 1 segment exists (no restart), exactly 1 kernel launch occurs with zero overhead.

### S4: Review, final gate and task completion [done]

**Code:**
Update `tasks/global_plan.md` marking T26 (#295) `[done #295]`. Add regression test in `tests/test_opencl_mxm_pipeline.cpp` validating multi-segment chunk pool restart without reallocating larger buffers or copying old chunks.

**Tests:**
Run full quality gate from `DEVELOPMENT.md`:
- Release build (`python3 ./build.py --build-dir=build --build-type=Release --tests=YES`)
- Full test suite (`python3 ./run_tests.py --build-dir=build`)
- clang-format v21 dry-run
- Doxygen documentation build (`doxygen Doxyfile`)
- Python doc build (`SPLA_DOCS=true pdoc -o pydocs python/pyspla`)

**Docs:**
Record the review and gate results in this plan, mirror the final detailed plan to issue #295, mirror global plan to hub #251.

**Spec:**
- The final commit carries `Closes #295`.
- Feature branch rebased and fast-forward merged into `mxm-opencl`.
- No pull request to `main` is opened.

## Design notes

### User decisions (verbatim)
- Pack chunk pointer as `((ulong)segment << 32) | (ulong)offset`, passing segment as an argument to compute and merge kernels.
- Change `chunk_storage` to `std::vector<cl::Buffer>`, with the active segment passed to current iteration kernels.
- Use per-segment launch in `chunks_to_csr` to gather chunks from each segment into the final CSR without copying or concatenating buffers.

### GALATIC reference
- `Multiply.cuh:587-594`: allocates `tempChunkBuffers[run+1]` of same size `new_buffer_size = tempChunkBufferSizes[run]`.
- `Multiply.cuh:374-376`: sets `currentChunckAllocation = chunckAllocations + 2*run`, starting offset at 0 for each new buffer.
- `Chunk.cuh:82-85,213`: stores chunk pointers as 64-bit device pointers into respective buffers.
- `ChunksToCSR.cuh:68`: dereferences chunk pointers across all buffers.

### Reuse
- Reuse `CLAlloc`, `ChunkPoolEstimate`, `spla_chunk_alloc`, `spla_chunk_const_header`, `CLProgramBuilder`, generated headers workflow via `generate.py`.
- No CUB replacement needed; native OpenCL bit-packing and per-segment dispatch directly implement the design.

## Verification
- S1: focused build and `test_opencl_mxm_chunk_pool`, `test_opencl_mxm_chunk` passed (`43456d91`).
- S2: focused build and `test_opencl_compute_spgemm_part`, `test_opencl_mxm_merge_*` passed (`c063731e`).
- S3: focused build and `test_opencl_mxm_chunks_to_csr`, `test_opencl_mxm_pipeline` passed (`d6294cee`).
- S4: whole-task review found zero defects. Full quality gate from `DEVELOPMENT.md`: `python3 ./build.py --build-dir=build --build-type=Release --tests=YES` passed (exit 0), `python3 ./run_tests.py --build-dir=build` passed (35 binaries, 0 FAILED, 0 skipped), clang-format v21.1.0 dry-run clean (exit 0), `doxygen Doxyfile` passed (exit 0), and `SPLA_DOCS=true pdoc -o pydocs python/pyspla` passed (exit 0). Stacked integration into `mxm-opencl` via fast-forward; no PR to `main` is opened.
