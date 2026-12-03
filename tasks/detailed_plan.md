# Detailed plan: #315 OpenCL mxm: fix chunk pool estimation and multi-segment row-list pointers

## Subtasks

### S1: Account for chunk header/prefix overhead (`48` bytes per chunk) in `estimate_chunk_pool` [done]

**Code:**
- `src/opencl/cl_mxm_chunk_estimate.hpp`:
  - Add `static constexpr std::size_t chunk_header_overhead_bytes = 48;` to `ChunkPoolTraits` (`CHUNK_HEADER_BYTES (32) + CHUNK_PREFIX_BYTES (16)`).
  - Add `static_cast<double>(traits.chunk_header_overhead_bytes) * estimate.mergepointer_estimate` to `raw_pool_bytes` in `estimate_chunk_pool`.
- `tests/test_mxm_chunk_estimate.cpp`:
  - Update expected `chunk_pool_bytes` in existing tests and verify the 48-byte-per-chunk overhead calculation.

### S2: Add `CHUNK_MULTI_SEGMENT=0/1` row-list pointer support in `chunk.cl` and `compute_spgemm_part` [done]

**Code:**
- `src/opencl/kernels/chunk.cl`:
  - Gate multi-segment row-list pointers with `#ifndef CHUNK_MULTI_SEGMENT` (`0` default).
  - Add `spla_chunk_pack_row_pointer`, `spla_chunk_row_pointer_segment`, `spla_chunk_row_pointer_offset`, `spla_chunk_row_pointer_is_first`.
  - Update `spla_chunk_add_potentially_shared_row` to accept `const uint segment` when `CHUNK_MULTI_SEGMENT != 0` and encode `(segment, offset, first_row)` into the 64-bit `output_row_list_heads` / `next_*` pointers.
- `src/opencl/cl_mxm_compute_spgemm_part.hpp` & `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Pass `-D CHUNK_MULTI_SEGMENT=1` in `setup_compute_spgemm_part_builder` and pass `common->segment` / `common.segment` to `spla_chunk_add_potentially_shared_row`.
- Regenerate `src/opencl/generated/auto_*.hpp` via `python3 generate.py`.
- `tests/test_opencl_mxm_chunk.cpp`:
  - Add unit test exercising `CHUNK_MULTI_SEGMENT=1` packing/unpacking and `spla_chunk_add_potentially_shared_row` across distinct segments.

### S3: Add `CHUNK_MULTI_SEGMENT=0/1` support to `mxm_merge_*` and `cl_mxm_pipeline.hpp` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_simple.cl` & `src/opencl/cl_mxm_merge_simple.hpp`:
  - Add `std::vector<cl::Buffer> chunk_segments` to `MergeSimpleBuffers`; pass `-D CHUNK_MULTI_SEGMENT=0/1` (and `CHUNK_NUM_SEGMENTS` when `1`) and segment buffer arguments.
  - Decode `(segment, offset)` from `output_row_list_heads` / `next_*` and dispatch input chunk reads/consumed-flag updates to the corresponding segment buffer.
- `src/opencl/kernels/mxm_merge_max_chunks.cl` & `src/opencl/cl_mxm_merge_max_chunks.hpp`:
  - Add `std::vector<cl::Buffer> chunk_segments` to `MergeMaxChunksBuffers`; pass `-D CHUNK_MULTI_SEGMENT=0/1` and segment buffer arguments.
  - Decode `(segment, offset)` from `output_row_list_heads` / `next_*`, pack `(segment, offset)` in ordinary `index_offset`/`value_offset` (preserving across `restart_chunk_*`), and dispatch `spla_mmc_index_ptr` / `spla_mmc_read_value` to the corresponding segment buffer.
- `src/opencl/kernels/mxm_merge_generalized.cl` & `src/opencl/cl_mxm_merge_generalized.hpp`:
  - Add `std::vector<cl::Buffer> chunk_segments` to `MergeGeneralizedBuffers`; pass `-D CHUNK_MULTI_SEGMENT=0/1` and segment buffer arguments.
  - Decode `(segment, offset)` from `output_row_list_heads` / `next_*`, pack `(segment, offset)` in ordinary `index_offset`/`value_offset`, and dispatch `spla_mgg_index_ptr` / `spla_mgg_read_value` to the corresponding segment buffer.
- `src/opencl/cl_mxm_pipeline.hpp`:
  - Pass `pool.chunk_storage` as `chunk_segments` to `merge_simple`, `merge_max_chunks`, and `merge_generalized` when `pool.chunk_storage.size() > 1`.
- Regenerate `src/opencl/generated/auto_mxm_merge_*.hpp` via `python3 generate.py`.
- Add multi-segment tests to `tests/test_opencl_mxm_merge_simple.cpp`, `tests/test_opencl_mxm_merge_max_chunks.cpp`, `tests/test_opencl_mxm_merge_generalized.cpp`, and `tests/test_opencl_mxm_pipeline.cpp`.
- Update `tasks/global_plan.md` with `#315` (`Closes #315` in S3 commit).
