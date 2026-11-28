# Detailed plan: port OpenCL mxm ChunksToCSR.cuh (task #283)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/283-chunks-to-csr`, created from `mxm-opencl`.

Task #283 ports GALATIC's `copyChunks` / `h_copyChunks` from `GALATIC/include/device/acSpGEMM_ChunksToCSR.cuh` to spla as a fused OpenCL kernel plus a private generic host wrapper and unit tests. The port reuses the chunk layout helpers from `chunk.cl`, the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator` limits and `spla::Status`. The scope is kernel + wrapper + tests; wiring the gather into the end-to-end mxm pipeline stays outside this task. The wrapper derives a persistent grid from OpenCL device limits, mirroring GALATIC's occupancy-derived launch policy as closely as portable OpenCL allows. No public C/C++ or Python API is changed.

### S1: fused ChunksToCSR OpenCL kernel and direct kernel tests [done 84bd675b]

**Code:** add `src/opencl/kernels/mxm_chunks_to_csr.cl` and regenerate `src/opencl/generated/auto_mxm_chunks_to_csr.hpp` with `python ./generate.py`. Include `chunk.cl` and reuse its offset, count, flag and direct-array helpers instead of re-decoding the chunk header. Register only the new test target in `tests/CMakeLists.txt`; no host wrapper yet.

**Tests:** add `tests/test_opencl_mxm_chunks_to_csr.cpp` using the generated source directly through `CLProgramBuilder`, following `tests/test_opencl_mxm_merge_simple.cpp`. Cover a plain chunk, several chunks of one row with a nonzero `CHUNK_STARTING_OFFSET_FLAG`, a consumed first row count, a consumed last count on an ordinary chunk, a direct chunk, a zero-length effective chunk, 64-bit indices, a non-`int` value type, `chunk_pointer_alloc == 0`, and a grid-stride case where `chunk_pointer_alloc` exceeds the launched work-group count. Compare the full output value/index buffers against a CPU reference and verify untouched sentinel slots. Finish with `SPLA_GTEST_MAIN_WITH_FINALIZE`.

**Docs:** S1 records the GALATIC source contract, the absence of a CUB primitive in this header and the direct-array representation in the design notes of this detailed plan, then mirrors the plan to task issue #283. The generated source and private kernel are the device-side source of truth; no public API docs are required.

**Spec:**
- Kernel arguments in order: `chunks`, `chunks_pointers`, `chunk_pointer_alloc`, `direct_indices_base`, `direct_values_base`, `value_out`, `index_out`, `result_offsets`. The chunk pool and the two direct arrays are separate OpenCL buffers; chunk-pool pointers are 64-bit byte offsets into `chunks`, while direct-array pointers are byte offsets into their respective typed buffers.
- Define defaults `CTC_VALUE_TYPE int`, `CTC_DIRECT_VALUE_TYPE CTC_VALUE_TYPE`, `CTC_INDEX_BITS 32`. Use the same `ChunkIndex` typedef rule as `chunk.cl`, and output columns through that same type.
- Use one small local struct with `chunksize`, `writeoffset`, `in_values` and `in_indices`, written only by `get_local_id(0) == 0` and published with `barrier(CLK_LOCAL_MEM_FENCE)` before the copy loop, exactly as GALATIC's `Smem` does. All work-items then copy with `for (i = lid; i < smem.chunksize; i += get_local_size(0))`.
- Iterate with `for (counter = get_group_id(0); counter < *chunk_pointer_alloc; counter += get_num_groups(0))`, preserving GALATIC's block-level persistent traversal and reading the live pointer-allocation counter each iteration. All work-items in the group then copy the selected chunk with `for (i = lid; i < chunksize; i += get_local_size(0))`.
- Load `chunksize` from `spla_chunk_num_entries`, `firstrow` from `spla_chunk_firstrow` and `startingOffset` from `spla_chunk_startingoffset`. For an ordinary chunk use `spla_chunk_const_values` and `spla_chunk_const_indices`; for `spla_chunk_is_direct` use `spla_direct_const_values` and `spla_direct_const_indices` with the explicit base buffers. Do not apply the direct multiplier here: GALATIC's gather copies the referenced values verbatim and direct chunks are expected to have been merged before this stage.
- When `startingOffset == 0`, if `spla_chunk_first_consumed` then advance `in_values` / `in_indices` by `spla_chunk_first_count_cleared`, reduce `chunksize`, and increment `firstrow`; if `spla_chunk_last_consumed` and the chunk is not direct, reduce `chunksize` by `spla_chunk_last_count_cleared`. For a chunk with a nonzero starting offset, skip both trims, matching GALATIC's `if(startingOffset == 0)` guard.
- Compute `writeoffset = startingOffset + result_offsets[firstrow]`. The `result_offsets` buffer has `row_slots + 1` entries from T5; the trailing total is only a sentinel and is never indexed by this kernel.
- Preserve additive-identity entries in the gather. Identity removal belongs to the merge paths, and no sorting, combining or reduction is added here.

### S2: generic private host wrapper [done b47778ae]

**Code:** add `src/opencl/cl_mxm_chunks_to_csr.hpp` and register it in the OpenCL source list in `CMakeLists.txt`. Define `ChunksToCsrConfig`, `ChunksToCsrLimits`, `current_chunks_to_csr_limits()`, `ChunksToCsrBuffers`, `chunks_to_csr_threads()`, `chunks_to_csr_blocks_per_cu()`, `chunks_to_csr_global_work_items()`, config/buffer validation helpers, `setup_chunks_to_csr_builder()` and `chunks_to_csr()`. Inject `CTC_VALUE_TYPE`, `CTC_DIRECT_VALUE_TYPE` and `CTC_INDEX_BITS` through `CLProgramBuilder`; no operation objects are needed.

**Tests:** extend `tests/test_opencl_mxm_chunks_to_csr.cpp` to call the wrapper instead of building the program manually for the semantic cases. Add validation cases for null value/direct types, unsupported type sizes, invalid `index_bits`, zero or oversized `threads`, no accelerator, null or undersized buffers for every argument, and synthetic limit tuples that prove the occupancy-derived grid formula. Add `INT`/`INT`, `FLOAT`/`FLOAT` and `INT`/`FLOAT` direct-value combinations to prove output and direct-value genericity.

**Docs:** S2 records the wrapper contract and the occupancy mapping in the design notes, updates this detailed plan and mirrors it to issue #283. No public API docs; the wrapper is private and its config/buffer structs are the source of truth.

**Spec:**
- `ChunksToCsrConfig` carries `threads = 256`, `value_type`, `direct_value_type` and `index_bits = 32`. `ChunksToCsrLimits` carries `max_cu` and `max_wgs`, populated from `CLAccelerator::get_max_cu()` and `get_max_wgs()`; a zero limit means `Status::NoAcceleration`.
- Validate that both types are non-null and have sizes in `1..sizeof(uint64_t)`, that `index_bits` is 32 or 64, and that `threads` is a power of two in `1..min(256u, max_wgs)`. GALATIC launches 256 threads; the cap keeps that thread count while the 64-bit case still uses the same chunk index width.
- `chunks_to_csr_threads()` returns `min(config.threads, max_wgs)`. `chunks_to_csr_blocks_per_cu()` returns `max(1u, max_wgs / threads)`, and `chunks_to_csr_global_work_items()` returns `max_cu * blocks_per_cu * threads`. This is the portable OpenCL stand-in for `cudaOccupancyMaxActiveBlocksPerMultiprocessor` with GALATIC's tiny shared-memory footprint; retain the grid-stride loop so any smaller or larger grid remains correct.
- `ChunksToCsrBuffers` carries every kernel buffer plus explicit counts: `chunk_size`, `chunk_pointer_capacity`, `row_slots`, `output_count`, `direct_indices_count` and `direct_values_count`. Require `chunk_pointer_capacity >= 1`, `row_slots <= UINT_MAX - 1`, and byte sizes at least `chunk_size`, `chunk_pointer_capacity * sizeof(uint64_t)`, `sizeof(uint)`, `(row_slots + 1) * sizeof(uint)`, `output_count * value_bytes`, `output_count * index_bytes`, `direct_indices_count * index_bytes` and `direct_values_count * direct_value_bytes`. Return `Status::InvalidArgument` for null or undersized buffers.
- Build the kernel with `setup_chunks_to_csr_builder()`, acquire it through the shared program cache, set all eight arguments in the documented order, and enqueue `chunks_to_csr_global_work_items()` work items with local size `chunks_to_csr_threads()`. Return `Status::Ok` only after enqueue succeeds.

### S3: final coverage, review and task completion [done f7f2f1d9]

**Code:** adjust only the kernel or wrapper if the added tests expose missing GALATIC-equivalent behavior. Keep all fixes inside the modules introduced by S1-S2.

**Tests:** extend `tests/test_opencl_mxm_chunks_to_csr.cpp` with an interleaved multi-row case that proves `firstrow` selects different offsets, a consumed first count that crosses into the next row, a direct chunk with a consumed first count, an ordinary chunk with both first and last consumed where the trims overlap, a large in-range last-row `result_offsets` value, `UINT` and `FLOAT` outputs, a call with `chunk_pointer_alloc` larger than the number of populated chunks, a 64-bit direct chunk, a starting-offset case that must ignore both consumed flags, a grid-stride case with an explicitly small global work size, and wrapper entry-point status/enqueue-failure cases. Assert exact value and index placement, no writes to untouched slots, and no added or removed entries. All tests must pass with 0 failures and 0 skipped.

**Docs:** S3 records implementation findings, marks T15 `[done #283]` in `tasks/global_plan.md`, mirrors the global plan to hub #251, mirrors the detailed plan to issue #283, and commits `Closes #283` as a standalone line in the final subtask commit. No public API docs are required.

**Spec:**
- Direct chunks are copied with their referenced values cast from `CTC_DIRECT_VALUE_TYPE` to `CTC_VALUE_TYPE` and their indices exactly as GALATIC's `copyChunks` does; the gather never uses the multiplier and never filters identity values.
- The last-count trim applies only when the chunk is not direct, even when the consumed flag is set on a direct chunk header.
- The starting-offset flag takes precedence over first/last consumption trims, as in GALATIC's `if(startingOffset == 0)` structure.
- `chunk_pointer_alloc` is read from the device on every iteration, so a host-side value that changes between launches is observed without recompilation.
- Any grid size produced by the occupancy helper is semantically equivalent to GALATIC's persistent grid because the grid-stride loop covers every pointer exactly once.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the task description: "You are porting step by step the multiplication algorithm from GALATIC and integrating it into the spla library, following spla architecture. Its semantics are given to you. The \"HOW\" of implementing it is in the GALATIC sources (links to the specific ones are in Algorithm Sematics.md). Read spla/AGENTS.md, then Algorithm Semantics.md. Right now you need to do implement the ChunksToCSR.cuh for spla. Simplifying the implementation without a reason is not allowed. If you have doubts, uncertainty, or ambiguity, ask immediately. If you see are cub primitives,which don't have a direct OpenCL or spla direct analog,  you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- From the scope decision: "Kernel + wrapper + tests (Recommended)".
- From the grid-sizing decision: "Occupancy-derived (Recommended)".

### GALATIC source contract

`GALATIC/include/device/acSpGEMM_ChunksToCSR.cuh:46-108` defines the templated `copyChunks` kernel: one block per chunk counter, a grid-stride `counter += gridDim.x` loop, a four-field shared struct published by thread 0, first/last consumed trims guarded by `startingOffset == 0`, and a strided value/index copy into `result_offsets[firstrow] + startingOffset`. `GALATIC/source/device/Multiply.cuh:707-733` shows the call site after `computeRowOffsets` and output allocation. `GALATIC/include/device/Chunk.cuh:50-178` defines the ordinary chunk header and its flags; `:221-282` defines direct chunks whose `values_direct` / `indices_direct` return the referenced B-row arrays rather than chunk-local storage.

The semantics that must not be simplified: the occupancy-derived persistent grid, the single-writer local metadata publication, the `startingOffset` precedence, the direct-chunk exception to last-count trimming, the `firstrow` increment when the first count is consumed, the byte-offset pointer representation used by spla, and the absence of any identity filtering in the gather.

### CUB primitive observation

`acSpGEMM_ChunksToCSR.cuh` instantiates no CUB primitive; it only reads the row offsets produced earlier by `computeRowOffsets`. That helper was already ported in task #269 using `cl_exclusive_scan` from `cl_prefix_sum.hpp`, so this task reuses `cl_mxm_row_offsets.hpp` semantics instead of introducing a naive host scan. Nothing in this header needs a CUB-to-OpenCL translation.

### Pointer and state representation

GALATIC stores native `void*` chunk pointers. spla stores 64-bit byte offsets into the chunk pool, as in the other mxm merge ports, so the kernel takes the chunk pool as a separate buffer argument and uses `spla_chunk_const_header(chunks, offset)`. Direct chunks store byte offsets into the separate direct indices and values buffers; the kernel takes those bases explicitly because OpenCL cannot portably persist native pointers inside chunk headers. No chunk-pool allocation happens in this kernel.

### S1 implementation finding

GALATIC's `counter = blockIdx.x` maps to `get_group_id(0)`, not `get_global_id(0)`. Using the global thread id made only the work-item with `lid == 0 && gid == counter` enter a chunk, so single-chunk cases copied only the first entry. The kernel now traverses chunk pointers per work-group with `get_group_id(0)` and `get_num_groups(0)`, matching GALATIC's one-block-per-chunk-counter model. The direct-chunk test crash was in the host reference builder: writes that append to the direct index/value vectors must resize them first.

### Generic wrapper contract

`src/opencl/cl_mxm_chunks_to_csr.hpp` is the private host-side source of truth. `ChunksToCsrConfig` carries launch parameters and generic types, `ChunksToCsrBuffers` carries every buffer plus explicit byte/element counts, and the grid helpers make the CUDA occupancy-derived block count reproducible from `CLAccelerator` limits. `chunks_to_csr()` accepts optional limits so tests can fix the persistent grid without changing the production default. `CTC_VALUE_TYPE`, `CTC_DIRECT_VALUE_TYPE` and `CTC_INDEX_BITS` are injected through `CLProgramBuilder`; no public API is exposed.

### S2 implementation finding

`chunks_to_csr()` validates both type sizes and every buffer byte capacity before building the program, and derives its launch from `max_cu` / `max_wgs`; validation tests use synthetic limits because the physical device tuple is fixed. Direct chunks read `CTC_DIRECT_VALUE_TYPE` values and cast each one to `CTC_VALUE_TYPE`, so output/direct-value genericity does not reinterpret bytes. The grid-stride test gives each chunk a distinct `firstrow` and result offset; otherwise multiple chunks with the same `firstrow` race to the same output slot and the observed result depends on the occupancy-derived group count.

### S3 implementation finding

Final coverage adds interleaved rows, a consumed first count crossing into the next row, a direct chunk with a consumed first count, overlapping first/last trims that reduce the chunk to zero entries, a large in-range last-row `result_offsets` value, `UINT` output, and a `chunk_pointer_alloc` case whose extra chunks are empty. Post-review coverage adds a 64-bit direct chunk, starting-offset precedence over both consumed flags, a fixed small grid that forces multiple `counter += groups` iterations, wrapper entry-point `NoAcceleration` / `InvalidArgument` statuses, enqueue-failure propagation, minimum chunk-header size validation, and null-type checks in buffer validation. `chunks_to_csr()` now returns `Status::Error` when the enqueue fails and rejects a chunk pool shorter than `make_chunk_layout().header_bytes`. All 25 tests pass. End-to-end pipeline wiring remains out of scope, and no commit was created without an explicit request.

### Scope boundaries

Host-side pool growth, pointer-array growth and the documented three-recovery limit remain outside this task. Sorting, duplicate combining, identity removal and merge-case routing remain owned by the earlier merge tasks; this gather only copies already-finalized chunks into CSR.
