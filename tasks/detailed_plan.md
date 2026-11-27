# Detailed plan: port OpenCL mxm MergeMaxChunks (task #278)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/278-merge-max-chunks`, created from `mxm-opencl`.

Task #278 ports GALATIC's `mergeSharedRowsMaxChunks` MAX_CHUNKS merge path to spla as a fused OpenCL kernel plus a private generic host wrapper and unit tests. The port reuses and generalizes the existing OpenCL chunk, work-distribution, radix-sort and block-scan device modules. No public C/C++ or Python API is changed. Host-side pool growth, pointer-array growth and the 128-restart implementation limit remain outside this task; the kernel preserves GALATIC's failure-bit, restart-state and restart-progress contract so those paths can be wired later.

### S1: fused MergeMaxChunks OpenCL kernel and direct kernel tests `[done #278]`

**Code:** add `src/opencl/kernels/mxm_merge_max_chunks.cl` and regenerate `src/opencl/generated/auto_mxm_merge_max_chunks.hpp` with `generate.py`. Add a reusable `src/opencl/kernels/block_radix_sort.cl` with macro-generated scratch types and stable 4-bit LSD radix-sort functions for key+payload arrays, and switch `src/opencl/kernels/sort_and_combine_device.cl` to it without changing SAC behavior. Generalize `src/opencl/kernels/chunk.cl` direct value and multiplier helpers with default-preserving `CHUNK_DIRECT_VALUE_TYPE` and `CHUNK_MULTIPLIER_TYPE` macros so the new kernel can use separate right and left types. Include `common_func.cl`, `block_radix_sort.cl`, `block_scan.cl`, `chunk.cl`, `work_distribution.cl` and `sort_and_combine_device.cl`; do not duplicate radix sort, scan, work distribution, chunk layout or SAC combine logic. Implement `spla_mxm_merge_max_chunks_kernel`. Register only the test target in `tests/CMakeLists.txt`; no host wrapper yet.

**Tests:** add `tests/test_opencl_mxm_merge_max_chunks.cpp` using the generated source directly through `CLProgramBuilder`, following `tests/test_opencl_mxm_merge_simple.cpp`. Cover one chunk, two chunks and more-than-two chunks with duplicate columns, both original and swapped chunk sort-key order, all front/back marker combinations, direct chunks with a non-trivial left multiplier, a zero-count row, a row boundary at the thread-tile boundary, padding slots, and a custom add op. Compare output columns, values, `output_row_count`, consumed flags, run flags and `shared_rows_handled` against a CPU reference. Finish with `SPLA_GTEST_MAIN_WITH_FINALIZE`.

**Docs:** S1 updates this detailed plan and records implementation findings in the design notes. The generated source and private kernel are the device-side source of truth; no public API docs are required. Mirror the detailed plan to the task issue.

**Spec:**
- Kernel arguments in order: `block_offsets`, `shared_rows`, `output_row_list_heads`, `output_row_count`, `chunks`, `chunk_alloc`, `chunk_size`, `chunks_pointers`, `chunk_pointer_alloc`, `chunk_pointer_capacity`, `run_flag`, `restart_completion`, `shared_rows_handled`, `direct_indices_base`, `direct_values_base`, `restart_chunk_indices`, `restart_chunk_indices_kind`, `restart_chunk_values`, `restart_chunk_values_kind`, `restart_multiplier`, `restart_chunk_element_count`, `restart_num_chunks`, `restart_offset`, `chunk_pointer_pos`.
- Use one shared row per workgroup: `row = shared_rows[get_group_id(0)]`; `shared_rows_handled[get_group_id(0) + restart_offset] == 1` means the row is already complete.
- Use 64-bit byte offsets for all chunk and direct-array pointers. Decode a head as `head & ~3ul`; bit 1 selects the front end and bit 0 is the list marker, matching `spla_chunk_add_potentially_shared_row`.
- On the first iteration, walk the head chain, load at most `MMC_MAX_CHUNKS` chunk ends, mark each consumed front/back end, and store sort key, index byte offset, value byte offset, value kind, multiplier and element count per chunk. Ordinary chunks use the chunk pool as the byte-offset base and output values; direct chunks use `direct_indices_base`/`direct_values_base` and right values multiplied by the stored left multiplier. If `RESTART_OFF`, publish `restart_num_chunks[block]`.
- On restart, load `restart_num_chunks[block]`, `restart_chunk_element_count`, pointer/kind arrays and multiplier from the restart buffers without re-walking or re-marking the head chain. Use the exact symbolic state values from `GALATIC/include/device/MultiplyKernels.h`: `RESTART_OFF=0`, `RESTART_WRONG_CASE=1`, `RESTART_FIRST_ITERATION=2`, `RESTART_ITERATION_FINISH=3`, `RESTART_ITERATION_UNKNOWN=4`.
- Sort chunk sort keys with the reusable radix sort (key uint, payload = original chunk slot). Store the sorted payload in `indexing[0..num_chunks)` like GALATIC; all loads from chunk metadata go through `indexing`.
- Sample `MMC_PATH_OPTIONS` elements per chunk, pack `(chunk << 16) | sample` into the sort payload, sort samples by id with the reusable radix sort, build per-chunk path fields of width `MMC_PATH_BITS`, and compute the inclusive block path scan with a custom max-per-field op via `block_scan.cl`. Pad unused samples with `~0` and the out-of-range payload. Implement the sample ownership, equal-id count propagation and first-crossing selection exactly as GALATIC, including the `usePath == 0` half-step fallback with local-memory min/ballot emulation.
- Work distribution uses `WD_THREADS = MMC_THREADS`, `WD_ELEMENTS_PER_THREAD_IN = 1`, `WD_MAX_ELEMENTS_PER_THREAD_OUT = MMC_ELEMENTS_PER_THREAD`, `WD_BLOCKIN = 1`, `WD_BLOCKOUT = 0`, `WD_SCAN_SUM_SIZE = MMC_THREADS`, `WD_SCAN_MAX_SIZE = MMC_THREADS * MMC_ELEMENTS_PER_THREAD`.
- Combine with `spla_sac_sort_and_combine_entries` using 32-bit column keys, `SAC_COL_BITS = 0`, `SAC_SAME_ROW` true for all entries, `SAC_ADD_VALUES = MMC_ADD`, and output values produced by `MMC_MUL(left, right)` for direct chunks or copied for ordinary chunks. Do not filter additive-identity results; GALATIC's `MergeMaxChunks` writes every `isResult()` entry.
- Allocate one output chunk per completed pass with `spla_chunk_alloc(..., next_pointers = 0)`. On success, place a chunk with first row count `CHUNK_STARTING_OFFSET_FLAG | smem.sumOut`, last count 0 and sort key 0, write its pointer into `chunks_pointers`, increment `output_row_count[row]`, write combined values/columns, and set `shared_rows_handled[block + restart_offset] = 1` only when `completed`.
- Pool failure sets run flag `0x1`, pointer-array overflow sets `0x2` and writes `chunk_pointer_pos` only when the first failing position equals capacity, matching GALATIC. On failure or non-final restart, persist restart state so a later host orchestration can resume the row.

### S2: generic private host wrapper `[done #278]`

**Code:** add `src/opencl/cl_mxm_merge_max_chunks.hpp` and register it in the OpenCL source list in `CMakeLists.txt`. Define `MergeMaxChunksConfig`, `MergeMaxChunksLimits`, `current_merge_max_chunks_limits()`, `MergeMaxChunksBuffers`, `merge_max_chunks_local_memory_bytes()`, config/validation helpers, `setup_merge_max_chunks_builder()` and `merge_max_chunks()`. Inject `MMC_LEFT_TYPE`, `MMC_RIGHT_TYPE`, `MMC_VALUE_TYPE`, `MMC_ADD` and `MMC_MUL` through `CLProgramBuilder`, and inject all numeric macro parameters through `add_define`. Derive `MMC_ELEMENTS_PER_THREAD`, `MMC_PATH_BITS`, `MMC_PATH_ENCODING_BITS`, `MMC_LENGTH_SAMPLES_PER_THREAD`, `WD_SCAN_SUM_SIZE` and `WD_SCAN_MAX_SIZE` from the config.

**Tests:** extend `tests/test_opencl_mxm_merge_max_chunks.cpp` to call the wrapper instead of building the program manually. Keep the S1 semantic cases. Add validation cases for null types/ops, multiply/add type mismatches, non-power-of-two threads, invalid `max_chunks`/`path_options`/`input_elements_per_thread`, payload overflow, path-encoding overflow, undersized buffers, and local-memory limits using synthetic limits where no accelerator is needed. Add `INT`/`INT`/`INT`, `INT`/`INT`/`FLOAT`, `FLOAT`/`FLOAT`/`FLOAT` and a custom non-commutative add case to prove full left/right/output genericity.

**Docs:** S2 records the generic wrapper contract and implementation findings in the design notes, updates this detailed plan and mirrors it to the task issue. No public API docs; the wrapper is private and its config struct is the source of truth.

**Spec:**
- `MergeMaxChunksConfig` carries `threads`, `input_elements_per_thread`, `max_chunks`, `path_options`, `left_type`, `right_type`, `value_type`, `multiply_op`, `add_op` and `additive_identity`; `elements_per_thread` is derived as `2 * input_elements_per_thread`.
- Validate `add_op` result/arguments as output type/output type, `multiply_op` result as output type with argument 0 as left type and argument 1 as right type, all type sizes in `1..sizeof(uint64_t)`, non-empty additive identity, power-of-two threads of at least 2, `threads <= max_wgs`, `input_elements_per_thread` in `1..4`, `max_chunks` in `1..0xffff`, `path_options` in `1..0xffff`, `max_chunks * path_bits <= 64`, and local memory within `max_local_mem`.
- Use portable 32-bit chunk indices and 64-bit byte offsets; no `cl_khr_int64_base_atomics` gate. `MMC_INDEX_TYPE` remains `uint`.
- `MergeMaxChunksBuffers` explicitly carries counts for every buffer: `block_count`, `row_slots`, `chunk_size`, `chunk_pointer_capacity`, `restart_offset`, `direct_indices_count`, `direct_values_count`, plus counts for each restart array (`block_count * max_chunks`, `restart_num_chunks` uses `block_count`, and completion/handled arrays use `block_count + restart_offset`). Return `Status::InvalidArgument` for null/undersized buffers and `Status::NoAcceleration` when no OpenCL accelerator exists.
- Give custom test ops unique names because `CLProgramBuilder` caches operations by name.
- The wrapper launches `block_count * threads` work items with local size `threads`.

### S3: failure, restart and completion coverage `[done #278]`

**Code:** adjust only the kernel or wrapper if the added tests expose missing GALATIC-equivalent behavior. Keep all fixes inside the modules introduced by S1-S2.

**Tests:** extend `tests/test_opencl_mxm_merge_max_chunks.cpp` with forced chunk-pool failure, forced chunk-pointer failure, combined failure bits, restart-array round trips for all five restart states, `RESTART_ITERATION_FINISH` final-write resume, `restart_offset` progress skipping, exact `chunk_pointer_pos` behavior, a non-commutative custom add to verify combine order, and a direct-chunk semiring that proves `MMC_MUL` is applied. Assert that no additive-identity filtering happens in this path. All tests must pass with 0 failures and 0 skipped.

**Docs:** S3 records implementation findings, marks T12 `[done #278]` in `tasks/global_plan.md`, mirrors the global plan to hub #251, mirrors the detailed plan to issue #278, and commits `Closes #278` as a standalone line in the final subtask commit. No public API docs are required.

**Spec:**
- Pool failure must leave `shared_rows_handled` unchanged and set only run flag `0x1`; pointer failure must set `0x2`.
- `chunk_pointer_pos` is written only when the first failing pointer position equals capacity, matching GALATIC's boundary condition.
- A nonzero `restart_offset` must skip already handled rows and index completion/handled/restart arrays with `block + restart_offset`, while `restart_num_chunks` and restart chunk arrays remain indexed by `block`.
- Restart arrays store byte offsets plus separate kind flags: index kind 0 = chunk pool, 1 = direct indices base; value kind 0 = direct right values, 1 = chunk output values; multiplier is always a left-type value.
- Failing or non-final iterations must persist chunk count, element counts, pointers/kinds and multipliers so the next launch resumes without re-consuming input chunk ends.
- Additive-identity results are not filtered: zero-valued result entries are written to output chunks and counted in `output_row_count`.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the task description: "You are porting step by step the multiplication algorithm from GALATIC and integrating it into the spla library, following spla architecture. Its semantics are given to you. The \"HOW\" of implementing it is in the GALATIC sources (links to the specific ones are in Algorithm Sematics.md). Read spla/AGENTS.md, then Algorithm Semantics.md. Right now you need to do implement the mergeSharedRowsMaxChunks for spla. Simplifying the implementation without a reason is not allowed. If you have doubts, uncertainty, or ambiguity, ask immediately. If you see are cub primitives,which don't have a direct OpenCL or spla direct analog,  you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- From the scope decision: "Kernel + wrapper + tests (Recommended)".
- From the genericity decision: "Full left/right/output (Recommended)".

### GALATIC source contract

`GALATIC/include/device/acSpGEMM_MergeMaxChunks.cuh:101-111` defines the kernel signature; `:139-194` defines the shared-memory union; `:214-297` loads or restores chunk metadata; `:384-571` samples, sorts, scans and selects the merge path; `:576-627` determines consumed ends; `:629-711` distributes work and combines entries; `:713-861` allocates output chunks, writes results, persists restart state and publishes completion. The host launcher is `:865-880`, and the call site is `GALATIC/source/device/Multiply.cuh:510-536`. Restart constants are in `GALATIC/include/device/MultiplyKernels.h:49-53`. Defaults come from `GALATIC/include/default_scheduling_traits.h`: `THREADS=256`, `INPUT_ELEMENTS_PER_THREAD=4`, `ELEMENTS_PER_THREAD=8`, `MERGE_MAX_CHUNKS=16`, `MERGE_MAX_PATH_OPTIONS=8`.

### CUB primitive observation

`GALATIC/include/device/acSpGEMM_MergeMaxChunks.cuh:135-137` instantiates `cub::BlockRadixSort<INDEX_TYPE, THREADS, LengthSamplesPerThread, ushort2>`, `cub::BlockScan<PathEncoding, THREADS>` with `PathMergerOp`, and `cub::BlockRadixSort<ChunkSortType, THREADS, 1, uint32_t>`. CUB's radix sort is LSD with 4-bit digits and stable digit ranking (`cub/cub/block/block_radix_sort.cuh:211-223,383-423`), and its multi-item scan reduces thread-local items, performs an exclusive block scan, then an inclusive thread-local scan (`cub/cub/block/block_scan.cuh:1911-2004`). The port reuses these algorithms through `block_radix_sort.cl` and `block_scan.cl`; it does not replace them with naive loops. `__ballot_sync`, `__shfl_sync`, `__ffs` and shared `atomicMin` are observed but replaced by portable local-memory reduction/ballot equivalents for OpenCL.

### Type and pointer representation

GALATIC stores native pointers in restart arrays and uses `Either<RIGHT*, OUT*>` for tagged value pointers plus `LEFT_T multiplier`. OpenCL cannot portably persist those native pointers, so this task represents all input/output addresses as 64-bit byte offsets with separate kind flags. Direct chunks keep right values and left multiplier outside the output chunk; ordinary chunks use output values and ignore the multiplier. This preserves the semiring distinction required by the user's "Full left/right/output (Recommended)" guidance.

### Generic wrapper contract

`src/opencl/cl_mxm_merge_max_chunks.hpp` is the private host-side source of truth: `MergeMaxChunksConfig` carries all launch parameters, `MergeMaxChunksBuffers` carries every buffer plus its explicit element count, and `merge_max_chunks_local_memory_bytes()` sizes the fused kernel's local common state plus scratch union from the same config. `MMC_ELEMENTS_PER_THREAD`, `MMC_PATH_BITS`, `MMC_PATH_ENCODING_BITS`, `MMC_LENGTH_SAMPLES_PER_THREAD`, `MMC_PATH_SCAN_SIZE`, `MMC_ADDITIVE_IDENTITY`, `MMC_LEFT_TYPE`, `MMC_RIGHT_TYPE`, `MMC_VALUE_TYPE`, `MMC_ADD` and `MMC_MUL` are injected through `CLProgramBuilder`; no public API is exposed.

Wrapper validation checks all op argument/result types, type sizes, config bounds, payload/path width bounds and synthetic device limits before launch. `max_chunks * path_bits == 64` is rejected because the kernel encodes path fields with 32- or 64-bit shifts; `path_bits = max(bit_width(max_chunks - 1), bit_width(path_options))` keeps every field value representable. `CLProgramBuilder` caches by name, defines and op names, so custom test ops use distinct names even when their source changes.

### S2 implementation findings

Wrapper-level tests exercise `INT`/`INT`/`INT`, `INT`/`INT`/`FLOAT`, `FLOAT`/`FLOAT`/`FLOAT`, `UINT`/`UINT`/`UINT`, a non-commutative add, and direct-chunk multiplication. A non-commutative CPU reference must reverse elements inside each selected chunk because `wd_assign_striped` assigns within-element ids from the back of each chunk; this matches GALATIC's striped distribution and is observable only for non-associative ops. The C++ type to `SortAndCombineValueType` mapping lives in `cl_sort_and_combine.hpp`; both private merge wrappers reuse it instead of duplicating the switch.

### S3 implementation findings

Completion/handled arrays are indexed by `block + restart_offset`; restart metadata remains indexed by `block`. Test fixtures therefore key their initial completion/handled values by status-slot index, not by block index, when `restart_offset != 0`.

For small rows the head walk marks the case complete before output allocation; a subsequent pool or pointer failure persists `MMC_RESTART_WRONG_CASE`. Forced combined failure uses three equal rows, pool room for two output chunks and pointer capacity one: one block completes, a second fails pointers, and a third fails the pool, so `run_flag` accumulates `0x1 | 0x2` without relying on launch-order assumptions beyond atomic allocation order. `chunk_pointer_pos` is written only when the failing pointer position equals capacity; when it is already past capacity the caller value is preserved.

Restart states below `MMC_RESTART_FIRST_ITERATION` re-walk the input head chain; states at or above it load byte offsets, kind flags, element counts and multipliers from the restart arrays. `MMC_RESTART_ITERATION_FINISH` forces the final-write path. For the small direct-chunk restart fixture all five states complete in one pass and preserve their initial restart code. Zero-valued results are still emitted.

Whole-repo review found GALATIC mismatches that are now fixed in the S1 kernel. The default `MMC_PATH_SCAN_SIZE` is rounded up with `MMC_POW2_SMEAR_*`/`MMC_POW2_CEIL` because `SPLA_DEFINE_BLOCK_SCAN` requires a power-of-two scan array while CUB's `BlockScan` accepts arbitrary counts; the derived-size probe expects `32` for 8 threads and 3 samples per thread. Only lane 0 writes `common.num_chunks`; a second writer could reset the shared count after sorting. The shared `spla_mmc_load_samples()` helper samples through `common.indexing[wip]` for both the initial and restart loops, so sorted slots read their own source chunk metadata; the probe test uses reversed indexing and checks exact sample ids. All workers contributing a remaining chunk count call `spla_mmc_local_atomic_add()` once, matching GALATIC's per-chunk lane-0 accumulation; limiting the update to the single work item with `lid == 0` prematurely marked completion after one chunk. The sort-key radix pass is skipped on restart states at or above `MMC_RESTART_FIRST_ITERATION` because `restart` metadata already carries the chunk order; sorting there read uninitialized `sort_keys`. A test also covers a preset run flag to confirm the kernel returns before touching output or handled state.

### Scope boundaries

Host-side pool growth, pointer-array growth, and the documented three-restart limit versus GALATIC's 128-restart implementation limit are not part of this task. The kernel writes the same failure bits and restart arrays that a later host orchestration task will consume. The SIMPLE and GENERALIZED merge paths remain owned by their own tasks.
