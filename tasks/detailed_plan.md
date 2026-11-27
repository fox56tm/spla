# Detailed plan: port OpenCL mxm MergeSimple (task #275)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/275-merge-simple`, created from `mxm-opencl`.

Task #275 ports GALATIC's `mergeSharedRowsSimple` SIMPLE merge path to spla as a fused OpenCL kernel plus a private generic host wrapper and unit tests. The port reuses the existing OpenCL chunk, work-distribution and sort/combine device modules. No public C/C++ or Python API is changed. Pool growth/restart orchestration and the MAX_CHUNKS/ITERATIVE merge paths remain outside this task; the kernel preserves GALATIC's failure-bit and restart-progress contract so those paths can be wired later.

### S1: fused MergeSimple OpenCL kernel and direct kernel tests

**Code:** add `src/opencl/kernels/mxm_merge_simple.cl` and regenerate `src/opencl/generated/auto_mxm_merge_simple.hpp` with `generate.py`. Include `chunk.cl`, `work_distribution.cl` and `sort_and_combine_device.cl`; do not duplicate their device logic. Implement `spla_mxm_merge_simple_kernel` with GALATIC-equivalent block setup, two chunk-end loading, `WorkDistribution`-style striped assignment, packed sort keys, `spla_sac_sort_and_combine_entries`, row-count extraction, chunk allocation, output writes, failure flags and restart-progress update. Register only the test target in `tests/CMakeLists.txt`; no host wrapper yet.

**Tests:** add `tests/test_opencl_mxm_merge_simple.cpp` using the generated source directly through `CLProgramBuilder`, following `tests/test_opencl_sort_and_combine.cpp`. Cover a two-chunk row with duplicate columns, both original and swapped chunk sort-key order, all front/back marker combinations, a zero-count row, a row boundary at the thread-tile boundary, padding slots, 32-bit and 64-bit keys, and a custom add op. Compare values, columns, row counts, consumed flags, run flags and `shared_rows_handled` against a CPU reference. Finish with `SPLA_GTEST_MAIN_WITH_FINALIZE`.

**Docs:** S1 is implemented in commit `39018802`. The detailed plan, design notes and issue #275 were kept current. No public API docs are required; generated source and private kernel are the device-side source of truth.

**Spec:**
- Kernel arguments in order: `block_offsets`, `shared_rows`, `output_row_list_heads`, `output_row_count`, `chunks`, `chunk_alloc`, `chunk_size`, `chunks_pointers`, `chunk_pointer_alloc`, `chunk_pointer_capacity`, `run_flag`, `shared_rows_handled`, `restart_offset`, `chunk_pointer_pos`, `sort_bits`.
- Use 64-bit byte offsets for all chunk pointers. Decode a head as `head & ~3ul`; bit 1 selects the front end and bit 0 is the list marker, matching `spla_chunk_add_potentially_shared_row`.
- For each shared row, read the head chunk and its front/back successor, optionally swap access order when `spla_chunk_sort_key(second) < spla_chunk_sort_key(first)`, mark the consumed end, and store chunk offset, value base offset and value-to-index byte offset per flattened input slot.
- Configure work distribution with `WD_THREADS = MS_THREADS`, `WD_ELEMENTS_PER_THREAD_IN = 2`, `WD_MAX_ELEMENTS_PER_THREAD_OUT = MS_ELEMENTS_PER_THREAD`, `WD_BLOCKIN = 1`, `WD_BLOCKOUT = 0`, and scan sizes rounded to the next power of two. Use `wd_initialize` and `wd_assign_striped`.
- Build packed keys exactly as GALATIC: `(row_id << MS_COL_BITS) | (column - min_column_id[row_id])`; padding uses key `~0` and `MS_ADDITIVE_IDENTITY`. Set `MS_SAME_ELEMENT(a,b)` to equality and `MS_SAME_ROW(a,b)` to high-bit equality.
- Preserve the `SacEntry` state layout and the write loop from GALATIC: result bit 0, row-end bit 16, count bits 17+, and memory offset `((state >> 1) & 0x7fff) - 1`.
- Allocate one output chunk per shared row with `spla_chunk_alloc(..., next_pointers = 0)`. Pool failure sets run flag `0x1`; pointer-array overflow sets `0x2` and writes `chunk_pointer_pos` only when the first failing position is not beyond capacity. Increment `shared_rows_handled` only after successful completion.
- Do not explicitly filter additive-identity results in this kernel; GALATIC's `MergeSimple` writes every `isResult()` entry. Document this decision in the design notes.

### S2: generic private host wrapper [done ffc8a0b0]

**Code:** add `src/opencl/cl_mxm_merge_simple.hpp` and register it in the OpenCL source list in `CMakeLists.txt`. Define `MergeSimpleConfig`, `MergeSimpleLimits`, `current_merge_simple_limits()`, `MergeSimpleBuffers`, `merge_simple_local_memory_bytes()`, config/validation helpers, `setup_merge_simple_builder()` and `merge_simple()`. Inject `MS_VALUE_TYPE` via `add_type`, the semiring add via `add_op("MS_ADD", ...)`, and all numeric macro parameters via `add_define`. Derive `MS_COL_BITS`, `MS_SORT_BITS`, `WD_SCAN_SUM_SIZE` and `WD_SCAN_MAX_SIZE` from `threads`, `key_bits` and `elements_per_thread`.

**Tests:** extend `tests/test_opencl_mxm_merge_simple.cpp` to call the wrapper instead of building the program manually. Keep the S1 semantic cases. Add validation cases for null type/op, result type mismatch, non-power-of-two threads, invalid key width, undersized buffers, and local-memory limits using synthetic limits where no accelerator is needed. Add a `PLUS_INT`, a custom `INT` min and a `PLUS_FLOAT` semiring case to prove genericity.

**Docs:** S2 is implemented in commit `ffc8a0b0`. The generic wrapper contract and implementation findings are recorded in the design notes, and the detailed plan is mirrored to issue #275. No public API docs; the wrapper is private and its config struct is the source of truth.

**Spec:**
- `MergeSimpleConfig` carries `threads`, `input_elements_per_thread`, `key_bits`, `value_type`, `add_op` and `additive_identity`; `elements_per_thread` is derived as `2 * input_elements_per_thread`.
- `MS_COL_BITS` is `32 - bit_width(threads - 1)` for 32-bit keys and `32` for 64-bit keys; `MS_SORT_BITS` is `32` for 32-bit keys and `32 + bit_width(threads - 1) + 1` for 64-bit keys, matching GALATIC.
- Require power-of-two threads of at least 2, `threads <= max_wgs`, `elements_per_thread <= 8`, `tile <= 0x7fff`, `col_bits < key_bits`, `sort_bits <= key_bits`, `add_op->get_type_res()->get_cpp() == value_type->get_cpp()`, non-empty additive identity, and local memory within `max_local_mem`.
- Use portable 32-bit chunk indices and avoid the `cl_khr_int64_base_atomics` gate.
- Validate buffer presence and byte sizes before building the program; return `Status::InvalidArgument` for bad buffers and `Status::NoAcceleration` when no OpenCL accelerator exists.
- Give custom test ops unique names because `CLProgramBuilder` caches operations by name.

### S3: failure, restart and completion coverage

**Code:** adjust only the kernel or wrapper if the added tests expose missing GALATIC-equivalent behavior. Keep all fixes inside the modules introduced by S1-S2.

**Tests:** extend `tests/test_opencl_mxm_merge_simple.cpp` with forced chunk-pool failure, forced chunk-pointer failure, combined failure bits, `restart_offset` progress skipping, exact `chunk_pointer_pos` behavior, column keys near the short/long boundary, and a non-commutative custom add to verify scan order. Add a CPU reference comparison for every output chunk and assert that no additive-identity filtering happens in this path.

**Docs:** mark S3 done with its commit hash, add implementation findings to `## Design Notes (discovered during implementation)`, mirror the detailed plan to issue #275, mark T11 `[done #275]` in `tasks/global_plan.md`, and mirror the global plan to hub #251. The last S3 commit carries `Closes #275` as a standalone line.

**Spec:**
- Pool failure must leave `shared_rows_handled` unchanged and set only run flag `0x1` in the isolated test; pointer failure must set `0x2`.
- `chunk_pointer_pos` is written only when the first failing position is less than or equal to capacity, matching GALATIC's boundary condition.
- A nonzero `restart_offset` must skip already handled rows by reading `shared_rows_handled[block + restart_offset]`.
- 64-bit key tests must exercise columns beyond the 32-bit short-key field and verify that row bits do not collide with column bits.
- All tests must pass with 0 failures and 0 skipped before the task is complete.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the task description: "You are porting step by step the multiplication algorithm from GALATIC and integrating it into the spla library, following spla architecture. Its semantics are given to you. The \"HOW\" of implementing it is in the GALATIC sources (links to the specific ones are in Algorithm Sematics.md). Read spla/AGENTS.md, then Algorithm Semantics.md. Right now you need to do implement the MergeSimple for spla. Simplifying the implementation without a reason is not allowed. If you have doubts, uncertainty, or ambiguity, ask immediately. If you see are cub primitives,which don't have a direct OpenCL or spla direct analog,  you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- From the scope decision: "Kernel + wrapper + tests (Recommended)".
- From the genericity decision: "Generic via Type + OpBinary (Recommended)".

### GALATIC source contract

`GALATIC/include/device/acSpGEMM_MergeSimple.cuh:50-58` defines `mergeSharedRowsSimple`; the algorithm spans `:60-362` and the host launcher is `:366-378`. Defaults come from `GALATIC/include/default_scheduling_traits.h:50-79`: `THREADS=256`, `INPUT_ELEMENTS_PER_THREAD=4`, `ELEMENTS_PER_THREAD=8`. For 256 threads, `SharedRowsShift=24`, `SharedRowsBits=8`, and `sort_bits=32` in short mode or `41` in long mode. The `CombResult` state layout is defined in `GALATIC/include/device/SortAndCombine.cuh:95-132` and reproduced by `src/opencl/generated/auto_sort_and_combine.hpp:134-150,221-293`.

### CUB primitive observation

GALATIC's `WorkDistribution.cuh:50,68-91,135` uses CUB `BlockScan` sum and max scans. CUB implements these as thread-local reduction, block-level exclusive scan and thread-local scan (`cub/cub/block/block_scan.cuh:1981-2005`), with `cub::Max` at `cub/cub/thread/thread_operators.cuh:142-153`. SPLA's `block_scan.cl` and `work_distribution.cl` already implement the same pattern, so the port reuses them.

GALATIC's `SortAndCombine.cuh:154` uses `CUBCombIndexValueSort::Sort` backed by `cub::BlockRadixSort` (`cub/cub/block/block_radix_sort.cuh:211-223,751-758`). CUB sorts LSD digit passes with stable digit ranking and shared-memory exchange (`:383-423`). SPLA's `sort_and_combine_device.cl:86-153` implements a 4-bit, 16-bin stable block radix sort with the same role; the port includes this device module instead of writing a naive sort.

### Additive identity decision

`Algorithm Semantics.md:10,39` requires the final result to contain no additive-identity entries. GALATIC's `MergeSimple` writes every `isResult()` entry without an identity check (`acSpGEMM_MergeSimple.cuh:321-356`). The user explicitly required GALATIC-equivalent semantics and "do the same", so this port preserves the kernel's behavior and records the discrepancy here. Identity elimination for the SIMPLE path must be addressed in the earlier SpGEMM emission stage or in a separate explicitly authorized follow-up task.

### Port scope

The kernel is fused per workgroup and keeps GALATIC's local-memory phase reuse, striped work assignment, packed key scheme, state-bit contract and failure/restart bits. Host-side pool growth, pointer-array growth, the 128-restart implementation limit versus the documented three-restart limit, MAX_CHUNKS and ITERATIVE paths are not part of this task. Unused GALATIC template arguments and parameters (`NNZ_PER_THREAD`, `RETAIN_ELEMENTS_PER_THREAD`, `MERGE_MAX_CHUNKS`, `MERGE_MAX_PATH_OPTIONS`, `VALUE_TYPE`, `T`, `U`, `Label`, `chunk_pre_alloc`, `restart_completion`) are omitted because they do not affect device behavior.

### Implementation findings from S1

- Chunk metadata must be remapped through `access[i]` together with the input counts: count slots, chunk offsets, value offsets and index offsets all use the same flattened slot order. Losing the remapped count write silently disables work distribution; remapping only a subset of the metadata produces shifted values.
- Source chunk metadata lives outside the phase union because `wd_*` work buffers overwrite the load-phase layout in the shared-memory union.
- Direct kernel tests must size `output_row_list_heads` by the maximum row id, not by the number of shared rows, otherwise sparse row ids read out of bounds.
- Output chunk pointer order is not deterministic; tests locate output chunks by the stored row id.
- Short 32-bit keys only have `32 - bit_width(threads - 1)` column bits, so unit-test row ids must fit that field. The long 64-bit test uses `MS_COL_BITS = 32` and `sort_bits = 35` for four threads.

### Implementation findings from S2

- The host wrapper is generic over `ref_ptr<Type>` and `ref_ptr<OpBinary>` only; enum-based value types are used solely to reuse the existing SAC local-memory estimator and are never exposed in the wrapper API.
- `MS_KEY_BITS` selects the 32/64-bit entry width, while derived `sort_bits` is the runtime radix pass count passed as kernel argument 14. Four threads therefore derive `(col_bits, sort_bits) = (30, 32)` for 32-bit keys and `(32, 35)` for 64-bit keys.
- `WD_SCAN_SUM_SIZE` and `WD_SCAN_MAX_SIZE` stay derived inside the kernel from `MS_THREADS` and `MS_ELEMENTS_PER_THREAD`. Defining them in the builder would collide with the kernel's own definitions, so the wrapper validates using the same `WorkDistributionConfig` helper formulas instead.
- Local-memory validation is `common arrays + max(work phase, SAC phase, output phase)` with padding slots included through the existing `local_memory_slots` helper. This mirrors the kernel's local union without duplicating the device formulas.
- Buffer validation relies on explicit counts in `MergeSimpleBuffers`: `block_offsets` needs `block_count + 1` bounds, and `shared_row_count`, `row_slots`, `chunk_size`, `chunk_pointer_capacity` and `block_count + restart_offset` must describe the bound buffers exactly. `MS_INDEX_TYPE` remains `uint`, so 32-bit chunk indices are retained and no 64-bit atomic extension is required.
- Semiring genericity is exercised with `PLUS_INT`, a custom `INT` min `OpBinary`, and `PLUS_FLOAT`; custom ops use unique names because `CLProgramBuilder` caches operations by name.

### Implementation findings from S3

- Combined failure bits are produced by preserving a pre-existing failure bit in `run_flag` and OR-ing the pool or pointer failure into it; the kernel never clears `run_flag`, matching GALATIC's restart flag contract.
- `chunk_pointer_pos` is written only when the allocation cursor is at or below capacity. Starting the cursor past capacity leaves the caller's sentinel value intact, verifying the GALATIC boundary condition.
- A nonzero `restart_offset` indexes a prefix of `shared_rows_handled`; the kernel starts at `block_offsets[block] + shared_rows_handled[block + restart_offset]` and increments that same slot on success.
- Short-key column boundaries were checked at `2^30 - 2` and `2^30 - 1`; long-key boundaries at `2^32 - 2` and `2^32 - 1` with a nonzero row id verify that row bits do not collide with the 32-bit reduced column field.
- A non-commutative `10 * a + b` add op verifies that equal-key entries are combined in stable scan order.
- Additive-identity results are not filtered: zero-valued result entries are written to output chunks and counted in `output_row_count`.
