# Detailed plan: OpenCL mxm: port Chunk.cuh (task #268)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/268-chunk`, created from `mxm-opencl` (see `git-workflow`).

This increment ports `GALATIC/include/device/Chunk.cuh` into spla's OpenCL mxm module. It is tracked as task #268 and attached to hub #251 as a sub-issue. The task delivers a reusable device-only chunk module, a host configuration/layout wrapper and dedicated tests; it does not wire the chunk module into the SpGEMM or merge kernels yet.

### S1: Chunk and DirectChunk device layout [done]

**Code:** add `src/opencl/kernels/chunk.cl` as a device-only module (no `__kernel`) and generate `src/opencl/generated/auto_chunk.hpp` via `python3 ./generate.py` (never edited by hand). Port every member of GALATIC's `Chunk` and `DirectChunk`: the byte layout, placement/casting, values/indices accessors, previous/next chunk pointer links, consumed/starting-offset/direct flags, counts with cleared flags, multiplier, `size()` helpers and the direct-chunk reference semantics. Device pointers become 64-bit byte offsets into the chunk pool, as chosen by the user; direct-chunk `indices`/`values` are stored as 64-bit byte offsets into the B buffers and resolved against those buffers passed to the helper. Reuse `common_def.cl` patterns for compile-time type aliases and the existing generated-kernel workflow; no CUB primitive appears in `Chunk.cuh`, so none is reimplemented.

**Tests:** add `tests/test_opencl_mxm_chunk.cpp` registered as `test_opencl_mxm_chunk` inside `if (SPLA_BUILD_OPENCL)` in `tests/CMakeLists.txt`, with the same private include dirs as the other mxm tests. Follow the ARowStorage device-helper test pattern: a test-local kernel calls the new helpers and writes observable results to global buffers; compare against a CPU model of the GALATIC byte layout. Cover 32- and 64-bit index types, chunk `place`/`cast`, field offsets, values-before-indices packing, flag bits (`isDirect`, consumed bits, starting offset, cleared counts), multiplier 1 for ordinary chunks, direct-chunk placement/reference resolution/multiplier, both `nextPointers` modes in `size()`, and front/back next-pointer offsets. Also assert the generated source has no `__kernel`.

**Docs:** this file is the record of the internal contract and the user guidance; no public API is introduced, so no Doxygen/README/Python doc update is required. The `.cl` source and its generated header are the single source of truth for device code.

**Spec:**
- Preserve GALATIC's byte layout exactly: chunk header bytes are 32; `chunk_member_offset` is alignment of five 32-bit fields (four counts/keys plus `ChunkSortType`) to 8, i.e. 24; values start at header offset 24 and indices after `count * sizeof(CHUNK_VALUE_TYPE)`; a 16-byte prefix before each chunk holds front/back links at -16/-8 when `nextPointers` is enabled.
- Field offsets depend on the index width: with 32-bit indices the fields are `firstrow@0`, `num_entries@4`, `last_row_count@8`, `first_row_count@12`, `sort_key@16`; with 64-bit indices they are `firstrow@0`, `num_entries@8`, `last_row_count@12`, `first_row_count@16`, `sort_key@20`. Use explicit byte-offset accessors rather than relying on OpenCL struct padding.
- `chunk_size(count, nextPointers) = align16((nextPointers ? 16 : 0) + count * (value_bytes + index_bytes) + 32)`. `direct_chunk_size(nextPointers) = align16((nextPointers ? 16 : 0) + 64)`.
- DirectChunk writes base fields `first_row_count = num` and `last_row_count = 0xFFFFFFFF`; stores `indices` at header offset 32, `values` at 40 and `multiplier` at 48. `isDirect()` is exactly `last_row_count == 0xFFFFFFFF`. DirectChunk accessors resolve through caller-supplied B buffers plus stored offsets; they never materialize the row.
- Consumed and starting-offset bits match GALATIC: `0x80000000` marks consumed first/last counts, `0x40000000` marks a starting offset in `first_row_count`, `startingoffset()` returns the low 30 bits when that flag is set, `firstCountCleared()` masks `0xC0000000`, and `lastCountCleared()` masks `0x80000000`.
- Next-pointer helpers write/read `ulong` pool offsets at header-relative -16 (front) and -8 (back); zero means no next chunk.

### S2: Pool allocation, failure status and host wrapper [done]

**Code:** extend `chunk.cl` with `spla_chunk_alloc`, `spla_chunk_complete_alloc` and `spla_direct_chunk_alloc`, translating GALATIC's `allocChunk`, `completeChunkAlloc` and `allocDirectChunk` signatures to OpenCL device functions with pointer outputs. Add `src/opencl/cl_mxm_chunk.hpp` in `spla::cl_mxm` with `ChunkConfig`, `ChunkLayout`, `make_chunk_layout()`, `chunk_size_bytes()`, `direct_chunk_size_bytes()`, `setup_chunk_builder()` and `validate_chunk_config()`. Register the host header in `SRC_OPENCL` in `CMakeLists.txt`. The host wrapper configures `CHUNK_VALUE_TYPE` and `CHUNK_INDEX_BITS` through `CLProgramBuilder`; the direct-chunk multiplier uses the same `CHUNK_VALUE_TYPE`, matching spla's homogeneous mxm semiring; future kernels can include `source_chunk` and call the device helpers directly.

**Tests:** extend `tests/test_opencl_mxm_chunk.cpp` with device-kernel cases for allocation and pointer publication: atomic allocation returns offsets starting at 16, advances by the aligned `size()`, decrements `worstcaseRem` even on failed allocation, reports pool overflow through status bit 1, publishes successful chunk offsets into the 64-bit pointer array, reports pointer-array overflow through status bit 2 and writes `chunk_pointer_pos = capacity` only when the first failing position equals capacity. Cover direct-chunk allocation success/failure. Add host cases for layout/size parity with S1, type/index validation, and builder define setup.

**Docs:** this file is the record of the internal contract; no public API is introduced, so no Doxygen/README/Python doc update is required.

**Spec:**
- `spla_chunk_alloc(count, alloc, pool_bytes, offset, worstcaseRem, nextPointers)` computes `s`, subtracts `s` from `worstcaseRem`, sets `*offset = atomic_add(alloc, s) + (nextPointers ? 16 : 0)` and returns `*offset + s <= pool_bytes`. Keep GALATIC's conservative bound: the prefix is included in `s` and added to `offset`, so the check intentionally counts the prefix twice.
- `spla_chunk_complete_alloc` calls `spla_chunk_alloc`; on pool failure it sets status bit `0x1` and returns `CHUNK_INVALID_OFFSET`. Otherwise it atomically reserves a pointer slot; if the slot is out of range it sets status bit `0x2`, writes `chunk_pointer_pos = capacity` only when `position == capacity`, and returns `CHUNK_INVALID_OFFSET`. On success it stores the chunk offset as a `ulong` and returns the offset.
- `spla_direct_chunk_alloc` has the same atomic allocation rule as `spla_chunk_alloc` but uses `direct_chunk_size()` and has no `worstcaseRem` parameter.
- OpenCL C has no device-side function callbacks, so GALATIC's two lambdas are replaced by a `uint` status bitmask written with `atomic_or`. This is the only intentional semantic translation; callers retain the same two recovery decisions.
- The pointer array remains 8 bytes per entry (`ulong` offset), matching the existing `ChunkPoolEstimate::chunk_pointer_bytes = count * sizeof(void*)` and avoiding a change to T1's pool sizing.
- Validate that the value type resolves, index bits are 32 or 64, and count arithmetic cannot overflow `uint`; no accelerator is required for pure host layout checks.

## Design Notes (discovered during planning)

### User guidance recorded verbatim on task #268

- "Full Chunk.cuh port (Recommended)"
- "64-bit byte offsets (Recommended)"
- "Status bitmask (Recommended)"
- "Device helper + host wrapper (Recommended)"

### Chunk pointer representation

Device pointers in GALATIC are replaced by 64-bit byte offsets into the chunk pool, both in the per-chunk front/back links and in `chunks_pointers`. This keeps the existing 8-byte-per-pointer allocation from T1 and avoids non-portable OpenCL pointer-to-integer casts. DirectChunk likewise stores 64-bit byte offsets into the B value/index buffers and resolves them against the typed buffers passed to the helpers. Pool sizes and the atomic allocation counter remain `uint` as in GALATIC and T1; the 64-bit representation applies to stored pointer values.

### Failure interface

`completeChunkAlloc` receives two C++ callbacks for out-of-memory and pointer-array overflow. OpenCL C 1.2 cannot pass device callbacks, so the port writes a status bitmask using `atomic_or`: bit 0 for pool overflow, bit 1 for pointer-array overflow. Callers keep GALATIC's restart semantics and decide how to recover.

### Direct multiplier type

GALATIC's `DirectChunk<LEFT_T, ...>` has a separate left-input scalar type because its semiring templates distinguish `leftInput_t`. spla has no such semiring type: `exec_mxm` receives multiply/add/init, and both CPU and OpenCL mxm dispatch cast `R/A/B`, both binary ops and init to one `T` (`src/cpu/cpu_mxm.hpp`, `src/opencl/cl_mxmT_masked.hpp`), while OpenCL exports one `TYPE` macro. Therefore the port maps GALATIC's `LEFT_T` to spla's single value type. The initial `ChunkConfig::left_type`, `CHUNK_LEFT_TYPE` and `CHUNK_LEFT_BITS` are removed because the emitted `CHUNK_LEFT_TYPE` was never referenced by the device helpers and `ChunkLeft` was derived from `CHUNK_LEFT_BITS`, which could truncate a `float` multiplier.

### Index alignment

GALATIC computes `chunk_member_offset = 24` and packs indices immediately after values, so a 64-bit index array can start at an 8-byte-misaligned address when the value type is 4 bytes and the entry count is odd. The port preserves that byte layout and declares the device `ChunkIndex` alias byte-aligned so helper accessors remain valid for all counts.
