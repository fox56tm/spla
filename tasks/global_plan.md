# Global plan: OpenCL mxm

Hub issue: #251
Integration branch: `mxm-opencl` (stacked mode)

## Tasks

| ID | Issue | Description | Status |
|----|-------|-------------|--------|
| T1 | #252 | OpenCL mxm: chunk pool and work distribution | [done #252] |
| T2 | #266 | OpenCL mxm: reusable ARowStorage kernel module | [done #266] |
| T3 | #267 | OpenCL mxm: port SortAndCombine.cuh | [done #267] |
| T4 | #268 | OpenCL mxm: port Chunk.cuh | [done #268] |
| T5 | #269 | OpenCL mxm: port computeRowOffsets | [done #269] |
| T6 | #270 | OpenCL mxm: port tempMemSize | [done #270] |
| T7 | #271 | OpenCL mxm: port assignCombineBlocks and MergeCaseOffsets | [done #271] |
| T8 | #272 | OpenCL mxm: port addPotentiallySharedRow | [done #272] |
| T9 | #273 | OpenCL mxm: port updateMinValue and updateMaxValue | [done #273] |
| T10 | #274 | OpenCL mxm: align updateMinValue and updateMaxValue with GALATIC semantics | [done #274] |
| T11 | #275 | OpenCL mxm: port MergeSimple | [done #275] |
| T12 | #278 | OpenCL mxm: port MergeMaxChunks | [done #278] |
| T13 | #280 | OpenCL mxm: port MergeGeneralized | [done #280] |
| T14 | #281 | OpenCL mxm: fix MergeGeneralized scan_max local-memory sizing | [done #281] |
| T15 | #283 | OpenCL mxm: port ChunksToCSR.cuh | [done #283] |
| T16 | #284 | OpenCL mxm: port acSpGEMM_SpGEMM.cuh computeSpgemmPart | [done #284] |
| T17 | #286 | OpenCL mxm: fix computeSpgemmPart OOM, case bits and restart descriptors | [done #286] |
| T18 | #287 | OpenCL mxm: fix computeSpgemmPart row bounds, key bits and restart masks | [done #287] |
| T19 | #288 | OpenCL mxm: fix SAC sizing and direct compute checks | [done #288] |
| T20 | #289 | OpenCL mxm: align direct OOM completion semantics with GALATIC | [done #289] |
| T21 | #290 | OpenCL mxm: port Multiply.cuh and wire the public mxm path | [done #290] |
| T22 | #291 | Fix OpenCL mxm sort-mode fallback, pinned staging and batched status readback | [done #291] |
| T23 | #292 | Align OpenCL mxm identity semantics with GALATIC | [done #292] |
| T24 | #293 | OpenCL mxm: align per-restart run flag with GALATIC | [done #293] |
| T25 | #294 | OpenCL mxm: overlap merge paths on three queues | [done #294] |
| T26 | #295 | OpenCL mxm: stop copying chunks on restart and store (segment, offset) pointers | [done #295] |
| T27 | #296 | Optimize Block Radix Sort via CUB ScanCounters | [done #296] |
| T28 | #297 | Prune redundant workgroup barriers, eliminate integer division in LM_ADDR, and streamline computeSpGemmPart | [done #297] |
| T29 | #298 | Overlap Local Memory via union SMem to Double GPU Occupancy | [done #298] |
| T30 | #299 | Fix range_out buffer off-by-one failure in assign_combine_blocks | [done #299] |
| T31 | #300 | Fix chunk_counter clearing & remove bogus last_shared_rows check | [done #300] |
| T32 | #301 | Eliminate redundant fills, skip merge loop when restart_rows == 0, and use direct read/write in ClMxmStaging | [done #301] |
| T33 | #302 | Fix intra-workgroup data races in spla_mxm_compute_spgemm_part_kernel | [done #302] |
| T34 | #303 | Optimize assign_combine_blocks single-workgroup fast path, dummy reuse, and program caching | [done #303] |
| T35 | #304 | Optimize chunks_to_csr thread count and multi-segment launch | [done #304] |
| T36 | #305 | Fix SORT_TYPE_MODE == 1 row bit-width clamp in compute_spgemm_part_sort_type_mode and csp_row_bits | [done #305] |
| T37 | #306 | Replace OpenCL block-level scans with CUB BlockScanWarpScans / BlockScanRaking | [done #306] |
| T38 | #307 | Optimize `spla_mxm_compute_spgemm_part_kernel` local memory, barriers, and atomics | [done #307] |
| T39 | #311 | Replace `spla_sac_combine_entries` raking scan with `WarpScanSmem` + `BlockScanWarpScans` under `SPLA_HAS_SUBGROUPS` | [done #311] |
| T40 | #312 | Detect OpenCL 3.0 `__opencl_c_subgroups` in `CLAccelerator` and guard `cl_khr_subgroups` pragma | [done #312] |
| T41 | #313 | Optimize `compute_spgemm_part` chunk flushes, atomics, radix sort, SLM, `restrict`, and subgroup shuffle scan | [done #313] |
| T42 | #314 | Fix intra-workgroup `counts`/`scan_sum` race in `spla_mxm_merge_simple_kernel` | [done #314] |
| T43 | #315 | OpenCL mxm: fix chunk pool estimation and multi-segment row-list pointers | [done #315] |
| T44 | #316 | OpenCL mxm: move output_count and sample_ids to private memory in MergeMaxChunks | [done #316] |
| T45 | #318 | Fix nested conditional barriers and SLM OOB write in spla_mxm_merge_max_chunks_kernel | [done #318] |
| T46 | #319 | OpenCL mxm: fix MergeGeneralized blocked indexing and cap initial chunk pool | [done #319] |
| T47 | #324 | OpenCL mxm: optimize merge_max_chunks and block_scan subgroups | [done #324] |
| T48 | #325 | OpenCL primitives: consolidate block_scan into prefix_sum and refactor mxm_assign_combine_blocks | [done #325] |
| T49 | #326 | OpenCL primitives: consolidate block_radix_sort into sort_radix and reuse in cl_sort_by_key | [done #326] |
| T50 | #327 | OpenCL primitives: extend reduce.cl with subgroup/barrier-safe warp reduction and share with mxm_helper_functions | [done #327] |
| T51 | #328 | OpenCL primitives: optimize SPLA_DEFINE_BLOCK_RADIX_SORT in sort_radix.cl | [done #328] |
| T52 | #329 | OpenCL primitives: optimize block_scan and spla_block_scan_sum_uint in prefix_sum.cl | [done #329] |
| T53 | #330 | OpenCL primitives: optimize DeviceScan coalesced loads/stores and items_per_thread | [done #330] |
| T54 | #336 | OpenCL mxm: shrink MergeGeneralized local memory footprint and fix mgg_common_local_bytes | [done #336] |
| T55 | #339 | OpenCL mxm: align csp_emit_chunk_range and retained ring-buffer with GALATIC | [done #339] |
| T56 | #340 | OpenCL mxm: reduce register pressure and spills in mxm_merge_simple.cl | [done #340] |
| T57 | #341 | OpenCL mxm: reduce register pressure and spills in mxm_merge_generalized.cl | [done #341] |
| T58 | #342 | OpenCL mxm: further reduce register pressure and spills in mxm_merge_simple.cl | [done #342] |
| T59 | #343 | OpenCL mxm: further reduce register pressure and spills in mxm_merge_generalized.cl | [done #343] |
| T60 | #344 | OpenCL mxm: reduce register pressure and spills in mxm_merge_max_chunks.cl | [done #344] |
| T61 | #345 | OpenCL mxm: keep SLM under 32 KiB for retain=2 on pair semirings | [done #345] |
| T62 | #346 | OpenCL mxm: remove expected_overlap, expected_overlap_inv, and nnz_buffer | [done #346] |
| T63 | #347 | OpenCL mxm: move compute_row_offsets out of the merge loop | [done #347] |

## Dependencies
- T2 follows T1; it adds a reusable A-row storage module to the same mxm work.
- T3 follows T2; it ports the block-local sort/combine utility used by the SpGEMM and merge paths.
- T4 follows T3; it ports the chunk memory layout and allocation helpers used by the SpGEMM and merge paths.
- T5 follows T4; it ports the CSR row-offset computation that consumes the accumulated row counts.
- T6 follows T5; it ports the temporary-memory sizing helper that reserves the aligned block-offset range area used by the merge paths.
- T7 follows T6; it ports the merge-case classification, simple-row block grouping, and block-end offset assignment from `assignCombineBlocks`, together with the `MergeCaseOffsets` result type.
- T8 follows T4; it ports the tagged row-head publication helper used by the SpGEMM chunk-emission and merge paths into the same chunk module.
- T9 follows T8; it ports the warp-level shared min/max update helpers used by the SpGEMM kernel into a reusable mxm helper module.
- T10 follows T9; it aligns the helper module with fixed 32-lane GALATIC warp semantics, signed `num`, and block-local accumulator address-space semantics before compute wiring.
- T11 follows T3, T4, T7 and T10; it ports the two-chunk SIMPLE merge path as a fused OpenCL kernel plus a private generic host wrapper and tests.
- T12 follows T3, T4, T7, T10 and T11; it ports the MAX_CHUNKS merge path as a fused OpenCL kernel plus a private generic host wrapper and tests, reusing the same chunk, work-distribution, radix-sort, block-scan and generated-kernel infrastructure.
- T13 follows T3, T4, T7, T10, T11 and T12; it ports the GENERALIZED merge path as a fused OpenCL kernel plus a private generic host wrapper and tests, reusing the same chunk, work-distribution, radix-sort, block-scan, sort/combine and generated-kernel infrastructure without reducing GALATIC's sampling, resampling or restart behavior.
- T14 follows T13; it fixes the Generalized kernel scratch allocation to match the work-distribution `WD_SCAN_MAX_SIZE` passed by the host wrapper and adds regression coverage for a non-power-of-two input element count.
- T15 follows T5 and T13; it ports GALATIC's final chunk-to-CSR gather as a fused OpenCL kernel plus a private generic host wrapper and tests, reusing the chunk layout and row-offset semantics without wiring the end-to-end mxm pipeline.
- T16 follows T1-T15; it ports GALATIC's SpGEMM compute kernel as a fused OpenCL kernel plus a private generic host wrapper and tests, reusing the A-row storage, work distribution, sort/combine, chunk, scan, radix-sort and min/max modules without wiring the end-to-end mxm pipeline.
- T17 follows T16; it aligns the direct OOM status bit, ordinary case-bit derivation, and multi-chunk split/restart descriptor of the existing compute kernel and wrapper with GALATIC without changing the private API or other mxm tasks.
- T18 follows T17; it clamps A row bounds with `rows`, derives packed-key bits per iteration, applies `status_mask` before the run-flag read and removes the unused private `pointer_mask` parameter.
- T19 follows T16-T18; it aligns the compute kernel's SAC tile and host local-memory sizing with `CSP_COMBINE_ELEMENTS_PER_THREAD` and adds direct descriptor, tracker and case-bit checks.
- T20 follows T16-T19; it removes direct OOM completion/chunk-counter publication so only run flags report direct allocation failure, matching GALATIC.
- T21 follows T1-T20; it ports the GALATIC Multiply orchestrator as a private host pipeline and registers the resulting algorithm for public `mxm`.
- T22 follows T21; it corrects the sort-mode bit accounting and replaces per-call staging and per-scalar blocking reads in the private `mxm` pipeline.
- T23 follows T21 and T22; it removes SPLA-specific input identity filtering from the private `mxm` pipeline so OpenCL follows literal GALATIC value semantics while CPU behavior stays unchanged.
- T24 follows T21-T23; it replaces per-compute-block run flags with GALATIC's one shared flag word and makes every pipeline status snapshot constant-size.
- T25 follows T21-T24; it runs the SIMPLE, MAX_CHUNKS and GENERALIZED merge paths on three distinct OpenCL queues with event dependencies from compute/assign and back to the final status read, matching GALATIC's three streams.
- T26 follows T21-T25; it stops allocating a larger chunk buffer and copying old chunk data in `cl_mxm_handle_restart`, allocates another same-size buffer instead, keeps old chunks in place, stores each chunk pointer as `(segment, offset)`, and gathers chunks segment by segment into CSR.
- T27 follows T3, T11-T13, T16; it replaces the O(N * DIGITS) sequential counter accumulation in block radix sort with CUB's parallel ScanCounters algorithm.
- T28 follows T16, T27; it prunes redundant workgroup barriers and thread 0 serial loops in computeSpGemmPart and replaces integer division with bit shift in LM_ADDR.
- T29 follows T16, T28; it overlaps computeSpGemmPart local memory by aliasing mutually exclusive phase buffers into a union matching GALATIC's SMem layout, doubling GPU occupancy.
- T30 follows T7, T21, T29; it fixes range_out allocation sizing in cl_mxm_pipeline.hpp and corrects range validation in cl_mxm_assign_combine_scan.hpp.
- T31 follows T1, T21, T30; it clears chunk_counter across completion_count blocks in mxm_work_split.cl and removes the bogus last_shared_rows guard in cl_mxm_work_split.hpp.
- T32 follows T21, T22, T25, T30, T31; it eliminates redundant `enqueueFillBuffer` calls for kernel-cleared/overwritten buffers, skips the merge loop/queue barriers when `restart_rows == 0`, and replaces `enqueueMapBuffer`/`enqueueUnmapMemObject` in `ClMxmStaging` with direct `enqueueReadBuffer`/`enqueueWriteBuffer`.
- T33 follows T28, T29; it fixes intra-workgroup data races in `spla_mxm_compute_spgemm_part_kernel`, `sort_and_combine_device.cl`, `block_scan.cl`, and `common_def.cl`.
- T34 follows T7, T30; it adds a single-workgroup fast path (`groups == 1`) in `cl_mxm_assign_combine_scan.hpp` and `mxm_assign_combine_blocks.cl`, reuses a single preallocated dummy buffer across `assign_combine_blocks`, and caches `CLProgram` within `assign_scan_run`.
- T39 follows T37 and T38; it replaces `spla_sac_combine_entries`'s 2-level raking scan with CUB `WarpScanSmem` + `BlockScanWarpScans` using portable `cl_khr_subgroups` under `SPLA_HAS_SUBGROUPS == 1`.
- T40 follows T37, T38, and T39; it enables OpenCL 3.0 C version (`CL_DEVICE_OPENCL_C_ALL_VERSIONS`) and `__opencl_c_subgroups` (`CL_DEVICE_OPENCL_C_FEATURES` / `CL_DEVICE_MAX_NUM_SUB_GROUPS`) detection in `CLAccelerator::set_device` and guards `#pragma OPENCL EXTENSION cl_khr_subgroups : enable` with `#ifdef cl_khr_subgroups` across the subgroup kernels.
- T41 follows T38, T39, and T40; it drops `volatile` on barrier-synchronized `__local` pointers, adds `restrict` on read-only A/B inputs, unpads linear local arrays and shrinks `scan_max`, merges radix-sort pass barriers with unrolled loops and `COMBINE>=4` exchange padding, accumulates chunks up to `CSP_TEMP_ITEMS_PER_BLOCK` with direct interior `output_row_count` writes, and uses register-only `sub_group_shuffle_up` in `spla_sac_combine_entries` when `cl_khr_subgroup_shuffle_relative` is supported.
- T42 follows T11 and T41; it adds the missing `barrier(CLK_LOCAL_MEM_FENCE)` in `spla_mxm_merge_simple_kernel` after reading `scratch.load.counts` and before `wd_initialize(...)` overwrites `scratch.work.scan_sum`.

## Conflicts / overlapping changes
- T2 touches `CMakeLists.txt` and `tests/CMakeLists.txt`, which T1 also touched; both changes are additive.
- T3 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1 and T2.
- T4 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T3.
- T5 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T4.
- T6 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T5.
- T7 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T6.
- T8 extends the existing chunk module and chunk test binary from T4; it adds no new CMake targets.
- T9 adds a new helper module, generated source, host wrapper and test binary; it does not modify the modules changed by T1-T8.
- T10 extends the helper module and its test binary from T9; it does not modify the modules changed by T1-T8.
- T11 adds a new kernel, generated source, host wrapper and test binary; it adds one wrapper entry to `CMakeLists.txt` and one test target to `tests/CMakeLists.txt`, both additive to T1-T10.
- T12 adds a new kernel, generated source, host wrapper and test binary, plus default-preserving generic type macros in `chunk.cl` and a reusable radix-sort module consumed by `sort_and_combine_device.cl`; it adds one wrapper entry to `CMakeLists.txt` and one test target to `tests/CMakeLists.txt`, both additive to T1-T11.
- T13 adds a new kernel, generated source, host wrapper and test binary; it adds one wrapper entry to `CMakeLists.txt` and one test target to `tests/CMakeLists.txt`, both additive to T1-T12. It reuses the modules introduced by T12 without modifying their default behavior.
- T14 modifies the T13 kernel, generated source and test binary only; it makes no CMake changes and does not affect other tasks.
- T15 adds a new kernel, generated source, host wrapper and test binary; it adds one wrapper entry to `CMakeLists.txt` and one test target to `tests/CMakeLists.txt`, both additive to T1-T14.
- T16 adds a new kernel, generated source, host wrapper and test binary; it adds one wrapper entry to `CMakeLists.txt` and one test target to `tests/CMakeLists.txt`, both additive to T1-T15. Its kernel reuses the modules introduced by T1-T10 and T12-T14 without changing their default behavior.
- T17 modifies only the T16 kernel, generated source, host wrapper and test binary; it makes no CMake changes and does not affect other tasks.
- T18 modifies the T16/T17 kernel, the shared `sort_and_combine_device.cl` helper, their generated sources, the private host wrapper and the focused test binary. The sort/combine change preserves existing macro semantics for merge kernels; no CMake changes and no other task behavior changes.
- T19 modifies only the T16-T18 kernel, its generated source, the private host wrapper and the focused test binary; no CMake changes and no other mxm task behavior changes.
- T20 modifies only the T16-T19 kernel, its generated source and the focused test binary; non-direct descriptor publication and all other mxm tasks are unchanged.
- T21 adds a private host pipeline header, a public OpenCL algorithm header, a registry include/entry, and a focused test target; it also corrects the two retained-row copies in the T16 compute kernel and regenerated source and refreshes the merge generated headers left stale by T18, with no other private wrapper behavior changes.
- T22 modifies only the T21 pipeline header, the T16/T17 wrapper's sort-mode derivation and the two focused test binaries; it adds no CMake targets and does not change kernel sources, generated sources or the public API.
- T23 modifies the T21/T22 pipeline header, the T21 public OpenCL adapter and focused test binary, the T12/T13 merge kernels and their generated headers, `chunk.cl` and its generated header, and `core/dispatcher.cpp`; it adds no CMake targets or public API changes. The dispatcher fallback is additive and applies only when an accelerator algorithm reports `Status::NotImplemented`.
- T24 modifies only the T16 compute kernel and its generated header, the T16 private wrapper, the T21/T22 pipeline header and the two focused test binaries; no CMake targets, public APIs or other task behavior change.
- T25 modifies only the T21/T22/T23/T24 pipeline header and its focused test binary; no kernels, generated sources, CMake targets or public API changes.
- T26 modifies `cl_mxm_chunk_pool.hpp`, `chunk.cl`, `mxm_compute_spgemm_part.cl`, `mxm_merge_*.cl`, `mxm_chunks_to_csr.cl`, their host wrappers, `cl_mxm_pipeline.hpp`, and focused tests. No new CMake targets or public API changes.
- T27 modifies `block_radix_sort.cl` and generated OpenCL headers; it keeps the same macro API and caller interfaces for sort/combine and merge kernels. No new CMake targets or public API changes.
- T28 modifies `common_def.cl`, `common_func.cl`, `mxm_compute_spgemm_part.cl`, generated OpenCL headers, and tests. No new CMake targets or public API changes.
- T29 modifies `mxm_compute_spgemm_part.cl`, `cl_mxm_compute_spgemm_part.hpp`, generated OpenCL headers, and `test_opencl_compute_spgemm_part.cpp`. No new CMake targets or public API changes.
- T30 modifies `cl_mxm_pipeline.hpp`, `cl_mxm_assign_combine_scan.hpp`, and tests. No new CMake targets or public API changes.
- T31 modifies `mxm_work_split.cl`, `cl_mxm_work_split.hpp`, generated OpenCL headers, and tests. No new CMake targets or public API changes.
- T32 modifies `cl_mxm_pipeline.hpp` and `tests/test_opencl_mxm_pipeline.cpp`. No new CMake targets or public API changes.
- T33 modifies `common_def.cl`, `block_scan.cl`, `sort_and_combine_device.cl`, `mxm_compute_spgemm_part.cl`, generated OpenCL headers, and focused tests (`test_opencl_block_scan.cpp`, `test_opencl_compute_spgemm_part.cpp`). No new CMake targets or public API changes.
- T34 modifies `mxm_assign_combine_blocks.cl`, `auto_mxm_assign_combine_blocks.hpp`, `cl_mxm_assign_combine_scan.hpp`, `cl_mxm_assign_combine_blocks.hpp`, and focused tests (`test_opencl_mxm_assign_combine_scan.cpp`, `test_opencl_mxm_assign_combine_blocks.cpp`). No new CMake targets or public API changes.
- T35 modifies `mxm_chunks_to_csr.cl`, `auto_mxm_chunks_to_csr.hpp`, `cl_mxm_chunks_to_csr.hpp`, `cl_mxm_pipeline.hpp`, and `tests/test_opencl_mxm_chunks_to_csr.cpp`. No new CMake targets or public API changes.
- T36 modifies `cl_mxm_compute_spgemm_part.hpp` and `tests/test_opencl_compute_spgemm_part.cpp`. No new CMake targets or public API changes.
- T37 modifies `block_scan.cl`, `block_radix_sort.cl`, `sort_and_combine_device.cl`, `work_distribution.cl`, generated headers, and focused tests. No new CMake targets or public API changes.
- T38 modifies `mxm_compute_spgemm_part.cl`, `auto_mxm_compute_spgemm_part.hpp`, `cl_mxm_compute_spgemm_part.hpp`, and `tests/test_opencl_compute_spgemm_part.cpp`. No new CMake targets or public API changes.
- T39 modifies `sort_and_combine_device.cl`, `cl_sort_and_combine.hpp`, generated OpenCL headers (`auto_sort_and_combine_device.hpp`, `auto_sort_and_combine.hpp`, `auto_mxm_compute_spgemm_part.hpp`, `auto_mxm_merge_simple.hpp`, `auto_mxm_merge_max_chunks.hpp`, `auto_mxm_merge_generalized.hpp`), and `tests/test_opencl_sort_and_combine.cpp`. No new CMake targets or public API changes.
- T40 modifies `cl_accelerator.cpp`, `cl_accelerator.hpp`, `cl_block_scan.hpp`, `block_scan.cl`, `mxm_compute_spgemm_part.cl`, `sort_and_combine_device.cl`, regenerated `src/opencl/generated/auto_*.hpp`, and `tests/test_opencl_block_scan.cpp` / `test_opencl_sort_and_combine.cpp` / `test_opencl_compute_spgemm_part.cpp`. No new CMake targets or public API changes.
- T41 modifies `cl_accelerator.hpp/.cpp`, `cl_program_builder.cpp`, `cl_sort_and_combine.hpp`, `cl_work_distribution.hpp`, `cl_mxm_compute_spgemm_part.hpp`, `mxm_compute_spgemm_part.cl`, `block_scan.cl`, `block_radix_sort.cl`, `sort_and_combine_device.cl`, `work_distribution.cl`, `sort_and_combine.cl`, `mxm_merge_*.cl`, regenerated `src/opencl/generated/auto_*.hpp`, and `tests/test_opencl_work_distribution.cpp` / `test_opencl_sort_and_combine.cpp` / `test_opencl_compute_spgemm_part.cpp`. No new CMake targets or public API changes.
- T42 modifies `src/opencl/kernels/mxm_merge_simple.cl`, `src/opencl/generated/auto_mxm_merge_simple.hpp`, `src/opencl/cl_mxm_merge_simple.hpp`, and `tests/test_opencl_mxm_merge_simple.cpp`. No new CMake targets or public API changes.
- T54 modifies `src/opencl/cl_mxm_merge_generalized.hpp` and `tests/test_opencl_mxm_merge_generalized.cpp`. No new CMake targets or public API changes.

## Shared infrastructure
- T3 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator` limits, `LM_ADDR`/`LM_SIZE`, and `spla::Status` already used by T1 and T2; per-task reuse is recorded in `tasks/detailed_plan.md`.
- T4 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator`, `CLAlloc`, `spla::Status`, and the `ChunkPool` buffers from T1; the device pointer representation is a 64-bit byte offset into the chunk pool and allocation failures are reported through a status bitmask. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T5 reuses `cl_exclusive_scan`, `PLUS_UINT`, `CLAlloc`, `CLAccelerator` and `spla::Status`; no new kernel source is needed because CUB's `ExclusiveSum` has a direct spla analog. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T6 reuses `spla::aligns` from `core/common.hpp` and the host-only test registration pattern of `test_mxm_chunk_estimate`; scan scratch remains owned by `CLAlloc`, so only GALATIC's aligned block-offset range area is ported. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T7 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator` limits, `CLAlloc`, `spla::Status`, `temp_mem_size_bytes` from T6, and the existing test registration pattern of `test_opencl_mxm_row_offsets`; the scan scratch remains owned by `CLAlloc` and only the aligned range area uses the T6 helper. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T8 reuses `source_chunk`, `spla_chunk_write_next_pointer`, `CLProgramBuilder`, `CLAccelerator` device extension information, `spla::Status`, and the OpenCL test pattern of `test_opencl_mxm_chunk`. It requires native `cl_khr_int64_base_atomics` instead of a lock-based fallback. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T9 reuses `common_def.cl`, the `WARP_SIZE` and `LM_ADDR` conventions, the generated-kernel workflow, `CLProgramBuilder`, `spla::Status`, and the OpenCL test pattern of `test_opencl_mxm_chunk`. CUB's `WarpReduceShfl` is observed in `cub/`; the port uses a portable local-memory butterfly instead of a naive per-lane atomic. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T10 reuses the helper module, generated source, host wrapper and test binary from T9, plus GALATIC's helper definitions and CUB observations as the semantic reference. It adds explicit address-space variants without duplicating the reduction algorithm. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T11 reuses `sort_and_combine_device.cl` for in-block radix sort and stateful combine, `work_distribution.cl` for two-input work distribution, `chunk.cl` for chunk layout/allocation, `CLProgramBuilder` for generic `Type` + `OpBinary` injection, generated-kernel workflow, `CLAccelerator` limits, `spla::Status`, and the OpenCL test pattern of `test_opencl_sort_and_combine.cpp`. CUB `BlockRadixSort` and `BlockScan` were inspected in `cub/`; the SPLA analogs are reused rather than replaced with naive scans or sorts. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T12 reuses a generalized radix-sort module from `block_radix_sort.cl` for both sample/chunk sorting and the existing SAC sort, `block_scan.cl` with a custom max-per-chunk op, `work_distribution.cl`, `chunk.cl`, `CLProgramBuilder`, generated-kernel workflow, `CLAccelerator` limits, `spla::Status`, and the OpenCL test pattern of `test_opencl_mxm_merge_simple.cpp`. CUB `BlockRadixSort`, `BlockScan`, `PathMergerOp`, warp ballot/shfl and shared `atomicMin` were inspected in `cub/` and `GALATIC/`; the port uses portable local-memory scans/ballots and preserves the restart contract instead of naive sorts/scans. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T13 reuses `block_radix_sort.cl`, `block_scan.cl`, `work_distribution.cl`, `chunk.cl`, `sort_and_combine_device.cl`, `CLProgramBuilder`, generated-kernel workflow, `CLAccelerator` limits, `spla::Status`, and the OpenCL test pattern of `test_opencl_mxm_merge_max_chunks.cpp`. CUB `BlockRadixSort`, `BlockScan`, `WorkDistribution::assignWorkAllThreads` and warp ballot were inspected in `cub/` and `GALATIC/`; the port reuses the SPLA analogs and adds only a portable block-wide AND reduction. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T14 reuses the T13 kernel scratch layout, `WD_SCAN_MAX_SIZE` macro injected from `scan_max_pow2`, `LM_SIZE` padding, `generate.py` generated-source workflow and the existing `test_opencl_mxm_merge_generalized.cpp` harness; no new abstraction is introduced. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T15 reuses `chunk.cl` header/flag/direct-array helpers, `cl_mxm_row_offsets.hpp` semantics, `CLProgramBuilder`, generated-kernel workflow, `CLAccelerator` limits, `spla::Status` and the OpenCL test pattern of `test_opencl_mxm_merge_simple.cpp`. `acSpGEMM_ChunksToCSR.cuh` instantiates no CUB primitive; GALATIC's CUDA occupancy-derived grid is mapped to a portable persistent grid from OpenCL device limits. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T16 reuses `a_row_storage.cl`, `work_distribution.cl`, `sort_and_combine_device.cl`, `block_scan.cl`, `block_radix_sort.cl`, `chunk.cl`, `mxm_helper_functions.cl`, `CLProgramBuilder`, generated-kernel workflow, `CLAccelerator` limits and `spla::Status`. CUB `BlockScan`, `BlockRadixSort` and `WarpReduce` were inspected under `cub/`; the port uses the existing spla device analogs instead of naive scans, sorts or reductions. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T17 reuses the T16 kernel, generated source, host wrapper and test binary, plus the existing `spla_block_scan_sum_uint` analog of CUB `BlockScan` observed in `cub/block/block_scan.cuh`. It keeps the estimate buffers inert for source parity and changes no other mxm module. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T18 reuses the T16/T17 kernel and test harness, the existing `spla_sac_sort_and_combine_entries` helper generalized with a runtime same-row shift, `CLProgramBuilder` and `generate.py`, and CUB's runtime `sameRow` lambda from `GALATIC/include/device/SortAndCombine.cuh` as the semantic reference. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T19 reuses `csp_combine_elements_per_thread()`, `csp_sort_config()`, `sac_exchange_slots()`, the generated-kernel workflow and the existing `make_buffers()` / `read_result()` test harness. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T20 reuses the existing direct OOM early-return path, `run_flags` status bits, generated-kernel workflow and the existing `read_result()` harness. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T21 reuses every private mxm wrapper, `WorkSplitConfig`, `ComputeSpgemmPartConfig`, merge configs, `ChunksToCsrConfig`, `CLAlloc`, `CLProgramBuilder`, `cl_csr_resize`, `compute_row_offsets`, the registry dispatch key, and the existing OpenCL test patterns. CUB `BlockScan`, `BlockRadixSort`, `DeviceScan` and warp reductions were inspected; SPLA's portable analogs are reused rather than naive scans or sorts. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T22 reuses the T21 pipeline and its `CLAllocGeneral`-owned device buffers, the existing `cl_mxm_sub_buffer()` view helper, `csp_bit_width()` / `csp_col_bits()`, and the GALATIC combined flags+counters readback (`Multiply.cuh:569-571`) as the semantic reference for the single status snapshot. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T23 reuses the T22 `ClMxmStaging`, the T21 `multiply_unfiltered()` raw-CSR path, the existing `CHUNK_FAIL_*` status-bit convention in `chunk.cl`, the existing registry CPU fallback key, existing focused-test helpers, and GALATIC's direct `matA`/`matB` handoff (`Multiply.cuh:399-444`) as the semantic reference. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T24 reuses the T22 `ClMxmStatus` layout and pinned staging, the T16 `atomic_or` run-flag bits and per-block completion status, the existing `cl_mxm_sub_buffer()` / `generate.py` workflow, and GALATIC's single `currentFlag` readback (`Multiply.cuh:374-376,569-571`) as the semantic reference. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T25 reuses the existing `cl::CommandQueue` construction pattern from `CLAccelerator::set_queues_count()`, the OpenCL 1.2 `enqueueMarkerWithWaitList` / `enqueueBarrierWithWaitList` primitives, the three existing merge wrappers and the T22 pinned staging and status snapshot. GALATIC's three `mergeStreams` (`Multiply.cuh:207-215,465-566`) are the semantic reference. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T26 reuses `ChunkPoolEstimate`, `CLAlloc`, `spla_chunk_alloc`, `spla_chunk_const_header`, `CLProgramBuilder`, generated headers workflow via `generate.py`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T27 reuses CUB's `BlockRadixRank::ScanCounters` algorithm from `cub/block/block_radix_rank.cuh`, the existing `SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH` / `SPLA_DEFINE_BLOCK_RADIX_SORT` signatures, generated-kernel workflow via `generate.py`, and existing OpenCL test suites. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T28 reuses `generate.py` code-generation workflow, `LM_ADDR` macro convention, `spla_sac_sort_and_combine_entries_with_col_bits`, `spla_block_scan_sum_uint`, `test_opencl_compute_spgemm_part.cpp`, and `test_opencl_mxm_pipeline.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T29 reuses GALATIC's `SMem` layout from `GALATIC/include/device/acSpGEMM_SpGEMM.cuh`, `generate.py` code-generation workflow, `LM_ADDR`/`LM_SIZE` conventions, `cl_mxm_compute_spgemm_part.hpp`, `test_opencl_compute_spgemm_part.cpp`, and `test_opencl_mxm_pipeline.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T30 reuses `cl_mxm_buffer`, `assign_combine_blocks`, `assign_scan_buffer_ok`, `test_opencl_mxm_pipeline.cpp`, and `test_opencl_assign_combine_blocks.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T31 reuses `determine_block_starts`, `cl_mxm_work_split.hpp`, `test_opencl_work_split.cpp`, and `generate.py`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T32 reuses `CLAlloc::alloc`, `ClMxmStaging`, `ClMxmMergeQueues`, `compute_row_offsets`, and `test_opencl_mxm_pipeline.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T33 reuses `generate.py`, `block_scan.cl`, `sort_and_combine_device.cl`, `mxm_compute_spgemm_part.cl`, `test_opencl_block_scan.cpp`, and `test_opencl_compute_spgemm_part.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T34 reuses `generate.py`, `mxm_assign_combine_blocks.cl`, `assign_scan_dummy`, `assign_scan_program`, `test_opencl_mxm_assign_combine_scan.cpp`, and `test_opencl_mxm_assign_combine_blocks.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T35 reuses `generate.py`, `mxm_chunks_to_csr.cl`, `CLProgramBuilder`, `cl_mxm_chunks_to_csr.hpp`, `cl_mxm_pipeline.hpp`, and `tests/test_opencl_mxm_chunks_to_csr.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T36 reuses `csp_bit_width()`, `csp_col_bits()`, `compute_spgemm_part_sort_type_mode()`, `csp_row_bits()`, `make_buffers()`, `read_result()`, and `tests/test_opencl_compute_spgemm_part.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T37 reuses `generate.py`, `CLAccelerator`, `CLProgramBuilder`, `block_scan.cl`, `block_radix_sort.cl`, `sort_and_combine_device.cl`, `work_distribution.cl`, and `tests/test_opencl_block_scan.cpp` / `test_opencl_sort_and_combine.cpp` / `test_opencl_work_distribution.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T38 reuses `generate.py`, `spla_block_scan_sum_uint`, `spla_block_scan_sum_uint_scalar`, `spla_sac_memoffset`, `spla_chunk_*`, `local_memory_slots`, `SPLA_HAS_SUBGROUPS`, `test_opencl_compute_spgemm_part.cpp`, and `test_opencl_mxm_pipeline.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T39 reuses `generate.py`, `CLProgramBuilder`, `SPLA_HAS_SUBGROUPS`, `SacScratch`, `spla_sac_combine_op`, `spla_sac_make_entry`, `spla_sac_memoffset`, and `tests/test_opencl_sort_and_combine.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T40 reuses `CLProgramBuilder` (`SPLA_HAS_SUBGROUPS` injection and `-cl-std=CL3.0` selection), `CLAccelerator`, `CL_VERSION_MAJOR`/`CL_VERSION_MINOR`, `generate.py`, and `tests/test_opencl_block_scan.cpp` / `test_opencl_sort_and_combine.cpp` / `test_opencl_compute_spgemm_part.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T41 reuses `CLAccelerator`, `CLProgramBuilder` (`SPLA_HAS_SUBGROUPS` and `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE` injection), `generate.py`, `local_memory_slots`, `SacScratch`, and the existing OpenCL test harnesses (`test_opencl_sort_and_combine.cpp`, `test_opencl_work_distribution.cpp`, `test_opencl_compute_spgemm_part.cpp`, `test_opencl_mxm_pipeline.cpp`). Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T42 reuses `generate.py`, `CLProgramBuilder`, `cl_mxm::merge_simple`, and the existing `test_opencl_mxm_merge_simple.cpp` harness. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T54 reuses `mgg_common_local_bytes`, `merge_generalized_local_memory_bytes`, `validate_merge_generalized_config`, and `tests/test_opencl_mxm_merge_generalized.cpp`. Per-task reuse is recorded in `tasks/detailed_plan.md`.

## Reuse
- Run the `reusing` checklist when authoring each task.

## Execution order
- T1-T32 done → single final PR `mxm-opencl` → `main`.
- T22 was completed on `feature/291-opencl-mxm-status-readback` with `(291-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T23 was completed on `feature/292-literal-galatic-identity` with `(292-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T24 was completed on `feature/293-single-run-flag` with `(293-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T25 was completed on `feature/294-three-merge-queues` with `(294-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T26 was completed on `feature/295-multi-segment-chunk-pool` with `(295-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T27 was completed on `feature/296-optimize-block-radix-sort-cub-scancounters` with `(296-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T28 was completed on `feature/297-prune-barriers-streamline-computespgemmpart` with `(297-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T29 was completed on `feature/298-overlap-local-memory-union-smem` with `(298-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T30 was completed on `feature/299-fix-range-out-buffer-assign-combine` with `(299-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T31 was completed on `feature/300-fix-chunk-counter-clearing` with `(300-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T32 was completed on `feature/301-optimize-pipeline-allocs-and-staging` with `(301-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T33 was completed on `feature/302-fix-compute-spgemm-part-data-race` with `(302-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T34 was completed on `feature/303-assign-combine-fast-path` with `(303-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T35 was completed on `feature/304-optimize-chunks-to-csr` with `(304-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T36 was completed on `feature/305-fix-sort-mode-row-bits` with `(305-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T37 was completed on `feature/306-cub-block-scan` with `(306-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T38 was completed on `feature/307-optimize-compute-spgemm-part` with `(307-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T39 was completed on `feature/311-sac-combine-subgroups` with `(311-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T40 was completed on `feature/312-opencl3-subgroups-detection` with `(312-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T41 was completed on `feature/313-optimize-compute-spgemm-part-and-sac` with `(313-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T42 was completed on `feature/314-fix-merge-simple-counts-race` with `(314-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T43 was completed on `feature/315-multi-segment-row-list-pointers` with `(315-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T44 was completed on `feature/316-merge-max-chunks-private-mem` with `(316-S<n>)` subtask commits and fast-forward merged into `mxm-opencl`; the final PR to `main` is opened only on explicit request.
- T45 runs on `feature/318-fix-merge-max-chunks-barriers-slm` with `(318-S<n>)` subtask commits and fast-forward merges into `mxm-opencl`.
- T48 runs on `feature/325-consolidate-block-scan-prefix-sum` with `(325-S<n>)` subtask commits and fast-forward merges into `mxm-opencl`.
- T49 runs on `feature/326-consolidate-block-radix-sort-sort-radix` with `(326-S<n>)` subtask commits and fast-forward merges into `mxm-opencl`.
- T50 runs on `feature/327-extend-reduce-warp-reduction` with `(327-S<n>)` subtask commits and fast-forward merges into `mxm-opencl`.
- T54 runs on `feature/336-merge-generalized-local-mem` with `(336-S1)` commit and fast-forward merges into `mxm-opencl`.
- T62 runs on `feature/346-remove-unused-compute-buffers` with `(346-S<n>)` commit and fast-forward merges into `mxm-opencl`.
- T63 runs on `feature/347-move-compute-row-offsets-out-of-loop` with `(347-S<n>)` commit and fast-forward merges into `mxm-opencl`.

## Final integration
- Single PR `mxm-opencl` → `main`, on explicit request.
