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

## Dependencies
- T2 follows T1; it adds a reusable A-row storage module to the same mxm work.
- T3 follows T2; it ports the block-local sort/combine utility used by the SpGEMM and merge paths.
- T4 follows T3; it ports the chunk memory layout and allocation helpers used by the SpGEMM and merge paths.
- T5 follows T4; it ports the CSR row-offset computation that consumes the accumulated row counts.
- T6 follows T5; it ports the temporary-memory sizing helper that reserves the aligned block-offset range area used by the merge paths.

## Conflicts / overlapping changes
- T2 touches `CMakeLists.txt` and `tests/CMakeLists.txt`, which T1 also touched; both changes are additive.
- T3 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1 and T2.
- T4 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T3.
- T5 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T4.
- T6 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1-T5.

## Shared infrastructure
- T3 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator` limits, `LM_ADDR`/`LM_SIZE`, and `spla::Status` already used by T1 and T2; per-task reuse is recorded in `tasks/detailed_plan.md`.
- T4 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator`, `CLAlloc`, `spla::Status`, and the `ChunkPool` buffers from T1; the device pointer representation is a 64-bit byte offset into the chunk pool and allocation failures are reported through a status bitmask. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T5 reuses `cl_exclusive_scan`, `PLUS_UINT`, `CLAlloc`, `CLAccelerator` and `spla::Status`; no new kernel source is needed because CUB's `ExclusiveSum` has a direct spla analog. Per-task reuse is recorded in `tasks/detailed_plan.md`.
- T6 reuses `spla::aligns` from `core/common.hpp` and the host-only test registration pattern of `test_mxm_chunk_estimate`; scan scratch remains owned by `CLAlloc`, so only GALATIC's aligned block-offset range area is ported. Per-task reuse is recorded in `tasks/detailed_plan.md`.

## Reuse
- Run the `reusing` checklist when authoring each task.

## Execution order
- T1 done → T2 → remaining sub-issues of #251 → single final PR `mxm-opencl` → `main`.

## Final integration
- Single PR `mxm-opencl` → `main`, on explicit request.
