# Detailed plan: fix OpenCL mxm computeSpgemmPart OOM, case bits and restart descriptors (task #286)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/286-compute-spgemm-part-fixes`, created from `mxm-opencl`.

Task #286 fixes three divergences between `src/opencl/kernels/mxm_compute_spgemm_part.cl` and GALATIC's `computeSpgemmPart`: direct pool OOM does not publish `CHUNK_FAIL_POOL`, ordinary chunks derive case bits from unused `expected_row_overlap[]` estimates, and the multi-chunk split uses a simplified predicate with no GALATIC `allocData` accounting or `maxBrokenChunkRow + 1` restart descriptor. The source of truth is `GALATIC/include/device/acSpGEMM_SpGEMM.cuh`; no public API is changed and no behavior is simplified without a recorded reason.

### S1: direct pool OOM status bit [done]

**Code:** in the direct-chunk allocation branch of `spla_mxm_compute_spgemm_part_kernel`, publish `CHUNK_FAIL_POOL` on `run_flags[group]` when `spla_direct_chunk_alloc` fails, preserving the existing local failure aggregation and completion descriptor. Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp` with `python ./generate.py`.

**Tests:** add a focused OpenCL test that selects a direct B row and a pool smaller than one direct chunk, then asserts `run_flags[0] == CHUNK_FAIL_POOL`, the completion descriptor carries the shared failure status, no chunk pointer is published, and the group does not write the done sentinel. Keep the existing mixed-OOM test unchanged except for any expectation made exact by this fix.

**Docs:** record the GALATIC `atomicOr(run_flag, 0x1)` correspondence in this plan and mirror the global plan to hub #251 and this detailed plan to issue #286.

**Spec:**
- `spla_direct_chunk_alloc` failure is the only source of `CHUNK_FAIL_POOL`; pointer-slot exhaustion remains `CHUNK_FAIL_POINTERS`.
- The failing group writes `completion_status[group] = run_flags[group]` and `chunk_counter[group]` before returning.
- The generated header is committed with the kernel source.

**Finding:** `spla_direct_chunk_alloc` advances the shared allocation counter even when the pool check fails, matching GALATIC; the new regression asserts `chunk_alloc == 160` for two rejected direct chunks and verifies that no pointer is published.

### S2: remove ordinary case bits [done]

**Code:** delete the ordinary-emission block that reads `expected_row_overlap[row]` / `expected_row_overlap_inv[row]` and writes `CSP_MAX_CHUNKS_CASE` or `CSP_GENERALIZED_CASE` into `output_row_chunk_count`. Leave the kernel arguments and buffer validation unchanged because GALATIC keeps the same unused estimate parameters.

**Tests:** add a test with ordinary chunks and deliberately large/small `expected_row_overlap` values; assert exact `row_chunk_counts`, including that neither case bit is set. Extend the direct-chunk test to keep asserting that direct rows still receive their case bits.

**Docs:** record that GALATIC uses `expected_row_overlap` only as a host estimate and never derives per-chunk case bits from it, then mirror the plan to issue #286.

**Spec:**
- Ordinary and split chunks increment `output_row_chunk_count` only in `csp_emit_chunk_range`.
- Direct chunks retain the existing `CSP_MAX_CHUNKS_CASE` / `CSP_GENERALIZED_CASE` classification from `b_num`.
- No buffer is removed; the estimate buffers stay inert for source-parity and ABI stability inside this private wrapper.

**Finding:** the ordinary-chunk regression uses a three-row chunk and asserts exact row chunk counts `{0}=1`, `{1}=0`, `{2}=1`; only the first and last rows of a chunk are published as potentially shared, which matches GALATIC and the kernel's header publication.

### S3: GALATIC split predicate, allocation accounting and restart descriptor [pending]

**Code:** replace `csp_next_split_end` with a full per-entry break computation over staged combine entries, encoded direct rows, `minRow`/`maxRow` and GALATIC's `allocData == tempData` tail condition. Generalize `csp_emit_chunk_range` so the allocated/emitted `num` is separate from the staged range length. Track broken-chunk start/end, min/max broken row and break count in `CspCommon`; update the host local-memory estimate for the added fields. Preserve the existing spla block-scan and radix-sort modules and use a 64-bit break mask because `CSP_MERGE_ELEMENTS_PER_THREAD` can be 64 for the default wrapper config.

**Tests:** add a split restart test where a direct row lies strictly between ordinary rows and the second chunk exhausts the pool; assert completion `0x80000000 | restartRowEncode(maxBrokenChunkRow + 1)` and the exact emitted first chunk. Extend `SplitAroundDirectChunk` to assert both chunk headers, row counts and row chunk counts. Keep direct and ordinary tests passing. All focused tests must pass with 0 failures and 0 skipped.

**Docs:** record the full GALATIC predicate, `allocData` decrement, shared-last retention, restart encoding and CUB `BlockScan<int>` correspondence in this plan; mirror plans to #251 and #286. Commit the final subtask with `Closes #286` on its own line.

**Spec:**
- Decision: `tempData >= TEMP_ITEMS_PER_BLOCK || workavailable <= 0 || lastRowCount < tempData`.
- Initial allocation: `workavailable > 0 && lastRowCount < TEMP_ITEMS_PER_BLOCK ? tempData - lastRowCount : tempData`.
- Multi-chunk only when a compacted direct row is strictly between `minRow` and `maxRow`.
- Break: `r != next_r && splitRow <= next_r && (next_r != maxRow || (splitRow != maxRow && tempData == allocData))`.
- Each split allocates `num`, then decrements `allocData`; final descriptor is `consumedwork` when everything was emitted, otherwise `0x80000000 | restartRowEncode(maxBrokenChunkRow + 1)`.
- Shared-last retention follows `(allocData > 0 || tempData == num) && minBrokenChunkRow != maxBrokenChunkRow`.

### Design notes

- User guidance recorded verbatim: "Simplifying the implementation without a reason is not allowed. If you have doubts, uncertainty, or ambiguity, ask immediately." and "If you see are cub primitives,which don't have a direct OpenCL or spla direct analog, you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- CUB `BlockScan<uint32_t>` maps to the existing `spla_block_scan_sum_uint` in `block_scan.cl`; CUB's `ExclusiveSum` exposes one input per thread and an optional block aggregate, while the spla helper clears the last slot, so totals are accumulated in `CspCommon`.
- GALATIC's `expected_row_overlap` and `expected_row_overlap_inv` are scalar host estimates and are unused inside the kernel; retaining them as inert buffers is the minimal parity-preserving change.
- All changes stay inside the kernel introduced by task #284, its generated header, its host wrapper and its test binary; no merge or CSR task behavior changes.

## Verification

Focused debug build and test for `test_opencl_compute_spgemm_part`; full Release quality gate with repo-wide clang-format v21 dry-run, build, all tests (0 failures, 0 skipped), `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`. Each subtask is committed separately with `(286-S<n>): ...`; the final commit includes `Closes #286` as a standalone line.
