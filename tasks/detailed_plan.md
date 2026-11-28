# Detailed plan: check and fix compute_spgemm_part review findings (task #287)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/287-compute-spgemm-part-fixes`, created from `mxm-opencl`.

Task #287 fixes four divergences between `src/opencl/kernels/mxm_compute_spgemm_part.cl` and GALATIC's `computeSpgemmPart`: A row bounds ignore `rows`, packed-key bit widths are matrix-wide instead of per-iteration, `status_mask` is ORed after the run flag is read, and `pointer_mask` is unused. Source of truth is `GALATIC/include/device/acSpGEMM_SpGEMM.cuh` and `GALATIC/include/device/SortAndCombine.cuh`. Per user guidance, `pointer_mask` is removed rather than given invented semantics, and the `rid < rows` guard is applied to both emission paths. No public API changes.

### S1: GALATIC row bounds and row-count guard [done]

**Code:** in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, replace `offsets_a[row + 1u]` with `offsets_a[min(rows, row + 1u)]`; pass `rows` into `csp_emit_chunk_range`; guard `atomic_add(output_row_count + row, count)`, `spla_chunk_add_potentially_shared_row(...)`, `atomic_add(output_row_chunk_count + row, 1u)` and the direct-chunk publications with `row < rows`. Reuse the existing `csp_emit_chunk_range` and `spla_arow_decode_row` helpers instead of adding a separate publication path. Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp` with `python ./generate.py`.

**Tests:** extend the local `make_buffers` helper in `tests/test_opencl_compute_spgemm_part.cpp` with an optional `rows` override; add a regression that supplies an extra A row beyond the declared `rows` and asserts that the row-slot canary at index `rows` stays zero in `output_row_count`, `output_row_chunk_count` and `output_row_list_heads`, and that no chunk pointer references that row. Cover both the ordinary path (`cut_off` above all B row lengths) and the direct path (`cut_off == 1`). Keep all existing tests unchanged except for helper defaults.

**Docs:** record the GALATIC `offsetsA[min(rows, r + 1)]` and `if (rcount != 0 && rid < rows)` correspondence in this plan, including the user's "Both paths (Recommended)" guidance, and mirror the detailed plan to issue #287.

**Spec:**
- The kernel uses the `rows` argument; `(void) rows;` is removed.
- Staged and split chunks publish row values and row chunk counts only when `row < rows`.
- Direct chunks use the same guard because they publish into the same row-count arrays.
- Buffer validation is unchanged: `offsets_a` still requires `rows + 1` entries, and callers may pass a larger buffer.
- Entries not covered by a valid row below `rows` are marked invalid through the existing `direct_flags` local scratch; both direct allocation and combine work skip them before any row publication.

**Finding:** `RowsBeyondDeclaredRowsAreIgnored` exercises an A block whose `end_row` is one past the declared `rows`; both the ordinary and direct publication paths leave `output_row_count[2]`, `output_row_chunk_count[2]` and `output_row_list_heads[2]` at zero. Review found that clamping only the row bound left the extra entries encoded as row 0, so they leaked into valid rows; the row store now marks every position covered by a valid row and the direct loop skips uncovered positions before allocating. A follow-up review found that deriving an invalid range from `offsets_a[row + 1]` could read past the validated `rows + 1` offsets and that sparse offset buffers do not guarantee `offsets_a[rows]` covers all valid entries; the validity marker avoids both assumptions, and barriers separate initialization, row storage and the direct loop. The test now also asserts pointer counts, chunk counts and decoded values. The focused binary passes 27/27 tests.

### S2: per-iteration dynamic packed-key bits [done]

**Code:** add `key_col_bits` and `key_row_bits` to `CspCommon`; add a helper that computes `key_width - clz(range)` for the selected 32-bit or 64-bit key type; derive `col_bits = bit_width(max_col - min_col)` and `row_bits = bit_width(max_row - min_row + 1)` inside the work loop after min/max reduction. Change `csp_make_key` to take the dynamic column-bit count and change key decoding to use the same count with a runtime mask. Generalize `spla_sac_sort_and_combine_entries` in `src/opencl/kernels/sort_and_combine_device.cl` with a `..._with_col_bits` variant that passes the runtime same-row shift into the shared combine implementation; the existing wrappers keep passing `SAC_COL_BITS` so merge kernels retain their compile-time macro semantics. Remove the compute kernel's fixed `CSP_ROW_BITS + CSP_COL_BITS` call. Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`, `src/opencl/generated/auto_sort_and_combine.hpp` and `src/opencl/generated/auto_sort_and_combine_device.hpp`.

**Tests:** add `DynamicKeyBitsPreserveWideColumnRange`, where the encountered `colRange` needs fewer bits than the matrix-wide estimate and a wrong runtime shift would collapse distinct columns, and assert exact combined entries and row counts. Keep all existing equivalence, split, restart and 64-bit tests.

**Docs:** record the GALATIC formulas (`colBits = 32 - __clz(colRange)`, `rowBits = 32 - __clz(rowRange)`, `sortbits = colBits + rowBits`) and the CUB dynamic lambda correspondence in this plan; mirror the plan to issue #287.

**Spec:**
- Key layout stays `(row - min_row) << col_bits | (col - min_col)`.
- `col_bits` may be zero when all columns in the iteration are equal; `row_bits` is at least one because `rowRange = max_row - min_row + 1`.
- The compute path's same-row predicate is `(a >> col_bits) == (b >> col_bits)`, matching GALATIC's lambda.
- Existing merge kernels keep using `SAC_SAME_ROW(a, b)` unchanged; no naive duplicate of sort/combine is introduced.
- Host validation remains conservative and still rejects matrix-wide bit sums that exceed the chosen key width: GALATIC only prints on overflow, while spla must not generate undefined shifts. This is a safety constraint, not a simplification.
- `CSP_ROW_BITS` / `CSP_COL_BITS` remain compile-time host estimates for sort-config sizing and other kernels; they no longer define compute-key encoding.

**Finding:** the existing `spla_mxm_update_*_value_local` calls reduce through `scratch.minmax.values`, which aliases `SacScratch`; retained-tail iterations then read stale combine state (`0x90009`) as `max_col` / `max_row`, producing incorrect dynamic key widths and row-count headers. The compute kernel now updates `min_col`/`max_col`/`min_row`/`max_row` with direct local atomics (`spla_mxm_atomic_*_local` for 64-bit indices, `atomic_*` for 32-bit) before deriving key bits. Review also found that host local-memory accounting counted the removed `minmax` union plus the old scalar size; host sizing now uses `23u` scalars with `max(sac, compact)`. A runtime same-row mode remains necessary so merge kernels that override `SAC_SAME_ROW` keep their compile-time semantics; the compute path passes the runtime shift through that mode. The focused binaries pass 27/27 compute and 13/13 sort/combine tests.

### S3: status mask ordering and pointer mask removal [done]

**Code:** in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, apply `atomic_or(run_flags + group, status_mask)` before work-group 0 reads `run_flags[group]` / `completion_status[group]`, with a barrier separating the OR from initialization. Remove `pointer_mask` from `ComputeSpgemmPartConfig`, the `kernel.setArg(30, ...)` call and the kernel parameter list; regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`.

**Tests:** add `StatusMaskStopsBeforeAnyWork` with `status_mask = 1`, zero initial run flags and zero completion status; assert `completion_status == kDone`, `run_flags == status_mask`, `chunk_alloc == 0`, no chunk pointer and zero row counts. Update `WrapperConfigAndValidation` to drop the `pointer_mask` expectation while keeping `status_mask`. Keep all OOM/restart tests unchanged.

**Docs:** record that the mask must be observed before the run-flag read and the user's "Remove the parameter" guidance in this plan; mirror the plan to issue #287. Commit this subtask with `Closes #287` as a standalone line.

**Spec:**
- Every group applies `status_mask` to its own `run_flags` slot before any group reads that slot.
- A nonzero `status_mask` makes the group take the existing early-exit path and write `completion_status[group] = 0xFFFFFFFFu`.
- `pointer_mask` has no remaining declaration, setArg or kernel argument; no compatibility shim is added because the wrapper is private.
- The generated header is committed with the kernel source.

**Finding:** group 0 previously read `run_flags[group]` and `completion_status[group]` before group 1 ORed `status_mask` into that slot, so the mask could be missed. Work item 0 now applies the OR, a local barrier separates it from initialization, and every group observes its own masked slot. `pointer_mask` had no use in the wrapper or kernel, so it is removed outright per user guidance: no config field, `setArg`, kernel parameter, or compatibility shim remains. The focused binary passes 27/27 tests.

### Design notes

- User guidance recorded verbatim: "Remove the parameter" and "Both paths (Recommended)".
- User guidance from the original task recorded verbatim: "Simplifying the implementation without a reason is not allowed. If you have doubts, uncertainty, or ambiguity, ask immediately." and "If you see are cub primitives,which don't have a direct OpenCL or spla direct analog,  you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- CUB `SortAndCombine::combine` takes a runtime `sameRow` lambda; the generalized `spla_sac_sort_and_combine_entries_with_col_bits` is the direct spla counterpart. No new sorting primitive is introduced.
- All edits are confined to the compute kernel, its host wrapper, the shared sort/combine helper, their generated headers and the focused test binary; no public include/ API or Python binding changes, so no Doxygen/pdoc update is required.

## Verification

Each subtask is committed separately with `(287-S<n>): ...`; the final commit includes `Closes #287` as a standalone line. Review fixes are committed separately as `(287-R<n>): ...`. Focused debug build and `test_opencl_compute_spgemm_part` after each subtask; full Release quality gate with clang-format v21 dry-run, build, all tests (0 failures, 0 skipped), `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla` before integration.
