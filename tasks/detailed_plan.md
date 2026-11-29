# Detailed plan: fix SAC sizing and direct compute checks (task #288)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/288-sac-sizing-and-checks`, created from `mxm-opencl`.

Task #288 fixes two review findings in the computeSpgemmPart port: the compute kernel's sort/combine tile uses `64` elements per thread while the combine phase uses `CSP_COMBINE_ELEMENTS_PER_THREAD == 3`, and the focused tests lack direct assertions for descriptor bit/payload, a positive `shared_rows_tracker` value, and `CSP_MAX_CHUNKS_CASE` versus `CSP_GENERALIZED_CASE`. Source of truth is the existing `CSP_COMBINE_ELEMENTS_PER_THREAD` definition in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, the host-side `SortAndCombineConfig` sizing in `src/opencl/cl_mxm_compute_spgemm_part.hpp`, and the direct-path publication branches in the compute kernel. No public API changes.

### S1: Align SAC tile and host sizing with combine elements [done]

**Code:** in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, define `CSP_MERGE_ELEMENTS_PER_THREAD` from `CSP_COMBINE_ELEMENTS_PER_THREAD` instead of `CSP_MERGE_MAX_PATH_OPTIONS * CSP_MERGE_PATH_BITS * 2u`; remove the now-unused `CSP_MERGE_PATH_BITS`. In `src/opencl/cl_mxm_compute_spgemm_part.hpp`, make `csp_merge_elements_per_thread()` return `csp_combine_elements_per_thread()` so `csp_sort_config()` and `compute_spgemm_part_local_memory_bytes()` allocate the same 3-element tile as the kernel. Reuse the existing `csp_combine_elements_per_thread()` helper and the existing plain exchange indexing path; no new generic type or host abstraction is added. Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp` with `python ./generate.py`.

**Tests:** extend `tests/test_opencl_compute_spgemm_part.cpp` with a direct sizing check that derives `SortAndCombineConfig` through `csp_sort_config()` and asserts `elements_per_thread == input + retain == 3`, plus that `sac_exchange_slots()` returns the un-padded tile at EPT=3. Keep all existing compute and sort/combine tests unchanged.

**Docs:** record in this plan why the SAC tile must match `CSP_COMBINE_ELEMENTS_PER_THREAD`, why plain exchange indexing remains valid at EPT=3, and that the private API needs no Doxygen/pdoc update. Mirror the detailed plan to issue #288.

**Spec:**
- `merge_max_path_options` remains a validation and work-distribution parameter; it no longer multiplies the SAC tile size.
- Host and device tile sizes are derived from the same combine element count, so the generated kernel's local scratch matches the wrapper's local-memory request.
- `sac_exchange_slots()` keeps its existing power-of-two padding branch; EPT=3 uses plain `SAC_TILE` indexing by design.
- Existing merge kernels keep their own configurable `SAC_ELEMENTS_PER_THREAD`; only computeSpgemmPart's derived value changes.

**Finding:** the compute kernel previously requested a 64-element SAC tile (`merge_max_path_options * path_bits * 2`) while `CSP_COMBINE_ELEMENTS_PER_THREAD` and the host staging arrays used 3 elements per thread, wasting local memory and making the generated kernel disagree with wrapper sizing. Both sides now derive EPT=3 from the same helper. Because `sac_exchange_slots()` adds padding only for power-of-two EPT above 4, EPT=3 correctly keeps plain `SAC_TILE` exchange indexing. S1 commit: `e22ee753`.

### S2: Add direct descriptor, tracker and case-bit regression checks [done]

**Code:** no production code change. Reuse the existing `make_buffers()`, `read_result()` and direct-chunk test patterns in `tests/test_opencl_compute_spgemm_part.cpp`.

**Tests:** add direct assertions that an OOM restart completion has the high descriptor bit and the encoded row payload; add a direct-chunk regression with a nonzero A row that asserts `shared_rows_tracker[0] == 1`; add direct-chunk cases with B row lengths at and above the `CSP_INPUT_ELEMENTS_PER_THREAD * CSP_THREADS * CSP_MERGE_MAX_PATH_OPTIONS` threshold and assert `row_chunk_counts` values `0x80000001u` (`MAX_CHUNKS_CASE`) and `0xC0000001u` (`GENERALIZED_CASE`). Keep existing descriptor and case-bit tests intact.

**Docs:** record in this plan which publication paths produce each value and why the assertions use exact high-bit and low-count values. Mirror the detailed plan to issue #288.

**Spec:**
- Descriptor assertions decode both the `0x80000000u` marker and the low payload bits; they do not rely only on a resume succeeding.
- Positive tracker assertions use A row `1`, so a stored row id cannot be confused with an uninitialized zero slot.
- MAX/GENERALIZED assertions use `cut_off == 256`, `threads == 128`, `input_elements_per_thread == 2` and `merge_max_path_options == 1`, giving a threshold of `256`; B row length `256` selects MAX and `257` selects GENERALIZED.
- Focused tests must pass with zero failures and zero skipped tests.

**Finding:** descriptor assertions now decode the `0x80000000u` marker and low payload separately in both the ordinary restart test (`row 1`) and the encoded-row restart test (`row 2`). `DirectChunkPublishesPositiveSharedRowTracker` uses a direct chunk for A row `1`, so the stored tracker value must be nonzero. `DirectChunkCaseBitsForMaxAndGeneralized` uses B row lengths `256` and `257` at a `256` cut-off, directly producing `0x80000001u` and `0xC0000001u`; both cases also verify the positive tracker. The focused compute binary passes 30/30 tests and sort/combine passes 13/13. S2 commit: `c4dbe53f`.

### Design notes

- User guidance recorded verbatim: "Kernel: set merge elements equal to combine elements.", "Wrapper: make host-side SAC sizing use the same value.", "Exchange indexing: plain is valid at EPT=3; padding is optional.", "Regenerate the embedded header and rerun the focused tests."
- The task issue body also records: "SAC tile: 64 elements/thread instead of CombineElements = 3." and "Tests: no direct checks for restart descriptor, positive tracker, or MAX/GENERALIZED path."
- CUB `BlockRadixSort` exchange padding was inspected previously in `cub/`; the existing `sac_exchange_slots()` already encodes the bank-conflict-only padding rule, so EPT=3 needs no new indexing scheme.

## Verification

Each subtask is committed separately with `(288-S<n>): ...`; the final commit includes `Closes #288` and `Closes #251` as standalone lines. Focused build and `test_opencl_compute_spgemm_part` after each subtask; full Release quality gate with clang-format, build, all tests, `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla` before integration.
