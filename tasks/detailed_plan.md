# Detailed plan: fix OpenCL mxm sort-mode fallback, pinned staging and batched status readback (task #291)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/291-opencl-mxm-status-readback`, created from `mxm-opencl`.

Task #291 fixes three defects in the ported OpenCL multiply pipeline without changing the GALATIC algorithm structure: (1) 32-bit sort mode must be rejected when the packed row+column key does not fit; (2) the host-side staging allocation must be persistent and reused; (3) device status fields must live in one buffer and be read with a single pinned map per stage, matching GALATIC's one `cudaMemcpy` for flags+counters (`GALATIC/source/device/Multiply.cuh:569-571`).

### S1: Gate 32-bit sort modes on the actual key width [done a993dee9]

**Code:** modify `src/opencl/cl_mxm_compute_spgemm_part.hpp`: `compute_spgemm_part_sort_type_mode()` computes the row and column bit widths of each candidate 32-bit mode and selects mode 0 or 1 only when `row_bits + col_bits <= 32`; otherwise it selects mode 2. Preserve the explicit `config.sort_type_mode >= 0` override and the existing `csp_row_bits()` / `csp_col_bits()` helpers as the single source of truth for downstream key packing. No new sizing rule is introduced: mode 0 uses `csp_bit_width(rows)`, mode 1 uses `max(16, csp_bit_width(csp_nnz_per_block(config)))`, and both use `csp_col_bits(cols)`.

**Tests:** extend `tests/test_opencl_compute_spgemm_part.cpp` `WrapperConfigAndValidation` with mode assertions for `cols = 227320` (18 column bits), for large row counts, and for the unchanged small/mode-1 cases; add a `csp_sort_config()` assertion that the large-column case yields 64-bit `key_bits` and `Status::Ok` instead of `InvalidArgument`.

**Docs:** record the mode-selection rule and the large-column regression in this plan (a private host wrapper change; no public C/C++ or Python API change, so no Doxygen/pdoc update).

**Spec:**
- `rows = 16, cols = 16, block_size = 256` -> mode 0.
- `rows = 0x10000, cols = 8, block_size = 256` -> mode 1 (16 row bits + 4 col bits).
- `cols = 227320` -> mode 2 regardless of whether the row fits 16 bits, because `col_bits = 18` and mode 1 requires at least 16 row bits (34 > 32).
- Explicit `sort_type_mode = 2` still overrides derivation.
- All existing compute-wrapper validation tests keep passing.

### S2: Persistent pinned staging for every pipeline transfer [done 53895f18]

**Code:** add a small `ClMxmStaging` owner in `src/opencl/cl_mxm_pipeline.hpp` holding one `cl::Buffer` created with `CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR`; it grows only when a request exceeds its capacity and exposes blocking map-based `read()` / `write()` using `memcpy` on the mapped pointer. Generalize `cl_mxm_read()`, `cl_mxm_write()` and their scalar variants to take that owner instead of constructing a fresh staging buffer; thread the owner through `cl_mxm_handle_restart()`, `cl_mxm_copy_row_counts()`, `cl_mxm_drop_identity()` and `multiply_unfiltered()`, creating exactly one owner in `multiply()` so input filtering and the whole compute/merge/gather loop reuse it. Reuse `CLAllocGeneral` for device buffers and keep `cl::CommandQueue` as the only execution handle.

**Tests:** extend `tests/test_opencl_mxm_pipeline.cpp` with a focused test that performs two reads/writes of different sizes through one staging owner and verifies the underlying `cl_mem` and buffer size are reused; keep the existing identity-filtering and end-to-end product cases as regression coverage for transferred data.

**Docs:** record in this plan that the staging owner replaces per-call allocations while preserving the existing read/write semantics; no public API change, so no Doxygen/pdoc update.

**Spec:**
- One pinned buffer per `multiply()` invocation, created lazily on the first host transfer and reused for all later transfers; it is recreated only when a larger transfer is required.
- Every host read uses `enqueueCopyBuffer()` into the pinned buffer, one blocking `enqueueMapBuffer(..., CL_MAP_READ)`, `memcpy` and `enqueueUnmapMemObject()`; every host write uses one blocking map for write, `memcpy`, unmap and `enqueueCopyBuffer()` into the destination.
- No `CL_TRUE` blocking `enqueueReadBuffer`/`enqueueWriteBuffer` remains in the pipeline path.
- Existing restart, identity-dropping and empty-result behavior is unchanged.

### S3: Single status buffer and one read/map per stage [done]

**Code:** in `src/opencl/cl_mxm_pipeline.hpp`, add a `ClMxmStatus` layout that owns one device buffer containing, in order: `block_count` flag slots, `chunk_alloc`, `chunk_worst_case` (reserved dead slot retained per user decision), `pointer_alloc`, `pointer_position`, `shared_rows_alloc`, and one `output_count` slot. Expose non-overlapping `cl_mxm_sub_buffer()` views for every kernel argument currently supplied by those separate buffers, and bind only those views into `ComputeSpgemmPartBuffers` and merge buffers. After compute, copy the whole status buffer into pinned staging once, derive combined flags and `num_shared_rows` from that snapshot, and use the snapshot's `pointer_position` on restart. In each merge attempt, copy row counts into `output_row_offsets`, compute row offsets, copy `output_row_offsets[a_rows]` into the status `output_count` slot with `enqueueCopyBuffer`, then take one status snapshot for flags and output count. Reset flags with `enqueueFillBuffer()` instead of a host write. Keep `output_row_offsets`, `shared_rows_tracker` and all merge scratch buffers as their existing device buffers.

**Tests:** extend `tests/test_opencl_mxm_pipeline.cpp` with a status-layout test (non-overlapping views, exact slot indices, one snapshot read) and keep the end-to-end product, cancellation, direct-chunk and empty cases as correctness coverage; add a restart-triggering case if an existing fixture can force a small chunk pool without changing library-wide configuration.

**Docs:** record the status layout and the one-snapshot-per-stage/attempt contract in this plan, including the user decision to keep the dead `chunk_worst_case` slot; no public API change, so no Doxygen/pdoc update.

**Spec:**
- Kernels read and write the status views directly; no additional per-scalar copies are enqueued.
- Compute stage: exactly one status snapshot after `compute_spgemm_part()` completes (or after each restart attempt).
- Merge stage: exactly one status snapshot after each merge attempt's kernels and row-offset calculation, and it also carries `output_count`.
- `cl_mxm_handle_restart()` receives scalar values from the snapshot rather than issuing its own blocking read.
- Flags are reset on the device with `enqueueFillBuffer()`, so no host-to-device staging drain is introduced.
- Final CSR dimensions and values are unchanged from the pre-fix pipeline.

## Design notes

### User decisions (verbatim)

- "I choose 1. but i also think that chunk_worst_case is dead"
- "Keep reserved slot (Recommended)"
- "I didn't say that [done; no commit (user choice)]. Finish your work how in workflow skills"

`chunk_worst_case` is cast to `void` in `src/opencl/kernels/mxm_compute_spgemm_part.cl:491` and only validated/passed by the private wrapper. It is kept as a reserved status slot to avoid an unrelated private API change.

### Reuse

- Reuse `csp_bit_width()`, `csp_col_bits()`, `cl_mxm_sub_buffer()`, `cl_mxm_buffer()`, `CLAllocGeneral`, `CLProgramBuilder`, `cl_csr_resize()`, `compute_row_offsets()`, `assign_combine_blocks()` and the existing pipeline test harness. No CUB primitive is reimplemented; GALATIC's combined flags+counters transfer is mapped onto the existing pinned-buffer and sub-buffer facilities.
- Earlier task plans are mirrored on their own issues; `#290` (`Port Multiply.cuh to spla`) is the immediate predecessor and supplies the current pipeline structure.

## Verification

Focused build and focused tests after each subtask. One commit per subtask, with the `(291-S<n>)` subject format; the last subtask commit carries standalone `Closes #291` and `Closes #251`. Whole-task review reached zero findings after `(291-R1)` removed dead scalar helpers. Final gate from `DEVELOPMENT.md`: Release build, `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`. Final gate result: build exit 0, full tests 0 `FAILED` and 0 skipped, clang-format v21.1.0 clean, Doxygen and pdoc exit 0; Doxygen emitted graphviz rename errors because `dot` is not installed locally. After the gate, fast-forward the task into `mxm-opencl` and mark T22 `[done #291]` in `tasks/global_plan.md`.
