# Detailed plan: OpenCL mxm: port computeRowOffsets (task #269)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/269-row-offsets`, created from `mxm-opencl` (see `git-workflow`).

This increment ports `AcSpGEMMKernels::computeRowOffsets` from `GALATIC/include/device/HelperFunctions.cuh` into spla's OpenCL mxm module. It is tracked as task #269 and attached to hub #251 as a sub-issue. The task delivers a reusable host wrapper over spla's existing parallel exclusive scan and dedicated tests; it does not wire the wrapper into the SpGEMM pipeline yet.

### S1: Row-offset wrapper, registration and tests [done 89a3a73d]

**Code:** add `src/opencl/cl_mxm_row_offsets.hpp` in `spla::cl_mxm` with a `compute_row_offsets` function. Reuse `spla::cl_exclusive_scan<uint>` from `src/opencl/cl_prefix_sum.hpp` with `PLUS_UINT` cast to `TOpBinary<uint, uint, uint>`; do not add a new `.cl` file or generated kernel, because CUB's `ExclusiveSum` has a direct spla analog. Register the header in `SRC_OPENCL` in `CMakeLists.txt`. Reuse `CLAlloc* tmp_alloc` for scan carry buffers, `get_acc_cl()` for accelerator presence, `spla::Status` for validation, and the existing `mxm-opencl` configuration/limit checks.

**Tests:** add `tests/test_opencl_mxm_row_offsets.cpp` registered as `test_opencl_mxm_row_offsets` inside `if (SPLA_BUILD_OPENCL)` in `tests/CMakeLists.txt` with the same private include dirs as the other mxm tests. Follow the existing OpenCL test pattern (`ensure_opencl()`, `CLAlloc* tmp_alloc` from `get_acc_cl()`, blocking buffer reads, CPU reference model). Cover: counts to offsets with empty rows and the trailing zero sentinel; a case spanning multiple scan groups (recursive carry path); a zero-row matrix; a non-zero sentinel confirming that the exclusive scan ignores the sentinel input and does not inject one; buffer-size/allocator/row-count validation. Do not weaken or skip assertions.

**Docs:** update `tasks/global_plan.md` with T5 (#269) and this detailed plan with the internal contract and user guidance. No public C/C++ or Python API is introduced, so no Doxygen/README/Python doc update is required; the header is the single source of truth for the wrapper contract.

**Spec:**
- Preserve GALATIC's in-place semantics: `inout` is a buffer of `Crows + 1` `uint` elements. On entry `inout[0..Crows-1]` are row counts and `inout[Crows]` is a zero sentinel; on exit `inout[r] = sum(in[0..r-1])` for `0 <= r <= Crows`, so `inout[Crows]` is total NNZ. The wrapper must not zero the sentinel itself: GALATIC relies on the caller doing that.
- Use an exclusive sum with identity `0` over exactly `Crows + 1` elements, matching `cub::DeviceScan::ExclusiveSum` on `uint32_t`. Arithmetic wraps modulo 2^32, as in CUB's `uint32_t` accumulator.
- Do not duplicate CUB's tile-state implementation. CUB uses a decoupled-look-back single-pass scan with per-tile status/value records and loads a whole tile before writing it back, which makes exact in-place aliasing safe; spla's `cl_exclusive_scan` performs the same observable in-place scan using a Blelloch workgroup scan plus recursive carry propagation, and is the direct existing abstraction.
- Validate accelerator availability (`Status::NoAcceleration`), `tmp_alloc`, the buffer handle, buffer byte size, and `Crows + 1 <= INT_MAX` (CUB's `int num_items` limit); invalid inputs return `Status::InvalidArgument`.
- Success returns `Status::Ok` after enqueueing the scan; queue synchronization remains the caller's responsibility, matching the other OpenCL helpers.

## Design Notes (discovered during planning)

### User guidance recorded verbatim on task #269

- "Task have already fiinished"
- "Reuse cl_exclusive_scan (Recommended)"

### CUB primitive mapping

`cub::DeviceScan::ExclusiveSum` is the only CUB primitive in `computeRowOffsets`. Its `cub/` implementation uses `DispatchScan`, per-tile status/value records, and exact in-place aliasing; the extra zero sentinel at `Crows` is supplied by GALATIC, not by CUB. spla's `cl_exclusive_scan` already exposes the same observable contract over a `cl::Buffer`, so reusing it is a direct architectural mapping rather than a simplification.

### Index type

GALATIC templates `computeRowOffsets` on `INDEX_TYPE` but explicitly instantiates only `uint32_t`, and spla mxm uses `uint` for row offsets and counters. The wrapper therefore fixes `uint` instead of adding an unused template parameter. The `Crows + 1 <= INT_MAX` check preserves CUB's `int num_items` limit.
