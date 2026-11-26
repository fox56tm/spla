# Detailed plan: OpenCL mxm: port tempMemSize (task #270)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/270-temp-mem`, created from `mxm-opencl` (see `git-workflow`).

This increment ports the aligned block-offset range-area sizing performed by `AcSpGEMMKernels::tempMemSize` in `GALATIC/include/device/HelperFunctions.cuh:609-631` into spla's OpenCL mxm module. It is tracked as task #270 and attached to hub #251 as a sub-issue. The task delivers a reusable host-side byte-size helper and dedicated host-only tests; it does not wire the helper into `assignCombineBlocks` yet.

### S1: Range-area size helper, registration and tests [done 7b6a504a]

**Code:** add `src/opencl/cl_mxm_temp_mem.hpp` in `spla::cl_mxm` with `temp_mem_size_bytes(uint c_rows)`. Reuse `spla::aligns` from `src/core/common.hpp` and GALATIC's `uint2` pair width (8 bytes). Register the header in `SRC_OPENCL` in `CMakeLists.txt`. Reuse the host-only test registration pattern of `test_mxm_chunk_estimate`; no OpenCL context, accelerator query, allocator or new `.cl` kernel is needed because the helper only computes a byte count. No CUB storage query is ported: CUB's scratch is arch/policy-dependent (`cub/cub/device/dispatch/dispatch_scan.cuh`, `cub/cub/agent/single_pass_scan_operators.cuh`, `cub/cub/util_device.cuh`), while spla's scans allocate their own carry buffers through `CLAlloc` (`src/opencl/cl_prefix_sum.hpp:60-61`).

**Tests:** add `tests/test_mxm_temp_mem.cpp`, registered as `test_mxm_temp_mem` outside `if (SPLA_BUILD_OPENCL)` in `tests/CMakeLists.txt` with the same private include dir as `test_mxm_chunk_estimate`. Use `SPLA_GTEST_MAIN`. Cover: zero rows; one/two rows sharing one 16-byte unit; three rows crossing to the next unit; large counts including `UINT_MAX` to prove 64-bit arithmetic does not overflow; and an equivalence check against the CPU reference `((n * 8 + 15) / 16) * 16` for a range of row counts. Do not weaken or skip assertions.

**Docs:** update `tasks/global_plan.md` with T6 (#270) and this detailed plan with the contract and user guidance. No public C/C++ or Python API is introduced, so no Doxygen/README/Python doc update is required; the header is the single source of truth for the helper contract.

**Spec:**
- Return `aligns(static_cast<std::size_t>(c_rows) * 8u, 16u)`, where 8 is `sizeof(uint2)` in GALATIC's block-offset range output and 16 is GALATIC's range-area alignment (`HelperFunctions.cuh:630`).
- GALATIC's full expression is `max(scan_queries) + outtempsize + 16`, with `outtempsize = (CRows * sizeof(uint2) + 15) / 16 * 16`. Port only `outtempsize`: the scan queries and the trailing `+16` exist solely for CUB's 256-byte-aligned scratch (`cub/cub/util_device.cuh:63-109`), which spla does not use.
- Fix the row-count/index type to `uint`, matching GALATIC's only explicit instantiation (`HelperFunctions.cuh:873`) and spla mxm's row/counter types.
- The helper is pure host arithmetic: no accelerator check, no `Status`, no buffer handles, no side effects. Zero rows returns zero bytes.
- The result is an upper bound for the aligned `uint2` range region only; it does not include scan carry storage, which remains owned by `CLAlloc`.

## Design Notes (discovered during planning)

### User guidance recorded verbatim on task #270

- "Just range area" — Only compute the aligned uint2 range output area, leaving scan scratch to CLAlloc as today.
- "Fix to uint (Recommended)" — Match GALATIC's only instantiation and spla mxm row/counter types.

### CUB primitive mapping

CUB's `DeviceScan::InclusiveSum` and `InclusiveScan` perform a `nullptr` storage query whose size depends on accumulator type, item count, scan-op classification, tile policy and PTX version, with 256-byte alignment slack: `cub/cub/device/device_scan.cuh:1066-1090,1317-1342`, `cub/cub/device/dispatch/dispatch_scan.cuh:229-237,350-402,567-607`, `cub/cub/agent/single_pass_scan_operators.cuh:473-553,659-734`, `cub/cub/util_device.cuh:63-109`. GALATIC takes the max of four such queries because the scratch is reused sequentially, then reserves the aligned `uint2` range output region. Per the user's guidance, spla ports only the latter: its scan scratch is allocated per call by `CLAlloc`, so encoding CUDA-specific policy constants in this helper would duplicate storage management that spla does not have.

### Alignment and type

`uint2` is two 32-bit words, so GALATIC's range region is `CRows * 8` bytes rounded up to a 16-byte boundary. `spla::aligns` already performs the same size_t rounding, so no new alignment primitive is introduced. `uint` row counts avoid GALATIC's narrowing of `size_t` to CUB's `int num_items`; the helper has no CUB calls and therefore does not need an `INT_MAX` limit.
