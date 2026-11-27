# Detailed plan: fix OpenCL mxm MergeGeneralized scan_max sizing (task #281)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/281-scan-max-size`, created from `mxm-opencl`.

Task #281 fixes the local-memory scratch mismatch in the Generalized merge kernel: for `threads=8` and `input_elements_per_thread=3`, the host wrapper injects `WD_SCAN_MAX_SIZE=64` while the kernel declares `scan_max` with only `MGG_TILE=48` slots, so the work-distribution max scan writes past the array. The fix reuses the already-derived `WD_SCAN_MAX_SIZE` macro as the array extent, regenerates the embedded kernel source, and adds regression coverage for the previously missed input count. No public C/C++ or Python API is changed.

### S1: size Generalized scan_max by WD_SCAN_MAX_SIZE [done 9fb2a764]

**Code:** modify `src/opencl/kernels/mxm_merge_generalized.cl` so `scratch.work.scan_max` uses `LM_SIZE(WD_SCAN_MAX_SIZE)` instead of `LM_SIZE(MGG_TILE)`. Reuse the existing `WD_SCAN_MAX_SIZE` definition injected by `setup_merge_generalized_builder()` from `scan_max_pow2()` and the existing `LM_SIZE` padding helper; do not introduce a new sizing helper. Regenerate `src/opencl/generated/auto_mxm_merge_generalized.hpp` with `python ./generate.py`. Update `tasks/global_plan.md` with task #281 and this detailed plan with the decision and commit record. No CMake or public API changes.

**Tests:** extend `tests/test_opencl_mxm_merge_generalized.cpp` using its existing `RunOverrides`, `run_rows`/`run_kernel` harness and `expect_output` reference checks. Add an override for `input_elements_per_thread` so a case can launch with `threads=8`, `input_elements_per_thread=3` and the existing `max_chunks=8`; assert that `scan_max_pow2` is 64 while `MGG_TILE`/`work_offsets_slots` is 48 so the regression is dimensionally explicit, then run a single row through the wrapper and compare emitted output. Keep all existing cases unchanged.

**Docs:** this private device-kernel fix needs no Doxygen or Python docstring change. The documentation action is updating `tasks/global_plan.md`, this detailed plan with the sizing decision, and mirroring the detailed plan to task issue #281.

**Spec:**
- Keep `MGG_TILE` for the work tile and output staging arrays; use `WD_SCAN_MAX_SIZE` only for the max-scan scratch extent so the array matches every index written by `wd_max_scan_kernel`.
- Preserve the existing local-memory accounting in `local_memory_bytes()`, which already includes `scan_max_pow2(config)` padded by `LM_NUM_MEM_BANKS`; do not change `cl_work_distribution.hpp`.
- The regression case must use the wrapper path because `setup_merge_generalized_builder()` is what injects `WD_SCAN_MAX_SIZE=64` for `threads=8`, `input_elements_per_thread=3`, `max_chunks=8`.
- Regenerate the embedded header from the edited kernel so direct-kernel tests and the wrapper both consume the corrected scratch declaration.
- Verify build, focused MergeGeneralized tests, full unit tests, clang-format, Doxygen and pdoc before commit; check that the test output has 0 failures and 0 skipped.
