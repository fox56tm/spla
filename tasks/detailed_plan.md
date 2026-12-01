# Detailed plan: Optimize assign_combine_blocks single-workgroup fast path, dummy reuse, and program caching (#303)

### S1: Add single-workgroup fast path, dummy buffer reuse, and CLProgram caching [done e9c6b244]

**Code:**
- `src/opencl/kernels/mxm_assign_combine_blocks.cl`: in `assign_combine_blocks_propagate`, read `carry` as `(get_num_groups(0) == 1u) ? scan_identity() : g_carry[block]` so single-workgroup launches do not require a carry buffer or prescan pass.
- `src/opencl/generated/auto_mxm_assign_combine_blocks.hpp`: regenerate via `generate.py`.
- `src/opencl/cl_mxm_assign_combine_scan.hpp`:
  - Reuse a caller-provided `dummy` buffer in `detail::assign_scan_inplace` and `detail::assign_scan_run` (with optional `const cl::Buffer* dummy = nullptr` on `scan_case_offsets`, `scan_block_ranges`, `scan_block_range_pairs`, `scan_block_markers`, `scan_block_marker_pairs`).
  - Cache `std::shared_ptr<CLProgram>` within `detail::assign_scan_run` and `detail::assign_scan_inplace` instead of calling `assign_scan_program()` twice.
  - Add a `groups == 1u` fast path in both `detail::assign_scan_inplace` and `detail::assign_scan_run` that skips `carry` allocation, `assign_scan_write_identity`, `assign_combine_blocks_prescan`, and recursive `assign_scan_inplace`, launching only `assign_combine_blocks_propagate` with `dummy` as `g_carry`.
- `src/opencl/cl_mxm_assign_combine_blocks.hpp`: allocate a single `dummy` buffer via `detail::assign_scan_dummy(queue)` in `assign_combine_blocks` and pass it to `scan_case_offsets`, `scan_block_range_pairs`, and `scan_block_marker_pairs`.

**Tests:** Run `test_opencl_mxm_assign_combine_scan`, `test_opencl_mxm_assign_combine_blocks`, and `test_opencl_mxm_pipeline` to verify existing behavior and correctness.

**Docs:** Add concise comments/docstrings in `src/opencl/cl_mxm_assign_combine_scan.hpp` and `src/opencl/cl_mxm_assign_combine_blocks.hpp` documenting the single-workgroup fast path and shared dummy buffer reuse.

**Spec:**
- Ensure `assign_combine_blocks_propagate` never dereferences `g_carry` when `get_num_groups(0) == 1u`, using `scan_identity()` instead.
- Ensure `assign_scan_run` and `assign_scan_inplace` preserve full multi-workgroup behavior when `groups > 1u`.
- Ensure all public `scan_*` functions remain backwards-compatible when `dummy` is omitted (`nullptr`).

### S2: Add unit tests for single-workgroup fast path and zero carry allocation [done]

**Code:** No production code changes (test-only subtask).

**Tests:**
- `tests/test_opencl_mxm_assign_combine_scan.cpp`: add tests for `groups == 1u` inputs (`n = 1`, `n = 256` for `UInt`/`ULong` and `n = 1920` for `Range`) across `assign_scan_inplace`, `scan_case_offsets`, `scan_block_ranges`, `scan_block_markers`, `scan_block_range_pairs`, and `scan_block_marker_pairs`, verifying CPU reference equivalence and zero `CLAlloc` allocations.
- `tests/test_opencl_mxm_assign_combine_blocks.cpp`: add a single-workgroup test (`n = 1` and `n = 256`) verifying CPU reference equivalence and zero `CLAlloc` allocations.

**Docs:** Update `tasks/global_plan.md` with T34 (`#303`) entry and mark it `[done #303]` upon integration.

**Spec:**
- Use a counting `CLAlloc` wrapper in the new tests to assert `alloc_calls == 0` when `groups == 1u`.
- Run the full quality gate (build, unit tests, clang-format v21, doxygen, pdoc) before integrating into `mxm-opencl`.
