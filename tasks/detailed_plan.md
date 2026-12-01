# Detailed plan: Fix SORT_TYPE_MODE == 1 row bit-width clamp (#305)

### S1: Fix row bit-width calculation in compute_spgemm_part_sort_type_mode and csp_row_bits [done 8807e35b]

**Code:**
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`:
  - Remove `csp_clz64`.
  - Add `csp_arow_reference_bits(uint block_size)` returning `std::max(16u, csp_bit_width(block_size > 0u ? block_size - 1u : 0u))` and reuse it in both `compute_spgemm_part_local_memory_bytes` and `setup_compute_spgemm_part_builder`.
  - Update `compute_spgemm_part_sort_type_mode` so `SORT_TYPE_MODE == 1` checks `block_size != 0u && std::max(1u, csp_bit_width(block_size)) + col_bits <= 32u` instead of `std::max(16u, csp_bit_width(block_size)) + col_bits <= 32u` and `csp_clz64(block_size)`.
  - Update `csp_row_bits` so `sort_type_mode == 1u` returns `std::max(1u, csp_bit_width(static_cast<std::size_t>(block_size)))` instead of clamping to `16u`.
**Tests:** Run `test_opencl_compute_spgemm_part` and `test_opencl_mxm_pipeline` to verify compilation and existing tests.
**Docs:** Add concise comments in `src/opencl/cl_mxm_compute_spgemm_part.hpp` documenting why `csp_row_bits` uses `csp_bit_width(block_size)` (matching `row_range = max_row - min_row + 1` in `mxm_compute_spgemm_part.cl` and GALATIC's 32-bit `LZCNT`) while `csp_arow_reference_bits` keeps `16u` as the minimum storage width of `AROW_REFERENCE_TYPE`.

**Spec:**
- Ensure `cols` up to `2^(32 - row_bits) - 1` (e.g., `65536 <= cols < 8388608` for `block_size = 256`, `row_bits = 9`) select `SORT_TYPE_MODE == 1` with 32-bit keys.
- Ensure `AROW_REFERENCE_BITS` remains `>= 16u` and uses `block_size - 1u`.

### S2: Update unit tests, add SORT_TYPE_MODE == 1 large-column test, and update global plan [done]

**Code:** No production code changes (test and plan update only).
**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`:
  - Update `SortModeFits32BitKey` to assert `SORT_TYPE_MODE == 1` for `0x10000u` and `227320u` columns, `1u` at boundary `8388607u`, `2u` at `8388608u`, `csp_row_bits == 9u` for `block_size = 256u`, `csp_arow_reference_bits` minimum `16u`, and `csp_sort_config` producing 32-bit keys for `227320u` columns.
  - Add a kernel execution test in `tests/test_opencl_compute_spgemm_part.cpp` with `rows >= 0x10000u`, `cols >= 0x10000u`, and 256 local rows in a block verifying `SORT_TYPE_MODE == 1` runs and produces exact results.
**Docs:** Update `tasks/global_plan.md` with T36 (`#305`) and mark it `[done #305]` upon integration.

**Spec:**
- Run the full quality gate (build, unit tests, clang-format v21, doxygen, pdoc) before integrating into `mxm-opencl`.
