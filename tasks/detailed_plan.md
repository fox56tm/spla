# Detailed plan: #313 Optimize `spla_mxm_compute_spgemm_part_kernel` chunk flushes, row-count atomics, radix sort, local memory, `restrict`, and subgroup shuffle scan

## Subtasks

### S1: Drop `volatile` on `__local` pointers and add `restrict` to read-only `__global const` kernel parameters [done f85dca9b]

**Code:**
- `src/opencl/kernels/block_scan.cl`, `src/opencl/kernels/block_radix_sort.cl`, `src/opencl/kernels/sort_and_combine_device.cl`, `src/opencl/kernels/work_distribution.cl`, `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Remove `volatile` from `__local` pointer parameters where `barrier(CLK_LOCAL_MEM_FENCE)` or `sub_group_barrier(CLK_LOCAL_MEM_FENCE)` ensures intra-workgroup memory visibility.
- `src/opencl/kernels/sort_and_combine.cl`, `src/opencl/kernels/mxm_merge_simple.cl`, `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/kernels/mxm_merge_generalized.cl`:
  - Drop `(volatile __local ...*)` casts when calling `spla_sac_*` and `SPLA_DEFINE_BLOCK_RADIX_SORT` helpers.
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Add `restrict` to read-only `__global const` parameters (`values_a`, `indices_a`, `offsets_a`, `values_b`, `indices_b`, `offsets_b`).
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
- Reuse existing `CLProgramBuilder`, `generate.py`, and `common_def.cl` (`#define restrict` for IDE compatibility).

**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`: add regression assertion verifying `source_mxm_compute_spgemm_part` carries `restrict` on the six read-only `__global const` matrix parameters and compiles/runs across `test_opencl_block_scan`, `test_opencl_work_distribution`, `test_opencl_sort_and_combine`, `test_opencl_compute_spgemm_part`, and merge/pipeline suites.

**Docs:**
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`: update Doxygen comment on `compute_spgemm_part` / `setup_compute_spgemm_part_builder` documenting non-aliasing (`restrict`) assumptions for read-only A/B matrix buffers and barrier-synchronized non-`volatile` `__local` scratch.

**Spec:**
- Preserve all `volatile __local` qualifiers where atomics (`atomic_*`, `atom_cmpxchg`) require them (`mxm_helper_functions.cl`, `mxm_merge_max_chunks.cl` local atomics).

---

### S2: Drop unnecessary `LM_ADDR`/padding on conflict-free linear accesses and shrink `CSP_COMBINE_SCAN_ITEMS` [done c2e3187c]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Remove `LM_SIZE`/`LM_ADDR` padding and arithmetic on `a_col_ids`, `a_values`, `comb.current.{row_ids,col_ids,values}`, and `work_sum`.
  - Reduce `CSP_COMBINE_SCAN_ITEMS` from `512u` to `(CSP_THREADS + 1u)`.
- `src/opencl/kernels/work_distribution.cl`, `src/opencl/kernels/mxm_merge_simple.cl`, `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/kernels/mxm_merge_generalized.cl`:
  - Drop `LM_SIZE`/`LM_ADDR` on `work_sum` / `s_work_sum` consistently across `work_distribution.cl` and all callers.
- `src/opencl/cl_mxm_compute_spgemm_part.hpp` & `src/opencl/cl_work_distribution.hpp`:
  - Update `compute_spgemm_part_local_memory_bytes` (`nnz_slots`, `retain_slots`, `current_row_slots`, `scan_slots`, `work_sum_slots`) and `local_memory_bytes` (`work_sum_slots` unpadded).
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
- Reuse `local_memory_slots` for padded conflict-prone arrays (`temp.setup.*`, `temp.work_dist.{scan_sum,work_offsets,scan_max}`, `temp.emit.*`).

**Tests:**
- `tests/test_opencl_work_distribution.cpp`: update `default_matches_galatic` local-memory byte expectation for unpadded `work_sum_slots`.
- `tests/test_opencl_compute_spgemm_part.cpp`: add assertions verifying `CSP_COMBINE_SCAN_ITEMS` equals `CSP_THREADS + 1u`, unpadded `a_col_ids`/`a_values`/`comb.current`/`work_sum` sizing in `compute_spgemm_part_local_memory_bytes`, and execution equivalence on multi-element rows.

**Docs:**
- `src/opencl/cl_mxm_compute_spgemm_part.hpp` & `src/opencl/cl_work_distribution.hpp`: update Doxygen comments on `compute_spgemm_part_local_memory_bytes` and `local_memory_bytes` describing unpadded linear buffers and `(threads + 1)` scalar scan sizing.

**Spec:**
- `comb.current.row_ids` keeps size `CSP_CURRENT_ROW_SLOTS` (`max(CSP_TEMP_ITEMS_PER_BLOCK, CSP_THREADS + 1u)`) so split-break neighbor exchange `[0..CSP_THREADS]` stays in bounds.
- `temp.work_dist.scan_max` retains `LM_SIZE(CSP_COMBINE_SCAN_ITEMS)` (`CSP_THREADS + 1u`), matching `spla_block_scan_max_int_scalar`'s `scratch[0..threads]` contract.

---

### S3: Merge trailing radix-sort pass barrier, unroll inner loops, and pad `SAC_EXCHANGE_ADDR` for `>= 4` [done 04b6c151]

**Code:**
- `src/opencl/kernels/block_radix_sort.cl`:
  - Move the trailing pass barrier (`L123`) to the start of subsequent passes (`if (bit > 0u) barrier(CLK_LOCAL_MEM_FENCE);`), eliminating the redundant trailing barrier on the final pass.
  - Add `#pragma unroll` on `items` and `SPLA_BLOCK_RADIX_RAKING_SEGMENT` loops.
- `src/opencl/kernels/sort_and_combine_device.cl` & `src/opencl/cl_sort_and_combine.hpp`:
  - Add `barrier(CLK_LOCAL_MEM_FENCE);` between `spla_sac_radix_sort` and `spla_sac_combine_entries` in `spla_sac_sort_and_combine_entries` / `spla_sac_sort_and_combine_entries_with_col_bits` (matching GALATIC `SortAndCombine.cuh`).
  - Enable `LM_ADDR` / `LM_SIZE` in `SAC_EXCHANGE_ADDR` / `SAC_EXCHANGE_SLOTS` and `sac_exchange_slots` for `SAC_ELEMENTS_PER_THREAD >= 4` (power-of-two), eliminating 4-way bank conflicts at `COMBINE=4`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.

**Tests:**
- `tests/test_opencl_sort_and_combine.cpp`: update `config_and_local_memory` for padded `elements_per_thread == 4` exchange slots, verify `SAC_ELEMENTS_PER_THREAD >= 4` padding in `source_sort_and_combine_device`, and run 32-bit/64-bit `elements_per_thread = 4` sort and combine tests.

**Docs:**
- `src/opencl/cl_sort_and_combine.hpp`: add/update Doxygen comment on `sac_exchange_slots` documenting bank-conflict padding for `elements_per_thread >= 4`.

**Spec:**
- Callers (`sort_and_combine.cl`, `mxm_merge_max_chunks.cl`, `mxm_merge_generalized.cl`) remain race-free: `sort_and_combine.cl` only reads registers after sort, and the merge kernels already synchronize before reusing scratch.

---

### S4: Accumulate chunks up to `CSP_TEMP_ITEMS_PER_BLOCK` and skip `atomic_add` on strictly interior rows [done b3246531]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Change `emit_now` from `common.temp_data >= CSP_TEMP_ITEMS_PER_BLOCK || workavailable <= 0 || common.last_row_count < common.temp_data` to `common.temp_data >= CSP_TEMP_ITEMS_PER_BLOCK || workavailable <= 0`.
  - In `csp_emit_chunk_range`, capture both `common->min_broken_row` (`poffset == start`) and `common->max_broken_row` (`poffset == emitted_end - 1u`) before the `L337` barrier, so during all streaming batches strictly interior rows (`encoded_row != common->min_broken_row && encoded_row != common->max_broken_row`) write `output_row_count[row] = rcount;` directly without `atomic_add`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.

**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`: add tests verifying (a) small multi-row results (`< CSP_TEMP_ITEMS_PER_BLOCK`) accumulate across combine iterations into a single chunk instead of flushing early, and (b) multi-batch chunks with strictly interior rows (`min_broken_row < row < max_broken_row`) and boundary rows produce exact `output_row_count` values across both single-batch and multi-batch streaming.

**Docs:**
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`: document chunk accumulation threshold (`CSP_TEMP_ITEMS_PER_BLOCK`) and non-atomic interior row-count publication in Doxygen comments.

**Spec:**
- Preserves exact restart semantics (`common.runflag` stays at the prior emitted boundary when `emit_now == 0`).
- Boundary rows (`encoded_row == min_broken_row || encoded_row == max_broken_row`) continue using `atomic_add(output_row_count + row, rcount)`.

---

### S5: Detect `cl_khr_subgroup_shuffle_relative` and use register-only `sub_group_shuffle_up` scan in `spla_sac_combine_entries` [done]

**Code:**
- `src/opencl/cl_accelerator.hpp` & `src/opencl/cl_accelerator.cpp`:
  - Detect `"cl_khr_subgroup_shuffle_relative"` in `CL_DEVICE_EXTENSIONS` during `CLAccelerator::set_device`, expose `has_subgroup_shuffle_relative()` (`m_has_subgroups && has_khr_subgroup_shuffle_relative`), and log it in `m_description`.
- `src/opencl/cl_program_builder.cpp`:
  - Auto-inject `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE` (`1` when `use_subgroups && acc->has_subgroup_shuffle_relative()`, unless overridden in `m_defines`) and include it in `cache_key`.
- `src/opencl/kernels/sort_and_combine_device.cl`:
  - Guard `#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle_relative : enable` under `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1) && defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)` and `#ifdef cl_khr_subgroup_shuffle_relative`.
  - In `spla_sac_combine_entries`, add register-only `sub_group_shuffle_up` intra-subgroup scan and `delta = 1u` lane-exclusive shift (avoiding `scratch->scan.{states,indices,values}` and `sub_group_barrier` loops), while retaining the `SPLA_HAS_SUBGROUPS == 1` SLM + `sub_group_barrier` path and `SPLA_HAS_SUBGROUPS == 0` 2-level raking fallback.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.

**Tests:**
- `tests/test_opencl_sort_and_combine.cpp`: verify `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE` detection/override equivalence across all three paths (`shuffle_relative == 1`, `shuffle_relative == 0` with `subgroups == 1`, and `subgroups == 0`) for 32-bit and 64-bit keys/values.
- `tests/test_opencl_compute_spgemm_part.cpp`: verify equivalence across `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE = 1`, `0`, and `SPLA_HAS_SUBGROUPS = 0`.
- Run full quality gates (`build.py`, `run_tests.py`, OpenCL GPU tests including `test_opencl_mxm` and `test_opencl_mxm_pipeline`, `clang-format --dry-run -Werror`, `doxygen Doxyfile`, `pdoc`).

**Docs:**
- `src/opencl/cl_accelerator.hpp` & `src/opencl/cl_sort_and_combine.hpp`: document `has_subgroup_shuffle_relative()` and the 3-tier scan strategy in `spla_sac_combine_entries`.
- `tasks/global_plan.md`: record T41 / `#313` (`Closes #313` in S5 commit).
