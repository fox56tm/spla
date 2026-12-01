# Detailed plan: #307 Optimize `spla_mxm_compute_spgemm_part_kernel` local memory, barriers, and atomics

## Subtasks

### S1: Prune init/setup barriers, guard `status_mask`, and skip compaction when `direct_chunk_rows == 0` [done 6047cd78]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Guard `if (status_mask != 0u) { atomic_or(run_flags, status_mask); }`.
  - Merge `block_start_end`, scalar `common` init (including `min_col`/`max_col`/`min_row`/`max_row`), `spla_arow_clear`, and clearing `common.comb.setup.direct_flags` before the single initial `barrier(CLK_LOCAL_MEM_FENCE)`, eliminating the redundant `L516` and `L563` barriers.
  - Populate `thread_work[CSP_NNZ_PER_THREAD]` during the `offsets_b` loop, reduce `local_direct_rows` into `common.direct_chunk_rows` (using `sub_group_reduce_add` under `SPLA_HAS_SUBGROUPS == 1`), and guard `local_direct_failed` with `sub_group_any` under `SPLA_HAS_SUBGROUPS == 1`.
  - Wrap direct chunk placement and compaction in `if (common.direct_chunk_rows != 0u)`, remove `nondirect_scan` from `CspTempMem::setup` (compute non-direct target via `common.direct_chunk_rows + (position - direct_pos)`), add the missing barrier before `spla_block_scan_sum_uint`, and reuse `wd_initialize` directly on `thread_work` when `direct_chunk_rows == 0u`.
  - Remove the redundant post-`wd_initialize` min/max init and barrier (`L745-751`), keeping a barrier only inside the `wd_remove_work` restart branch.
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`: update `temp_setup_bytes` in `compute_spgemm_part_local_memory_bytes` to account for 1 `uint` scan array (`direct_scan`) instead of 2.
- `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp` and `tests/test_opencl_mxm_pipeline.cpp`: verify all existing compute, direct-split, OOM, restart, and pipeline tests pass (including `StatusMaskStopsBeforeAnyWork`).
**Docs:**
- Update inline comments in `src/opencl/kernels/mxm_compute_spgemm_part.cl` and `src/opencl/cl_mxm_compute_spgemm_part.hpp` documenting the single-barrier init and conditional compaction invariants.

**Spec:**
- Reuses `spla_block_scan_sum_uint` (`block_scan.cl`), `wd_initialize` / `wd_remove_work` (`work_distribution.cl`), `spla_arow_*` (`a_row_storage.cl`), and `generate.py`.
- `direct_chunk_rows == 0u` completely bypasses `direct_scan`, `spla_block_scan_sum_uint`, and `temp.setup.compact` scatter/gather.

### S2: Use subgroup reductions for min/max & `split_mode` and eliminate `CSP_CONSUME_WORK` [done f247f4f2]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Explicitly guard `#pragma OPENCL EXTENSION cl_khr_subgroups : enable` under `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)`.
  - Remove `CSP_CONSUME_WORK` macro (local `atomic_add` + `barrier`) and update `common.consumedwork` on `lid == 0u` only.
  - Under `SPLA_HAS_SUBGROUPS == 1`, reduce `local_min_col`, `local_max_col`, `local_min_row`, `local_max_row` via `sub_group_reduce_min` / `sub_group_reduce_max` and call `csp_update_min`/`csp_update_max` only on `get_sub_group_local_id() == 0u`; preserve the `csp_update_min`/`csp_update_max` fallback for `SPLA_HAS_SUBGROUPS == 0`.
  - In `split_mode` detection, add `break;` on first splitting direct row and use `sub_group_any` (`get_sub_group_local_id() == 0u`) under `SPLA_HAS_SUBGROUPS == 1`, or `if (local_split != 0)` under `SPLA_HAS_SUBGROUPS == 0`.
- `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`: run existing tests and add a test verifying equivalence between default (`SPLA_HAS_SUBGROUPS=1` when supported) and forced `SPLA_HAS_SUBGROUPS=0` builds for min/max, `direct_chunk_rows`, and `split_mode`.
**Docs:**
- Update inline comments in `src/opencl/kernels/mxm_compute_spgemm_part.cl` explaining the subgroup reduction and `consumedwork` single-thread invariant.

**Spec:**
- Reuses `SPLA_HAS_SUBGROUPS` injection from `CLProgramBuilder` (`src/opencl/cl_program_builder.cpp`) and `generate.py`.

### S3: Replace `CspTempMem::emit` staging with direct `entries[i]` streaming, fix local-memory sizing, and finalize `#307` [done]

**Code:**
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Remove `#define CSP_STAGE_ITEMS`, `comb.current.counts`, and all 7 `CspTempMem::emit` arrays (`break_positions`, `scan`, `staged_*`); size `comb.current.{col_ids, values}` to `LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)` and `comb.current.row_ids` to `LM_SIZE(CSP_CURRENT_ROW_SLOTS)`.
  - Replace `CspTempMem::emit` with `union { uint row_counts[LM_SIZE(CSP_TEMP_ITEMS_PER_BLOCK)]; uint break_scan[LM_SIZE(CSP_THREADS + 1u)]; } emit;`.
  - Add `uint emit_first_count;` to `CspCommon` and remove unused `key_col_bits`, `key_row_bits`, `emit_count`, `emit_processed`, `emit_shared_last`.
  - Detect `split_mode` breaks directly from register `entries[i]` (with explicit `entries[i].index != (SacKey) -1` and `offset < emit_total` guards) and scan `popcount(chunk_breaks)` via `spla_block_scan_sum_uint_scalar`.
  - Under the uniform `if (common.split_mode != 0u && c < total_breaks)` guard, write `common.emit_end` on the owning thread and place `barrier(CLK_LOCAL_MEM_FENCE)` outside the per-thread `if (c >= my_break_offset && ...)` branch.
  - Stream `[emit_start, emit_start + num)` in `CSP_TEMP_ITEMS_PER_BLOCK` batches inside `csp_emit_chunk_range`: capture `common.min_broken_row` when `written == emit_start && pwrite == 0u` before the batch barrier, compare `encoded_row == common.min_broken_row` for `emit_first_count` across batches, capture `common.max_broken_row` and `common.emit_last_count` at `writeout == num - 1u`, and delete `csp_last_row_count`.
  - Write retained tail (`poffset >= emitted_total`) and non-emit (`emit_now == 0`) results directly from register `entries[i]` into `comb.current`.
- `src/opencl/cl_mxm_compute_spgemm_part.hpp`: fix `compute_spgemm_part_local_memory_bytes` to use `retain_slots = local_memory_slots(threads * retain_elements_per_thread, mem_banks)` instead of `stage_slots` for `current_row_slots` and `comb_current_bytes`, and update `temp_emit_bytes` and `scalar_bytes` to match `CspCommon`.
- `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp`: regenerate via `python3 generate.py`.
**Tests:**
- `tests/test_opencl_compute_spgemm_part.cpp`: update `SMemFootprintEnablesDoubleOccupancy` to assert the reduced footprint, and add multi-batch (`num > CSP_TEMP_ITEMS_PER_BLOCK`) streaming tests covering `first_count` across batch boundaries, `split_mode` + retained tail, and sentinel/tail filtering.
- Run full `run_tests.py` and quality gates (`clang-format`, `doxygen`, `pdoc`).
**Docs:**
- Update Doxygen/inline comments in `src/opencl/cl_mxm_compute_spgemm_part.hpp` and `src/opencl/kernels/mxm_compute_spgemm_part.cl`, and update `tasks/global_plan.md` with T38 / `#307` (`Closes #307` in the S3 commit).

**Spec:**
- Reuses `spla_block_scan_sum_uint_scalar` (`block_scan.cl`), `spla_sac_memoffset` (`sort_and_combine_device.cl`), `spla_chunk_*` (`chunk.cl`), `local_memory_slots` (`cl_sort_and_combine.hpp`), and `generate.py`.
- Preserves `spla`'s exact chunk row/count boundary semantics (`emit_start + num - 1u`, `shared_last`, `spla_chunk_add_potentially_shared_row`, and restart descriptors).
