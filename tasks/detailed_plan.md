# Detailed plan: Prune redundant workgroup barriers, eliminate integer division in LM_ADDR, and streamline computeSpGemmPart (task #297)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/297-prune-barriers-streamline-computespgemmpart`, created from `mxm-opencl`.

Task: "Now you need to prune redundant workgroup barriers, eliminate integer division in local memory padding, and streamline hot-loop execution in computeSpGemmPart. e.g.  mxm_compute_spgemm_part.cl:
      • Lines 802–810: Back-to-back barriers around thread 0 bit-width calculation (key_col_bits, key_row_bits).
      • Lines 832, 843, 860, 876: Clustered barriers during row-count staging and chunk boundary decisions.
      • Audit remaining barriers across the while-loop to eliminate redundant synchronization points.
  • spla/src/opencl/kernels/common_def.cl (and relevant headers):
      • Macro LM_ADDR(address): replace integer division / LM_NUM_MEM_BANKS with bit shift >> 5u."

### Analysis & Architectural Decisions

1. **`LM_ADDR` Macro Optimization**:
   Currently, `common_func.cl` defines:
   ```c
   #define LM_ADDR(address) (address + ((address) / LM_NUM_MEM_BANKS))
   ```
   Integer division by 32 on GPU involves software emulated division or multi-cycle division operations.
   Since `LM_NUM_MEM_BANKS` is 32, `address / 32` is equivalent to `address >> 5u`.
   We update `common_def.cl` and `common_func.cl` to define `LM_ADDR(address)` as `((address) + ((address) >> 5u))` and run `python3 ./generate.py` to regenerate all generated OpenCL kernel headers in `src/opencl/generated/`.

2. **computeSpGemmPart Barrier Pruning**:
   - **Lines 802-810 (Bit-width calculation)**:
     Line 802 barrier synchronizes `csp_update_min/max` into `common.min_col`, `common.max_col`, `common.min_row`, `common.max_row`.
     Instead of having thread 0 calculate `key_col_bits` and `key_row_bits` into shared memory followed by a second barrier at line 810, all threads independently compute `key_col_bits` and `key_row_bits` into private registers directly from `common.min/max`. Thread 0 also stores them to `common` if needed. Barrier at line 810 is eliminated.
   - **Lines 832, 843, 860, 876 (Row-count staging & boundary decisions)**:
     Previously:
     - Barrier 832 followed `spla_sac_sort_and_combine_entries_with_col_bits`.
     - Thread 0 serially looped over `0..temp_data` zeroing `current_counts` and `staged_counts`.
     - Barrier 843 followed thread 0's zeroing loop.
     - Threads wrote staged row/col/value/counts.
     - Barrier 860 followed threads' writes.
     - Thread 0 serially looped over `0..temp_data` checking row ends, zeroing non-row-end counts, and computing `last_row_count`.
     - Barrier 876 followed thread 0's fixup loop.
     Optimization:
     Every combined entry `write = spla_sac_memoffset(state)` uniquely and densely covers `0..temp_data - 1`. Each thread directly writes `common.staged_counts[LM_ADDR(write)] = is_row_end ? (state >> CSP_SAC_ROW_COUNT_SHIFT) : 0u;` and `common.current_counts[LM_ADDR(write)] = is_row_end;`. The owning thread where `is_row_end && write + 1u == temp_data` writes `common.last_row_count = row_cnt;` directly. Thread 0 initializes `common.last_row_count = 0u` when `temp_data == 0u`. Thread 0 initializes `common.split_mode = 0u;` and `common.total_breaks = 0u;`.
     A single barrier (retained at line 860) synchronizes all staged arrays, `last_row_count`, `split_mode`, and `total_breaks`.
     Barriers 832, 843, and 876 and both thread 0 serial loops are eliminated.
   - **Barrier 896 & 915 (Chunk boundary decisions)**:
     Since `split_mode` is reset and synchronized before barrier 860, and threads checking direct chunks do not read thread 0's `emit_count`/`alloc_data`, barrier 896 is eliminated. Barrier 910 synchronizes both thread 0's chunk state and `atomic_or(&common.split_mode, local_split)`.
     Barrier 915 after `csp_collect_chunk_breaks` is eliminated because `csp_collect_chunk_breaks` already concludes with an internal barrier (line 331).
   - **While-loop synchronization points**:
     - Barrier 744 at the start of the while loop is eliminated by resetting `common.min_col/max_col/min_row/max_row` before loop entry and at the end of each iteration before line 1035 barrier.
     - Barrier 449 in `csp_emit_chunk_range` is eliminated because line 990 barrier immediately follows after thread 0 assigns `runflag`.
     - Barrier 325 (in `csp_collect_chunk_breaks`) and barrier 705 (in kernel setup) immediately follow `spla_block_scan_sum_uint`, which already ends with a barrier; both redundant barriers are eliminated.

---

### S1: Prune redundant barriers in computeSpGemmPart and optimize LM_ADDR with bit shift [done]

**Code:**
- In `spla/src/opencl/kernels/common_def.cl` and `spla/src/opencl/kernels/common_func.cl`:
  - Define `LM_ADDR(address)` using bit shift: `((address) + ((address) >> 5u))` instead of `/ LM_NUM_MEM_BANKS`.
- In `spla/src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Remove redundant barrier 705 after `spla_block_scan_sum_uint`.
  - Remove redundant barrier 325 inside `csp_collect_chunk_breaks` after `spla_block_scan_sum_uint`.
  - Remove redundant barrier 449 inside `csp_emit_chunk_range`.
  - Move `min_col/max_col/min_row/max_row` reset before while loop and before line 1035 barrier; eliminate barrier 744.
  - Eliminate barrier 810: threads compute `key_col_bits` and `key_row_bits` privately from synchronized `min/max`.
  - Eliminate barriers 832, 843, 876 and thread 0 serial loops; threads directly populate `staged_counts`, `current_counts`, and `last_row_count`.
  - Eliminate barrier 896 and barrier 915.
- Regenerate embedded OpenCL headers via `python3 ./generate.py`.

**Tests:**
- Build and run existing tests:
  `test_opencl_compute_spgemm_part`
  `test_opencl_mxm_pipeline`
  `test_opencl_sort_and_combine`
  `test_opencl_mxm_merge_simple`
  `test_opencl_mxm_merge_max_chunks`
  `test_opencl_mxm_merge_generalized`
  `test_opencl_a_row_storage`
  `test_opencl_work_distribution`

**Docs:**
- Update `tasks/detailed_plan.md` documenting the exact barrier audit and pruning rationale.

**Spec:**
- `LM_ADDR` uses bit shift `>> 5u` without integer division.
- Back-to-back barriers around bit-width calculation reduced to single barrier.
- Four-barrier cluster in row-count staging reduced to single barrier; thread 0 O(N) loops eliminated.
- Redundant barriers in chunk split and scan boundaries eliminated.
- All existing OpenCL mxm and compute tests pass without regression.

---

### S2: Add unit tests for LM_ADDR and stress computeSpGemmPart boundary paths [done]

**Code:**
- In `spla/tests/test_opencl_compute_spgemm_part.cpp`:
  - Add explicit test case validating `LM_ADDR` equivalence with `addr + (addr >> 5u)` across powers of 2 and non-powers of 2 up to memory buffer limits.
  - Add test cases covering single-chunk emission, multi-chunk breaks with direct rows, and varying row counts.

**Tests:**
- Build and run `test_opencl_compute_spgemm_part` and `test_opencl_mxm_pipeline`.

**Docs:**
- Document newly added test cases in `tasks/detailed_plan.md`.

**Spec:**
- Unit test coverage for `LM_ADDR` arithmetic correctness.
- Successful verification across various matrix shapes and chunk break paths.

---

### S3: Run quality gates, whole-repo code review, and finalize task #297 [done]

**Code:**
- Run `clang-format` on changed files.
- Perform whole-repo code review.

**Tests:**
- Run full test suite via `python3 ./run_tests.py --build-dir=build`.

**Docs:**
- Run documentation build (`doxygen Doxyfile` and `pdoc`).
- Update `tasks/global_plan.md` marking T28 as `[done #297]`.
- Update hub issue comment mirror.

**Spec:**
- Quality gates pass (PASS).
- Commit message follows `(297-S3): ...` and carries `Closes #297`.
