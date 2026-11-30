# Detailed plan: Optimize Block Radix Sort via CUB ScanCounters (task #296)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/296-optimize-block-radix-sort-cub-scancounters`, created from `mxm-opencl`.

Task: "Optimize Block Radix Sort via CUB ScanCounters: replace the sequential prefix accumulation in SPLA's block radix sort with CUB's parallel ScanCounters algorithm."

Currently, SPLA's block radix sort in `spla/src/opencl/kernels/block_radix_sort.cl` performs a nested serial accumulation across all radix digits (16) and all threads:
```c
for (uint digit = 0u; digit < SPLA_BLOCK_RADIX_DIGITS; ++digit) {
    global_prefix[digit] = running;
    for (uint other = 0u; other < threads; ++other) {
        running += scratch->radix.digits[digit][other];
    }
}
```
For 128 threads, every thread sequentially executes 16 * 128 = 2048 inner loop iterations.
In CUB (`cub/cub/block/block_radix_rank.cuh`), this is replaced by the parallel `ScanCounters` algorithm:
1. Two 16-bit counters (`DigitCounter` / `ushort`) are packed into one 32-bit word (`PackedCounter` / `uint`).
2. Digits are partitioned into 8 counter lanes (0..7) and 2 sub-counters (0..1). A 9th lane is added for padding (`PADDED_COUNTER_LANES = 9`, `RAKING_SEGMENT = 9`), ensuring coprime bank stride (9 vs 32) and completely eliminating shared memory bank conflicts.
3. Storage is aliased between `ushort digit_counters[9][threads][2]` and `uint raking_grid[threads][9]`.
4. Raking Upsweep: Each thread reduces its 9 words of `raking_grid` into a single `raking_partial`.
5. BlockScan: A parallel block prefix scan over `raking_partial` across `threads` produces `exclusive_partial` and `block_aggregate`. A prefix callback seeds `block_prefix = (block_aggregate & 0xffffu) << 16u`, shifting the total count of sub-counter 0 into the upper 16 bits to serve as the initial prefix for sub-counter 1.
6. Raking Downsweep: Each thread performs an in-place sequential exclusive scan over its 9 `raking_grid` words starting from `exclusive_partial`.
7. Rank Extraction: Each key's rank is computed in O(1) as `thread_prefix + digit_counters[lane][thread_id][sub]`.

### S1: Replace sequential counter accumulation with CUB parallel ScanCounters in block_radix_sort.cl [done]

**Code:**
In `src/opencl/kernels/block_radix_sort.cl`:
- Define `SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES 9u`, `SPLA_BLOCK_RADIX_RAKING_SEGMENT 9u`, `SPLA_BLOCK_RADIX_PACKING_RATIO 2u`.
- Update `SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH` to define `radix` with:
  ```c
  struct {
      union {
          ushort digit_counters[SPLA_BLOCK_RADIX_PADDED_COUNTER_LANES][threads][SPLA_BLOCK_RADIX_PACKING_RATIO];
          uint   raking_grid[threads][SPLA_BLOCK_RADIX_RAKING_SEGMENT];
      } aliasable;
      uint scan_storage[threads];
  } radix;
  ```
- Update `SPLA_DEFINE_BLOCK_RADIX_SORT` to implement `ScanCounters`:
  - Reset counters: each thread zeroes its 9 raking words in `scratch->radix.aliasable.raking_grid[thread_id]`.
  - Item counting: each thread computes `digit = (keys[i] >> bit) & mask`, `lane = digit & 7`, `sub = digit >> 3`, records `prefixes[i] = (uint) scratch->radix.aliasable.digit_counters[lane][thread_id][sub]`, and increments `scratch->radix.aliasable.digit_counters[lane][thread_id][sub]`.
  - Upsweep: each thread sums its 9 raking words into `raking_partial`.
  - BlockScan: Kogge-Stone inclusive scan on `scratch->radix.scan_storage`, extract `block_aggregate = scratch->radix.scan_storage[threads - 1u]`, compute `block_prefix = (block_aggregate & 0xffffu) << 16u`, and `exclusive_partial = (thread_id == 0u ? 0u : (scratch->radix.scan_storage[thread_id] - raking_partial)) + block_prefix`.
  - Downsweep: sequential in-place scan of 9 raking words seeded with `exclusive_partial`.
  - Rank extraction: `ranks[i] = prefixes[i] + (uint) scratch->radix.aliasable.digit_counters[lane][thread_id][sub]`.
- Regenerate embedded OpenCL headers via `python3 ./generate.py`.

**Tests:**
Run existing focused OpenCL tests:
`test_opencl_sort_and_combine`, `test_opencl_mxm_merge_simple`, `test_opencl_mxm_merge_max_chunks`, `test_opencl_mxm_merge_generalized`, `test_opencl_compute_spgemm_part`.

**Docs:**
Document the CUB ScanCounters algorithm, raking grid layout, and Kogge-Stone block scan in `spla/src/opencl/kernels/block_radix_sort.cl` comments and this plan.

**Spec:**
- Sequential nested loops over digits and threads are replaced with parallel ScanCounters.
- Scratch memory size per thread decreases from 64 words to 40 words.
- All existing sort and combine tests pass without regression.

### S2: Add focused block radix sort unit tests for various thread and item configurations [done]

**Code:**
In `tests/test_opencl_sort_and_combine.cpp`:
- Add test suites for sort and combine covering:
  - Different thread configurations: small blocks (threads = 4, 16), medium blocks (threads = 32, 64), standard blocks (threads = 128).
  - Reverse/descending input order.
  - All-identical keys (stressing counter accumulation in a single digit).
  - Keys spanning across all 16 radix digits (stressing packing ratio and sub-counter transitions).
  - Sparse keys with random digits.

**Tests:**
Compile and run `test_opencl_sort_and_combine`. Verify all newly added test cases pass.

**Docs:**
Record newly added test scenarios in `tasks/detailed_plan.md`.

**Spec:**
- Comprehensive coverage of block radix sort across multiple block thread counts and key distributions.

### S3: Run quality gates, whole-repo code review, and finalize task #296 [done]

**Code:**
- Check style with `clang-format`.
- Fix any code review findings.

**Tests:**
- Run full test suite via `python3 ./run_tests.py --build-dir=build`.

**Docs:**
- Run documentation build (`doxygen Doxyfile` and `pdoc`).
- Update `tasks/global_plan.md` marking T27 as `[done #296]` and update the hub mirror.

**Spec:**
- Quality gate passes (PASS).
- Commit message follows `(296-S3): ...` and carries `Closes #296`.
