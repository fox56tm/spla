# Detailed Plan: #345 — OpenCL mxm: keep SLM under 32 KiB for retain=2 on pair semirings

## Subtasks

### S1: Union radix-sort exchange, remove `CspTempMem.setup` bank-padding, and enable `RETAIN = 2` [done]

**Code:**
- `src/opencl/kernels/sort_radix.cl`:
  - In `SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH`, change `exchange` from `struct { key_type keys[slots]; payload_type payloads[slots]; } exchange;` to `union { key_type keys[slots]; payload_type payloads[slots]; } exchange;`.
  - In `SPLA_DEFINE_BLOCK_RADIX_SORT`, split the exchange into two sequential phases separated by `barrier(CLK_LOCAL_MEM_FENCE)`:
    1. Scatter `keys[i]` to `scratch->exchange.keys[exchange_addr(ranks[i])]`, `barrier(CLK_LOCAL_MEM_FENCE)`, gather `keys[i]` from `scratch->exchange.keys[exchange_addr(thread_id * items + i)]`.
    2. `barrier(CLK_LOCAL_MEM_FENCE)`, scatter `payloads[i]` to `scratch->exchange.payloads[exchange_addr(ranks[i])]`, `barrier(CLK_LOCAL_MEM_FENCE)`, gather `payloads[i]` from `scratch->exchange.payloads[exchange_addr(thread_id * items + i)]`.
  - Verify `radix_sort_local` in `sort_radix.cl` has no `exchange` buffer and remains consistent.
- `src/opencl/kernels/mxm_compute_spgemm_part.cl`:
  - Remove `LM_SIZE(...)` padding on `CspTempMem.setup.direct_scan` and `CspTempMem.setup.compact` (`columns`, `values`, `rows`, `work`), and replace `LM_ADDR(...)` with direct indexing at their access sites (`spla_block_scan_sum_uint_scalar` still fits within `CSP_NNZ_PER_BLOCK` = 512 uints).
- `src/opencl/cl_mxm_pipeline.hpp`:
  - Set `CL_MXM_RETAIN_ELEMENTS_PER_THREAD = 2u`.
- Regenerate `src/opencl/generated/*.hpp` via `python ./generate.py`.

**Tests:**
- Run `python ./build.py --build-dir=build --build-type=Release --tests=YES` and `python ./run_tests.py --build-dir=build` (plus GPU run if available).
- Verify SLM size < 32,768 B for `compute_spgemm_part`, `merge_simple`, `merge_generalized`, and `merge_max_chunks` on `pair_plus` with `RETAIN = 2`.
- Run 7 graphs × 5 semirings correctness check against SuiteSparse:GraphBLAS (`bench/run_mxm_bench.sh`).

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (`Closes #345`).

**Spec:**
- Reduces `SacRadixSortScratch`, `MggIndexSortScratch`, `MmcIndexSortScratch`, and `MmcSampleSortScratch` exchange SLM by overlapping `keys` and `payloads`, and saves 384 B in `CspTempMem.setup` so all mxm kernels stay under 32 KiB SLM at `RETAIN = 2` on `pair_*` semirings.
