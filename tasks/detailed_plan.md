# Detailed Plan: #324 — OpenCL mxm: optimize merge_max_chunks and block_scan subgroups

## Subtasks

### S1: Add subgroup scan path to `SPLA_DEFINE_BLOCK_SCAN` in `block_scan.cl` [done 8dc7e430]

**Code:** `src/opencl/kernels/block_scan.cl`, `src/opencl/generated/auto_block_scan.hpp` (via `python ./generate.py`), `src/opencl/cl_block_scan.hpp` (comments/docs if needed).
**Tests:** `tests/test_opencl_block_scan.cpp` (add a test exercising `SPLA_DEFINE_BLOCK_SCAN` with a custom associative operator under both `SPLA_HAS_SUBGROUPS == 1` and `SPLA_HAS_SUBGROUPS == 0`).
**Docs:** Update comments in `src/opencl/kernels/block_scan.cl` / `src/opencl/cl_block_scan.hpp` documenting the subgroup specialization of `SPLA_DEFINE_BLOCK_SCAN`.

**Spec:**
- Under `SPLA_HAS_SUBGROUPS == 1`, implement `SPLA_DEFINE_BLOCK_SCAN(name, type, op, identity)` using subgroup-level scan instead of 4-barrier SLM raking:
  - Each thread reduces its `items = size / threads` elements in `values[base .. base + items - 1]` into `thread_agg`.
  - Intra-subgroup inclusive scan of `thread_agg` using `sub_group_shuffle_up` (splitting `type` into `uint` words via a union when `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1`, or SLM/sub_group_broadcast fallback when `SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 0`).
  - Last lane of each subgroup broadcasts/writes `sg_aggregate` to `values[LM_ADDR(sg_id * items + items - 1u)]` across 1 barrier.
  - Each thread scans the `num_sg` subgroup aggregates to get `sg_prefix` and computes its exclusive `running` prefix, then scans its `items` elements in `values` across 1 barrier.

### S2: Optimize `mxm_merge_max_chunks.cl` (samples, propagation, `take_elements`, `index_ptr`) [done]

**Code:** `src/opencl/kernels/mxm_merge_max_chunks.cl`, `src/opencl/generated/auto_mxm_merge_max_chunks.hpp` (via `python ./generate.py`), `src/opencl/cl_mxm_merge_max_chunks.hpp` (if scratch/comments need update).
**Tests:** `tests/test_opencl_mxm_merge_max_chunks.cpp`, `tests/test_opencl_mxm_pipeline.cpp`, and 3-iteration GraphBLAS comparison in `bench/`.
**Docs:** Update kernel comments in `src/opencl/kernels/mxm_merge_max_chunks.cl` and `src/opencl/cl_mxm_merge_max_chunks.hpp`.

**Spec:**
- **Parallel `spla_mmc_load_samples`:** Iterate `for (uint idx = lid; idx < (uint) common->num_chunks * MMC_PATH_OPTIONS; idx += threads)` with `wip = idx / MMC_PATH_OPTIONS` and `sample = idx % MMC_PATH_OPTIONS` so all up to 128 samples are loaded in parallel in 1 step.
- **Single-barrier `down_stream_count` propagation:** Ping-pong `down_stream_count[2][LM_SIZE(MMC_THREADS + 1u)]` and `changed[2]` in `MxMMergeMaxChunksSample` so each iteration reads `down_stream_count[parity][lid + 1u]`, writes `down_stream_count[parity ^ 1u][lid]`, aggregates `changed` via `sub_group_any(changed)` (under `SPLA_HAS_SUBGROUPS == 1`), resets `changed[parity ^ 1u] = 0u` on `lid == 0u`, and issues 1 `barrier(CLK_LOCAL_MEM_FENCE)`.
- **Parallel `take_elements` search:**
  - Under `SPLA_HAS_SUBGROUPS == 1`: assign chunks per subgroup (`for (uint chunk = sg_id; chunk < (uint) common.num_chunks; chunk += num_sg)`), scan `start + sg_lid` by `sg_size`, reduce with `sub_group_reduce_min(current)`, and write `common.take_elements[chunk]` and `common.completed = 0u` on `sg_lid == 0u` with 0 in-loop barriers and 1 barrier after the loop.
  - Under `SPLA_HAS_SUBGROUPS == 0`: initialize `common.take_elements[lid] = end` before the loop (1 barrier), loop over chunks without in-loop barriers using `spla_mmc_local_atomic_min(&common.take_elements[chunk], i + 1u)`, then 1 barrier after the loop and update `common.completed = 0u`.
- **Hoist loop-invariant `spla_mmc_index_ptr`:** Compute `const __global MMC_INDEX_TYPE* indices = spla_mmc_index_ptr(...)` outside the inner `for (uint i = ...)` loop in `take_elements` search (and `spla_mmc_load_samples`).

### S3: Remove stale `spla_chunk_multiplier` references in `test_opencl_mxm_chunk.cpp` [done]

**Code:** None.
**Tests:** `tests/test_opencl_mxm_chunk.cpp`.
**Docs:** `tasks/detailed_plan.md`, `tasks/global_plan.md`.

**Spec:**
- Remove calls/assertions to `spla_chunk_multiplier` (removed in `610a4c03`) in `tests/test_opencl_mxm_chunk.cpp` so `test_opencl_mxm_chunk` compiles and passes.
