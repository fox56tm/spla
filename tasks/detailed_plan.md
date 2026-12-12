# Detailed Plan: #340 — OpenCL mxm: reduce register pressure and spills in mxm_merge_simple.cl

## Subtasks

### S1: Eliminate private source arrays, unroll loops, narrow `keys`/`values` scope, and add `restrict` in `mxm_merge_simple.cl` [done]

**Code:**
- `src/opencl/kernels/mxm_merge_simple.cl`:
  - Remove private arrays `source_offset`, `source_value_offset`, `source_index_offset`, and `source_row`; read `common.chunk_offset`, `common.value_offset`, `common.index_offset`, and `common.min_column_id` directly inside the keys/values loading loop (matching `GALATIC/include/device/acSpGEMM_MergeSimple.cuh:220-242`).
  - Add `#pragma unroll` to all `MS_ELEMENTS_PER_THREAD` loops (load, `row_counts` extraction, and output scatter).
  - Narrow the scope of `keys` and `values` to a `{ ... }` block enclosing the load loop and `spla_sac_sort_and_combine_entries`.
  - Add `restrict` to all non-aliasing `__global` pointer parameters of `spla_mxm_merge_simple_kernel`.
- Regenerate `src/opencl/generated/auto_mxm_merge_simple.hpp` via `python ./generate.py`.

**Tests:**
- Run `test_opencl_mxm_merge_simple` and `run_tests.py` (CPU and OpenCL).
- Measure register spill (`//.spill size`, `//.spill flag`, `*_simd*_entry_*.asm` via `IGC_ShaderDumpEnable=1`) and `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` with `LWS=256`.

**Docs:**
- Update `tasks/global_plan.md` and `tasks/detailed_plan.md` (with `Closes #340` on the S1 commit).

**Spec:**
- `common.chunk_offset`, `common.value_offset`, `common.index_offset`, and `common.min_column_id` are in `MxMMergeSimpleCommon` (outside `MxMMergeSimpleScratch`), so they remain live and untouched across `wd_assign_striped` and `spla_sac_sort_and_combine_entries` without needing private array copies.
- All `__global` pointer parameters of `spla_mxm_merge_simple_kernel` point to distinct buffers (note: `CHUNK_MULTI_SEGMENT_PARAMS` may alias `chunks` if unused, so keep `chunks` and segment pointers clean; `block_offsets`, `shared_rows`, `output_row_list_heads`, `output_row_count`, `chunks`, `chunk_alloc`, `chunks_pointers`, `chunk_pointer_alloc`, `run_flag`, `shared_rows_handled`, `chunk_pointer_pos` are disjoint).
