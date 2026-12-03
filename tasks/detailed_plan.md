# Detailed plan: #320 — Add reusable CLBufferPool owned by CLAccelerator and use it in mxm

## Subtasks

### S1: Add `CLBufferPool` and wire it into `CLAccelerator` [done]
- **Code**:
  - Add `src/opencl/cl_buffer_pool.hpp` and `src/opencl/cl_buffer_pool.cpp` implementing `CLBufferPool : public CLAlloc` with best-fit `acquire(bytes, flags)`, `release(buffer)`, `release_all()`, `clear()`, `ScopeGuard`, limit/OOM eviction of free entries, and inspection helpers (`entry_count()`, `active_count()`, `free_count()`, `total_bytes()`, `set_max_bytes()`).
  - Register `cl_buffer_pool.cpp` and `cl_buffer_pool.hpp` in `CMakeLists.txt`.
  - Own `std::unique_ptr<CLBufferPool> m_buffer_pool` in `CLAccelerator` (`src/opencl/cl_accelerator.hpp`, `src/opencl/cl_accelerator.cpp`) and expose `get_buffer_pool()`.
- **Tests**:
  - Add `tests/test_opencl_buffer_pool.cpp` (registered in `tests/CMakeLists.txt`) covering best-fit `acquire`, `release` / `release_all` / `ScopeGuard` reuse without releasing `cl_mem`, `cl_mem_flags` separation, `sub-buffer` creation on top-level pooled buffers, limit eviction, and `clear()`.

### S2: Integrate `CLBufferPool` into `mxm` pipeline and merge queue safety [pending]
- **Code**:
  - Update `src/opencl/cl_mxm_pipeline.hpp` (`multiply_unfiltered`, `multiply`, `ClMxmStaging`, `ClMxmMergeQueues`, `cl_mxm_grow`) to acquire all temporary `mxm` buffers (including `num_merge_blocks`, `ChunkPool`, `WorkSplitState`, `ClMxmStatus`, merge scratch/restart buffers, `prefix_sum`/`assign_combine_scan` carries, and `ClMxmStaging` via `CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR`) from `CLAccelerator::get_buffer_pool()`, while keeping `R.Ap`/`R.Aj`/`R.Ax` owned by `CLCsr<T>` (`cl_csr_resize`).
  - Update `src/opencl/cl_mxm_work_split.hpp`, `src/opencl/cl_mxm_assign_combine_blocks.hpp`, and `src/opencl/cl_mxm_assign_combine_scan.hpp` so `dummy` buffers are allocated through `CLAlloc*` (`CLBufferPool`) instead of direct `cl::Buffer` calls.
  - Ensure `ClMxmTempGuard` is declared before all pooled local `cl::Buffer`s/sub-buffers so `release_all()` runs after local handles are destroyed, and ensure `~ClMxmMergeQueues()` synchronizes secondary queues if an early return occurs before `make_source_wait()`.
- **Tests**:
  - Add tests in `tests/test_opencl_mxm_pipeline.cpp` verifying buffer pool reuse across repeated `mxm` calls, non-pooling of `R` (`R.Ap`, `R.Aj`, `R.Ax`), and `ClMxmMergeQueues` early-return synchronization.
