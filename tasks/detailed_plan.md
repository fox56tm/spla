# Detailed plan: OpenCL mxm: port addPotentiallySharedRow (task #272)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/272-add-potentially-shared-row`, created from `mxm-opencl`.

This increment ports the device helper `addPotentiallySharedRow` from `GALATIC/include/device/HelperFunctions.cuh:832-868` into spla's private `spla::cl_mxm` OpenCL chunk module. It preserves the tagged 64-bit row-head protocol, the front/back next-pointer placement, the pending-shared-row marker, and the exact condition under which a row is appended to `shared_rows_tracker`. No public C/C++ or Python API is changed.

### S1: Tagged row-head publication with native 64-bit atomics [done 77eaf21f]

**Code:** extend `src/opencl/kernels/chunk.cl` with a pure decision helper and the device function `spla_chunk_add_potentially_shared_row`, then regenerate `src/opencl/generated/auto_chunk.hpp` with `generate.py`. Extend `src/opencl/cl_mxm_chunk.hpp` with the host-side `shared_row_atomics_status()` guard. Reuse the existing `spla_chunk_write_next_pointer` layout helper, the existing `source_chunk` generated-kernel workflow, the existing `CLProgramBuilder`, and the existing `cl::Buffer`-based OpenCL test pattern in `tests/test_opencl_mxm_chunk.cpp`. Do not add a new CMake target: the helper is part of the chunk module and its tests belong in the existing chunk test binary.

**Tests:** extend `tests/test_opencl_mxm_chunk.cpp` with device kernels and cases that verify: the host guard matches the device extension string; the decision helper covers empty/forced/CAS-success/CAS-failure/pending-bit/no-pending-bit branches; the full device helper publishes the encoded head, writes the previous head into the selected front or back next-pointer slot, clears only the pending bit on the linked value, and updates the tracker and counter exactly when the decision helper requires it; a concurrent multi-work-item case builds one intact linked list and records the row at least once. Initialize both next-pointer slots with distinct sentinels so an incorrect slot choice is detected. Read all results with blocking buffer reads. Skip device cases only when the extension guard reports that the device cannot run the helper; never weaken an assertion.

**Docs:** mark S1 done in `tasks/detailed_plan.md` with its commit hash, add the implementation design notes below, mark task #272 `[done #272]` in `tasks/global_plan.md`, and mirror both plans to their issue comments. No public API docs are required; the generated source and private headers are the source of truth for this device helper. The last subtask commit carries `Closes #272` as a standalone line.

**Spec:**
- Reproduce GALATIC's protocol exactly on spla's representation: a row head is a `ulong` whose low bit is the pending-shared-row marker, bit 1 is the first-row flag, and the remaining bits are the chunk header byte offset in the chunk pool. spla uses 64-bit byte offsets for tagged heads while the chunk allocator itself still uses 32-bit offsets; all tested chunk offsets are 16-byte aligned so the two flag bits remain free.
- Device signature: `spla_chunk_add_potentially_shared_row(uint row, __global uchar* chunks, ulong chunk_offset, int first_row, __global ulong* output_row_list_heads, __global uint* shared_rows_tracker, __global uint* shared_rows_alloc, int force_addlist)`.
- Compute `encoded = chunk_offset | (first_row ? 2UL : 0UL)`. Issue `mem_fence(CLK_GLOBAL_MEM_FENCE)` before publication, then `next = atom_xchg((volatile __global ulong*) (output_row_list_heads + row), encoded)`.
- When `next == 0` and `force_addlist == 0`, perform `atom_cmpxchg((volatile __global ulong*) (output_row_list_heads + row), encoded, encoded | 1UL)` and treat a returned value different from `encoded` as CAS failure. Do not perform this CAS when `next != 0` or when `force_addlist != 0`.
- Factor the branch decision into `spla_chunk_shared_row_should_add_list(ulong next, int force_addlist, int cas_succeeded)`: `next == 0 && force` → add; `next == 0 && !force` → add only on CAS failure; `next & 1` → add; otherwise do not add. The helper clears only bit 0 from `next` before writing it, preserving bit 1 exactly as GALATIC does.
- Write the linked value with `spla_chunk_write_next_pointer(spla_chunk_header(chunks, (uint) chunk_offset), next & ~1UL, first_row)`; `first_row` selects the front slot and any other value selects the back slot.
- If the decision helper returns true, take `p = atomic_add(shared_rows_alloc, 1u)` and write `shared_rows_tracker[p] = row`. Keep the same order: publication and next-pointer write happen before the tracker append.
- Enable 64-bit atomics with `#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable` guarded by `#ifdef cl_khr_int64_base_atomics`. Guard the device helper with the same macro so programs that include `chunk.cl` but do not use the helper still compile on devices without the extension. `shared_row_atomics_status()` returns `NoAcceleration` without an accelerator, `NotImplemented` when `CL_DEVICE_EXTENSIONS` lacks `cl_khr_int64_base_atomics`, and `Ok` otherwise. Future production wrappers must call this guard before building a program that uses the helper.
- No CUB primitive is involved in this function. The CUDA `atomicExch`, `atomicCAS`, and `atomicAdd` calls have direct OpenCL equivalents (`atom_xchg`, `atom_cmpxchg`, `atomic_add`) once `cl_khr_int64_base_atomics` is enabled; no lock-based or naive replacement is introduced.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the task description: "Simplifying the implementation without a reason is not allowed."
- From the task description: "If you see are cub primitives,which don't have a direct OpenCL or spla direct analog, you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- From the answer to the atomic-support question: "Require extension (Recommended)".
- Carried forward from earlier mxm tasks: "Fix to uint (Recommended)" — `INDEX_TYPE` is `uint`, matching GALATIC's only explicit instantiation and spla's mxm row/counter types.

### Atomic-protocol decision

GALATIC uses native 64-bit `atomicExch`/`atomicCAS` on a tagged pointer. The OpenCL port uses native `atom_xchg`/`atom_cmpxchg` on a tagged `ulong` byte offset instead. This preserves the single-word head update and the lock-free pending-marker protocol without adding locks, extra buffers, or host synchronization. Per the user's decision, devices without `cl_khr_int64_base_atomics` are reported through `Status::NotImplemented` rather than emulated.

## Design Notes (discovered during implementation)

### Pending marker after successful CAS

A first publication that finds an empty head intentionally leaves bit 0 set in the head when the marking CAS succeeds. The second publisher is the work item that consumes that marker: it clears bit 0 from the linked value while appending the first chunk. The initial test expected a marker-free head and failed with `0x41` instead of `0x40`; the expectation was corrected because the helper matches GALATIC. This is the mechanism that records "this row has more than one chunk" without a separate flag array.
