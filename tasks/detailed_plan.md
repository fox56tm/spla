# Detailed plan: align OpenCL mxm run-flag readback with GALATIC (task #293)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/293-single-run-flag`, created from `mxm-opencl`.

Task: "I think in cl_mxm_pipeline: the OpenCL pipeline replaces GALATIC’s single per-restart flag word with per-compute-block flags, forcing an O(block_count) device-to-host readback, host-side OR reduction, and fill-buffer reset on every restart instead of a constant-size read." The confirmed divergence is in the compute stage: `mxm_compute_spgemm_part.cl` indexes `run_flags[group]` (`GALATIC/include/device/acSpGEMM_SpGEMM.cuh:188` reads the one shared `*run_flag`), while `ClMxmStatus` allocates `block_count` flag slots, reads `block_count + 6` words per stage and OR-reduces the flag prefix on the host (`cl_mxm_pipeline.hpp:269,297,603-607,805-809`). The merge kernels already consume one flag word. The port will use one shared flag word for compute and merge, making every status read a constant 7 words.

### S1: Use one shared run flag in the compute kernel and wrapper

**Code:** in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, replace every `run_flags + group` / `run_flags[group]` access with the single shared word (the `status_mask` injection, the chunk-allocation and pointer-allocation failure bits in `csp_emit_chunk_range()` and the kernel, and the initial run-flag read). Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp` with `python ./generate.py` after editing the `.cl` source; never edit the generated header by hand. In `src/opencl/cl_mxm_compute_spgemm_part.hpp`, change `validate_compute_spgemm_part_buffers()` to require one scalar slot for `run_flags` instead of `block_count` slots; keep the per-block `completion_status` and `chunk_counter` buffers unchanged because they carry per-block restart progress. Reuse the existing `atomic_or`, `cl::Buffer` binding and generated-kernel workflow; introduce no new kernel, allocator or host type.

**Tests:** in `tests/test_opencl_compute_spgemm_part.cpp`, reuse the existing `make_buffers()` / `read_result()` / `run_kernel()` harness with a one-word run-flag buffer; change multi-block assertions that indexed `result.run_flags[block]` to the shared word, make the multi-block OOM test assert both failure bits in the shared word rather than a per-block distribution, and remove the redundant one-word-flag validation case that the generic buffer-clearing loop already covers. Keep `StatusMaskStopsBeforeAnyWork` as a multi-block shared-flag regression: a single injected bit must stop every block, leave all per-block completion statuses untouched for a later retry and publish no output.

**Docs:** record in this plan that the compute run flag is one shared word, matching GALATIC's `currentFlag`, and that no public C/C++ or Python API changes (kernel and private wrapper only, so no Doxygen/pdoc action).

**Spec:**
- Every block reads the same flag word at kernel entry; a nonzero word means GALATIC's `0xFFFFFFFF` skip state for that block.
- Failure bits from any block are atomic-ORed into the one word; no block writes run flags by plain store.
- `validate_compute_spgemm_part_buffers()` accepts a one-word `run_flags` buffer for any block count and still rejects a missing buffer.
- `completion_status`, `chunk_counter`, chunk and pointer counters keep their existing per-block or scalar shapes.
- All existing compute correctness, restart and OOM coverage stays enabled with assertions adapted to the shared word.

### S2: Shrink the pipeline status snapshot to constant size

**Code:** in `src/opencl/cl_mxm_pipeline.hpp`, change `ClMxmStatus` from `block_count` flag slots to one flag slot at offset 0, expose a `flag_slot()` accessor as the single source of truth for the flag index, and make `total_slots()`, `cl_mxm_alloc_status()` and `reset_flags()` use the single slot. In `multiply_unfiltered()`, replace the host OR loop after each compute and merge snapshot by reading `compute_snapshot[status_layout.flag_slot()]` / `merge_snapshot[status_layout.flag_slot()]`. Reuse `cl_mxm_sub_buffer()`, `cl_mxm_buffer()`, `ClMxmStaging`, `ClMxmRestartState` and the existing snapshot calls; change no restart growth logic, merge buffers, public adapter or CSR assembly.

**Tests:** in `tests/test_opencl_mxm_pipeline.cpp`, update `packs_status_slots` to assert 7 total slots for any block count, the exact slot indices, a one-word `flags` view, a snapshot of seven words and a `reset_flags()` poison-clearing check. Keep all existing product, cancellation, direct-chunk, empty-input and identity-valued-output cases unchanged so the end-to-end result is checked against the reference.

**Docs:** record in this plan that each compute/merge stage now performs one constant-size pinned status read and one one-word device fill instead of an O(block_count) read, host OR reduction and fill.

**Spec:**
- `ClMxmStatus::total_slots()` is 7 regardless of `block_count`; `flags` is a one-word sub-buffer at slot 0 and all other slot indices shift by `1 - block_count`.
- The status snapshot is read exactly once per compute attempt and once per merge attempt, as before, but carries seven words.
- No host-side OR reduction remains; the flag word is used directly for restart decisions and for `CL_MXM_CHUNK_FAIL`.
- `reset_flags()` fills one word; merge kernels keep receiving the same one-word view.
- Final CSR dimensions and values are unchanged from the pre-change pipeline.

### S3: Review, final gate and task completion

**Code:** update `tasks/global_plan.md` with T24 and mark it `[done #293]` only after this final subtask is integrated. No production code change in this subtask.

**Tests:** after all code-bearing subtasks are committed, perform whole-repo review against `mxm-opencl` until zero findings, then run the full quality gate from `DEVELOPMENT.md`: Release build, full `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`.

**Docs:** record the review and gate result in this plan, mirror the final detailed plan to issue #293 and the final global plan to hub #251, and keep `Algorithm Semantics.md` unchanged because this is a readback/parity fix, not a semantics change.

**Spec:**
- The final `(293-S3)` commit carries standalone `Closes #293`; it does not close hub #251 because other tasks of the batch remain open.
- After the review and gate pass, fast-forward the feature branch into `mxm-opencl`, push the stacked integration branch and delete the feature branch.
- No pull request to `main` is opened.

## Design notes

### User decisions (verbatim)

- "Align as new task (Recommended)"

### GALATIC run-flag semantics

`GALATIC/source/device/Multiply.cuh:374-376` points every block at the same `currentFlag` word for a restart, launches all blocks with that pointer (`:399-444`), copies back the constant-size flags+counters array once per attempt (`:569-571`) and tests only `flagsAndListAllocCounters[run + chunk_pointer_restart_run]`. In the kernel, `GALATIC/include/device/acSpGEMM_SpGEMM.cuh:188` reads `*run_flag` and treats any nonzero value as `0xFFFFFFFF` (stop this block); failure paths OR bits into that same word. Per-block restart progress stays in `completion_status[blockIdx.x]`. The port keeps that split: one shared run flag plus per-block completion status.

### Shared run flag observability

With one shared word, `BothOomBitsTogether` can no longer observe which block set which bit, so it asserts the exact combined failure word, one recorded restart position and the unchanged allocation counters instead of a scheduling-dependent per-block bit distribution. A block that stops because another block set the shared flag returns without writing `completion_status`, matching GALATIC's `*run_flag` early return (`acSpGEMM_SpGEMM.cuh:188-199`); otherwise a stopped block would publish `0xFFFFFFFF` and skip its work forever after the host clears the flag for a retry. `StatusMaskStopsBeforeAnyWork` uses two blocks to assert that no completion status is overwritten by a global stop. Single-bit failure coverage remains in the dedicated pool and pointer restart cases.

### Constant-size status snapshot

`ClMxmStatus` now has one flag slot at offset 0 followed by the six scalar counters, so `total_slots()` is always 7. Each compute attempt and each merge attempt still takes exactly one pinned snapshot, but the read is now constant-size; the host no longer OR-reduces a flag prefix. `reset_flags()` fills only the one flag word. The flag word is read directly for restart decisions and `CL_MXM_CHUNK_FAIL`, matching GALATIC's single `flagsAndListAllocCounters` readback.

### Reuse

- Reuse the existing `atomic_or` OpenCL primitive (direct analog of GALATIC's `atomicOr`), the existing `cl_mxm_sub_buffer()`, `cl_mxm_buffer()` and `ClMxmStaging` helpers, the existing focused-test harnesses, and `generate.py` for embedded kernel sources. No CUB primitive is involved in this readback path; no naive replacement is introduced.

## Verification

Focused build and `OpenCLMxmComputeSpgemmPart.*` / `mxm_pipeline.*` tests after each code-bearing subtask. One commit per subtask, with the `(293-S<n>)` subject format. Whole-task review found two issues: `(293-R1)` made `reset_flags()` fill the one-word view from its own origin instead of offsetting by the slot index again, and `(293-R2)` stopped a globally-halted block from publishing `0xFFFFFFFF` into its completion status, added a multi-block stop assertion and strengthened the both-OOM assertion to both bits. Re-review reached zero findings. Final gate from `DEVELOPMENT.md`: `python ./build.py --build-dir=build --build-type=Release --tests=YES`, `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`. Final gate result: build exit 0, 29 suites / 388 tests passed with 0 `FAILED` and 0 skipped, clang-format v21.1.0 clean, Doxygen and pdoc exit 0. After the gate, fast-forward the task into `mxm-opencl` and mark T24 `[done #293]` in `tasks/global_plan.md`.
