# Detailed plan: align direct OOM completion semantics (task #289)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/289-direct-oom-semantics`, created from `mxm-opencl`.

Task #289 fixes the reference divergence found during the task #288 GALATIC audit: on direct chunk allocation failure and direct pointer allocation failure, SPLA publishes the OOM bits into `completion_status[group]` and `chunk_counter[group]`, while GALATIC only ORs the run-flag bits and returns. Source of truth is `GALATIC/include/device/acSpGEMM_SpGEMM.cuh:292-322`. Non-direct chunk publication descriptors remain unchanged.

### S1: Return from direct OOM without publishing completion state [done]

**Code:** in `src/opencl/kernels/mxm_compute_spgemm_part.cl`, remove the `lid == 0u` publication block from the `common.direct_alloc_failed` early-return path so neither `completion_status[group]` nor `chunk_counter[group]` is written after direct pool/pointer OOM. Keep the existing `atomic_or(run_flags + group, ...)` bits, the partial `chunk_pointer_position` publication, and all non-direct `csp_emit_chunk_range` descriptor writes unchanged. Regenerate `src/opencl/generated/auto_mxm_compute_spgemm_part.hpp` with `python ./generate.py`. Reuse the existing early-return path; no new status field or helper is introduced.

**Tests:** update `tests/test_opencl_compute_spgemm_part.cpp` so `DirectChunkPoolOomSetsRunFlagOnly` asserts `run_flags[0] == 1u` and untouched `completion[0] == 0u`, and `RestartAfterPartialPointerPublication` asserts `run_flags[0] == 2u`, untouched `completion[0] == 0u`, and untouched `chunk_counters[0] == 0u`. Keep the retry path resetting completion state before the second run and keep all non-direct descriptor tests unchanged. The pointer OOM test already asserts that no chunk pointer was published.

**Docs:** record in this plan that GALATIC's direct OOM path returns after `atomicOr(run_flag, 0x1)` or `atomicOr(run_flag, 0x2)` without writing `completion_status` or `chunk_counter`, and that the public/private API is unchanged, so no Doxygen/pdoc update is required. Mark T20 done in `tasks/global_plan.md`. Mirror the detailed plan to issue #289.

**Spec:**
- Direct pool OOM sets `CHUNK_FAIL_POOL` in `run_flags[group]`; direct pointer OOM sets `CHUNK_FAIL_POINTERS`.
- `completion_status[group]` retains its pre-call value on both direct failure paths.
- `chunk_counter[group]` retains its pre-call value on both direct failure paths.
- Non-direct `csp_emit_chunk_range` may still publish a restart descriptor when its own chunk allocation fails; this behavior is out of scope.
- Focused compute tests must pass with zero failures and zero skipped tests.

**Finding:** the previous direct failure block wrote `completion_status[group] = run_flags[group]`, causing tests to expect `1u` or `2u` in completion even though GALATIC leaves completion untouched. It also wrote `chunk_counter[group]`, which GALATIC does not do on this path. Both writes are removed so a direct OOM is detected only through run flags.

### Design notes

- User guidance recorded verbatim: "yes, you need to rework this and tests also."
- GALATIC reference: `GALATIC/include/device/acSpGEMM_SpGEMM.cuh:292-322`; SPLA audit finding: direct OOM publication at `src/opencl/kernels/mxm_compute_spgemm_part.cl:642-645` before the fix.
- CUB/GALATIC run-flag semantics were inspected previously under `cub/` and `GALATIC/`; no new primitive or status channel is introduced.

## Verification

One subtask commit `(289-S1): ...` includes `Closes #289` and `Closes #251` as standalone lines. Focused build and `test_opencl_compute_spgemm_part` after the subtask; full Release quality gate with clang-format, build, all tests, `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla` before integration.
