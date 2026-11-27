# Detailed plan: align OpenCL mxm min/max helpers with GALATIC semantics (task #274)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/274-galatic-semantics`, created from `mxm-opencl`.

Task #273 added reusable device helpers from `GALATIC/include/device/HelperFunctions.cuh:739-786`, but three semantic details need correction before compute wiring: fixed 32-lane warp grouping, signed `num`, and an address-space-correct accumulator corresponding to GALATIC's `__shared__` block state. No public C/C++ or Python API is changed.

### S1: fixed 32-lane warp and signed num [done fec52c88]

**Code:** modify `src/opencl/kernels/mxm_helper_functions.cl` and regenerate `src/opencl/generated/auto_mxm_helper_functions.hpp` with `generate.py`. Reuse the existing reduce loop, `LM_ADDR`/`LM_SIZE` bank mapping, generated-kernel workflow, and `CLProgramBuilder`. Do not touch modules from tasks T1-T9 other than this helper and its test.

**Tests:** modify `tests/test_opencl_mxm_helper_functions.cpp`. Keep generated-source, host-wrapper, scalar, array, partial-array, full-wrapper, and seeding coverage for both min and max. Replace accelerator-derived warp width with fixed 32, remove the helper dependency on a runtime `WARP_SIZE` define, add a lane-8/16/24 regression that fails under 8-lane grouping, and add a negative `num` case proving no array values are folded.

**Docs:** mark S1 done in `tasks/detailed_plan.md` with its commit hash, replace the old “Generic warp width” implementation note, mirror the plan to issue #274, and keep the hub global-plan mirror current. No public API docs are required; the generated source and private header remain the device-helper source of truth.

**Spec:**
- Define internal `MXM_WARP_SIZE 32u` in `mxm_helper_functions.cl`. Use it for `lane_id`, `base`, the reduction loop bound, the lane guard, and the lane-0 atomic condition. Do not read `WARP_SIZE` anywhere in this helper; leave `LM_NUM_MEM_BANKS` as a caller-provided define for `LM_ADDR`/`LM_SIZE`.
- Workgroups using these helpers must have a multiple of 32 work items, and all work items in the workgroup must enter each helper call so the barriers match. With `MXM_WARP_SIZE == 32`, the loop offsets are exactly `1, 2, 4, 8, 16`.
- Change `spla_mxm_local_min`, `spla_mxm_local_max`, `spla_mxm_update_min_value_array`, and `spla_mxm_update_max_value_array` to take `const int num`. Loop with `for (int i = 0; i < (int) UPDATE_VALUE_COUNT; ++i) if (i < num)` so negative `num` skips all values, as in GALATIC.
- `_array_full` passes `(int) UPDATE_VALUE_COUNT`, reproducing GALATIC's default `num = N`.
- Tests use fixed host constant `kWarpSize = 32`; local sizes are 32 and 128 regardless of `CLAccelerator::get_wave_size()`. Remove `WARP_SIZE` from the helper program builder and update the define-count assertions accordingly.
- The lane-8/16/24 regression must include non-identity scalar candidates at local IDs 8, 16, and 24. Expected results must include those values; old 8-lane grouping would have treated them as lane 0 and excluded them.
- The negative-`num` test must initialize the shared accumulator to a non-identity value and assert that the result is unchanged after the array update.

### S2: address-space-correct accumulator variants [done b1cb8c29]

**Code:** continue in `src/opencl/kernels/mxm_helper_functions.cl` and regenerate `src/opencl/generated/auto_mxm_helper_functions.hpp`. Factor the common warp reduction once, then add explicit `_global` and `_local` min/max scalar, array, and `_array_full` helpers. Reuse `spla_mxm_local_min`/`spla_mxm_local_max` for per-item folding and keep the lane-0 single-atomic rule for both address spaces.

**Tests:** extend `tests/test_opencl_mxm_helper_functions.cpp`. Retain all global-variant coverage from S1. Add local-accumulator kernels that initialize an `__local` accumulator at local ID 0, call the `_local` helpers, and have lane 0 publish the per-workgroup result to global memory for blocking host reads. Cover scalar min/max, array min/max, `_array_full`, partial `num`, and negative `num`.

**Docs:** mark S2 done in `tasks/detailed_plan.md` with its commit hash, record the address-space rationale in the design notes, mirror the detailed plan to issue #274, mark T10 `[done #274]` in `tasks/global_plan.md`, and mirror the global plan to hub #251. No public API docs are required.

**Spec:**
- Rename current accumulator-taking helpers with explicit `_global` suffixes: `spla_mxm_update_min_value_global`, `spla_mxm_update_max_value_global`, `spla_mxm_update_min_value_array_global`, `spla_mxm_update_max_value_array_global`, and matching `_array_full_global` wrappers. Keep `__global UPDATE_VALUE_TYPE*` accumulator parameters.
- Add `_local` counterparts: `spla_mxm_update_min_value_local`, `spla_mxm_update_max_value_local`, `spla_mxm_update_min_value_array_local`, `spla_mxm_update_max_value_array_local`, and matching `_array_full_local` wrappers. Use `__local UPDATE_VALUE_TYPE*` accumulator parameters so `atomic_min`/`atomic_max` apply to block-local state.
- Both address-space families reuse the same `spla_mxm_warp_reduce_min`/`spla_mxm_warp_reduce_max` and the same local per-item fold helpers. In OpenCL C 1.2 there is no portable generic address space, so short address-space-specific wrappers are required; do not duplicate the reduction algorithm.
- Array variants in both families seed from `*sv` exactly as GALATIC seeds `T v = sv`, then fold only `i < num`, reduce across the 32-lane group, and let lane 0 perform one atomic update.
- Local-variant tests mirror GALATIC's `__shared__ SMem` accumulators at `GALATIC/include/device/acSpGEMM_SpGEMM.cuh:108-167,543-552`: initialization is per workgroup, results are compared per workgroup, and no global cross-workgroup accumulator is assumed.
- Global variants remain an OpenCL extension for standalone/global aggregation coverage. Future compute wiring must use `_local` variants when the accumulator lives in local memory.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the initial follow-up request: "check that your implmemnetatniom match with galatic semantics and do the same."
- From the clarification: "- WARP_SIZE: result is still correct (atomic_min/max is idempotent), but it breaks the agreed fixed-32 contract. Fix to internal MXM_WARP_SIZE 32. See mxm_helper_functions.cl:45,52,90,100, tests at test_opencl_mxm_helper_functions.cpp:50-60,147; GALATIC reference HelperFunctions.cuh:739-786."
- From the clarification: "- num type: no live bug — GALATIC’s array overloads are unused; all 4 calls are scalar (acSpGEMM_SpGEMM.cuh:543-546). But uint -1 folds in all values instead of none. Use int num + (int)i < num. See HelperFunctions.cuh:740-747,774-781 vs mxm_helper_functions.cl:106-145."
- From the clarification: "- Accumulator memory: GALATIC uses __shared__ per block; SPLA uses __global*. Check before wiring into compute. See acSpGEMM_SpGEMM.cuh:543-552 vs mxm_helper_functions.cl:86-103."
- From the workflow decision: "New follow-up task (Recommended)".
- From the semantics decision: "Strict GALATIC (Recommended)".
- From the accumulator API decision: "Global + local variants (Recommended)".

### Fixed GALATIC warp width

`cub::WarpReduce<T>` defaults to `CUB_PTX_WARP_THREADS`, and GALATIC defines `WARP_SIZE 32`; its helpers therefore reduce over fixed 32-lane physical warps. The previous OpenCL helper used the accelerator wave size, which is correct for min/max results because atomic min/max is idempotent, but violates the agreed fixed-32 contract and changes how many lane-0 atomics are issued. S1 replaces that dependency with internal `MXM_WARP_SIZE 32u`, avoiding collisions with the runtime `WARP_SIZE` define used by other OpenCL modules.

### Signed num

GALATIC declares `int num = N` and uses signed `i < num`. The previous unsigned helper turns `num == -1` into a very large positive count, folding all array values instead of none. There is no live GALATIC call site using the array overloads, but exact semantic equivalence requires signed `num`; S1 changes the array helpers and `_array_full` wrappers to signed counts.

### Accumulator address space

GALATIC's four update calls target fields of `__shared__ SMem smem`, so CUDA atomics operate on block-local state. The previous OpenCL helper accepted only `__global*` accumulators. OpenCL C 1.2 has no generic address space, so S2 exposes explicit global and local wrappers while sharing the reduction core. Local variants are the GALATIC-equivalent API for future compute wiring; global variants remain a deliberate OpenCL extension.
