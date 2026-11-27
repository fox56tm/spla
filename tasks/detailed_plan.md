# Detailed plan: OpenCL mxm: port updateMinValue and updateMaxValue (task #273)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/273-update-min-max`, created from `mxm-opencl`.

This increment ports the four device helpers from `GALATIC/include/device/HelperFunctions.cuh:739-786` into a new reusable `spla::cl_mxm` OpenCL helper module. It preserves the local per-item min/max seeding from `*sv`, the warp-wide min/max reduction whose result is valid in lane 0, the single lane-0 `atomicMin`/`atomicMax` update, the unrolled bounded `num` array overloads, and GALATIC's `INDEX_TYPE = uint32_t` use. No public C/C++ or Python API is changed.

### S1: Typed warp min/max update helpers [done a20ff935]

**Code:** add `src/opencl/kernels/mxm_helper_functions.cl` and regenerate `src/opencl/generated/auto_mxm_helper_functions.hpp` with `generate.py`; add `src/opencl/cl_mxm_helper_functions.hpp` with the builder setup/validation. Reuse `common_def.cl`, the `WARP_SIZE`, `LM_ADDR` and `LM_SIZE` conventions from `common_func.cl`, the generated-kernel workflow, `CLProgramBuilder`, `spla::Status`, and the OpenCL test pattern of `test_opencl_mxm_chunk`. Register a new test binary in `tests/CMakeLists.txt` with the same include directories as the other mxm OpenCL tests. Do not modify modules from tasks T1-T8.

**Tests:** add `tests/test_opencl_mxm_helper_functions.cpp` covering: generated source contains no kernels; host builder defines and validation; scalar min/max with a single warp and with a 128-item multi-warp workgroup; array min/max with `num == UPDATE_VALUE_COUNT` and with `num < UPDATE_VALUE_COUNT` (out-of-range tail entries set to values that must be ignored); seeding from the current shared value for both directions; and a concurrent multi-work-item update that reaches the true global min/max. Always initialize `*sv` to the identity boundary (`UINT_MAX` for min, `0` for max) unless the test explicitly checks seeding. Read all results with blocking buffer reads. Skip device cases only when the OpenCL accelerator is unavailable; never weaken an assertion.

**Docs:** mark S1 done in `tasks/detailed_plan.md` with its commit hash, add the implementation design notes below, mark task #273 `[done #273]` in `tasks/global_plan.md`, and mirror both plans to their issue comments. No public API docs are required; the generated source and private header are the source of truth for these device helpers. The last subtask commit carries `Closes #273` as a standalone line.

**Spec:**
- Source layout: new `mxm_helper_functions.cl` with include guard `SPLA_MXM_HELPER_FUNCTIONS_CL`, including `common_def.cl` and `common_func.cl`. Define `UPDATE_VALUE_TYPE` (default `uint`) and `UPDATE_VALUE_COUNT` (default `8u`, matching GALATIC's `CombineElements = INPUT_ELEMENTS_PER_THREAD + RETAIN_ELEMENTS_PER_THREAD` in `default_scheduling_traits.h`). Use `static inline` functions only; no kernels in the generated source.
- Scalar overloads: `spla_mxm_update_min_value(__global UPDATE_VALUE_TYPE* sv, UPDATE_VALUE_TYPE v, volatile __local UPDATE_VALUE_TYPE* scratch)` and `spla_mxm_update_max_value(...)`. Array overloads: `spla_mxm_update_min_value_array(__global UPDATE_VALUE_TYPE* sv, __private const UPDATE_VALUE_TYPE* values, uint num, volatile __local UPDATE_VALUE_TYPE* scratch)` and the matching max variant, plus `_array_full` convenience wrappers that pass `UPDATE_VALUE_COUNT` to reproduce GALATIC's default `num = N`.
- Lane contract: `lane = get_local_id(0) % WARP_SIZE`, `warp = get_local_id(0) / WARP_SIZE`; every workgroup must be a multiple of `WARP_SIZE`, and all its work items must enter the helper so the barrier counts match. The scratch buffer must have at least `get_local_size(0)` typed entries; use `LM_ADDR(local_id)` indexing for bank-conflict avoidance. For the 32-lane CUDA/CUB case `WARP_SIZE` is 32; the generated helper also works with other power-of-two wave sizes reported by `CLAccelerator`.
- Local reduce: each lane writes its candidate to scratch, then for `offset = 1; offset < WARP_SIZE; offset <<= 1` a lane combines its accumulator with `scratch[LM_ADDR(local_id + offset)]` when `lane + offset < WARP_SIZE`, with a barrier after each step before the next read. With `WARP_SIZE == 32` this is exactly the offsets `1, 2, 4, 8, 16`. This is the portable OpenCL analogue of `cub::WarpReduceShfl`: CUB's `ReduceImpl` iterates five `ReduceStep` calls with `1 << STEP` shuffle-down offsets, and `cub::Min`/`cub::Max` select the smaller/larger value; the aggregate is valid only in lane 0. No per-lane atomic is introduced.
- Atomic update: after the reduction, only the lane with `lane == 0` calls `atomic_min(sv, res)` or `atomic_max(sv, res)`. With multiple warps, each warp's lane 0 issues one atomic, matching GALATIC's `if (laneid() == 0) atomicMin/Max` executed once per hardware warp.
- Array seeding: initialize `v = *sv` before the unrolled loop `#pragma unroll for (i = 0; i < UPDATE_VALUE_COUNT; ++i) if (i < num) v = min/max(v, values[i]);`, exactly as GALATIC seeds `v = sv` and guards each unrolled item with `i < num`. The scalar overloads do not read `*sv` locally.
- Host wrapper: `cl_mxm::HelperFunctionsConfig { ref_ptr<Type> value_type; uint value_count = 8u; }`, `validate_mxm_helper_functions_config()` (reject null type, non-atomic `float`/`bool` types, zero count, and counts above the GALATIC-compatible maximum of 8), and `setup_mxm_helper_functions_builder()` adding `UPDATE_VALUE_TYPE` via `add_type`, `UPDATE_VALUE_COUNT` via `add_define`, name `mxm_helper_functions`, and `source_mxm_helper_functions`. The caller supplies the runtime `WARP_SIZE` and `LM_NUM_MEM_BANKS` defines, as other mxm OpenCL modules do.
- CUB observation: `cub::WarpReduce<T>` selects `WarpReduceShfl` for power-of-two logical warps; for `uint` its `TempStorage` is `NullType` (GALATIC declares it on the stack), and the reduction is synchronization-free in CUDA. OpenCL has no portable direct equivalent, so the local-memory butterfly is used instead of a naive serial scan; its logarithmic depth and lane-0 result semantics are preserved.

## Design Notes (discovered during planning)

### User guidance recorded verbatim

- From the task description: "Simplifying the implementation without a reason is not allowed."
- From the task description: "If you have doubts, uncertainty, or ambiguity, ask immediately."
- From the task description: "If you see are cub primitives,which don't have a direct OpenCL or spla direct analog, you need to observe how they work(in cub/), so that you don’t end up writing a naive or inefficient implementation."
- From the answer to the module question: "New mxm module (Recommended)".
- From the answer to the reduction question: "Local-memory butterfly (Recommended)".
- From the answer to the type question: "Macro-typed, uint default (Recommended)".
- From the answer to the lane contract question: "Local size multiple of 32 (Recommended)".

### Warp-reduction decision

`cub::WarpReduce<uint>` uses five shuffle-down steps and yields the aggregate only in lane 0. The OpenCL port uses five barrier-separated local-memory exchange steps and keeps the same lane-0 aggregate convention. The extra local memory and barriers are required because OpenCL C has no portable shuffle primitive; the logarithmic depth and single atomic per warp keep the implementation efficient rather than naive.

## Design Notes (discovered during implementation)

### Runtime program defines

`CLProgramBuilder` prepends only `source_common_api`; it does not inject the defaults from `common_def.cl`. Generated sources must still be built with caller-provided `WARP_SIZE` and `LM_NUM_MEM_BANKS` defines, otherwise the OpenCL compiler rejects `lane % WARP_SIZE` and `LM_ADDR`. The test program adds both from `CLAccelerator`, matching the existing mxm OpenCL modules.

### Reserved OpenCL identifier

OpenCL C reserves `local` as an address-space qualifier. The first array-overload build failed with `error: expected identifier or '('` at a variable named `local`; it was renamed to `local_value` in both min and max overloads. No algorithmic change was needed.

### Generic warp width

The reduce loop uses `for (offset = 1; offset < WARP_SIZE; offset <<= 1)` instead of five hard-coded steps. For the CUDA/CUB 32-lane case this produces exactly `1, 2, 4, 8, 16`, while also preserving correctness when `CLAccelerator::get_wave_size()` reports another power-of-two width. Tests derive their local sizes and expected lane-0 exclusions from the runtime wave size.
