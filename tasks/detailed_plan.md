# Detailed plan: #312 Detect OpenCL 3.0 `__opencl_c_subgroups` in `CLAccelerator` and guard `cl_khr_subgroups` pragma

## Subtasks

### S1: Detect OpenCL 3.0 `__opencl_c_subgroups` in `CLAccelerator::set_device`, guard `cl_khr_subgroups` pragma, regenerate headers, add OpenCL 3.0 subgroup tests, and finalize `#312` [done]

**Code:**
- `src/opencl/cl_accelerator.cpp` & `src/opencl/cl_accelerator.hpp`:
  - Add a shared anonymous-namespace helper `query_device_name_versions` (compatible with `CL_HPP_TARGET_OPENCL_VERSION 120`, using `::clGetDeviceInfo` and local `CLNameVersion { cl_version version; char name[64]; }` layout) for `CL_DEVICE_OPENCL_C_ALL_VERSIONS` (`0x1066`) and `CL_DEVICE_OPENCL_C_FEATURES` (`0x106F`).
  - Update `m_opencl_c_major` / `m_opencl_c_minor` from the maximum `(major, minor)` reported by `CL_DEVICE_OPENCL_C_VERSION` and `CL_DEVICE_OPENCL_C_ALL_VERSIONS` using `CL_VERSION_MAJOR` / `CL_VERSION_MINOR`.
  - Detect OpenCL 3.0 `__opencl_c_subgroups` in `CL_DEVICE_OPENCL_C_FEATURES` alongside the OpenCL 2.x `cl_khr_subgroups` check in `CL_DEVICE_EXTENSIONS`, and verify `CL_DEVICE_MAX_NUM_SUB_GROUPS` (`0x105C`) is `> 0` whenever that query succeeds.
- `src/opencl/kernels/block_scan.cl`, `src/opencl/kernels/mxm_compute_spgemm_part.cl`, and `src/opencl/kernels/sort_and_combine_device.cl`:
  - Guard `#pragma OPENCL EXTENSION cl_khr_subgroups : enable` inside `#ifdef cl_khr_subgroups` under `#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)`.
- `src/opencl/generated/auto_*.hpp`: regenerate via `python3 generate.py`.
- Reuse `CLProgramBuilder` (`SPLA_HAS_SUBGROUPS` injection and `-cl-std=CL3.0` selection when `get_opencl_c_major() >= 3`), `CLAccelerator`, `CL_VERSION_MAJOR`/`CL_VERSION_MINOR`, and `generate.py`.

**Tests:**
- `tests/test_opencl_block_scan.cpp`: extend `subgroup_detection_and_program_builder` (or add focused assertions) to verify OpenCL 3.0 devices reporting `__opencl_c_subgroups` in `CL_DEVICE_OPENCL_C_FEATURES` report `get_opencl_c_major() >= 3`, `has_subgroups() == true`, and compile/execute `SPLA_HAS_SUBGROUPS == 1` (`run_block_scan_int` + explicit `SPLA_HAS_SUBGROUPS=1` probe).
- `tests/test_opencl_sort_and_combine.cpp`: verify `SPLA_HAS_SUBGROUPS == 1` compiles and passes on OpenCL 3.0 devices (asserting `#ifdef cl_khr_subgroups` guard in `source_sort_and_combine_device` and explicitly testing `force_has_subgroups = 1` when `accelerator->has_subgroups()` is true alongside default and `0` fallback).
- `tests/test_opencl_compute_spgemm_part.cpp`: verify `SPLA_HAS_SUBGROUPS == 1` compiles and passes on OpenCL 3.0 devices (explicit `SPLA_HAS_SUBGROUPS = 1` verification alongside default and `SPLA_HAS_SUBGROUPS = 0` in `SubgroupAndFallbackEquivalenceWithDirectSplit`).
- Run `python ./build.py --build-dir=build --build-type=Release --tests=YES`, `python ./run_tests.py --build-dir=build` (plus focused GPU OpenCL test binaries including `test_opencl_mxm` and `test_opencl_mxm_pipeline`), `clang-format --dry-run -Werror`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`.

**Docs:**
- Update Doxygen comments in `src/opencl/cl_accelerator.hpp` (`has_subgroups()`, `get_opencl_c_major()`, `get_opencl_c_minor()`) and `src/opencl/cl_block_scan.hpp` (`run_block_scan_int`) to document OpenCL 3.0 `__opencl_c_subgroups` support alongside OpenCL 2.x `cl_khr_subgroups`.
- Update `tasks/global_plan.md` with T40 / `#312` (`Closes #312` in the S1 commit).

**Spec:**
- Compatible with `CL_HPP_TARGET_OPENCL_VERSION 120` and `CL_HPP_MINIMUM_OPENCL_VERSION 120`.
- Preserves OpenCL 2.x `cl_khr_subgroups` detection and OpenCL 1.2 fallback (`m_has_subgroups == false`) when neither OpenCL 2.x `cl_khr_subgroups` nor OpenCL 3.0 `__opencl_c_subgroups` is available (or when `CL_DEVICE_MAX_NUM_SUB_GROUPS == 0`).
- Preserves `#ifdef cl_khr_subgroups` compatibility on OpenCL 2.x platforms that require the extension pragma while avoiding warnings/errors on OpenCL 3.0 platforms (e.g. Intel NEO) that expose `__opencl_c_subgroups` without `cl_khr_subgroups`.
