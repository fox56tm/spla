# Global plan: OpenCL mxm

Hub issue: #251
Integration branch: `mxm-opencl` (stacked mode)

## Tasks

| ID | Issue | Description | Status |
|----|-------|-------------|--------|
| T1 | #252 | OpenCL mxm: chunk pool and work distribution | [done #252] |
| T2 | #266 | OpenCL mxm: reusable ARowStorage kernel module | [done #266] |
| T3 | #267 | OpenCL mxm: port SortAndCombine.cuh | [done #267] |

## Dependencies
- T2 follows T1; it adds a reusable A-row storage module to the same mxm work.
- T3 follows T2; it ports the block-local sort/combine utility used by the SpGEMM and merge paths.

## Conflicts / overlapping changes
- T2 touches `CMakeLists.txt` and `tests/CMakeLists.txt`, which T1 also touched; both changes are additive.
- T3 touches `CMakeLists.txt` and `tests/CMakeLists.txt`; its additions are additive to T1 and T2.

## Shared infrastructure
- T3 reuses the generated-kernel workflow, `CLProgramBuilder`, `CLAccelerator` limits, `LM_ADDR`/`LM_SIZE`, and `spla::Status` already used by T1 and T2; per-task reuse is recorded in `tasks/detailed_plan.md`.

## Reuse
- Run the `reusing` checklist when authoring each task.

## Execution order
- T1 done → T2 → remaining sub-issues of #251 → single final PR `mxm-opencl` → `main`.

## Final integration
- Single PR `mxm-opencl` → `main`, on explicit request.
