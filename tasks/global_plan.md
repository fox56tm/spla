# Global plan: OpenCL mxm

Hub issue: #251
Integration branch: `mxm-opencl` (stacked mode)

## Tasks

| ID | Issue | Description | Status |
|----|-------|-------------|--------|
| T1 | #252 | OpenCL mxm: chunk pool and work distribution | [done #252] |
| T2 | #266 | OpenCL mxm: reusable ARowStorage kernel module | [done #266] |

## Dependencies
- T2 follows T1; it adds a reusable A-row storage module to the same mxm work.

## Conflicts / overlapping changes
- T2 touches `CMakeLists.txt` and `tests/CMakeLists.txt`, which T1 also touched; both changes are additive.

## Shared infrastructure
- None identified yet; per-task reuse is recorded in `tasks/detailed_plan.md`.

## Reuse
- Run the `reusing` checklist when authoring each task.

## Execution order
- T1 done → T2 → remaining sub-issues of #251 → single final PR `mxm-opencl` → `main`.

## Final integration
- Single PR `mxm-opencl` → `main`, on explicit request.
